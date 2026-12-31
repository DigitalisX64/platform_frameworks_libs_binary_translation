/*
 * Copyright (C) 2016 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "berberis/base/mmap.h"

#include <sys/mman.h>

// region digitalis
#include <fcntl.h>
#include <sched.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <limits>
// endregion
#include <atomic>
// region digitalis
#include <cerrno>
// endregion
#include <cstdint>
#include <cstdlib>
// region digitalis
#include <cstring>
// endregion
#include <random>  // for old versions of GLIBC only (see below)

#include "berberis/base/bit_util.h"
#include "berberis/base/checks.h"
// region digitalis
#include "berberis/base/fd.h"
// endregion

namespace berberis {

// region digitalis
// #if defined(__LP64__) && !defined(__x86_64__)
#if defined(__LP64__)
// endregion
namespace {

// arc4random was introduced in GLIBC 2.36
#if defined(__GLIBC__) && ((__GLIBC__ < 2) || ((__GLIBC__ == 2) && (__GLIBC_MINOR__ < 36)))
uint32_t arc4random_uniform(uint32_t upper_bound) {
  // Fall back to implementation-defined stl random
  static std::random_device random_device("/dev/urandom");
  static std::mt19937 generator(random_device());
  std::uniform_int_distribution<uint32_t> distrib(0, upper_bound);
  return distrib(generator);
}
#endif

void* TryMmap32Bit(MmapImplArgs args) {
  // region digitalis
  // Also used on x86_64 when MAP_32BIT fails because the kernel's MAP_32BIT
  // window (1 GiB to 2 GiB) is full.
  // endregion
  // Outside of x86_64 mapping in the lower 32bit address space
  // is achieved by trying to map at the random 32bit address with
  // hint and then verifying that the resulted map indeed falls in
  // lower 32bit address space. Note that if another mapping already
  // exists "the kernel picks a new address that may or may not
  // depend on the hint." which makes it more difficult.

  constexpr uintptr_t kMinAddress = 0x1'0000;

  // This is always positive hence no sign-extend.
  constexpr uintptr_t kMaxAddress = std::numeric_limits<int32_t>::max();

  // This number is somewhat arbitrary. We want it to be big enough so that it
  // doesn't fail prematurely when 2G space has lower availability, but not too
  // big so it doesn't take forever.
  constexpr size_t kMaxMapAttempts = 512;

  static std::atomic<uintptr_t> saved_hint = 0;
  uintptr_t hint = saved_hint.load();

  uintptr_t arc4_random_upper_bound = kMaxAddress - kMinAddress;

  if (args.size == 0) {
    return MAP_FAILED;
  }

  if (__builtin_usubl_overflow(arc4_random_upper_bound, args.size, &arc4_random_upper_bound)) {
    return MAP_FAILED;
  }
  CHECK_LE(arc4_random_upper_bound, kMaxAddress - kMinAddress);

  if (hint == 0 || hint > (arc4_random_upper_bound + kMinAddress)) {
    hint = arc4random_uniform(static_cast<uint32_t>(arc4_random_upper_bound)) + kMinAddress;
  }

  for (size_t i = 0; i < kMaxMapAttempts; i++) {
    // PROT_NONE, MAP_NORESERVE to make it faster since this may take several attempts.
    // We'll do another mmap() with proper flags on top of this one below.
    void* addr = mmap(bit_cast<void*>(hint),
                      args.size,
                      PROT_NONE,
                      MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE,
                      0,
                      0);
    if (addr == MAP_FAILED) {
      return MAP_FAILED;
    }

    uintptr_t start = bit_cast<uintptr_t>(addr);
    uintptr_t end = start + args.size;

    if (end <= kMaxAddress) {
      saved_hint.store(AlignUpPageSize(end));  // next hint
      return mmap(addr, args.size, args.prot, MAP_FIXED | args.flags, args.fd, args.offset);
    }

    hint = arc4random_uniform(static_cast<uint32_t>(arc4_random_upper_bound)) + kMinAddress;
  }

  saved_hint.store(0);
  return MAP_FAILED;
}

}  // namespace

// region digitalis
// #endif  // defined(__LP64__) && !defined(__x86_64__)
#endif  // defined(__LP64__)

#if defined(__x86_64__)
namespace {

// Only the placement lock may access the stack-backed guest range list.
std::atomic<pid_t> g_mapping_owner{0};
ScopedGuestMappingChange* g_guest_changes = nullptr;
pid_t g_changes_pid = 0;

// Skip occupied VMAs after a collision. Read only the address prefix of each
// line, without stdio or malloc locks that a raw fork child could inherit.
// The map is only a hint: every actual claim uses MAP_FIXED_NOREPLACE.
class MappedRanges {
 public:
  MappedRanges() : fd_(syscall(SYS_openat, AT_FDCWD, "/proc/self/maps", O_RDONLY | O_CLOEXEC, 0)) {
    if (fd_ >= 0) {
      TagHostOwnedFdUnsafe(fd_);
    }
  }
  MappedRanges(const MappedRanges&) = delete;
  MappedRanges& operator=(const MappedRanges&) = delete;
  ~MappedRanges() {
    if (fd_ >= 0) {
      CloseHostOwnedFdUnsafe(fd_);
    }
  }

  enum class Result { kRange, kEnd, kError };

  Result Next(uintptr_t* begin, uintptr_t* end) {
    // Two hexadecimal addresses, a hyphen and a space.
    char prefix[4 * sizeof(uintptr_t) + 2];
    size_t length = 0;
    while (fd_ >= 0) {
      if (pos_ == size_) {
        ssize_t result;
        do {
          result = syscall(SYS_read, fd_, buffer_, sizeof(buffer_));
        } while (result < 0 && errno == EINTR);
        if (result <= 0) {
          return result == 0 && length == 0 ? Result::kEnd : Result::kError;
        }
        pos_ = 0;
        size_ = result;
      }
      char ch = buffer_[pos_++];
      if (ch == '\n') {
        const char* limit = prefix + length;
        auto first = std::from_chars(prefix, limit, *begin, 16);
        if (first.ec != std::errc{} || first.ptr == limit || *first.ptr != '-') {
          return Result::kError;
        }
        auto last = std::from_chars(first.ptr + 1, limit, *end, 16);
        return last.ec == std::errc{} && last.ptr != limit && *last.ptr == ' ' && *begin < *end
                   ? Result::kRange
                   : Result::kError;
      }
      if (length < sizeof(prefix)) {
        prefix[length++] = ch;
      }
    }
    return Result::kError;
  }

 private:
  int fd_;
  char buffer_[4096];
  size_t pos_ = 0;
  size_t size_ = 0;
};

class CodeWindow {
 public:
  static constexpr uintptr_t kSplit = uintptr_t{1} << 31;
  static constexpr uintptr_t kEnd = uintptr_t{1} << 32;

  CodeWindow() {
    uint64_t random;
    ssize_t n;
    do {
      n = syscall(SYS_getrandom, &random, sizeof(random), 0);
    } while (n < 0 && errno == EINTR);
    if (n == sizeof(random)) {
      high_.cursor = kSplit + AlignDownPageSize((random >> 32) % kSplit);
      low_.cursor = kMin + AlignDownPageSize((random & 0xffff'ffff) % (kSplit - kMin));
    }
  }

  void* Allocate(size_t size) {
    if (void* address = Find(high_, size)) {
      return address;
    }
    if (void* address = Find(low_, size)) {
      return address;
    }
    errno = ENOMEM;
    return MAP_FAILED;
  }

  bool Intersects(uintptr_t begin, size_t size) const {
    if (!size || begin >= kEnd) {
      return false;
    }
    size_t rounded;
    if (AlignUpPageSizeOverflow(size, &rounded)) {
      rounded = kEnd;
    }
    uintptr_t end = begin + std::min(rounded, kEnd - begin);
    return CheckPages(AlignDownPageSize(begin), AlignUpPageSize(end), false);
  }

  bool Contains(uintptr_t begin, size_t size) const {
    return size && begin >= kMin && begin < kEnd && size <= kEnd - begin &&
           IsAlignedPageSize(begin) && CheckPages(begin, AlignUpPageSize(begin + size), true);
  }

 private:
  static constexpr uintptr_t kMin = 0x10000;
  // x86-64 Linux uses 4 KiB pages. Keep one bit per page so ELF subranges
  // and even single-page allocations have exact protection boundaries.
  static constexpr size_t kPage = 4096;
  static constexpr size_t kWordSize = kPage * 64;

  static uint64_t Mask(uintptr_t begin, uintptr_t end) {
    return (~uint64_t{0} << ((begin % kWordSize) / kPage)) &
           (~uint64_t{0} >> (63 - ((end - 1) % kWordSize) / kPage));
  }

  bool CheckPages(uintptr_t begin, uintptr_t end, bool all) const {
    while (begin < end) {
      uintptr_t next = std::min(AlignDown(begin, kWordSize) + kWordSize, end);
      uint64_t mask = Mask(begin, next);
      uint64_t bits = owned_[begin / kWordSize].load(std::memory_order_acquire) & mask;
      if (all ? bits != mask : bits != 0) {
        return !all;
      }
      begin = next;
    }
    return all;
  }

  void* Claim(uintptr_t begin, size_t size, uintptr_t& cursor) {
    void* addr = bit_cast<void*>(begin);
    void* result = mmap(addr,
                        size,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | kMmapFixedNoReplace,
                        -1,
                        0);
    if (result != addr) {
      // An older kernel may have treated addr as a hint.
      if (result != MAP_FAILED) {
        munmap(result, size);
        errno = EEXIST;
      }
      return nullptr;
    }
    cursor = begin + size;
    while (begin < cursor) {
      uintptr_t next = std::min(AlignDown(begin, kWordSize) + kWordSize, cursor);
      owned_[begin / kWordSize].fetch_or(Mask(begin, next), std::memory_order_release);
      begin = next;
    }
    return addr;
  }

  // A failed large allocation must not suppress smaller ones. Read and
  // update the cursor and cooldown only under the placement lock.
  struct Window {
    uintptr_t begin;
    uintptr_t end;
    uintptr_t cursor;
    size_t exhausted_size = kSplit;
    int64_t retry_at = 0;
  };

  static constexpr int64_t kSecond = 1'000'000'000;

  static int64_t Now() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * kSecond + ts.tv_nsec;
  }

  void* Find(Window& window, size_t size) {
    uintptr_t begin = window.begin;
    const uintptr_t end = window.end;
    if (size > end - begin) {
      return nullptr;
    }

    bool deferred = false;
    {
      ScopedCodeWindowLock lock;
      if (size >= window.exhausted_size) {
        if (Now() < window.retry_at) {
          return nullptr;
        }
        window.exhausted_size = kSplit;
      }
      uintptr_t cursor = window.cursor;
      if (cursor <= end - size && lock.SkipGuestChanges(cursor, cursor + size) == cursor) {
        if (void* result = Claim(cursor, size, window.cursor)) {
          return result;
        }
      }
    }

    // Read maps outside the lock. Only a successful NOREPLACE claim confers
    // ownership, even when a gap has changed since it was read.
    MappedRanges maps;
    constexpr size_t kMaxProbes = 64;
    size_t probes = 0;
    while (begin <= end - size && probes < kMaxProbes) {
      uintptr_t start, stop;
      auto status = maps.Next(&start, &stop);
      bool more = status == MappedRanges::Result::kRange;
      uintptr_t limit = more ? std::min(start, end) : end;
      // Spread a bounded number of probes across the unknown tail on error.
      // A valid map retains page granularity even for unaligned gaps.
      uintptr_t step = kPageSize;
      if (status == MappedRanges::Result::kError) {
        step = std::max(step, AlignDownPageSize((end - begin - size) / (kMaxProbes - probes)));
      }
      while (begin <= limit && size <= limit - begin && probes < kMaxProbes) {
        ScopedCodeWindowLock lock;
        uintptr_t next = lock.SkipGuestChanges(begin, begin + size);
        if (next > begin) {
          deferred = true;
          begin = next;
          continue;
        }
        ++probes;
        if (void* result = Claim(begin, size, window.cursor)) {
          return result;
        }
        if (errno != EEXIST && errno != EPERM && errno != EACCES) {
          return nullptr;
        }
        begin += step;
      }
      if (!more || start >= end) {
        break;
      }
      begin = std::max(begin, stop);
    }
    // A pending guest operation can finish at any time. Do not treat
    // its temporary exclusion as an exhausted window.
    if (!deferred) {
      ScopedCodeWindowLock lock;
      int64_t now = Now();
      if (now >= window.retry_at || size < window.exhausted_size) {
        window.exhausted_size = size;
        window.retry_at = now + kSecond;
      }
    }
    return nullptr;
  }

  Window high_{kSplit, kEnd - kPageSize, kSplit};
  Window low_{kMin, kSplit, kMin};
  std::array<std::atomic<uint64_t>, kEnd / kWordSize> owned_{};
};

CodeWindow& GetCodeWindow() {
  static CodeWindow window;
  return window;
}

std::atomic<bool> g_code_window_enabled{false};

void* TryMmapCode32Bit(MmapImplArgs args) {
  size_t size;
  if (AlignUpPageSizeOverflow(args.size, &size) || size > CodeWindow::kSplit - kPageSize) {
    errno = ENOMEM;
    return MAP_FAILED;
  }
  void* address = GetCodeWindow().Allocate(size);
  if (address == MAP_FAILED) {
    return MAP_FAILED;
  }
  if (args.prot == PROT_NONE && args.flags == (MAP_PRIVATE | MAP_ANONYMOUS)) {
    return address;
  }
  return mmap(address, size, args.prot, args.flags | MAP_FIXED, args.fd, args.offset);
}

}  // namespace
#endif  // defined(__x86_64__)

ScopedCodeWindowLock::ScopedCodeWindowLock() {
#if defined(__x86_64__)
  // A raw fork bypasses bionic's update of its cached process id.
  pid_t pid = syscall(SYS_getpid);
  for (;;) {
    pid_t owner = g_mapping_owner.load(std::memory_order_relaxed);
    if (owner != pid &&
        g_mapping_owner.compare_exchange_weak(owner, pid, std::memory_order_acquire)) {
      break;
    }
    sched_yield();
  }
  // The list contains addresses on other threads' stacks. Discard it
  // before dereferencing anything in a fork child, even if the lock was free.
  if (g_changes_pid != pid) {
    g_guest_changes = nullptr;
    g_changes_pid = pid;
  }
#endif
}

ScopedCodeWindowLock::~ScopedCodeWindowLock() {
#if defined(__x86_64__)
  g_mapping_owner.store(0, std::memory_order_release);
#endif
}

#if defined(__x86_64__)
uintptr_t ScopedCodeWindowLock::SkipGuestChanges(uintptr_t begin, uintptr_t end) const {
  for (auto* change = g_guest_changes; change; change = change->next_) {
    if (begin < change->end_ && change->begin_ < end) {
      return change->end_;
    }
  }
  return begin;
}
#endif

ScopedGuestMappingChange::ScopedGuestMappingChange(const void* addr, size_t size) {
#if defined(__x86_64__)
  uintptr_t start = bit_cast<uintptr_t>(addr);
  if (!size || start >= CodeWindow::kEnd) {
    return;
  }
  begin_ = AlignDownPageSize(start);
  end_ = AlignUpPageSize(start + std::min(size, CodeWindow::kEnd - start));
  ScopedCodeWindowLock lock;
  next_ = g_guest_changes;
  g_guest_changes = this;
#else
  UNUSED(addr);
  UNUSED(size);
#endif
}

ScopedGuestMappingChange::~ScopedGuestMappingChange() {
#if defined(__x86_64__)
  if (!end_) {
    return;
  }
  ScopedCodeWindowLock lock;
  auto** link = &g_guest_changes;
  while (*link && *link != this) {
    link = &(*link)->next_;
  }
  if (*link) {
    *link = next_;
  }
#endif
}

void EnableCodeWindow() {
#if defined(__x86_64__)
  // Complete the local-static initialization guard before guest execution and
  // raw-clone children can reach code allocation.
  (void)GetCodeWindow();
  g_code_window_enabled.store(true, std::memory_order_release);
#endif
}

bool IntersectsCodeWindow(const void* addr, size_t size) {
#if defined(__x86_64__)
  if (g_code_window_enabled.load(std::memory_order_acquire)) {
    return GetCodeWindow().Intersects(bit_cast<uintptr_t>(addr), size);
  }
#else
  UNUSED(addr);
  UNUSED(size);
#endif
  return false;
}

int GetExecutableMmapFlags() {
#if defined(__x86_64__)
  if (g_code_window_enabled.load(std::memory_order_acquire)) {
    return kMmapBerberisCode32Bit;
  }
#endif
  return kMmapBerberis32Bit;
}
// endregion

void* MmapImpl(MmapImplArgs args) {
  // region digitalis
  if ((args.berberis_flags & kMmapBerberisCode32Bit) != 0) {
    int invalid_flags = MAP_FIXED | kMmapFixedNoReplace;
#if defined(__x86_64__)
    invalid_flags |= MAP_32BIT;
#endif
    if (args.size == 0 || (args.flags & invalid_flags) != 0 ||
        (args.berberis_flags & kMmapBerberis32Bit) != 0) {
      errno = EINVAL;
      return MAP_FAILED;
    }
#if defined(__x86_64__)
    return TryMmapCode32Bit(args);
#else
    args.berberis_flags |= kMmapBerberis32Bit;
#endif
  }
  // endregion
  if ((args.berberis_flags & kMmapBerberis32Bit) != 0) {
    // This doesn't make sense for MAP_FIXED
    CHECK_EQ(args.flags & MAP_FIXED, 0);
#if defined(__x86_64__)
    // region digitalis
    int flags = args.flags;
    // endregion
    args.flags |= MAP_32BIT;
    // region digitalis
    void* ptr = mmap(args.addr, args.size, args.prot, args.flags, args.fd, args.offset);
    if (ptr != MAP_FAILED || errno != ENOMEM) {
      return ptr;
    }
    args.flags = flags;
    return TryMmap32Bit(args);
    // endregion
#elif defined(__LP64__)
    return TryMmap32Bit(args);
#endif
  }
  return mmap(args.addr, args.size, args.prot, args.flags, args.fd, args.offset);
}

void* MmapImplOrDie(MmapImplArgs args) {
  void* ptr = MmapImpl(args);
  // region digitalis - the bare CHECK printed only "0xff..ff != 0xff..ff" on
  // failure, hiding both errno and the arguments; name them so a field abort
  // (EBADF from a swept fd, ENOMEM from a resource ceiling, ...) is
  // self-diagnosing.
  // CHECK_NE(ptr, MAP_FAILED);
  if (ptr == MAP_FAILED) {
    FATAL("mmap(addr=%p, size=%zu, prot=0x%x, flags=0x%x, fd=%d, offset=0x%llx) failed: %s",
          args.addr,
          args.size,
          args.prot,
          args.flags,
          args.fd,
          static_cast<unsigned long long>(args.offset),
          strerror(errno));
  }
  // endregion
  return ptr;
}

void MunmapOrDie(void* ptr, size_t size) {
  // region digitalis
#if defined(__x86_64__)
  if (g_code_window_enabled.load(std::memory_order_acquire) &&
      GetCodeWindow().Contains(bit_cast<uintptr_t>(ptr), size)) {
    // Retain address ownership when executable pages are released, so ordinary
    // guest allocations cannot acquire a hole inside the protected window.
    void* reserved =
        mmap(ptr, size, PROT_NONE, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK_EQ(reserved, ptr);
    return;
  }
#endif
  // endregion
  int res = munmap(ptr, size);
  CHECK_EQ(res, 0);
}

void MprotectOrDie(void* ptr, size_t size, int prot) {
  int res = mprotect(ptr, size, prot);
  CHECK_EQ(res, 0);
}

}  // namespace berberis
