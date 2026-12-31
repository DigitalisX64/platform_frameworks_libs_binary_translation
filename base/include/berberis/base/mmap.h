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

#ifndef BERBERIS_BASE_MMAP_H_
#define BERBERIS_BASE_MMAP_H_

#include <sys/mman.h>

#include <cstddef>
// region digitalis
#include <cstdint>
// endregion

#include "berberis/base/bit_util.h"
#include "berberis/base/macros.h"
#include "berberis/base/page_size.h"

namespace berberis {

template <typename T>
constexpr T AlignDownPageSize(T x) {
  return AlignDown(x, kPageSize);
}

template <typename T>
constexpr T AlignUpPageSize(T x) {
  static_assert(!std::is_signed_v<T>);
  T result = AlignUp(x, kPageSize);
  CHECK_GE(result, x);
  return result;
}

template <typename T>
constexpr bool AlignUpPageSizeOverflow(T x, T* result) {
  static_assert(!std::is_signed_v<T>);
  *result = AlignUp(x, kPageSize);
  return *result < x;
}

template <typename T>
constexpr bool IsAlignedPageSize(T x) {
  return IsAligned(x, kPageSize);
}

// region digitalis
#if defined(MAP_FIXED_NOREPLACE)
inline constexpr int kMmapFixedNoReplace = MAP_FIXED_NOREPLACE;
#else
// Compatibility with Linux headers predating MAP_FIXED_NOREPLACE.
inline constexpr int kMmapFixedNoReplace = 0x100000;
#endif
// endregion

enum MmapBerberisFlags {
  kMmapBerberis32Bit = 1,
  // region digitalis
  // On x86-64, claim only the requested pages, preferring [2 GiB, 4 GiB)
  // over the low 2 GiB. The hint is ignored. Released pages stay protected.
  // On other hosts, use the existing kMmapBerberis32Bit placement instead.
  // Zero size, fixed mappings and combining both flags return EINVAL on all hosts.
  // Data requiring signed 32-bit absolute addresses must use kMmapBerberis32Bit.
  kMmapBerberisCode32Bit = 2,
  // endregion
};

// region digitalis
// Call before creating any executable pool or starting translated guest threads.
// This selects the code window for executable factories and completes its
// initialization before raw-clone fork children can allocate code.
void EnableCodeWindow();
int GetExecutableMmapFlags();

// Keep guest changes visible to the allocator while it drops its lock for
// procfs reads, guest syscalls and translation cache invalidation.
class ScopedGuestMappingChange {
 public:
  ScopedGuestMappingChange(const void* addr, size_t size);
  ~ScopedGuestMappingChange();
  ScopedGuestMappingChange(const ScopedGuestMappingChange&) = delete;
  ScopedGuestMappingChange& operator=(const ScopedGuestMappingChange&) = delete;

 private:
#if defined(__x86_64__)
  friend class ScopedCodeWindowLock;
  uintptr_t begin_ = 0;
  uintptr_t end_ = 0;
  ScopedGuestMappingChange* next_ = nullptr;
#endif
};

// Serializes placement and the list of pending guest ranges. A raw fork child
// must not wait for a lock held by a vanished parent thread.
class ScopedCodeWindowLock {
 public:
  ScopedCodeWindowLock();
  ~ScopedCodeWindowLock();
#if defined(__x86_64__)
  uintptr_t SkipGuestChanges(uintptr_t begin, uintptr_t end) const;
#endif
  ScopedCodeWindowLock(const ScopedCodeWindowLock&) = delete;
  ScopedCodeWindowLock& operator=(const ScopedCodeWindowLock&) = delete;
};

// Includes released pages and excludes unclaimed holes in both windows.
bool IntersectsCodeWindow(const void* addr, size_t size);
// endregion

struct MmapImplArgs {
  void* addr = nullptr;
  size_t size = 0;
  int prot = PROT_READ | PROT_WRITE;
  int flags = MAP_PRIVATE | MAP_ANONYMOUS;
  int fd = -1;
  off_t offset = 0;
  int berberis_flags = 0;
};

void* MmapImpl(MmapImplArgs args);
void* MmapImplOrDie(MmapImplArgs args);

inline void* Mmap(size_t size) {
  return MmapImpl({.size = size});
}

inline void* MmapOrDie(size_t size) {
  return MmapImplOrDie({.size = size});
}

void MunmapOrDie(void* ptr, size_t size);

void MprotectOrDie(void* ptr, size_t size, int prot);

class ScopedMmap {
 public:
  ScopedMmap() : data_(nullptr), size_(0) {}
  explicit ScopedMmap(size_t size) { Init(size); }

  ~ScopedMmap() {
    if (size_) {
      MunmapOrDie(data_, size_);
    }
  }

  void Init(size_t size) {
    size_ = AlignUpPageSize(size);
    data_ = MmapOrDie(size_);
  }

  void* data() const { return data_; }
  size_t size() const { return size_; }

 private:
  void* data_;
  size_t size_;

  DISALLOW_COPY_AND_ASSIGN(ScopedMmap);
};

}  // namespace berberis

#endif  // BERBERIS_BASE_MMAP_H_
