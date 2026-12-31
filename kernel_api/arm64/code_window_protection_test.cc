/*
 * Copyright (C) 2026 utzcoz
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

#include "gtest/gtest.h"

#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <thread>

#include "berberis/base/mmap.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/kernel_api/sys_mman_emulation.h"

namespace berberis {
namespace {

class CodeWindowProtection : public testing::Test {
 protected:
  void SetUp() override {
    ASSERT_EQ(GetExecutableMmapFlags(), kMmapBerberisCode32Bit);
    code_ = MmapImpl({.size = kPageSize, .berberis_flags = kMmapBerberisCode32Bit});
    ASSERT_NE(code_, MAP_FAILED);
    *static_cast<uint64_t*>(code_) = kValue;
  }
  void TearDown() override {
    if (code_ != MAP_FAILED) {
      MunmapOrDie(code_, kPageSize);
    }
  }
  void* BeforeCode() const {
    auto addr = reinterpret_cast<uintptr_t>(code_);
    do {
      addr -= kPageSize;
    } while (IntersectsCodeWindow(reinterpret_cast<void*>(addr), kPageSize));
    return reinterpret_cast<void*>(addr);
  }
  void CheckValue() { EXPECT_EQ(*static_cast<uint64_t*>(code_), kValue); }
  static constexpr uint64_t kValue = 0x123456789abcdef0;
  void* code_ = MAP_FAILED;
};

TEST_F(CodeWindowProtection, RejectsFixedReplacementAndUnmapBeforeChangingData) {
  for (int fixed : {MAP_FIXED, kMmapFixedNoReplace}) {
    EXPECT_EQ(
        MmapForGuest(
            code_, kPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | fixed, -1, 0),
        MAP_FAILED);
    EXPECT_EQ(errno, fixed == kMmapFixedNoReplace ? EEXIST : EACCES);
    CheckValue();
  }
  EXPECT_EQ(MunmapForGuest(code_, kPageSize), -1);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(MprotectForGuest(code_, kPageSize, PROT_NONE), -1);
  EXPECT_EQ(errno, EACCES);
  CheckValue();
}

TEST_F(CodeWindowProtection, GuestAllocatorRetriesAfterNoReplaceCollision) {
  void* available = BeforeCode();
  void* guest = MAP_FAILED;
  for (void* candidate : {code_, available}) {
    guest = MmapForGuest(candidate,
                         kPageSize,
                         PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | kMmapFixedNoReplace,
                         -1,
                         0);
    if (guest != MAP_FAILED || errno != EEXIST) {
      break;
    }
  }
  ASSERT_NE(guest, MAP_FAILED);
  EXPECT_EQ(guest, available);
  *static_cast<uint64_t*>(guest) = 99;
  EXPECT_EQ(*static_cast<uint64_t*>(guest), 99u);
  CheckValue();
  EXPECT_EQ(MunmapForGuest(guest, kPageSize), 0);
}

TEST_F(CodeWindowProtection, RejectsRemapSourcesAndDestinations) {
  void* guest =
      MmapForGuest(nullptr, kPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(guest, MAP_FAILED);
  *static_cast<uint64_t*>(guest) = 42;
  EXPECT_EQ(MremapForGuest(guest, kPageSize, kPageSize, MREMAP_MAYMOVE | MREMAP_FIXED, code_),
            MAP_FAILED);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(MremapForGuest(code_, kPageSize, kPageSize, MREMAP_MAYMOVE | MREMAP_FIXED, guest),
            MAP_FAILED);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(MremapForGuest(code_, 0, kPageSize, MREMAP_MAYMOVE, nullptr), MAP_FAILED);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(*static_cast<uint64_t*>(guest), 42u);
  CheckValue();
  EXPECT_EQ(MunmapForGuest(guest, kPageSize), 0);
}

TEST_F(CodeWindowProtection, ProtectsUnusedAndReleasedReservations) {
  void* unused =
      MmapImpl({.size = kPageSize, .prot = PROT_NONE, .berberis_flags = kMmapBerberisCode32Bit});
  ASSERT_NE(unused, MAP_FAILED);
  EXPECT_EQ(MmapForGuest(unused,
                         kPageSize,
                         PROT_READ | PROT_WRITE,
                         MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS,
                         -1,
                         0),
            MAP_FAILED);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(MunmapForGuest(unused, kPageSize), -1);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(MprotectForGuest(unused, kPageSize, PROT_READ | PROT_WRITE), -1);
  EXPECT_EQ(errno, EACCES);
  MunmapOrDie(unused, kPageSize);
  EXPECT_TRUE(IntersectsCodeWindow(unused, kPageSize));
  EXPECT_EQ(
      mmap(unused, kPageSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | kMmapFixedNoReplace, -1, 0),
      MAP_FAILED);
  EXPECT_EQ(errno, EEXIST);
  void* hinted =
      MmapForGuest(unused, kPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(hinted, MAP_FAILED);
  EXPECT_FALSE(IntersectsCodeWindow(hinted, kPageSize));
  EXPECT_EQ(MunmapForGuest(hinted, kPageSize), 0);
}

TEST_F(CodeWindowProtection, ChecksPageRoundingAndOverflow) {
  void* before_owned_range = BeforeCode();
  EXPECT_FALSE(IntersectsCodeWindow(before_owned_range, kPageSize));
  EXPECT_TRUE(IntersectsCodeWindow(before_owned_range, kPageSize + 1));
  EXPECT_EQ(MunmapForGuest(before_owned_range, kPageSize + 1), -1);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(MunmapForGuest(code_, std::numeric_limits<size_t>::max()), -1);
  EXPECT_EQ(errno, EACCES);
  EXPECT_FALSE(IntersectsCodeWindow(code_, 0));
  CheckValue();
}

TEST_F(CodeWindowProtection, AllowsExistingMappingsAndOrdinaryGuestOperations) {
  // The startup collision belongs to the guest, not to the JIT reservation.
  void* existing = reinterpret_cast<void*>(0x90200000);
  EXPECT_FALSE(IntersectsCodeWindow(existing, kPageSize));
  EXPECT_EQ(MprotectForGuest(existing, kPageSize, PROT_READ | PROT_WRITE), 0);
  void* guest =
      MmapForGuest(nullptr, kPageSize, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(guest, MAP_FAILED);
  *static_cast<uint64_t*>(guest) = 99;
  EXPECT_EQ(MprotectForGuest(guest, kPageSize, PROT_READ), 0);
  EXPECT_EQ(MprotectForGuest(guest, kPageSize, PROT_READ | PROT_WRITE), 0);
  void* grown = MremapForGuest(guest, kPageSize, 2 * kPageSize, MREMAP_MAYMOVE, nullptr);
  ASSERT_NE(grown, MAP_FAILED);
  EXPECT_EQ(*static_cast<uint64_t*>(grown), 99u);
  EXPECT_EQ(MunmapForGuest(grown, 2 * kPageSize), 0);
  CheckValue();
}

TEST_F(CodeWindowProtection, AllowsMovingGrowthPastTheReservationBoundary) {
  void* available = BeforeCode();
  void* guest = MmapForGuest(available,
                             kPageSize,
                             PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | kMmapFixedNoReplace,
                             -1,
                             0);
  ASSERT_EQ(guest, available);
  *static_cast<uint64_t*>(guest) = 99;
  // Compare the retry error with the same request sent directly to the kernel.
  EXPECT_EQ(mremap(guest, kPageSize, 2 * kPageSize, 0), MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  void* grown = MremapForGuest(guest, kPageSize, 2 * kPageSize, 0, nullptr);
  EXPECT_EQ(grown, MAP_FAILED);
  EXPECT_EQ(errno, ENOMEM);
  const bool can_retry = grown == MAP_FAILED && errno == ENOMEM;
  EXPECT_EQ(*static_cast<uint64_t*>(guest), 99u);
  if (can_retry) {
    grown = MremapForGuest(guest, kPageSize, 2 * kPageSize, MREMAP_MAYMOVE, nullptr);
  }
  ASSERT_NE(grown, MAP_FAILED);
  EXPECT_FALSE(IntersectsCodeWindow(grown, 2 * kPageSize));
  EXPECT_EQ(*static_cast<uint64_t*>(grown), 99u);
  EXPECT_EQ(MunmapForGuest(grown, 2 * kPageSize), 0);
  CheckValue();
}

TEST_F(CodeWindowProtection, ProtectsLowPagesAfterHighWindowExhaustion) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  auto run = [] {
    constexpr uintptr_t kSplit = uintptr_t{1} << 31;
    constexpr size_t kSize = 4 * 1024 * 1024;
    void* low = MAP_FAILED;
    for (size_t i = 0; i <= kSplit / kSize; ++i) {
      low = MmapImpl({.size = kSize, .prot = PROT_NONE, .berberis_flags = kMmapBerberisCode32Bit});
      if (low == MAP_FAILED) {
        _exit(1);
      }
      if (reinterpret_cast<uintptr_t>(low) < kSplit) {
        break;
      }
    }
    if (reinterpret_cast<uintptr_t>(low) + kSize > kSplit) {
      _exit(2);
    }
    auto* last = static_cast<uint8_t*>(low) + kSize - kPageSize;
    if (MunmapForGuest(last, kPageSize) != -1 || errno != EACCES) {
      _exit(3);
    }
    if (MprotectForGuest(low, kPageSize, PROT_READ) != -1 || errno != EACCES) {
      _exit(4);
    }
    if (MmapForGuest(low, kSize, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) !=
            MAP_FAILED ||
        errno != EACCES) {
      _exit(5);
    }
    MunmapOrDie(low, kSize);
    _exit(IntersectsCodeWindow(last, kPageSize) ? 0 : 6);
  };
  ASSERT_EXIT(run(), ::testing::ExitedWithCode(0), "");
}

TEST_F(CodeWindowProtection, FailedChangesPreserveGuestExecutableBits) {
  void* guest = MmapForGuest(nullptr,
                             2 * kPageSize,
                             PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_32BIT,
                             -1,
                             0);
  ASSERT_NE(guest, MAP_FAILED);
  auto* shadow = GuestMapShadow::GetInstance();
  auto start = ToGuestAddr(guest);
  // Opposite growth directions are invalid even for a valid mapping.
  constexpr int invalid = PROT_GROWSUP | PROT_GROWSDOWN;
  EXPECT_EQ(MprotectForGuest(guest, kPageSize, PROT_EXEC | invalid), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(shadow->GetExecutable(start, 2 * kPageSize), kBitUnset);

  ASSERT_EQ(MprotectForGuest(guest, kPageSize, PROT_READ | PROT_EXEC), 0);
  EXPECT_EQ(MprotectForGuest(guest, 2 * kPageSize, invalid), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(MunmapForGuest(static_cast<char*>(guest) + 1, kPageSize), -1);
  EXPECT_EQ(errno, EINVAL);
  EXPECT_EQ(shadow->GetExecutable(start, kPageSize), kBitSet);
  EXPECT_EQ(shadow->GetExecutable(start + kPageSize, kPageSize), kBitUnset);
  EXPECT_EQ(MunmapForGuest(guest, 2 * kPageSize), 0);
}

TEST_F(CodeWindowProtection, RejectedCrossPageRequestsLeaveShadowUnchanged) {
  void* before = BeforeCode();
  void* guest = MmapForGuest(before,
                             kPageSize,
                             PROT_READ | PROT_EXEC,
                             MAP_PRIVATE | MAP_ANONYMOUS | kMmapFixedNoReplace,
                             -1,
                             0);
  ASSERT_EQ(guest, before);
  auto* shadow = GuestMapShadow::GetInstance();
  auto start = ToGuestAddr(guest);
  EXPECT_EQ(MunmapForGuest(guest, 2 * kPageSize), -1);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(MprotectForGuest(guest, 2 * kPageSize, PROT_EXEC), -1);
  EXPECT_EQ(errno, EACCES);
  EXPECT_EQ(shadow->GetExecutable(start, kPageSize), kBitSet);
  EXPECT_EQ(shadow->GetExecutable(start + kPageSize, kPageSize), kBitUnset);
  EXPECT_EQ(MunmapForGuest(guest, kPageSize), 0);
  CheckValue();
}

TEST_F(CodeWindowProtection, ConcurrentGuestRequestsCannotRemoveCodeOwnership) {
  std::atomic<bool> failed{false};
  std::array<std::thread, 4> threads;
  for (auto& thread : threads) {
    thread = std::thread([&] {
      for (int i = 0; i < 100; ++i) {
        if (MunmapForGuest(code_, kPageSize) != -1 || errno != EACCES ||
            MmapForGuest(code_,
                         kPageSize,
                         PROT_READ | PROT_WRITE,
                         MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS,
                         -1,
                         0) != MAP_FAILED ||
            errno != EACCES) {
          failed.store(true);
        }
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  EXPECT_FALSE(failed.load());
  CheckValue();
}

}  // namespace
}  // namespace berberis
