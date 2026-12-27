// Copyright (C) 2026 jinghero
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <cstddef>
#include <thread>

#include "gtest/gtest.h"

extern "C" void __wrap_free(void* ptr);

namespace {

constexpr size_t kSlots = 1024;
constexpr size_t kThreads = 8;
constexpr size_t kCount = 32 * kSlots;

// Stable addresses stand in for allocations. Flush with a different sentinel
// so repeated or shuffled tests start with no tracked pointers in the ring.
char tokens[kCount];
char sentinel;
std::atomic<unsigned> releases[kCount];
std::atomic<unsigned> null_frees;

void Flush() {
  for (size_t i = 0; i < kSlots; ++i) {
    __wrap_free(&sentinel);
  }
}

class FreeQuarantine : public ::testing::Test {
 protected:
  void SetUp() override {
    Flush();
    for (auto& count : releases) {
      count = 0;
    }
    null_frees = 0;
  }
};

TEST_F(FreeQuarantine, OneFullTurnBeforeEviction) {
  for (size_t i = 0; i < kCount; ++i) {
    __wrap_free(nullptr);
    if (i >= kSlots) {
      ASSERT_EQ(releases[i - kSlots].load(), 0u);
    }
    __wrap_free(&tokens[i]);
    if (i >= kSlots) {
      ASSERT_EQ(releases[i - kSlots].load(), 1u);
    }
  }
  EXPECT_EQ(null_frees.load(), kCount);
  for (size_t i = kCount - kSlots; i < kCount; ++i) {
    EXPECT_EQ(releases[i].load(), 0u);
  }
}

TEST_F(FreeQuarantine, ConcurrentEvictionReleasesEachOnce) {
  std::atomic<size_t> ready{0};
  std::thread workers[kThreads];
  for (size_t t = 0; t < kThreads; ++t) {
    workers[t] = std::thread([t, &ready] {
      ++ready;
      while (ready.load() != kThreads) {
        std::this_thread::yield();
      }
      for (size_t i = t; i < kCount; i += kThreads) {
        __wrap_free(&tokens[i]);
      }
    });
  }
  for (auto& worker : workers) {
    worker.join();
  }
  size_t pending = 0;
  for (auto& count : releases) {
    pending += count.load() == 0;
  }
  EXPECT_EQ(pending, kSlots);
  Flush();
  for (auto& count : releases) {
    ASSERT_EQ(count.load(), 1u);
  }
}

}  // namespace

extern "C" void __real_free(void* ptr) {
  if (ptr == nullptr) {
    ++null_frees;
  } else if (ptr != &sentinel) {
    ++releases[static_cast<char*>(ptr) - tokens];
  }
}
