/*
 * Copyright (C) 2027 utzcoz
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

#include <signal.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "berberis/ndk_program_tests/scoped_sigaction.h"

namespace {

volatile sig_atomic_t g_guard_faults;
unsigned char* g_guard;
size_t g_page_size;

void ResolveGuardFault(int, siginfo_t* info, void*) {
  auto offset = reinterpret_cast<uintptr_t>(info->si_addr) - reinterpret_cast<uintptr_t>(g_guard);
  if (info->si_code != SEGV_ACCERR || offset >= 2 * g_page_size || g_guard_faults >= 2 ||
      mprotect(
          g_guard + (offset / g_page_size) * g_page_size, g_page_size, PROT_READ | PROT_WRITE)) {
    _exit(1);
  }
  g_guard_faults = g_guard_faults + 1;
}

TEST(Signal, RetryLibcBufferAccessAcrossGuardPages) {
  g_page_size = getpagesize();
  g_guard = static_cast<unsigned char*>(
      mmap(nullptr, 2 * g_page_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(g_guard, MAP_FAILED);
  struct sigaction sa{};
  sa.sa_flags = SA_SIGINFO;
  sigemptyset(&sa.sa_mask);
  sa.sa_sigaction = ResolveGuardFault;
  ScopedSigaction scoped_sa(SIGSEGV, &sa);

  // Force out-of-line calls even when the compiler knows the transfer size.
  auto* volatile copy = &memcpy;
  auto* volatile fill = &memset;
  auto* volatile compare = &memcmp;
  unsigned char bytes[192] = {};
  auto* buffer = g_guard + g_page_size - sizeof(bytes) / 2;
  g_guard_faults = 0;
  EXPECT_EQ(fill(buffer, 0x57, sizeof(bytes)), buffer);
  EXPECT_EQ(g_guard_faults, 2);

  ASSERT_EQ(mprotect(g_guard, 2 * g_page_size, PROT_NONE), 0);
  g_guard_faults = 0;
  EXPECT_EQ(copy(bytes, buffer, sizeof(bytes)), bytes);
  EXPECT_EQ(g_guard_faults, 2);
  for (auto byte : bytes) {
    EXPECT_EQ(byte, 0x57);
  }

  ASSERT_EQ(mprotect(g_guard, 2 * g_page_size, PROT_READ), 0);
  g_guard_faults = 0;
  bytes[0] = 1;
  bytes[sizeof(bytes) - 1] = 2;
  EXPECT_EQ(copy(buffer, bytes, sizeof(bytes)), buffer);
  EXPECT_EQ(g_guard_faults, 2);

  ASSERT_EQ(mprotect(g_guard, 2 * g_page_size, PROT_NONE), 0);
  g_guard_faults = 0;
  EXPECT_EQ(compare(buffer, bytes, sizeof(bytes)), 0);
  EXPECT_EQ(g_guard_faults, 2);
  EXPECT_EQ(munmap(g_guard, 2 * g_page_size), 0);
}

}  // namespace
