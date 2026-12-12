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

#include <elf.h>
#include <sys/auxv.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "berberis/guest_state/guest_addr.h"

#include "guest_loader_impl.h"

namespace berberis {

namespace {

TEST(GuestLoaderArchArm64Test, PopulatesArgvEnvpAndAuxvWithAtPhentAndHwcapCpuid) {
  alignas(16) std::vector<uint8_t> stack(16 * 1024, 0);
  GuestAddr stack_top = ToGuestAddr(stack.data() + stack.size());

  const char* argv[] = {"/system/bin/test_app", "--flag", nullptr};
  char env0[] = "FOO=bar";
  char env1[] = "BAZ=qux";
  char* envp[] = {env0, env1, nullptr};

  constexpr GuestAddr kLinkerBase = 0x7000000000ULL;
  constexpr GuestAddr kEntry = 0x7000001234ULL;
  constexpr GuestAddr kPhdr = 0x5555550040ULL;
  constexpr size_t kPhdrCount = 9;
  constexpr GuestAddr kVdso = 0x7100000000ULL;
  const uint8_t kRandomBytes[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};

  GuestAddr sp = InitKernelArgs(
      stack_top, 2, argv, envp, kLinkerBase, kEntry, kPhdr, kPhdrCount, kVdso, &kRandomBytes);
  EXPECT_EQ(sp % 16, 0u);
  ASSERT_GT(sp, ToGuestAddr(stack.data()));
  ASSERT_LT(sp, stack_top);

  const uint64_t* words = ToHostAddr<const uint64_t>(sp);
  EXPECT_EQ(*words++, 2u);
  EXPECT_STREQ(reinterpret_cast<const char*>(*words++), "/system/bin/test_app");
  EXPECT_STREQ(reinterpret_cast<const char*>(*words++), "--flag");
  EXPECT_EQ(*words++, 0u);

  EXPECT_STREQ(reinterpret_cast<const char*>(*words++), "FOO=bar");
  EXPECT_STREQ(reinterpret_cast<const char*>(*words++), "BAZ=qux");
  EXPECT_EQ(*words++, 0u);

  std::unordered_map<uint64_t, uint64_t> auxv;
  while (*words != AT_NULL) {
    uint64_t key = *words++;
    uint64_t val = *words++;
    auxv[key] = val;
  }

  ASSERT_TRUE(auxv.count(AT_PHENT));
  EXPECT_EQ(auxv[AT_PHENT], sizeof(Elf64_Phdr));
  EXPECT_EQ(auxv[AT_PHDR], kPhdr);
  EXPECT_EQ(auxv[AT_PHNUM], kPhdrCount);
  EXPECT_EQ(auxv[AT_BASE], kLinkerBase);
  EXPECT_EQ(auxv[AT_ENTRY], kEntry);
  EXPECT_EQ(auxv[AT_PAGESZ], static_cast<uint64_t>(sysconf(_SC_PAGESIZE)));
  EXPECT_EQ(auxv[AT_CLKTCK], static_cast<uint64_t>(sysconf(_SC_CLK_TCK)));
  EXPECT_EQ(auxv[AT_RANDOM], ToGuestAddr(&kRandomBytes));
  EXPECT_EQ(auxv[AT_SYSINFO_EHDR], kVdso);
  EXPECT_EQ(auxv[AT_UID], getuid());
  EXPECT_EQ(auxv[AT_EUID], geteuid());
  EXPECT_EQ(auxv[AT_GID], getgid());
  EXPECT_EQ(auxv[AT_EGID], getegid());
  ASSERT_TRUE(auxv.count(AT_EXECFN));
  EXPECT_STREQ(reinterpret_cast<const char*>(auxv[AT_EXECFN]), "/system/bin/test_app");

  constexpr uint64_t kExpectedHwcap =
      (1UL << 0) |   // HWCAP_FP
      (1UL << 1) |   // HWCAP_ASIMD
      (1UL << 3) |   // HWCAP_AES
      (1UL << 4) |   // HWCAP_PMULL
      (1UL << 5) |   // HWCAP_SHA1
      (1UL << 6) |   // HWCAP_SHA2
      (1UL << 7) |   // HWCAP_CRC32
      (1UL << 8) |   // HWCAP_ATOMICS
      (1UL << 11);   // HWCAP_CPUID
  EXPECT_EQ(auxv[AT_HWCAP], kExpectedHwcap);
}

TEST(GuestLoaderArchArm64Test, EmptyArgvFallsBackToGuestExecfn) {
  alignas(16) std::vector<uint8_t> stack(16 * 1024, 0);
  GuestAddr stack_top = ToGuestAddr(stack.data() + stack.size());

  const char* argv[] = {nullptr};
  char* envp[] = {nullptr};
  const uint8_t kRandomBytes[16]{};

  GuestAddr sp = InitKernelArgs(stack_top, 0, argv, envp, 0, 0, 0, 0, 0, &kRandomBytes);
  EXPECT_EQ(sp % 16, 0u);

  const uint64_t* words = ToHostAddr<const uint64_t>(sp);
  EXPECT_EQ(*words++, 0u);  // argc
  EXPECT_EQ(*words++, 0u);  // argv[0] = nullptr
  EXPECT_EQ(*words++, 0u);  // envp[0] = nullptr

  const char* execfn = nullptr;
  while (*words != AT_NULL) {
    uint64_t key = *words++;
    uint64_t val = *words++;
    if (key == AT_EXECFN) {
      execfn = reinterpret_cast<const char*>(val);
    }
  }
  ASSERT_NE(execfn, nullptr);
  EXPECT_STREQ(execfn, "<guest>");
}

}  // namespace

}  // namespace berberis
