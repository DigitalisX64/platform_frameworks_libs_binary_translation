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

#include <cstdint>
#include <cstdio>

#include "berberis/base/mmap.h"
#include "berberis/runtime/berberis.h"

namespace {
constexpr uintptr_t kExistingPage = 0x90200000;
constexpr uint64_t kValue = 0x123456789abcdef0;

TEST(CodeWindowStartup, PreservesExistingDataAndLeavesUnusedPagesAvailable) {
  EXPECT_EQ(*reinterpret_cast<uint64_t*>(kExistingPage), kValue);
  EXPECT_FALSE(berberis::IntersectsCodeWindow(reinterpret_cast<void*>(kExistingPage), 4096));
  // A second component can still claim unused space in either window.
  for (uintptr_t base : {0x20000000u, 0x90000000u}) {
    void* mapping = MAP_FAILED;
    for (uintptr_t offset = 0; offset < 0x10000000; offset += 0x400000) {
      void* candidate = reinterpret_cast<void*>(base + offset);
      mapping = mmap(candidate,
                     berberis::kPageSize,
                     PROT_NONE,
                     MAP_PRIVATE | MAP_ANONYMOUS | berberis::kMmapFixedNoReplace,
                     -1,
                     0);
      if (mapping != MAP_FAILED) {
        ASSERT_EQ(mapping, candidate);
        break;
      }
    }
    ASSERT_NE(mapping, MAP_FAILED);
    EXPECT_FALSE(berberis::IntersectsCodeWindow(mapping, berberis::kPageSize));
    EXPECT_EQ(munmap(mapping, berberis::kPageSize), 0);
  }
}
}  // namespace

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  // Simulate a host mapping that predates the runtime.
  void* page = mmap(reinterpret_cast<void*>(kExistingPage),
                    berberis::kPageSize,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | berberis::kMmapFixedNoReplace,
                    -1,
                    0);
  if (page != reinterpret_cast<void*>(kExistingPage)) {
    std::fprintf(stderr, "Unable to create the startup collision mapping\n");
    return 1;
  }
  *static_cast<uint64_t*>(page) = kValue;
  berberis::InitBerberis();
  return RUN_ALL_TESTS();
}
