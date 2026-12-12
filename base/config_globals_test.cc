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

#include "berberis/base/config_globals.h"

#include <unistd.h>

#include <cstdlib>
#include <cstring>
#include <string>

namespace berberis {

namespace {

class ScopedEnv {
 public:
  ScopedEnv(const char* name, const char* value) : name_(name) {
    if (const char* prev = getenv(name_)) {
      had_prev_ = true;
      prev_value_ = prev;
    }
    setenv(name_, value, 1);
  }
  ~ScopedEnv() {
    if (had_prev_) {
      setenv(name_, prev_value_.c_str(), 1);
    } else {
      unsetenv(name_);
    }
  }

 private:
  const char* name_;
  bool had_prev_ = false;
  std::string prev_value_;
};

TEST(ConfigGlobalsGlibcTest, GlibcHostThreadIdHandoffFlagFromEnv) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ScopedEnv env("BERBERIS_FLAGS", "glibc-host-thread-id-handoff");
  auto run = [] {
    if (!IsConfigFlagSet(kGlibcHostThreadIdHandoff)) {
      _exit(2);
    }
    if (IsConfigFlagSet(kDisableIrCheck)) {
      _exit(3);
    }
    _exit(0);
  };
  ASSERT_EXIT(run(), ::testing::ExitedWithCode(0), "");
}

TEST(ConfigGlobalsGlibcTest, MultipleCommaSeparatedFlagsAndUnknownIgnored) {
  ::testing::FLAGS_gtest_death_test_style = "threadsafe";
  ScopedEnv env("BERBERIS_FLAGS", "unknown-flag,disable-ir-check,glibc-host-thread-id-handoff");
  auto run = [] {
    if (!IsConfigFlagSet(kDisableIrCheck)) {
      _exit(2);
    }
    if (!IsConfigFlagSet(kGlibcHostThreadIdHandoff)) {
      _exit(3);
    }
    if (IsConfigFlagSet(kVerboseTranslation)) {
      _exit(4);
    }
    _exit(0);
  };
  ASSERT_EXIT(run(), ::testing::ExitedWithCode(0), "");
}

TEST(ConfigGlobalsGlibcTest, ConfigStrReadsEnvOnNonBionic) {
  ASSERT_EQ(0, setenv("BERBERIS_TEST_GLIBC_VAR", "hello-glibc", 1));
  ConfigStr set_var("BERBERIS_TEST_GLIBC_VAR", "ro.berberis.unused");
  ASSERT_NE(nullptr, set_var.get());
  EXPECT_STREQ("hello-glibc", set_var.get());

  ASSERT_EQ(0, unsetenv("BERBERIS_TEST_GLIBC_VAR"));
  ConfigStr unset_var("BERBERIS_TEST_GLIBC_VAR", "ro.berberis.unused");
  EXPECT_EQ(nullptr, unset_var.get());
}

}  // namespace

}  // namespace berberis
