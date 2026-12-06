/*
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

#include "berberis/guest_os_primitives/guest_setjmp.h"
#include "berberis/guest_state/guest_state.h"

namespace berberis {

namespace {

// What setjmp returns in the guest (x0) after longjmp(env, retval).
uint64_t SetjmpResultAfterLongjmp(int retval) {
  ThreadState state{};
  state.cpu.x[30] = 0x1000;
  uint64_t jmp_buf[32];
  SaveRegsToJumpBuf(&state, jmp_buf, /* save_sig_mask= */ 0);
  state.cpu.x[30] = 0;
  RestoreRegsFromJumpBuf(&state, jmp_buf, retval);
  EXPECT_EQ(state.cpu.insn_addr, 0x1000u);
  return state.cpu.x[0];
}

TEST(GuestSetjmpArm64, LongjmpPassesItsValue) {
  EXPECT_EQ(SetjmpResultAfterLongjmp(1), 1u);
  EXPECT_EQ(SetjmpResultAfterLongjmp(42), 42u);
}

// C 7.13.2.1: longjmp(env, 0) makes setjmp return 1.
TEST(GuestSetjmpArm64, LongjmpZeroReturnsOne) {
  EXPECT_EQ(SetjmpResultAfterLongjmp(0), 1u);
}

}  // namespace

}  // namespace berberis
