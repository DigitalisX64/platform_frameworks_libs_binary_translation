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

#if defined(__GLIBC__)

#include <pthread.h>
#include <signal.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>

#include "berberis/base/gettid.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/translation_cache.h"

#include "guest_signal_action.h"

namespace berberis {

namespace {

class ScopedExecutableCode {
 public:
  ScopedExecutableCode(const void* code, size_t size) : addr_(ToGuestAddr(code)), size_(size) {
    GuestMapShadow::GetInstance()->SetExecutable(addr_, size_);
  }
  ~ScopedExecutableCode() { GuestMapShadow::GetInstance()->ClearExecutable(addr_, size_); }

 private:
  GuestAddr addr_;
  size_t size_;
};

class ScopedGuestSignalAction {
 public:
  explicit ScopedGuestSignalAction(int sig) : sig_(sig) {
    int err = 0;
    SetGuestSignalHandler(sig_, nullptr, &saved_, &err);
  }
  ~ScopedGuestSignalAction() {
    int err = 0;
    SetGuestSignalHandler(sig_, &saved_, nullptr, &err);
  }

 private:
  int sig_;
  Guest_sigaction saved_{};
};

struct alignas(16) SignalCapture {
  int32_t sig = 0;
  int32_t info_signo = 0;
  uint64_t info_addr = 0;
  uint64_t ucontext_addr = 0;
  uint64_t handler_sp = 0;
};

static_assert(offsetof(SignalCapture, sig) == 0);
static_assert(offsetof(SignalCapture, info_signo) == 4);
static_assert(offsetof(SignalCapture, info_addr) == 8);
static_assert(offsetof(SignalCapture, ucontext_addr) == 16);
static_assert(offsetof(SignalCapture, handler_sp) == 24);

TEST(GuestSignalHandlingGlibcTest, DeliversSigusr1WithUcontextOnGuestStack) {
  pthread_t worker;
  ASSERT_EQ(0, pthread_create(
                   &worker,
                   nullptr,
                   [](void*) -> void* {
                     InitBerberis();
                     GuestThread* thread = GetCurrentGuestThread();
                     if (thread == nullptr) {
                       ADD_FAILURE() << "GetCurrentGuestThread returned nullptr";
                       return nullptr;
                     }

                     ScopedGuestSignalAction restore(SIGUSR1);

                     SignalCapture capture{};
                     uint64_t capture_addr = ToGuestAddr(&capture);

                     alignas(16) uint32_t handler_code[11] = {
                         0x58000129,  // ldr x9, .+36 (&capture)
                         0xb9000120,  // str w0, [x9, #0]
                         0xf9000521,  // str x1, [x9, #8]
                         0xb940002a,  // ldr w10, [x1, #0] (info->si_signo)
                         0xb900052a,  // str w10, [x9, #4]
                         0xf9000922,  // str x2, [x9, #16]
                         0x910003ea,  // mov x10, sp
                         0xf9000d2a,  // str x10, [x9, #24]
                         0xd65f03c0,  // ret
                         static_cast<uint32_t>(capture_addr & 0xffffffffULL),
                         static_cast<uint32_t>(capture_addr >> 32),
                     };
                     ScopedExecutableCode exec_handler(handler_code, sizeof(handler_code));

                     Guest_sigaction new_sa{};
                     new_sa.guest_sa_sigaction = ToGuestAddr(&handler_code[0]);
                     new_sa.sa_flags = SA_SIGINFO;
                     int err = 0;
                     EXPECT_TRUE(SetGuestSignalHandler(SIGUSR1, &new_sa, nullptr, &err));
                     EXPECT_EQ(err, 0);

                     // Guest caller invokes ARM64 __NR_tgkill (131), then continues past nop to stop_pc.
                     alignas(16) const uint32_t caller_code[] = {
                         0xd4000001,  // svc #0 (__NR_tgkill(x0=pid, x1=tid, x2=SIGUSR1))
                         0xd503201f,  // nop
                         0x14000001,  // b .+4
                     };
                     ScopedExecutableCode exec_caller(caller_code, sizeof(caller_code));

                     GuestAddr stack_base = 0;
                     size_t stack_size = 0;
                     size_t guard_size = 0;
                     thread->GetAttr(&stack_base, &stack_size, &guard_size);
                     GuestAddr pre_signal_sp = thread->GetStackTop();
                     EXPECT_NE(stack_base, 0u);
                     EXPECT_GT(pre_signal_sp, stack_base);

                     auto& cpu = thread->state()->cpu;
                     cpu.insn_addr = ToGuestAddr(&caller_code[0]);
                     cpu.sp = pre_signal_sp;
                     cpu.x[8] = 131;  // ARM64 __NR_tgkill
                     cpu.x[0] = static_cast<uint64_t>(getpid());
                     cpu.x[1] = static_cast<uint64_t>(GettidSyscall());
                     cpu.x[2] = static_cast<uint64_t>(SIGUSR1);

                     GuestAddr stop_pc = ToGuestAddr(&caller_code[0]) + sizeof(caller_code);
                     auto* cache = TranslationCache::GetInstance();
                     cache->SetStop(stop_pc);
                     ExecuteGuest(thread->state());
                     cache->TestingClearStop(stop_pc);

                     EXPECT_EQ(cpu.insn_addr, stop_pc);
                     EXPECT_EQ(capture.sig, SIGUSR1);
                     EXPECT_EQ(capture.info_signo, SIGUSR1);
                     EXPECT_NE(capture.info_addr, 0u);
                     EXPECT_NE(capture.ucontext_addr, 0u);
                     EXPECT_EQ(capture.ucontext_addr % 16, 0u);
                     EXPECT_LT(capture.ucontext_addr, pre_signal_sp);
                     EXPECT_GE(capture.ucontext_addr, stack_base);
                     EXPECT_LE(capture.handler_sp, capture.ucontext_addr);
                     return nullptr;
                   },
                   nullptr));
  ASSERT_EQ(0, pthread_join(worker, nullptr));
}

TEST(GuestSignalHandlingGlibcTest, SigactionRoundTripPreservesFlagsOnGlibc) {
  ScopedGuestSignalAction restore(SIGUSR2);

  alignas(16) const uint32_t dummy_handler[] = {
      0xd65f03c0,  // ret
  };
  Guest_sigaction new_sa{};
  new_sa.guest_sa_sigaction = ToGuestAddr(&dummy_handler[0]);
  new_sa.sa_flags = SA_SIGINFO | SA_RESTART;

  int err = 0;
  ASSERT_TRUE(SetGuestSignalHandler(SIGUSR2, &new_sa, nullptr, &err));
  EXPECT_EQ(err, 0);

  Guest_sigaction queried{};
  ASSERT_TRUE(SetGuestSignalHandler(SIGUSR2, nullptr, &queried, &err));
  EXPECT_EQ(err, 0);
  EXPECT_EQ(queried.guest_sa_sigaction, new_sa.guest_sa_sigaction);
  EXPECT_EQ(queried.sa_flags, static_cast<unsigned long>(SA_SIGINFO | SA_RESTART));

  Guest_sigaction set_dfl{};
  set_dfl.guest_sa_sigaction = Guest_SIG_DFL;
  Guest_sigaction prev{};
  ASSERT_TRUE(SetGuestSignalHandler(SIGUSR2, &set_dfl, &prev, &err));
  EXPECT_EQ(err, 0);
  EXPECT_EQ(prev.guest_sa_sigaction, new_sa.guest_sa_sigaction);
  EXPECT_EQ(prev.sa_flags, static_cast<unsigned long>(SA_SIGINFO | SA_RESTART));
}

}  // namespace

}  // namespace berberis

#endif  // defined(__GLIBC__)
