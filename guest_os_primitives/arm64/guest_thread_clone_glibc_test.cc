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

#include <linux/futex.h>
#include <linux/sched.h>
#include <pthread.h>
#include <sched.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include "berberis/base/gettid.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/fork_lock.h"
#include "berberis/runtime_primitives/guest_function_wrapper_impl.h"
#include "berberis/runtime_primitives/translation_cache.h"

#include "guest_thread_manager_impl.h"
#include "guest_thread_map.h"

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

bool WaitForChildTidClear(std::atomic<pid_t>* child_tid, int timeout_ms) {
  struct timespec deadline;
  clock_gettime(CLOCK_MONOTONIC, &deadline);
  deadline.tv_sec += timeout_ms / 1000;
  deadline.tv_nsec += (timeout_ms % 1000) * 1000000L;
  if (deadline.tv_nsec >= 1000000000L) {
    deadline.tv_sec += 1;
    deadline.tv_nsec -= 1000000000L;
  }

  while (true) {
    pid_t cur = child_tid->load(std::memory_order_acquire);
    if (cur == 0) {
      return true;
    }
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    struct timespec rem;
    rem.tv_sec = deadline.tv_sec - now.tv_sec;
    rem.tv_nsec = deadline.tv_nsec - now.tv_nsec;
    if (rem.tv_nsec < 0) {
      rem.tv_sec -= 1;
      rem.tv_nsec += 1000000000L;
    }
    if (rem.tv_sec < 0) {
      return child_tid->load(std::memory_order_acquire) == 0;
    }
    syscall(SYS_futex, child_tid, FUTEX_WAIT, cur, &rem, nullptr, 0);
  }
}

struct CloneRegisterCapture {
  uint64_t x0 = 0xdeadbeefULL;
  uint64_t sp = 0;
  uint64_t lr = 0xdeadbeefULL;
  uint64_t tpidr_el0 = 0;
};

struct ClonedGlibcSlot {
  int index = 0;
  pthread_t host_pthread{};
  int* errno_addr = nullptr;
  pid_t tid = 0;
  GuestThread* guest_thread = nullptr;
  bool errno_preserved = false;
  std::atomic<pid_t> parent_tid{0};
  std::atomic<pid_t> child_tid{0};
};

void RecordClonedGlibcState(ClonedGlibcSlot* slot) {
  slot->host_pthread = pthread_self();
  slot->errno_addr = &errno;
  slot->tid = GettidSyscall();
  slot->guest_thread = GetCurrentGuestThread();

  for (size_t i = 0; i < 32; ++i) {
    size_t sz = 32 + (i * 41);
    void* p = malloc(sz);
    if (p != nullptr) {
      memset(p, static_cast<int>(slot->index + i), sz);
      free(p);
    }
  }

  const int expected_errno = 2000 + slot->index;
  errno = expected_errno;
  sched_yield();
  slot->errno_preserved = (errno == expected_errno);
}

TEST(GuestThreadCloneGlibcTest, CloneThreadSetsParentChildTidTlsAndClearsOnExit) {
  pthread_t worker;
  ASSERT_EQ(0, pthread_create(
                   &worker,
                   nullptr,
                   [](void*) -> void* {
                     InitBerberis();
                     GuestThread* parent = GetCurrentGuestThread();
                     if (parent == nullptr) {
                       ADD_FAILURE() << "GetCurrentGuestThread returned nullptr";
                       return nullptr;
                     }

                     alignas(16) const uint32_t code[] = {
                         0xd4000001,  // svc #0 (skipped by AdvanceInsnAddrBeyondSyscall)
                         0xf9000020,  // str x0, [x1, #0]
                         0x910003e9,  // mov x9, sp
                         0xf9000429,  // str x9, [x1, #8]
                         0xf900083e,  // str x30, [x1, #16]
                         0xd53bd049,  // mrs x9, tpidr_el0
                         0xf9000c29,  // str x9, [x1, #24]
                         0xd2800000,  // mov x0, #0
                         0xd2800ba8,  // mov x8, #93 (__NR_exit)
                         0xd4000001,  // svc #0
                     };
                     ScopedExecutableCode exec(code, sizeof(code));

                     alignas(16) std::vector<uint8_t> stack(64 * 1024, 0);
                     GuestAddr guest_stack_top = ToGuestAddr(stack.data() + stack.size());
                     constexpr uint64_t kExpectedTls = 0x123456789abc0000ULL;

                     CloneRegisterCapture out{};
                     std::atomic<pid_t> parent_tid{0};
                     std::atomic<pid_t> child_tid{0};

                     parent->state()->cpu.insn_addr = ToGuestAddr(&code[0]);
                     parent->state()->cpu.x[1] = ToGuestAddr(&out);

                     pid_t parent_kernel_tid = GettidSyscall();
                     pid_t tid = CloneGuestThread(
                         parent,
                         CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD |
                             CLONE_PARENT_SETTID | CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID |
                             CLONE_SETTLS,
                         guest_stack_top,
                         ToGuestAddr(&parent_tid),
                         kExpectedTls,
                         ToGuestAddr(&child_tid));
                     EXPECT_GT(tid, 0);
                     EXPECT_NE(tid, parent_kernel_tid);
                     EXPECT_EQ(parent_tid.load(std::memory_order_acquire), tid);
                     EXPECT_TRUE(WaitForChildTidClear(&child_tid, 5000));
                     EXPECT_EQ(child_tid.load(std::memory_order_acquire), 0);
                     EXPECT_EQ(out.x0, 0u);
                     EXPECT_EQ(out.sp, guest_stack_top);
                     EXPECT_EQ(out.lr, 0u);
                     EXPECT_EQ(out.tpidr_el0, kExpectedTls);
                     EXPECT_EQ(GuestThreadMap::GetInstance()->FindThread(tid), nullptr);
                     return nullptr;
                   },
                   nullptr));
  ASSERT_EQ(0, pthread_join(worker, nullptr));
}

TEST(GuestThreadCloneGlibcTest, CloneMultipleThreadsConcurrentlyWithHostGlibcCalls) {
  pthread_t worker;
  ASSERT_EQ(0, pthread_create(
                   &worker,
                   nullptr,
                   [](void*) -> void* {
                     InitBerberis();
                     GuestThread* parent = GetCurrentGuestThread();
                     if (parent == nullptr) {
                       ADD_FAILURE() << "GetCurrentGuestThread returned nullptr";
                       return nullptr;
                     }

                     WrapHostFunction(RecordClonedGlibcState, "RecordClonedGlibcState");

                     alignas(16) const uint32_t code[] = {
                         0xd4000001,  // svc #0 (skipped)
                         0xaa0103e0,  // mov x0, x1
                         0xd63f0040,  // blr x2
                         0xd2800000,  // mov x0, #0
                         0xd2800ba8,  // mov x8, #93 (__NR_exit)
                         0xd4000001,  // svc #0
                     };
                     ScopedExecutableCode exec(code, sizeof(code));

                     constexpr int kCount = 8;
                     std::vector<std::vector<uint8_t>> stacks(kCount);
                     std::vector<ClonedGlibcSlot> slots(kCount);
                     pid_t returned_tids[kCount]{};

                     pthread_t parent_pthread = pthread_self();
                     int* parent_errno_addr = &errno;

                     for (int i = 0; i < kCount; ++i) {
                       stacks[i].assign(64 * 1024, 0);
                       slots[i].index = i;
                       GuestAddr stack_top = ToGuestAddr(stacks[i].data() + stacks[i].size());
                       parent->state()->cpu.insn_addr = ToGuestAddr(&code[0]);
                       parent->state()->cpu.x[1] = ToGuestAddr(&slots[i]);
                       parent->state()->cpu.x[2] = ToGuestAddr(RecordClonedGlibcState);

                       returned_tids[i] = CloneGuestThread(
                           parent,
                           CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD |
                               CLONE_PARENT_SETTID | CLONE_CHILD_SETTID | CLONE_CHILD_CLEARTID,
                           stack_top,
                           ToGuestAddr(&slots[i].parent_tid),
                           0,
                           ToGuestAddr(&slots[i].child_tid));
                       EXPECT_GT(returned_tids[i], 0);
                     }

                     for (int i = 0; i < kCount; ++i) {
                       EXPECT_TRUE(WaitForChildTidClear(&slots[i].child_tid, 5000));
                       EXPECT_EQ(slots[i].parent_tid.load(std::memory_order_acquire),
                                 returned_tids[i]);
                       EXPECT_EQ(slots[i].tid, returned_tids[i]);
                       EXPECT_NE(slots[i].guest_thread, nullptr);
                       EXPECT_TRUE(slots[i].errno_preserved);
                       EXPECT_EQ(pthread_equal(slots[i].host_pthread, parent_pthread), 0);
                       EXPECT_NE(slots[i].errno_addr, nullptr);
                       EXPECT_NE(slots[i].errno_addr, parent_errno_addr);
                       EXPECT_EQ(GuestThreadMap::GetInstance()->FindThread(returned_tids[i]),
                                 nullptr);
                       for (int j = 0; j < i; ++j) {
                         EXPECT_NE(slots[i].tid, slots[j].tid);
                         EXPECT_NE(slots[i].errno_addr, slots[j].errno_addr);
                         EXPECT_EQ(pthread_equal(slots[i].host_pthread, slots[j].host_pthread), 0);
                       }
                     }
                     return nullptr;
                   },
                   nullptr));
  ASSERT_EQ(0, pthread_join(worker, nullptr));
}

// Exercise both the raw syscall path and the sequence used by the libc proxy.
// A child must not wait for an absent thread to finish a wrapper or translation.
void CheckForkSnapshot(bool libc) {
  InitBerberis();
  auto* parent = GetCurrentGuestThread();
  auto* cache = TranslationCache::GetInstance();
  static uint32_t code[2];
  const GuestAddr pc = ToGuestAddr(code);
  SlowFindGuestAddrByWrapperAddr(nullptr);  // Initialize the wrapper cache.
  auto* wrapper_mutex = g_wrapper_cache_fork_lock.TryGet();
  ASSERT_NE(wrapper_mutex, nullptr);
  auto* pending = cache->AddAndLockForTranslation(pc, 0);
  ASSERT_NE(pending, nullptr);
  auto* wrapping = cache->AddAndLockForWrapping(pc + 4);
  ASSERT_NE(wrapping, nullptr);

  std::atomic<bool> locked{false};
  std::thread worker([&] {
    std::lock_guard<std::mutex> lock(*wrapper_mutex);
    locked = true;
    usleep(20000);
  });
  while (!locked) std::this_thread::yield();
  const pid_t pid = libc ? fork() : CloneGuestThread(parent, SIGCHLD, 0, 0, 0, 0);
  if (pid == 0) {
    alarm(5);
    if (libc) ResetCurrentGuestThreadAfterFork(parent);
    if (!wrapper_mutex->try_lock()) _exit(1);
    wrapper_mutex->unlock();
    if (GetCurrentGuestThread() != parent) _exit(2);
    if (!cache->AddAndLockForTranslation(pc, 0)) _exit(3);
    if (!cache->AddAndLockForWrapping(pc + 4)) _exit(4);
    _exit(0);
  }
  worker.join();
  // The parent's in-flight entries must remain owned by the original callers.
  EXPECT_EQ(cache->LookupGuestCodeEntryUnsafeForTesting(pc), pending);
  EXPECT_EQ(cache->LookupGuestCodeEntryUnsafeForTesting(pc + 4), wrapping);
  cache->InvalidateGuestRange(pc, pc + 8);
  cache->SetTranslatedAndUnlock(pc, pending, 4, GuestCodeEntry::Kind::kLiteTranslated, {});
  cache->SetWrappedAndUnlock(pc + 4, wrapping, false, {});
  ASSERT_GT(pid, 0);
  int status;
  ASSERT_EQ(TEMP_FAILURE_RETRY(waitpid(pid, &status, 0)), pid);
  ASSERT_TRUE(WIFEXITED(status)) << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST(GuestThreadCloneGlibcTest, ForkSnapshotLocksOnlyPublishedState) {
  InitBerberis();
  auto* cache = TranslationCache::GetInstance();
  DataPool::GetInstance();
  auto* data = g_data_pool_fork_lock.TryGet();
  ASSERT_NE(data, nullptr);
  auto* cold = g_cold_pool_fork_lock.TryGet();
  auto* wrappers = g_wrapper_cache_fork_lock.TryGet();
  std::atomic<bool> ready{false}, done{false};
  bool map_locked = false, data_locked = false;
  std::thread worker([&] {
    while (!ready) std::this_thread::yield();
    auto& map = cache->AddressMapMutexForTesting();
    map_locked = !map.try_lock();
    if (!map_locked) map.unlock();
    data_locked = !data->try_lock();
    if (!data_locked) data->unlock();
    done = true;
  });
  BeforeGuestFork();
  ready = true;
  while (!done) std::this_thread::yield();
  AfterGuestFork(false);
  worker.join();
  EXPECT_TRUE(map_locked);
  EXPECT_TRUE(data_locked);
  EXPECT_EQ(g_cold_pool_fork_lock.TryGet(), cold);
  EXPECT_EQ(g_wrapper_cache_fork_lock.TryGet(), wrappers);
  ASSERT_TRUE(cache->AddressMapMutexForTesting().try_lock());
  cache->AddressMapMutexForTesting().unlock();
  ASSERT_TRUE(data->try_lock());
  data->unlock();
}

TEST(GuestThreadCloneGlibcTest, GuestForkSnapshot) {
  CheckForkSnapshot(false);
}

TEST(GuestThreadCloneGlibcTest, LibcForkSnapshot) {
  CheckForkSnapshot(true);
}

TEST(GuestThreadCloneGlibcTest, CloneVmWithoutStackOrVforkReturnsEinval) {
  pthread_t worker;
  ASSERT_EQ(0, pthread_create(
                   &worker,
                   nullptr,
                   [](void*) -> void* {
                     InitBerberis();
                     GuestThread* parent = GetCurrentGuestThread();
                     if (parent == nullptr) {
                       ADD_FAILURE() << "GetCurrentGuestThread returned nullptr";
                       return nullptr;
                     }
                     pid_t res = CloneGuestThread(
                         parent, CLONE_VM | CLONE_THREAD, kNullGuestAddr, 0, 0, 0);
                     EXPECT_EQ(res, EINVAL);
                     return nullptr;
                   },
                   nullptr));
  ASSERT_EQ(0, pthread_join(worker, nullptr));
}

}  // namespace

}  // namespace berberis

#endif  // defined(__GLIBC__)
