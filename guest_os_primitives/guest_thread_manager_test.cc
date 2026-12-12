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
#include <malloc.h>
#endif
#include <pthread.h>
#include <sys/types.h>  // pid_t

#include "berberis/base/config_globals.h"
#include "berberis/base/gettid.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_state_opaque.h"

#include "guest_thread_manager_impl.h"  // AttachCurrentThread, DetachCurrentThread
#include "guest_thread_map.h"

namespace berberis {

namespace {

// b/280671643: a pthread key created after the guest thread key gets its destructor called after
// GuestThreadDtor in the same round. The guest thread must still be attached then.

pthread_key_t g_late_key;
GuestThread* g_thread_in_body = nullptr;
GuestThread* g_thread_in_late_dtor = nullptr;
bool g_attached_in_late_dtor = true;
pid_t g_tid = 0;

void LateKeyDtor(void* /* value */) {
  bool attached;
  g_thread_in_late_dtor = AttachCurrentThread(false, &attached);
  g_attached_in_late_dtor = attached;
  if (attached) {
    DetachCurrentThread();
  }
}

void* LateKeyThreadFunc(void* /* arg */) {
  g_tid = GettidSyscall();
  g_thread_in_body = GetCurrentGuestThread();
  pthread_setspecific(g_late_key, &g_late_key);
  return nullptr;
}

TEST(GuestThreadManager, StaysAttachedForLaterKeyDestructors) {
  ASSERT_EQ(0, pthread_key_create(&g_late_key, LateKeyDtor));
  pthread_t thread;
  ASSERT_EQ(0, pthread_create(&thread, nullptr, LateKeyThreadFunc, nullptr));
  ASSERT_EQ(0, pthread_join(thread, nullptr));
  ASSERT_EQ(0, pthread_key_delete(g_late_key));

  ASSERT_NE(nullptr, g_thread_in_body);
  EXPECT_FALSE(g_attached_in_late_dtor);
  EXPECT_EQ(g_thread_in_body, g_thread_in_late_dtor);
  // Detached on the last destructor round all the same.
  EXPECT_EQ(nullptr, GuestThreadMap::GetInstance()->FindThread(g_tid));
}

// With glibc-host-thread-id-handoff the guest's pthread_t (the record) must stay the same for a
// host thread that gets a new GuestThread after a detach (Boehm GC looks threads up by
// pthread_self()). Run with BERBERIS_FLAGS=glibc-host-thread-id-handoff and a gtest filter on
// this test only: the flag is never set on a real bionic host.

void* RecordThreadFunc(void* arg) {
  auto* records = static_cast<void**>(arg);
  bool attached;
  GuestThread* thread = AttachCurrentThread(false, &attached);
  records[0] = thread->GetGlibcHostPthreadRecord();
  DetachCurrentThread();
  thread = AttachCurrentThread(false, &attached);
  records[1] = thread->GetGlibcHostPthreadRecord();
  DetachCurrentThread();
  return nullptr;
}

TEST(GuestThreadManager, GlibcHostPthreadRecordSurvivesReattach) {
#if !defined(__BIONIC__)
  GTEST_SKIP() << "Records are mapped by bionic builds of Berberis only";
#endif
  if (!IsConfigFlagSet(kGlibcHostThreadIdHandoff)) {
    GTEST_SKIP() << "Needs BERBERIS_FLAGS=glibc-host-thread-id-handoff";
  }
  void* first[2] = {};
  void* second[2] = {};
  pthread_t thread;
  ASSERT_EQ(0, pthread_create(&thread, nullptr, RecordThreadFunc, first));
  ASSERT_EQ(0, pthread_join(thread, nullptr));
  ASSERT_EQ(0, pthread_create(&thread, nullptr, RecordThreadFunc, second));
  ASSERT_EQ(0, pthread_join(thread, nullptr));

  ASSERT_NE(nullptr, first[0]);
  EXPECT_EQ(first[0], first[1]);
  EXPECT_EQ(second[0], second[1]);
}

#if defined(__GLIBC__)
// glibc's pthread_getattr_np allocates. An attach must not leave that allocation behind: host
// threads attach on every run of a guest TLS-key destructor.
TEST(GuestThreadManager, AttachCurrentThreadDoesNotLeak) {
  bool attached;
  AttachCurrentThread(false, &attached);
  if (!attached) {
    GTEST_SKIP() << "The main thread is already attached";
  }
  DetachCurrentThread();
  // mallinfo() covers the main arena only, which is why this runs on the main thread.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
  int in_use_before = mallinfo().uordblks;
  for (int i = 0; i < 1000; i++) {
    AttachCurrentThread(false, &attached);
    ASSERT_TRUE(attached);
    DetachCurrentThread();
  }
  int in_use_after = mallinfo().uordblks;
#pragma clang diagnostic pop
  // Without pthread_attr_destroy: about 200 KiB (glibc 2.44).
  EXPECT_LT(in_use_after - in_use_before, 16 * 1024);
}

TEST(GuestThreadManager, GlibcHostPthreadPassthrough) {
  struct Result {
    bool host_equal = false;
    void* record = nullptr;
    pid_t tid = 0;
  };
  Result res{};
  pthread_t thread;
  ASSERT_EQ(0, pthread_create(
                   &thread,
                   nullptr,
                   [](void* arg) -> void* {
                     auto* r = static_cast<Result*>(arg);
                     r->tid = GettidSyscall();
                     GuestThread* guest_thread = GetCurrentGuestThread();
                     r->record = guest_thread->GetGlibcHostPthreadRecord();
                     pthread_t self = pthread_self();
                     r->host_equal = pthread_equal(self, ToHostPthread(self)) != 0;
                     ReleaseGuestPthread(self);
                     return nullptr;
                   },
                   &res));
  ASSERT_EQ(0, pthread_join(thread, nullptr));
  EXPECT_TRUE(res.host_equal);
  EXPECT_EQ(nullptr, res.record);
  EXPECT_EQ(nullptr, GuestThreadMap::GetInstance()->FindThread(res.tid));
}

TEST(GuestThreadManager, GlibcHostStaticTlsIsPerThreadTid) {
  struct Slot {
    pid_t tid = 0;
    GuestAddr tls_addr = 0;
    bool map_matches = false;
  };
  constexpr int kThreads = 4;
  Slot slots[kThreads]{};
  pthread_t threads[kThreads]{};
  for (int i = 0; i < kThreads; ++i) {
    ASSERT_EQ(0, pthread_create(
                     &threads[i],
                     nullptr,
                     [](void* arg) -> void* {
                       auto* s = static_cast<Slot*>(arg);
                       s->tid = GettidSyscall();
                       GuestThread* gt = GetCurrentGuestThread();
                       s->tls_addr = GetTlsAddr(*gt->state());
                       s->map_matches = (GuestThreadMap::GetInstance()->FindThread(s->tid) == gt);
                       return nullptr;
                     },
                     &slots[i]));
  }
  for (int i = 0; i < kThreads; ++i) {
    ASSERT_EQ(0, pthread_join(threads[i], nullptr));
  }
  for (int i = 0; i < kThreads; ++i) {
    EXPECT_GT(slots[i].tid, 0);
    EXPECT_EQ(static_cast<GuestAddr>(slots[i].tid), slots[i].tls_addr);
    EXPECT_TRUE(slots[i].map_matches);
    EXPECT_EQ(nullptr, GuestThreadMap::GetInstance()->FindThread(slots[i].tid));
    for (int j = 0; j < i; ++j) {
      EXPECT_NE(slots[i].tid, slots[j].tid);
    }
  }
}

TEST(GuestThreadManager, GlibcHostDetachAndReattachThread) {
  struct Result {
    pid_t tid = 0;
    bool first_attached = false;
    bool found_after_first_attach = false;
    bool gone_after_detach = false;
    bool second_attached = false;
    bool found_after_second_attach = false;
  };
  Result res{};
  pthread_t thread;
  ASSERT_EQ(0, pthread_create(
                   &thread,
                   nullptr,
                   [](void* arg) -> void* {
                     auto* r = static_cast<Result*>(arg);
                     r->tid = GettidSyscall();
                     bool attached = false;
                     GuestThread* t1 = AttachCurrentThread(false, &attached);
                     r->first_attached = attached;
                     r->found_after_first_attach =
                         (t1 != nullptr && GuestThreadMap::GetInstance()->FindThread(r->tid) == t1);
                     DetachCurrentThread();
                     r->gone_after_detach =
                         (GuestThreadMap::GetInstance()->FindThread(r->tid) == nullptr);
                     GuestThread* t2 = AttachCurrentThread(true, &attached);
                     r->second_attached = attached;
                     r->found_after_second_attach =
                         (t2 != nullptr && GuestThreadMap::GetInstance()->FindThread(r->tid) == t2);
                     return nullptr;
                   },
                   &res));
  ASSERT_EQ(0, pthread_join(thread, nullptr));
  EXPECT_TRUE(res.first_attached);
  EXPECT_TRUE(res.found_after_first_attach);
  EXPECT_TRUE(res.gone_after_detach);
  EXPECT_TRUE(res.second_attached);
  EXPECT_TRUE(res.found_after_second_attach);
  EXPECT_EQ(nullptr, GuestThreadMap::GetInstance()->FindThread(res.tid));
}
#endif

}  // namespace

}  // namespace berberis
