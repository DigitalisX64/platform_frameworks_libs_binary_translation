/*
 * Copyright (C) 2023 The Android Open Source Project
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

#include "berberis/guest_os_primitives/guest_thread.h"

#include <sys/mman.h>  // mprotect
#include <bit>
// region digitalis
#include <pthread.h>
#include <sys/syscall.h>  // __NR_tgkill
#include <unistd.h>       // getpid, syscall
#include <cerrno>
#include <iterator>  // std::next
#include <mutex>
// endregion

#if defined(__BIONIC__)
#include "private/bionic_constants.h"
#include "private/bionic_tls.h"
// region digitalis
#include "bionic/pthread_internal.h"  // pthread_internal_t
#include "berberis/base/gettid.h"
// endregion
#endif

#include "berberis/base/bit_util.h"
#include "berberis/base/checks.h"
#include "berberis/base/config_globals.h"
// region digitalis
#include "berberis/base/forever_alloc.h"
#include "berberis/base/forever_map.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"  // ToHostPthread
// endregion
#include "berberis/base/mmap.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_state/guest_addr.h"  // ToGuestAddr
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime_primitives/host_stack.h"
#include "native_bridge_support/linker/static_tls_config.h"

#if defined(__BIONIC__)
#include "get_tls.h"
#endif

extern "C" void berberis_UnmapAndExit(void* ptr, size_t size, int status);

namespace berberis {

// Avoid depending on the whole intrinsics module just for this symbol.
// TODO(b/232598137): Maybe export an isolated header from intrinsics for this. Or
// alternatively export it from runtime_library.h.
namespace intrinsics {

void InitState();

}  // namespace intrinsics

NativeBridgeStaticTlsConfig g_static_tls_config;

namespace {

const size_t kGuestThreadPageAlignedSize = AlignUpPageSize(sizeof(GuestThread));

}  // namespace

// static
GuestThread* GuestThread::Create() {
  // ATTENTION: GuestThread is aligned on 16, as fp registers in CPUState are aligned on 16, for
  // efficient handling with aligned SSE memory access instructions. Thus, avoid using 'new', as
  // it might not honor alignment! See b/64554026.
  //
  // ATTENTION: Bionic allocates thread internal data together with thread stack.
  // In case of user provided stack, thread internal data goes there.
  void* thread_storage = Mmap(kGuestThreadPageAlignedSize);
  if (thread_storage == MAP_FAILED) {
    return nullptr;
  }

  GuestThread* thread = new (thread_storage) GuestThread;
  CHECK(thread);

  thread->state_ = CreateThreadState();
  if (!thread->state_) {
    TRACE("failed to allocate thread state");
    Destroy(thread);
    return nullptr;
  }
  SetGuestThread(*thread->state_, thread);

  intrinsics::InitState();

  return thread;
}

// static
GuestThread* GuestThread::CreateClone(const GuestThread* parent, bool share_signal_actions) {
  GuestThread* thread = Create();
  if (thread == nullptr) {
    return nullptr;
  }

  // Reserve 2 extra pages for bottom and top guard pages.
  size_t host_stack_size = GetStackSizeForTranslation() + 2 * kPageSize;
  thread->host_stack_ = MmapOrDie(host_stack_size);
  if (thread->host_stack_ == MAP_FAILED) {
    TRACE("failed to allocate host stack!");
    thread->host_stack_ = nullptr;
    Destroy(thread);
    return nullptr;
  }
  // Bottom guard page.
  MprotectOrDie(thread->host_stack_, kPageSize, PROT_NONE);
  // Top guard page.
  void* top_guard_addr =
      std::bit_cast<char*>(thread->host_stack_) + kPageSize + GetStackSizeForTranslation();
  MprotectOrDie(top_guard_addr, kPageSize, PROT_NONE);

  SetCPUState(*thread->state(), GetCPUState(*parent->state()));
  SetTlsAddr(*thread->state(), GetTlsAddr(*parent->state()));

  if (share_signal_actions) {
    // New shared_ptr user.
    thread->signal_actions_ = parent->signal_actions_;
  } else {
    thread->CloneSignalActionsTableFrom(parent->signal_actions_.get());
  }

  return thread;
}

// static
GuestThread* GuestThread::CreatePthread(void* stack, size_t stack_size, size_t guard_size) {
  GuestThread* thread = Create();
  if (thread == nullptr) {
    return nullptr;
  }

  if (!thread->AllocStack(stack, stack_size, guard_size)) {
    Destroy(thread);
    return nullptr;
  }

  SetStackRegister(GetCPUState(*thread->state()), thread->stack_top_);

  if (!thread->AllocShadowCallStack()) {
    Destroy(thread);
    return nullptr;
  }

  SetShadowCallStackPointer(GetCPUState(*thread->state()), thread->scs_base_);

  // Static TLS must be in an independent mapping, because on creation of main thread its config
  // is yet unknown. Loader sets main thread's static TLS explicitly later.
  if (!thread->AllocStaticTls()) {
    Destroy(thread);
    return nullptr;
  }

  thread->SetDefaultSignalActionsTable();

  return thread;
}

// region digitalis
#if defined(__BIONIC__)
namespace {

// With glibc-host-thread-id-handoff the guest's pthread_t is the record of
// GuestThread::GetGlibcHostPthreadRecord(), not the host's pthread_t; the libc trampolines hand the
// host its own (ToHostPthread). Like a host pthread_t, the record of a joinable guest pthread stays
// valid after the thread exits, until the guest joins or detaches it.
// A record that GetGlibcHostPthreadRecord mapped belongs to the host thread, as bionic's
// pthread_internal_t does, not to one GuestThread: a host thread gets a new GuestThread whenever it
// runs guest code again after a detach (signal handler, pthread key destructor), and its
// pthread_self() must stay the same (Boehm GC looks threads up by it). So such a record stays
// parked after its GuestThread goes and goes itself only once the host thread is gone.
struct GlibcHostPthread {
  pthread_t host;
  bool own;       // GetGlibcHostPthreadRecord mapped the record
  bool exited;    // no GuestThread uses the record
  bool released;  // joined, detached, or not created joinable by the guest
};

using GlibcHostPthreadMap = ForeverMap<void*, GlibcHostPthread>;

std::mutex g_glibc_host_pthreads_mutex;

GlibcHostPthreadMap& GlibcHostPthreads() {
  static auto* g_glibc_host_pthreads = NewForever<GlibcHostPthreadMap>();
  return *g_glibc_host_pthreads;
}

// The bionic_tls of a record GetGlibcHostPthreadRecord maps, with its libgen_buffers right behind it,
// as bionic's __allocate_temp_bionic_tls lays them out: the guest's dirname() and basename() write
// to libgen_buffers_ptr.
size_t GlibcHostBionicTlsSize() {
  return AlignUpPageSize(sizeof(bionic_tls) + sizeof(libgen_buffers));
}

// May run in a signal handler (AttachCurrentThread), so keep errno.
bool HostThreadGone(const pthread_internal_t* record) {
  const int32_t saved_errno = errno;
  bool gone = syscall(__NR_tgkill, getpid(), record->tid, 0) == -1 && errno == ESRCH;
  errno = saved_errno;
  return gone;
}

// Caller holds g_glibc_host_pthreads_mutex. Returns the next entry.
GlibcHostPthreadMap::iterator EraseIfUnused(GlibcHostPthreadMap::iterator it) {
  if (!it->second.exited || !it->second.released) {
    return std::next(it);
  }
  if (it->second.own) {
    auto* record = static_cast<pthread_internal_t*>(it->first);
    if (!HostThreadGone(record)) {
      return std::next(it);
    }
    MunmapOrDie(record->bionic_tls, GlibcHostBionicTlsSize());
    MunmapOrDie(record, AlignUpPageSize(sizeof(pthread_internal_t)));
  }
  return GlibcHostPthreads().erase(it);
}

void AddGlibcHostPthread(void* record, pthread_t host, bool own, bool joinable) {
  std::lock_guard<std::mutex> lock(g_glibc_host_pthreads_mutex);
  if (own) {
    // Free the parked records of host threads that are gone.
    for (auto it = GlibcHostPthreads().begin(); it != GlibcHostPthreads().end();) {
      it = EraseIfUnused(it);
    }
  }
  GlibcHostPthreads()[record] = {host, own, false, !joinable};
}

// The record that the current host thread had in an earlier GuestThread, if any.
void* TakeParkedGlibcHostPthread() {
  pthread_t self = pthread_self();
  pid_t tid = GettidSyscall();
  std::lock_guard<std::mutex> lock(g_glibc_host_pthreads_mutex);
  for (auto& [record, entry] : GlibcHostPthreads()) {
    if (entry.own && entry.exited && pthread_equal(entry.host, self) &&
        static_cast<pthread_internal_t*>(record)->tid == tid) {
      entry.exited = false;
      return record;
    }
  }
  return nullptr;
}

void GlibcHostPthreadExited(void* record) {
  std::lock_guard<std::mutex> lock(g_glibc_host_pthreads_mutex);
  auto it = GlibcHostPthreads().find(record);
  if (it != GlibcHostPthreads().end()) {
    it->second.exited = true;
    EraseIfUnused(it);
  }
}

}  // namespace
#endif  // defined(__BIONIC__)

pthread_t ToHostPthread(pthread_t guest_thread) {
#if defined(__BIONIC__)
  if (IsConfigFlagSet(kGlibcHostThreadIdHandoff)) {
    std::lock_guard<std::mutex> lock(g_glibc_host_pthreads_mutex);
    auto it = GlibcHostPthreads().find(reinterpret_cast<void*>(guest_thread));
    if (it != GlibcHostPthreads().end()) {
      return it->second.host;
    }
  }
#endif
  return guest_thread;
}

void ReleaseGuestPthread(pthread_t guest_thread) {
#if defined(__BIONIC__)
  if (IsConfigFlagSet(kGlibcHostThreadIdHandoff)) {
    std::lock_guard<std::mutex> lock(g_glibc_host_pthreads_mutex);
    auto it = GlibcHostPthreads().find(reinterpret_cast<void*>(guest_thread));
    if (it != GlibcHostPthreads().end()) {
      it->second.released = true;
      EraseIfUnused(it);
    }
  }
#else
  (void)guest_thread;
#endif
}
// endregion

// static
GuestThread* GuestThread::CreateForTest(ThreadState* state) {
  void* thread_storage = Mmap(kGuestThreadPageAlignedSize);
  if (thread_storage == MAP_FAILED) {
    return nullptr;
  }
  GuestThread* thread = new (thread_storage) GuestThread;
  thread->state_ = state;
  return thread;
}

// static
void GuestThread::Destroy(GuestThread* thread) {
  CHECK(thread);
  // ATTENTION: Don't run guest code from here!
  if (ArePendingSignalsPresent(*thread->state_)) {
    TRACE("thread destroyed with pending signals, signals ignored!");
  }
  thread->signal_actions_.reset();

  if (thread->host_stack_) {
    // This happens only on cleanup after failed creation.
    MunmapOrDie(thread->host_stack_, GetStackSizeForTranslation() + 2 * kPageSize);
  }
  if (thread->mmap_size_) {
    MunmapOrDie(thread->stack_, thread->mmap_size_);
  }
#if defined(__BIONIC__)
  if (thread->static_tls_ != nullptr) {
    MunmapOrDie(thread->static_tls_, AlignUpPageSize(g_static_tls_config.size));
  }
  if (thread->scs_region_ != nullptr) {
    MunmapOrDie(thread->scs_region_, SCS_GUARD_REGION_SIZE);
  }
  // region digitalis
  // InitStaticTls left this thread's state in TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE. A later GuestThread
  // of the same host thread (e.g. one attached for a signal handler or a pthread key destructor)
  // must not take that freed state for a record the host seeded.
  if (IsConfigFlagSet(kGlibcHostThreadIdHandoff) && thread->state_ != nullptr) {
    void*& slot = GetTls()[TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE];
    if (slot == GetThreadStateStorage(*thread->state_)) {
      slot = nullptr;
    }
  }
  if (thread->host_pthread_record_ != nullptr) {
    GlibcHostPthreadExited(thread->host_pthread_record_);
  }
  // endregion
#endif  // defined(__BIONIC__)
  if (thread->state_) {
    DestroyThreadState(thread->state_);
  }
  MunmapOrDie(thread, kGuestThreadPageAlignedSize);
}

// static
void GuestThread::Exit(GuestThread* thread, int status) {
  // Destroy the thread without unmapping the host stack.
  void* host_stack = thread->host_stack_;
  thread->host_stack_ = nullptr;
  Destroy(thread);

  if (host_stack) {
    berberis_UnmapAndExit(host_stack, GetStackSizeForTranslation() + 2 * kPageSize, status);
  } else {
    syscall(__NR_exit, status);
  }
  FATAL("thread didn't exit");
}

bool GuestThread::AllocStack(void* stack, size_t stack_size, size_t guard_size) {
  // Here is what bionic does, see bionic/pthread_create.cpp:
  //
  // For user-provided stack, it assumes guard_size is included in stack size.
  //
  // For new stack, it adds given guard and stack sizes to get actual stack size:
  //   |<- guard_size ->|<- stack_size -------------------->|
  //   | guard          | stack        | pthread_internal_t | tls | GUARD |
  //   |<- actual stack_size --------->|
  //   ^ stack_base                    ^ stack_top

  if (stack) {
    // User-provided stack.
    stack_ = nullptr;  // Do not unmap in Destroy!
    mmap_size_ = 0;
    guard_size_ = guard_size;
    stack_size_ = stack_size;
    stack_top_ = ToGuestAddr(stack) + stack_size_;
    return true;
  }

  if (AlignUpPageSizeOverflow(guard_size, &guard_size_)) {
    return false;
  }

  size_t aligned_stack_size{};
  if (AlignUpPageSizeOverflow(stack_size, &aligned_stack_size)) {
    return false;
  }

  if (__builtin_add_overflow(aligned_stack_size, guard_size_, &mmap_size_)) {
    return false;
  }
  stack_size_ = mmap_size_;

  if (stack_size_ == 0) {
    return false;
  }

  // region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
  // Bionic lays a thread mapping out as
  //   | guard | stack | pthread_internal_t | tls | GUARD |
  // so there is a MAPPED pthread_internal_t + TLS region ABOVE stack_top. Guest
  // code (notably hardened/anti-tamper libraries that poison or scan that region)
  // legitimately touches memory a few KB above the initial SP. Berberis places
  // its guest TLS in a separate mapping and, without this, ends the stack mapping
  // right at stack_top — so those accesses fall into the guard/unmapped page and
  // SIGSEGV (observed as a fatal SEGV_ACCERR at stack_base+stack_size while the
  // thread had barely started). Reserve a bionic-equivalent mapped headroom above
  // stack_top so the layout matches. It is extra address space only; it does not
  // reduce the usable stack (stack_top is unchanged relative to the usable range).
  constexpr size_t kGuestTlsHeadroom = 0x8000;  // 32 KiB, covers pthread_internal_t + tls
  size_t mmap_size_with_headroom{};
  if (__builtin_add_overflow(mmap_size_, kGuestTlsHeadroom, &mmap_size_with_headroom)) {
    return false;
  }
  stack_ = Mmap(mmap_size_with_headroom);
  if (stack_ == MAP_FAILED) {
    TRACE("failed to allocate stack!");
    stack_ = nullptr;  // Do not unmap in Destroy!
    return false;
  }
  // Track the full mapping (incl. headroom) so Destroy unmaps all of it.
  mmap_size_ = mmap_size_with_headroom;
#else
  // endregion
  stack_ = Mmap(mmap_size_);
  if (stack_ == MAP_FAILED) {
    TRACE("failed to allocate stack!");
    stack_ = nullptr;  // Do not unmap in Destroy!
    return false;
  }
  // region digitalis
#endif
  // endregion

  if (mprotect(stack_, guard_size_, PROT_NONE) != 0) {
    TRACE("failed to protect stack!");
    return false;
  }

  // `stack_size_ - 16` is guaranteed to not overflow since it is not 0 and
  // aligned to the page size. stack_top sits at the top of the USABLE stack
  // (stack_size_), leaving the arm64 TLS headroom above it mapped (see above).
  if (__builtin_add_overflow(ToGuestAddr(stack_), stack_size_ - 16, &stack_top_)) {
    return false;
  }

  return true;
}

bool GuestThread::AllocShadowCallStack() {
#if defined(__BIONIC__) && defined(BERBERIS_GUEST_LP64) && !defined(BERBERIS_GUEST_ARCH_X86_64)
  CHECK(IsAlignedPageSize(SCS_GUARD_REGION_SIZE));
  CHECK(IsAlignedPageSize(SCS_SIZE));

  scs_region_ = Mmap(SCS_GUARD_REGION_SIZE);
  if (scs_region_ == MAP_FAILED) {
    TRACE("failed to allocate shadow call stack!");
    scs_region_ = nullptr;  // do not unmap in Destroy!
    return false;
  }

  GuestAddr scs_region_base = ToGuestAddr(scs_region_);
  // TODO(b/138425729): use random offset!
  scs_base_ = AlignUp(scs_region_base, SCS_SIZE);
  GuestAddr scs_top = scs_base_ + SCS_SIZE;

  if (mprotect(scs_region_, scs_base_ - scs_region_base, PROT_NONE) != 0 ||
      mprotect(ToHostAddr<void>(scs_top),
               scs_region_base + SCS_GUARD_REGION_SIZE - scs_top,
               PROT_NONE) != 0) {
    TRACE("failed to protect shadow call stack!");
    return false;
  }
#endif  // defined(__BIONIC__) && defined(BERBERIS_GUEST_LP64) &&
        // !defined(BERBERIS_GUEST_ARCH_X86_64)
  return true;
}

bool GuestThread::AllocStaticTls() {
  // For the main thread, this function is called twice.

  CHECK_EQ(nullptr, static_tls_);

#if defined(__BIONIC__)
  if (g_static_tls_config.size > 0) {
    static_tls_ = Mmap(AlignUpPageSize(g_static_tls_config.size));
    if (static_tls_ == MAP_FAILED) {
      TRACE("failed to allocate static tls!");
      static_tls_ = nullptr;  // Do not unmap in Destroy!
      return false;
    }
  }
#endif  // defined(__BIONIC__)

  return true;
}

void GuestThread::InitStaticTls() {
#if defined(__BIONIC__)
  if (static_tls_ == nullptr) {
    // Leave the thread pointer unset when starting the main thread.
    return;
  }
  // First initialize static TLS using the initialization image, then update
  // some of the TLS slots. Reuse the host's pthread_internal_t and
  // bionic_tls objects. We verify that these structures are safe to use with
  // checks in berberis/android_api/libc/pthread_translation.h.
  memcpy(static_tls_, g_static_tls_config.init_img, g_static_tls_config.size);
  void** tls =
      reinterpret_cast<void**>(reinterpret_cast<char*>(static_tls_) + g_static_tls_config.tpoff);
  // region digitalis
  // On a glibc host running the translator under a bionic compatibility layer,
  // TLS_SLOT_THREAD_ID (%fs+0x08) is glibc's DTV pointer rather than a
  // pthread_internal_t*. Such a host seeds a synthetic bionic pthread record in
  // TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE; take the thread id from there and let
  // the store below replace it with the live GuestThread pointer.
  // The record's bionic_tls replaces the host's TLS_SLOT_BIONIC_TLS (%fs+0x48), which on glibc is
  // not a bionic_tls either (feature_1, CET).
  if (IsConfigFlagSet(kGlibcHostThreadIdHandoff)) {
    auto* record = static_cast<pthread_internal_t*>(GetGlibcHostPthreadRecord());
    tls[g_static_tls_config.tls_slot_thread_id] = record;
    tls[g_static_tls_config.tls_slot_bionic_tls] =
        record->bionic_tls != nullptr ? record->bionic_tls : GetTls()[TLS_SLOT_BIONIC_TLS];
  } else {
    tls[g_static_tls_config.tls_slot_thread_id] = GetTls()[TLS_SLOT_THREAD_ID];
    tls[g_static_tls_config.tls_slot_bionic_tls] = GetTls()[TLS_SLOT_BIONIC_TLS];
  }
  // endregion
  GetTls()[TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE] = GetThreadStateStorage(*state_);
  SetTlsAddr(*state_, ToGuestAddr(tls));
#else
  // For Glibc we provide stub which is only usable to distinguish different threads.
  // This is the only thing that many applications need.
  SetTlsAddr(*state_, GettidSyscall());
#endif
}

// region digitalis
void* GuestThread::GetGlibcHostPthreadRecord() {
#if defined(__BIONIC__)
  // InitStaticTls replaces the slot with the thread state, so keep the record here.
  if (host_pthread_record_ == nullptr) {
    void* record = GetTls()[TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE];
    own_host_pthread_record_ = record == nullptr;
    if (!own_host_pthread_record_) {
      AddGlibcHostPthread(record, pthread_self(), false, joinable_guest_pthread_);
    } else {
      record = TakeParkedGlibcHostPthread();
      if (record == nullptr) {
        auto* new_record = static_cast<pthread_internal_t*>(
            MmapOrDie(AlignUpPageSize(sizeof(pthread_internal_t))));
        new_record->tid = GettidSyscall();
        auto* tls = static_cast<bionic_tls*>(MmapOrDie(GlibcHostBionicTlsSize()));
        tls->libgen_buffers_ptr =
            reinterpret_cast<libgen_buffers*>(reinterpret_cast<char*>(tls) + sizeof(bionic_tls));
        new_record->bionic_tls = tls;
        record = new_record;
        AddGlibcHostPthread(record, pthread_self(), true, joinable_guest_pthread_);
      }
    }
    host_pthread_record_ = record;
  }
  return host_pthread_record_;
#else
  return nullptr;
#endif
}
// endregion

void GuestThread::ConfigStaticTls(const NativeBridgeStaticTlsConfig* config) {
  // This function is called during Bionic linker initialization, before any
  // guest constructor functions run. It should be safe to omit locking.
  g_static_tls_config = *config;

  // Reinitialize the main thread's static TLS.
  CHECK_EQ(true, AllocStaticTls());
  InitStaticTls();
}

void* GuestThread::GetHostStackTop() const {
  CHECK(host_stack_);
  return std::bit_cast<char*>(host_stack_) + kPageSize + GetStackSizeForTranslation();
}

}  // namespace berberis
