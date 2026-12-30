// Copyright (C) 2026 jinghero
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_FORK_LOCK_H_
#define BERBERIS_RUNTIME_PRIMITIVES_FORK_LOCK_H_

#include <pthread.h>

#include <atomic>
#include <mutex>
#include <type_traits>

#include "berberis/base/checks.h"

namespace berberis {

// A process-lifetime singleton publishes its lock after construction and
// before first use. The fork hooks only consult these slots.
// If a slot is empty, prevent first use until the snapshot is complete.
// Uses a PTHREAD_MUTEX_INITIALIZER gate so process-lifetime globals stay
// trivially destructible and are never destroyed during exit() while
// detached threads may still call GetInstance() or fork().
template <class T = std::mutex>
class ForkLock {
 public:
  void Publish(T* instance) {
    if (TryGet()) return;
    CHECK_EQ(0, pthread_mutex_lock(&gate_));
    instance_.store(instance, std::memory_order_release);
    CHECK_EQ(0, pthread_mutex_unlock(&gate_));
  }

  void Lock() {
    CHECK_EQ(0, pthread_mutex_lock(&gate_));
    if (auto* p = instance_.load(std::memory_order_relaxed)) p->lock();
  }

  void Unlock() {
    if (auto* p = instance_.load(std::memory_order_relaxed)) p->unlock();
    CHECK_EQ(0, pthread_mutex_unlock(&gate_));
  }

  T* TryGet() const { return instance_.load(std::memory_order_acquire); }

 private:
  pthread_mutex_t gate_ = PTHREAD_MUTEX_INITIALIZER;
  std::atomic<T*> instance_{nullptr};
};

static_assert(std::is_trivially_destructible_v<ForkLock<>>);

class TranslationCache;
static_assert(std::is_trivially_destructible_v<ForkLock<TranslationCache>>);
inline ForkLock<TranslationCache> g_translation_cache_fork_lock;
inline ForkLock<> g_wrapper_cache_fork_lock;
inline ForkLock<> g_default_pool_fork_lock;
inline ForkLock<> g_cold_pool_fork_lock;
#if defined(__BIONIC__)
inline ForkLock<> g_wrapper_pool_fork_lock;
#endif
inline ForkLock<> g_data_pool_fork_lock;
inline ForkLock<> g_thread_map_fork_lock;

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_FORK_LOCK_H_
