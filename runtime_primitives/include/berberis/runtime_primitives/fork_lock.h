// Copyright (C) 2026 jinghero
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_FORK_LOCK_H_
#define BERBERIS_RUNTIME_PRIMITIVES_FORK_LOCK_H_

#include <atomic>
#include <mutex>

namespace berberis {

// A process-lifetime singleton publishes its lock after construction and
// before first use. The fork hooks only consult these slots.
// If a slot is empty, prevent first use until the snapshot is complete.
template <class T = std::mutex>
class ForkLock {
 public:
  void Publish(T* instance) {
    if (TryGet()) return;
    std::lock_guard<std::mutex> lock(gate_);
    instance_.store(instance, std::memory_order_release);
  }

  void Lock() {
    gate_.lock();
    if (auto* p = instance_.load(std::memory_order_relaxed)) p->lock();
  }

  void Unlock() {
    if (auto* p = instance_.load(std::memory_order_relaxed)) p->unlock();
    gate_.unlock();
  }

  T* TryGet() const { return instance_.load(std::memory_order_acquire); }

 private:
  std::mutex gate_;
  std::atomic<T*> instance_{nullptr};
};

class TranslationCache;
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
