/*
 * Copyright (C) 2024 The Android Open Source Project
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

#include "berberis/runtime_primitives/runtime_library.h"

#if defined(__x86_64__)
// region digitalis
#include <atomic>

#include "berberis/base/mmap.h"
// endregion
#include "berberis/assembler/machine_code.h"
#include "berberis/assembler/x86_64.h"
#include "berberis/runtime_primitives/code_pool.h"
#endif

namespace berberis {

HostCodeAddr kEntryInterpret;
HostCodeAddr kEntryExitGeneratedCode;
HostCodeAddr kEntryStop;
HostCodeAddr kEntryNoExec;
HostCodeAddr kEntryNotTranslated;
HostCodeAddr kEntryTranslating;
HostCodeAddr kEntryInvalidating;
HostCodeAddr kEntryWrapping;

// region digitalis
#if defined(__x86_64__)
namespace {
struct WindowEntries {
  HostCodeAddr interpret;
  HostCodeAddr exit;
};

static_assert(std::atomic<WindowEntries>::is_always_lock_free);
std::atomic<WindowEntries> g_other_entries{WindowEntries{}};

intptr_t ResolveWindowEntry(intptr_t target) {
  if (target == kEntryInterpret) {
    return g_other_entries.load(std::memory_order_acquire).interpret;
  }
  if (target == kEntryExitGeneratedCode) {
    return g_other_entries.load(std::memory_order_acquire).exit;
  }
  return target;
}
}  // namespace

const uint8_t* PrepareCodeWindow(ExecRegion* region, MachineCode::Disp32Resolver* resolver) {
  *resolver = nullptr;
  const uint8_t* begin = region->begin();
  // The canonical entries occupy the first default pool and also serve as
  // translation cache state values. Only direct branches use the local pair.
  if (!kEntryExitGeneratedCode || GetExecutableMmapFlags() != kMmapBerberisCode32Bit ||
      (bit_cast<uintptr_t>(begin) >> 31) == (kEntryExitGeneratedCode >> 31) ||
      !IntersectsCodeWindow(begin, region->size())) {
    return begin;
  }
  if (g_other_entries.load(std::memory_order_acquire).interpret == 0) {
    // Build in the pool's own writable alias. Publishing both addresses at once
    // avoids taking another pool's lock or allocating a separate mapping.
    MachineCode mc;
    x86_64::Assembler as(&mc);
    as.Jmp(AsHostCode(berberis_entry_Interpret));
    uint32_t exit_offset = mc.code_offset();
    as.Jmp(AsHostCode(berberis_entry_ExitGeneratedCode));
    as.Finalize();
    CHECK_LE(mc.install_size(), kWindowEntrySpace);
    CHECK_GE(region->size(), kWindowEntrySpace);
    mc.Install(region, begin, nullptr);
    WindowEntries entries{AsHostCodeAddr(begin), AsHostCodeAddr(begin + exit_offset)};
    WindowEntries expected{};
    if (g_other_entries.compare_exchange_strong(expected, entries)) {
      begin += kWindowEntrySpace;
    }
  }
  *resolver = ResolveWindowEntry;
  return begin;
}
#endif
// endregion

namespace {
// This function installs a trampoline in the CodePool address space.
// This needed to ensure that all entries in the translation cache
// are always pointing to the memory allocated via CodePool.
HostCodeAddr InstallEntryTrampoline(HostCode target_function_ptr) {
#if defined(__x86_64__)
  MachineCode mc;
  x86_64::Assembler as(&mc);
  as.Jmp(target_function_ptr);
  as.Finalize();
  // TODO(b/232598137): maybe use ColdPool?
  return GetDefaultCodePoolInstance()->Add(&mc);
#else
  return AsHostCodeAddr(target_function_ptr);
#endif
}
}  // namespace

void InitHostEntries() {
  kEntryInterpret = InstallEntryTrampoline(AsHostCode(berberis_entry_Interpret));
  kEntryExitGeneratedCode = InstallEntryTrampoline(AsHostCode(berberis_entry_ExitGeneratedCode));
  kEntryStop = InstallEntryTrampoline(AsHostCode(berberis_entry_Stop));
  kEntryNoExec = InstallEntryTrampoline(AsHostCode(berberis_entry_NoExec));
  kEntryNotTranslated = InstallEntryTrampoline(AsHostCode(berberis_entry_NotTranslated));
  kEntryTranslating = InstallEntryTrampoline(AsHostCode(berberis_entry_Translating));
  kEntryInvalidating = InstallEntryTrampoline(AsHostCode(berberis_entry_Invalidating));
  kEntryWrapping = InstallEntryTrampoline(AsHostCode(berberis_entry_Wrapping));
}

}  // namespace berberis
