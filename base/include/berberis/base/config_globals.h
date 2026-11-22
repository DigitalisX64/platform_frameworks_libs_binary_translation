/*
 * Copyright (C) 2015 The Android Open Source Project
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

#ifndef BERBERIS_BASE_CONFIG_GLOBALS_H_
#define BERBERIS_BASE_CONFIG_GLOBALS_H_

#include <cstdint>
#include <string_view>

namespace berberis {

class ConfigStr {
 public:
  ConfigStr(const char* env_name, const char* prop_name);
  [[nodiscard]] const char* get() const { return value_; }

 private:
  const char* value_ = nullptr;
};

void SetMainExecutableRealPath(std::string_view path);
const char* GetMainExecutableRealPath();
const char** GetMainExecutableRealPathPointer();

void SetAppPackageName(std::string_view name);
const char* GetAppPackageName();

void SetAppPrivateDir(std::string_view name);
const char* GetAppPrivateDir();

const char* GetTracingConfig();

const char* GetTranslationModeConfig();

const char* GetProfilingConfig();

uintptr_t GetEntryPointOverride();

enum ConfigFlag {
  kTopByteIgnore,
  kDisableHeavyOptimizations,
  kDisableRegMap,
  kDisableAdjacentRegionsTranslation,
  kVerboseTranslation,
  kAccurateSigsegv,
  kDisableIntrinsicInlining,
  kMergeProfilesForSameModeRegions,
  kPrintTranslatedAddrs,
  kDeterministicTracing,
  kPrintIRs,
  kPrintIRsAsDot,
  kPrintCodePoolSize,
  // A convenience flag with no specific implied feature. Use it to conduct local experiments
  // without recompilation and without the need to add a new flag.
  kLocalExperiment,
  // A convenience flag which enables a custom platform capability.
  kPlatformCustomCPUCapability,
  kOptimizedInterRegionABI,
  // Setting this flag enables instrumentation of every executed region in the
  // main translation loop (ExecuteGuest).
  kAllJumpsExitGeneratedCode,
  // Disables translation cache search when jumping to the next region. Instead
  // we exit generated code to the main translation loop.
  kDisableLinkJumpsBetweenRegions,
  // Disables linking local jumps with target address within the
  // current region. Instead we dispatch to another region. Also
  // disables loops (back jumps).
  kDisableLinkJumpsWithinRegion,
  kGlobalContextOptimization,
  // region digitalis
  // Skip the MachineIR validation passes in GenCode. The checks stay on by
  // default (host tests and any product that does not opt out); a product can
  // ship ro.berberis.flags=disable-ir-check to drop the per-translation
  // validation cost in production.
  kDisableIrCheck,
  // Read the host bionic pthread_internal_t* for a new guest thread from
  // TLS_SLOT_NATIVE_BRIDGE_GUEST_STATE instead of TLS_SLOT_THREAD_ID. Set this
  // when the translator runs on a glibc host under a bionic compatibility
  // layer: there %fs+0x08 (TLS_SLOT_THREAD_ID) is glibc's DTV pointer and
  // %fs+0x48 (TLS_SLOT_BIONIC_TLS) is not a bionic_tls. The host may seed a
  // bionic pthread record in the guest-state slot; for a thread without one,
  // Berberis creates it (GuestThread::GetGlibcHostPthreadRecord). The guest's
  // thread id and bionic_tls slots come from that record. Never set it on a
  // real bionic host.
  kGlibcHostThreadIdHandoff,
  // endregion
  kNumConfigFlags
};

[[nodiscard]] bool IsConfigFlagSet(ConfigFlag flag);

}  // namespace berberis

#endif  // BERBERIS_BASE_CONFIG_GLOBALS_H_
