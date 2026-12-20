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

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_TO_X86_64_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_TO_X86_64_H_

#include <array>
#include <bitset>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "berberis/assembler/common.h"
#include "berberis/assembler/x86_64.h"
#include "berberis/base/checks.h"
#include "berberis/base/macros.h"
#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/platform.h"

#include "allocator.h"
#include "register_maintainer.h"

namespace berberis {

class LiteTranslator {
 public:
  // Use x86_64::Assembler directly since there is no ARM64-specific MacroAssembler yet.
  using Assembler = x86_64::Assembler;
  using Decoder = Decoder<SemanticsPlayer<LiteTranslator>>;
  using Register = Assembler::Register;
  static constexpr auto no_register = Assembler::no_register;
  using SimdRegister = Assembler::XMMRegister;
  static constexpr auto no_simd_register = Assembler::no_xmm_register;
  using Condition = Assembler::Condition;

  explicit LiteTranslator(MachineCode* machine_code,
                          GuestAddr pc,
                          LiteTranslateParams params = LiteTranslateParams{})
      : as_(machine_code),
        success_(true),
        pc_(pc),
        start_pc_(pc),
        params_(params),
        is_region_end_reached_(false),
        // track whether any SIMD/FP register was allocated.
        // If not, this region can't have dirtied MXCSR exception bits, so the
        // MXCSR -> FPSR mirror at region exit can be elided. Integer-only hot
        // loops (e.g. bionic linker CdEntryMapZip32::AddToMap hash probe) hit
        // 9+ region exits per iteration; eliding the 12-x86-insn mirror saves
        // ~100 host insns per iteration there. Instructions that only move
        // SIMD/FP data (NonRaisingSimdScope) don't count, so a region of
        // integer work plus vector loads, stores and permutes elides it too.
        fp_dirty_(false)
        {}

  //
  // Guest state getters/setters.
  //

  GuestAddr GetInsnAddr() const { return pc_; }

  void IncrementInsnAddr(uint8_t insn_size) { pc_ += insn_size; }

  Register GetReg(uint8_t reg) {
    CHECK_LT(reg, std::size(ThreadState{}.cpu.x));
    // bail early if already in error state (e.g. from Undefined())
    if (!success()) return no_register;
    if (IsRegMappingEnabled()) {
      auto [mapped_reg, is_new_mapping] = GetMappedRegisterOrMap(reg);
      // spill to temp when permanent pool is full
      if (!success()) {
        // Pool full: clear failure and fall through to temp-based load.
        success_ = true;
      } else {
        if (is_new_mapping) {
          int32_t offset = offsetof(ThreadState, cpu.x[0]) + reg * 8;
          as_.Movq(mapped_reg, {.base = Assembler::rbp, .disp = offset});
        }
        return mapped_reg;
      }
    }
    Register result = AllocTempReg();
    int32_t offset = offsetof(ThreadState, cpu.x[0]) + reg * 8;
    as_.Movq(result, {.base = Assembler::rbp, .disp = offset});
    return result;
  }

  // A final result can take over its guest register's mapping. Keep the
  // previous home live through this instruction for any remaining reads.
  void SetReg(uint8_t reg, Register value) {
    CHECK_LT(reg, std::size(ThreadState{}.cpu.x));
    if (!success()) {
      return;
    }
    // Loop back-edges must match the register layout at the loop head.
    if (loop_head_ == nullptr && IsRegMappingEnabled() && gp_allocator_.IsTemp(value) &&
        (gp_maintainer_.IsMapped(reg) || gp_allocator_.CanAddPermanent())) {
      if (gp_maintainer_.IsMapped(reg)) {
        gp_allocator_.Release(gp_maintainer_.GetMapped(reg));
      }
      gp_allocator_.PromoteTemp(value);
      gp_maintainer_.Map(reg, value);
      gp_maintainer_.NoticeModified(reg);
      return;
    }
    SetRegNoRename(reg, value);
  }

  // Helpers that reuse the result temp or write along multiple paths need
  // the same guest mapping before and after the write.
  void SetRegNoRename(uint8_t reg, Register value) {
    CHECK_LT(reg, std::size(ThreadState{}.cpu.x));
    // bail early if already in error state (e.g. from Undefined())
    if (!success()) return;
    if (IsRegMappingEnabled()) {
      auto [mapped_reg, _] = GetMappedRegisterOrMap(reg);
      if (success()) {
        as_.Movq(mapped_reg, value);
        known_addresses_[mapped_reg.GetPhysicalIndex()].reset();
        gp_maintainer_.NoticeModified(reg);
        return;
      }
      // spill: pool full, write through to ThreadState
      success_ = true;
    }
    int32_t offset = offsetof(ThreadState, cpu.x[0]) + reg * 8;
    as_.Movq({.base = Assembler::rbp, .disp = offset}, value);
  }

  // ORR Rd, ZR, Rm with zero shift. A W write clears the upper half.
  void MoveRegister(uint8_t dst, uint8_t src, bool is_64bit) {
    Register value = AllocTempReg();
    if (!success()) {
      return;
    }
    if (src == 31) {
      as_.Movl(value, int32_t{0});
    } else {
      Register source = GetReg(src);
      if (!success()) {
        return;
      }
      if (is_64bit) {
        as_.Movq(value, source);
        TrackAddress(value, source, 0);
      } else {
        as_.Movl(value, source);
      }
    }
    SetReg(dst, value);
  }

  Register GetSp() {
    Register result = AllocTempReg();
    int32_t offset = offsetof(ThreadState, cpu.sp);
    as_.Movq(result, {.base = Assembler::rbp, .disp = offset});
    return result;
  }

  void SetSp(Register value) {
    int32_t offset = offsetof(ThreadState, cpu.sp);
    as_.Movq({.base = Assembler::rbp, .disp = offset}, value);
  }

  [[nodiscard]] Register GetImm(uint64_t imm) {
    Register imm_reg = AllocTempReg();
    as_.Movq(imm_reg, imm);
    return imm_reg;
  }

  [[nodiscard]] Register Copy(Register value) {
    Register result = AllocTempReg();
    as_.Movq(result, value);
    return result;
  }

  void StoreMappedRegs() { StoreMappedRegs(ModifiedMappedRegs()); }

  //
  // Region exit methods.
  //

  void ExitGeneratedCode(GuestAddr target);
  void ExitRegion(GuestAddr target);
  void ExitRegionIndirect(Register target);

  // Binds recovery_label (the fault handler of the memory access just emitted)
  // to an exit to the current guest instruction. The exit stub goes out of
  // line, after the region's last exit (EmitRecoveryExits), so the fault-free
  // path falls through the access instead of jumping over an inline stub after
  // every load and store. The stub flushes the mapped registers modified so
  // far and mirrors MXCSR if FP work happened so far: exactly what an inline
  // ExitGeneratedCode(GetInsnAddr()) at this point would emit.
  void AddRecoveryExit(AssemblerBase::Label* recovery_label) {
    recovery_exits_.push_back({recovery_label, GetInsnAddr(), CaptureModifiedRegs(), fp_dirty_});
  }

  // Emits the stubs AddRecoveryExit deferred. Call once, after the region's
  // final exit, before finalizing the assembler.
  void EmitRecoveryExits();

  // Arm and x86 make different NaNs and the FP lowerings make x86's.
  // - FMAX/FMIN/FMAXNM/FMINNM and their pairwise/across forms: the x86 lowering is wrong for any
  //   NaN source, so such an instruction with a NaN source lane leaves the region before it runs
  //   and runs in the interpreter (Arm's FPProcessNaNs, FPCR.DN).
  // - FDIV and FSQRT, which make a NaN from NaN-free sources (0/0, sqrt(-x)): x86's default NaN
  //   is negative, Arm's positive. After them, an out-of-line stub clears the sign of rd's lanes
  //   that hold x86's default NaN, and resumes. Lanes rd's instruction does not write are zero.
  // Not covered (the interpreter is exact; a check after every FADD/FMUL/FMADD cost matmul 25%
  // in two-gear): the sign of NaNs FADD/FSUB/FMUL/FMA make (Inf-Inf, 0*Inf), FPCR.DN and the
  // signalling-before-quiet order of two NaN sources in arithmetic. FP16 is not guarded.
  void FpNaNGuardSources(std::initializer_list<uint8_t> srcs, bool is_double, int lanes);
  void FpNaNGuardResult(uint8_t rd, bool is_double);

  // Mirror host MXCSR cumulative exception bits into emulated_fpsr at ARM FPSR
  // positions. Called from every region-exit path: System V x86_64 ABI lets
  // C++ runtime callees clobber MXCSR exception bits, so the capture must
  // happen here in JIT context, not in the interpreter MRS-FPSR handler.
  void EmitMxcsrToFpsrMirror();

  //
  // Instruction implementations.
  // Each method corresponds to a SemanticsPlayer callback.
  // Unsupported instructions set success_ = false for interpreter fallback.
  //

  // FP instructions: the lowerings, wrapped in the NaN guards (see FpNaNGuardSources).
  // Lanes per source: scalar 1, vector by Q and the element size.
  static int FpLanes(bool q, bool is_double) { return q ? (is_double ? 2 : 4) : (is_double ? 1 : 2); }
  void FpDataProc1(const Decoder::FpDataProc1Args& args) {
    FpDataProc1Lowering(args);
    if (args.opcode == 0b000011 && args.ftype <= 0b01) FpNaNGuardResult(args.rd, args.ftype == 0b01);  // FSQRT
  }
  void FpDataProc2(const Decoder::FpDataProc2Args& args) {
    if (args.ftype > 0b01) return FpDataProc2Lowering(args);
    if (args.opcode >= 0b0100 && args.opcode <= 0b0111) {  // FMAX, FMIN, FMAXNM, FMINNM
      FpNaNGuardSources({args.rn, args.rm}, args.ftype == 0b01, 1);
    }
    FpDataProc2Lowering(args);
    if (args.opcode == 0b0001) FpNaNGuardResult(args.rd, args.ftype == 0b01);  // FDIV
  }
  void AdvSimdThreeSame(const Decoder::AdvSimdThreeSameArgs& args) {
    using O = Decoder::AdvSimdThreeSameOpcode;
    const O op = args.opcode;
    const bool min_max = op == O::kFmaxV || op == O::kFminV || op == O::kFmaxnmV ||
                         op == O::kFminnmV || op == O::kFmaxpV || op == O::kFminpV ||
                         op == O::kFmaxnmpV || op == O::kFminnmpV;
    if (args.is_fp16 || (!min_max && op != O::kFdivV)) return AdvSimdThreeSameLowering(args);
    const bool is_double = args.size & 1;
    if (min_max) FpNaNGuardSources({args.rn, args.rm}, is_double, FpLanes(args.q, is_double));
    AdvSimdThreeSameLowering(args);
    if (op == O::kFdivV) FpNaNGuardResult(args.rd, is_double);
  }
  void AdvSimdTwoRegMisc(const Decoder::AdvSimdTwoRegMiscArgs& args) {
    using O = Decoder::AdvSimdTwoRegMiscOpcode;
    const bool across_min_max = args.opcode == O::kFmaxv || args.opcode == O::kFminv ||
                               args.opcode == O::kFmaxnmv || args.opcode == O::kFminnmv;
    if (across_min_max && !args.is_fp16) FpNaNGuardSources({args.rn}, /*is_double=*/false, 4);  // .4S
    AdvSimdTwoRegMiscLowering(args);
    if (args.opcode == O::kFsqrtV && !args.is_fp16) FpNaNGuardResult(args.rd, args.size & 1);
  }
  void AdvSimdScalarPairwise(const Decoder::AdvSimdScalarPairwiseArgs& args) {
    using O = Decoder::AdvSimdScalarPairwiseOpcode;
    if (args.opcode == O::kAddp || args.opcode == O::kFaddpScalar || args.is_fp16) {
      return AdvSimdScalarPairwiseLowering(args);
    }
    FpNaNGuardSources({args.rn}, args.size & 1, 2);
    AdvSimdScalarPairwiseLowering(args);
  }

  // integer data-processing, branches, scalar load/store, system handlers (see lite_translator_integer_ctrl.inc).
#include "lite_translator_integer_ctrl.inc"
  // SIMD complex-FP / dot-product / modified-immediate / SIMD load-store handlers (see lite_translator_simd_fp_misc.inc).
#include "lite_translator_simd_fp_misc.inc"
  // scalar floating-point handlers (see lite_translator_fp_scalar.inc).
#include "lite_translator_fp_scalar.inc"
  // SIMD copy (INS/DUP/UMOV/SMOV) handlers (see lite_translator_simd_copy.inc).
#include "lite_translator_simd_copy.inc"
  // SIMD three-same-register vector arithmetic handlers (see lite_translator_simd_three_same.inc).
#include "lite_translator_simd_three_same.inc"
  // SIMD three-different-register, extract, permute, table handlers (see lite_translator_simd_three_diff_perm.inc).
#include "lite_translator_simd_three_diff_perm.inc"
  // cryptographic extension (SHA/SM3/SM4/AES) handlers (see lite_translator_crypto.inc).
#include "lite_translator_crypto.inc"
  // SIMD multi/single structure load/store (LD1/ST1 ...) handlers (see lite_translator_simd_struct_ldst.inc).
#include "lite_translator_simd_struct_ldst.inc"
  // integer carry, one-source, extract, cond-compare, exclusive/atomic handlers (see lite_translator_int_carry_excl.inc).
#include "lite_translator_int_carry_excl.inc"
  // scalar FP data-processing / compare / estimate tables handlers (see lite_translator_fp_dataproc.inc).
#include "lite_translator_fp_dataproc.inc"
  // SIMD two-register-misc vector handlers (see lite_translator_simd_two_reg_misc.inc).
#include "lite_translator_simd_two_reg_misc.inc"
  // SIMD scalar two-register-misc handlers (see lite_translator_simd_scalar_two_reg_misc.inc).
#include "lite_translator_simd_scalar_two_reg_misc.inc"
  // SIMD scalar three-same handlers (see lite_translator_simd_scalar_three_same.inc).
#include "lite_translator_simd_scalar_three_same.inc"
  // SIMD scalar pairwise + shift-by-immediate handlers (see lite_translator_simd_scalar_pairwise_shift.inc).
#include "lite_translator_simd_scalar_pairwise_shift.inc"
  // SIMD by-element (vector + scalar indexed) handlers (see lite_translator_simd_indexed.inc).
#include "lite_translator_simd_indexed.inc"
  //
  // Accessor helpers.
  //

  [[nodiscard]] Assembler* as() { return &as_; }
  [[nodiscard]] bool success() const { return success_; }
  bool is_region_end_reached() const { return is_region_end_reached_; }

  void FreeTempRegs() {
    gp_allocator_.FreeTemps();
    simd_allocator_.FreeTemps();
  }

  // In-region self-loops (LiteTranslateParams::allow_in_region_loops).
  //
  // An earlier backward-branch inlining (a per-PC label map + local jumps)
  // was removed: it looped without signal checks, and its back-edge variant
  // miscompiled codec loops. Two things make a back-edge safe here:
  //  - every iteration checks pending signals and exits through dispatch when
  //    one is pending, as every region exit does;
  //  - the loop head sees the register state the back-edge leaves. A first
  //    pass records the region's final guest-register mappings, modified set
  //    and fp_dirty_; the looping pass maps and loads all those registers
  //    before the head and marks the modified ones, so no lazy first-use load
  //    re-reads stale ThreadState in a later iteration, and every exit and
  //    recovery stub stores what any iteration may have changed. A back-edge
  //    reached after a new mapping (state differing from the head's) exits.
  struct LoopEntryState {
    std::bitset<kNumGuestRegs> mapped;
    std::bitset<kNumGuestRegs> modified;
    bool fp_dirty = false;
  };

  [[nodiscard]] bool saw_self_back_edge() const { return saw_self_back_edge_; }

  [[nodiscard]] LoopEntryState CaptureLoopEntryState() {
    LoopEntryState state;
    for (unsigned i = 0; i < kNumGuestRegs; i++) {
      state.mapped[i] = gp_maintainer_.IsMapped(i);
    }
    state.modified = ModifiedMappedRegs();
    state.fp_dirty = fp_dirty_;
    return state;
  }

  // Emits the preload for state and binds the loop head after it. Call
  // before translating the region's first instruction.
  void EmitLoopHead(const LoopEntryState& state);

  // Exit for a direct branch: loops to the head when target is the region
  // start (see above), else ExitRegion.
  void ExitRegionOrLoop(GuestAddr target);

  bool IsRegMappingEnabled() { return params_.enable_reg_mapping; }

  std::bitset<kNumGuestRegs> ModifiedMappedRegs() {
    std::bitset<kNumGuestRegs> modified;
    if (IsRegMappingEnabled()) {
      for (unsigned i = 0; i < kNumGuestRegs; i++) {
        modified[i] = gp_maintainer_.IsModified(i);
      }
    }
    return modified;
  }

  void StoreMappedRegs(const std::bitset<kNumGuestRegs>& modified) {
    for (unsigned i = 0; i < kNumGuestRegs; i++) {
      if (modified[i]) {
        auto mapped_reg = gp_maintainer_.GetMapped(i);
        int32_t offset = offsetof(ThreadState, cpu.x[0]) + i * 8;
        as_.Movq({.base = Assembler::rbp, .disp = offset}, mapped_reg);
      }
    }
  }

  struct RegisterSnapshot {
    struct Mapping {
      uint8_t guest;
      Register host = no_register;
    };
    std::array<Mapping, GpRegAllocator::kMaxPermanent> regs{};
    unsigned count = 0;
  };

  RegisterSnapshot CaptureModifiedRegs() {
    RegisterSnapshot snapshot;
    if (IsRegMappingEnabled()) {
      for (unsigned i = 0; i < kNumGuestRegs; ++i) {
        if (gp_maintainer_.IsModified(i)) {
          snapshot.regs[snapshot.count++] = {static_cast<uint8_t>(i), gp_maintainer_.GetMapped(i)};
        }
      }
    }
    return snapshot;
  }

  void StoreMappedRegs(const RegisterSnapshot& snapshot) {
    for (unsigned i = 0; i < snapshot.count; ++i) {
      const auto& mapping = snapshot.regs[i];
      int32_t offset = offsetof(ThreadState, cpu.x[0]) + mapping.guest * 8;
      as_.Movq({.base = Assembler::rbp, .disp = offset}, mapping.host);
    }
  }

  std::tuple<Register, bool> GetMappedRegisterOrMap(int reg) {
    if (gp_maintainer_.IsMapped(reg)) {
      return {gp_maintainer_.GetMapped(reg), false};
    }
    if (auto alloc_result = gp_allocator_.Alloc()) {
      known_addresses_[alloc_result->GetPhysicalIndex()].reset();
      gp_maintainer_.Map(reg, alloc_result.value());
      if (loop_head_ != nullptr) {
        mapped_after_loop_head_ = true;
      }
      return {alloc_result.value(), true};
    }
    success_ = false;
    return {Assembler::no_register, false};
  }

  // Track exact PC-relative values so a carry or borrow into the top byte
  // cannot turn a tagged address into a candidate for mask elimination.
  void TrackAddress(Register dst, Register src, int32_t offset) {
    if (success()) {
      if (auto address = known_addresses_[src.GetPhysicalIndex()]) {
        known_addresses_[dst.GetPhysicalIndex()] = *address + offset;
      }
    }
  }

  Register AllocTempReg() {
    if (auto reg_option = gp_allocator_.AllocTemp()) {
      known_addresses_[reg_option->GetPhysicalIndex()].reset();
      return reg_option.value();
    }
    success_ = false;
    return Assembler::no_register;
  }

  SimdRegister AllocTempSimdReg() {
    // any SIMD/FP work in the region marks MXCSR as
    // possibly-dirty so the mirror at region exit isn't elided, except in an
    // instruction that only moves data (see NonRaisingSimdScope).
    if (!in_non_raising_simd_insn_) {
      fp_dirty_ = true;
    }
    if (auto reg_option = simd_allocator_.AllocTemp()) {
      return reg_option.value();
    }
    success_ = false;
    return Assembler::no_xmm_register;
  }

  // Byte offset of guest vector register v within ThreadState.
  static constexpr int32_t VRegOffset(unsigned v) {
    return static_cast<int32_t>(offsetof(ThreadState, cpu.v[0]) + v * sizeof(__uint128_t));
  }
  // Load/store a full 128-bit guest vector register.
  void LoadVReg(SimdRegister xmm, unsigned v) {
    as_.Movdqu(xmm, {.base = Assembler::rbp, .disp = VRegOffset(v)});
  }
  void StoreVReg(unsigned v, SimdRegister xmm) {
    as_.Movdqu({.base = Assembler::rbp, .disp = VRegOffset(v)}, xmm);
  }
  // Forward one committed result to an immediately following instruction.
  // Lite only enters at the region start (including its sole loop header).
  // Both guest and emitted PCs must be consecutive: even an intervening
  // NaN guard can overwrite an XMM or correct the stored result out of line.
  // A scalar may only reuse a value with the required upper bytes zero.
  void StoreFpResult(unsigned v, SimdRegister xmm, unsigned bytes, size_t fma_path = 0) {
    StoreVReg(v, xmm);
    last_fp_ = {pc_ + 4, as_.pc(), v, bytes, xmm, fma_path};
  }
  bool CanForwardFp(unsigned v, unsigned bytes) const {
    return last_fp_.guest == v && last_fp_.bytes <= bytes && last_fp_.next_pc == pc_ &&
           last_fp_.end_offset == as_.pc();
  }

  SimdRegister ForwardedFp() {
    // The slow helper writes Vd in memory and clobbers caller-saved XMMs.
    // Reload just this result on that path, only if there is a consumer.
    if (last_fp_.fma_path) fma_slow_paths_[last_fp_.fma_path - 1].reload = last_fp_.xmm;
    return last_fp_.xmm;
  }

  // Use the actual temporary assigned to the preceding result. Swap the
  // host destinations, never the guest operands (in particular for FSUB).
  void LoadFpBinary(SimdRegister& n, SimdRegister& m, unsigned rn, unsigned rm, unsigned bytes) {
    SimdRegister reused = no_simd_register;
    if (CanForwardFp(rn, bytes)) {
      reused = ForwardedFp();
      if (reused == m) std::swap(n, m);
    } else if (CanForwardFp(rm, bytes)) {
      reused = ForwardedFp();
      if (reused == n) std::swap(n, m);
    }
    if (reused != no_simd_register) CHECK(reused == n || reused == m);
    auto load = [&](SimdRegister dst, unsigned v) {
      if (dst == reused) return;
      if (bytes == 4)
        as_.Movss(dst, {.base = as_.rbp, .disp = VRegOffset(v)});
      else if (bytes == 8)
        as_.Movsd(dst, {.base = as_.rbp, .disp = VRegOffset(v)});
      else
        LoadVReg(dst, v);
    };
    load(n, rn);
    load(m, rm);
  }

  // Zero the upper 64 bits (Q=0 / D-register semantics).
  void MaskLow64(SimdRegister xmm) {
    as_.Pslldq(xmm, int8_t{8});
    as_.Psrldq(xmm, int8_t{8});
  }

  // Shared RDX/RCX spill scaffolding for UDIV/SDIV. Both hand-place the
  // dividend in RDX:RAX and must preserve RDX — and RCX when the guest divisor
  // maps to RDX — across the host DIV/IDIV. ARM {U,S}DIV return 0 for a zero
  // divisor (x86 DIV/IDIV fault), so both check the divisor first. kSigned
  // selects IDIV + CQO/CDQ sign-extension and the INT_MIN/-1 special case (ARM
  // returns INT_MIN where x86 IDIV faults); the unsigned path zero-extends RDX
  // and skips that case. The emitted instruction sequence is identical to the
  // former per-opcode hand-written bodies.
  template <bool kSigned>
  void EmitDivCommon(Register res, Register src1, Register src2, bool is_64bit) {
    constexpr int32_t kSlot = sizeof(uint64_t);
    Assembler::Label* zero = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();
    as_.Subq(Assembler::rsp, kSlot);
    as_.Movq({.base = Assembler::rsp}, Assembler::rdx);  // save rdx (clobbered by DIV/IDIV)
    // If src2 is rdx, save rcx and use it as the divisor, since rdx is
    // clobbered below. The rcx SAVE must happen BEFORE the divide-by-zero (and,
    // for signed, the src2==-1) branch so the stack stays balanced on those
    // paths too: the `done` block always restores rcx when src2==rdx, so a save
    // that only ran on the divide path would leave the other paths popping a
    // phantom slot (corrupting rcx/rdx and unbalancing rsp).
    if (src2 == Assembler::rdx) {
      as_.Subq(Assembler::rsp, kSlot);
      as_.Movq({.base = Assembler::rsp}, Assembler::rcx);  // save rcx
    }
    if (is_64bit) {
      as_.Testq(src2, src2);
    } else {
      as_.Testl(src2, src2);
    }
    as_.Jcc(Condition::kEqual, *zero);
    if (kSigned) {
      // INT_MIN / -1: ARM64 returns INT_MIN, x86_64 IDIV faults.
      Assembler::Label* do_div = as_.MakeLabel();
      if (is_64bit) {
        as_.Cmpq(src2, static_cast<int32_t>(-1));
      } else {
        as_.Cmpl(src2, static_cast<int32_t>(-1));
      }
      as_.Jcc(Condition::kNotEqual, *do_div);
      // src2 == -1: result = -src1 (which equals INT_MIN for INT_MIN input).
      if (is_64bit) {
        as_.Movq(res, src1);
        as_.Negq(res);
      } else {
        as_.Movl(res, src1);
        as_.Negl(res);
      }
      as_.Jmp(*done);
      as_.Bind(do_div);
    }
    // {RDX:RAX (unsigned) or sign-extended src1} / divisor → quotient in RAX.
    // Move src1 to rax BEFORE clobbering rcx/rdx (src1 might be rcx or rdx).
    as_.Movq(Assembler::rax, src1);
    // Now that src1 is safely in rax, copy the divisor out of rdx into rcx.
    if (src2 == Assembler::rdx) {
      as_.Movq(Assembler::rcx, Assembler::rdx);
    }
    if (kSigned) {
      if (is_64bit) {
        as_.Cqo();
        as_.Idivq(src2 == Assembler::rdx ? Assembler::rcx : src2);
      } else {
        as_.Cdq();
        as_.Idivl(src2 == Assembler::rdx ? Assembler::rcx : src2);
      }
    } else {
      as_.Xorl(Assembler::rdx, Assembler::rdx);
      if (is_64bit) {
        as_.Divq(src2 == Assembler::rdx ? Assembler::rcx : src2);
      } else {
        as_.Divl(src2 == Assembler::rdx ? Assembler::rcx : src2);
      }
    }
    as_.Movq(res, Assembler::rax);
    as_.Jmp(*done);
    as_.Bind(zero);
    as_.Xorl(res, res);
    as_.Bind(done);
    // Restore rcx if we saved it (src2==rdx case).
    if (src2 == Assembler::rdx) {
      if (res != Assembler::rcx) {
        as_.Movq(Assembler::rcx, {.base = Assembler::rsp});
      }
      as_.Addq(Assembler::rsp, kSlot);  // pop rcx slot
    }
    if (res == Assembler::rdx) {
      as_.Addq(Assembler::rsp, kSlot);  // discard saved rdx
    } else {
      as_.Movq(Assembler::rdx, {.base = Assembler::rsp});
      as_.Addq(Assembler::rsp, kSlot);  // restore rdx
    }
  }

  // 8-bit widen-multiply: computes the per-lane byte product of xn and xm,
  // leaving the low-8-bit-truncated result in xn. x86 has no PMULLB, so each
  // 8 bytes is widened to 16-bit words (low + high half separately), PMULLW'd,
  // masked to the low byte of each word (so PACKUSWB doesn't saturate), then
  // packed. Clobbers xm and allocates two SIMD temps. Returns false (with
  // success_ already cleared) if the temp pool is exhausted; the caller must
  // Undefined()/return without emitting more.
  [[nodiscard]] bool EmitByteMulWiden(SimdRegister xn, SimdRegister xm) {
    SimdRegister xn_hi = AllocTempSimdReg();
    SimdRegister xm_hi = AllocTempSimdReg();
    if (!success()) {
      return false;
    }
    as_.Movdqa(xn_hi, xn);
    as_.Movdqa(xm_hi, xm);
    as_.Psrldq(xn_hi, int8_t{8});
    as_.Psrldq(xm_hi, int8_t{8});
    as_.Pmovzxbw(xn, xn);
    as_.Pmovzxbw(xm, xm);
    as_.Pmovzxbw(xn_hi, xn_hi);
    as_.Pmovzxbw(xm_hi, xm_hi);
    as_.Pmullw(xn, xm);
    as_.Pmullw(xn_hi, xm_hi);
    // Reuse xm as the 0x00FF×8 mask: PCMPEQB writes all-ones, PSRLW 8
    // clears the high byte of each 16-bit lane.
    as_.Pcmpeqb(xm, xm);
    as_.Psrlw(xm, int8_t{8});
    as_.Pand(xn, xm);
    as_.Pand(xn_hi, xm);
    as_.Packuswb(xn, xn_hi);
    return true;
  }

  void EmitFmaSingle(uint32_t args);
  void EmitFmaVectorSingle(uint32_t args);
  using CallerSavedRegs = std::bitset<16>;
  CallerSavedRegs CaptureCallerSavedRegs();
  void CallFmaSingle(uint32_t args, CallerSavedRegs saved);

  // A host helper may perform FP arithmetic without allocating an XMM register.
  void MarkFpDirty() { fp_dirty_ = true; }

  // Wraps the translation of an instruction whose host lowering only moves
  // data: SIMD/FP loads and stores, lane and register moves, immediates,
  // permutes, EXT and TBL. None of the x86 instructions these emit (moves,
  // inserts and extracts, shuffles, integer packs/compares/logic) can set an
  // MXCSR exception flag, so their temp SIMD registers leave the region's
  // FP-dirty bit alone. A region that does nothing else keeps the
  // MXCSR -> FPSR mirror elided, like an integer-only region. Instructions
  // that can raise (FP arithmetic, compares, conversions, rounding) must not
  // use this scope.
  class NonRaisingSimdScope {
   public:
    // `active` false makes the scope a no-op, for handlers where only some
    // encodings just move data.
    explicit NonRaisingSimdScope(LiteTranslator* translator, bool active = true)
        : translator_(translator), saved_(translator->in_non_raising_simd_insn_) {
      translator_->in_non_raising_simd_insn_ = saved_ || active;
    }
    ~NonRaisingSimdScope() { translator_->in_non_raising_simd_insn_ = saved_; }
    NonRaisingSimdScope(const NonRaisingSimdScope&) = delete;
    NonRaisingSimdScope& operator=(const NonRaisingSimdScope&) = delete;

   private:
    LiteTranslator* translator_;
    bool saved_;
  };
  bool fp_dirty() const { return fp_dirty_; }

 private:
  // Helper: extract ARM64 NZCV flags from x86_64 EFLAGS after ADD/SUB.
  //
  // x86_64 LAHF stores flags into AH with bit positions that happen to match
  // the ARM64 flag word layout:
  //   AX[15] = SF = ARM64 N    AX[14] = ZF = ARM64 Z    AX[8] = CF = ARM64 C
  // ARM64 V (overflow) at bit 0 is extracted via SETO.
  //
  // For SUB, ARM64 C = !x86_CF (ARM64 uses inverted borrow), so we XOR bit 8.
  // use AL for overflow (avoids clobbering rcx in allocator pool).
  // LAHF stores SF|ZF|CF to AH (bits 8-15). SETCC OF stores to AL (bits 0-7).
  // AND kFlagsNZCVMask keeps N(bit15), Z(bit14), C(bit8), V(bit0). No rcx save/restore needed.
  void EmitStoreArmNZCV(bool is_sub) {
    as_.Lahf();
    as_.Setcc(Condition::kOverflow, Assembler::rax);
    as_.Andl(Assembler::rax, static_cast<int32_t>(kFlagsNZCVMask));
    if (is_sub) {
      as_.Xorl(Assembler::rax, static_cast<int32_t>(CPUState::kFlagCarry));  // invert ARM borrow
    }
    int32_t flags_offset = offsetof(ThreadState, cpu.flags);
    as_.Movw({.base = Assembler::rbp, .disp = flags_offset}, Assembler::rax);
  }

  // Emit a jump to `not_met` when the ARM64 condition `cond` is NOT satisfied
  // by the current NZCV in ThreadState.cpu.flags. Shared by every flag
  // consumer (B.cond, CCMP/CCMN, CSEL family) — each branches over its action
  // when the condition fails, so this is the single place that decodes an ARM
  // condition.
  //
  // Single-bit conditions test cpu.flags in memory directly (Btw on
  // [rbp+flags]) and allocate no scratch register, keeping the hot branch path
  // off the GP pool (less register pressure -> fewer early region exits). Only
  // the N==V comparisons (GE/LT/GT/LE) load flags into a scratch for the XOR.
  // ARM flag bit positions in cpu.flags: N=15, Z=14, C=8, V=0. Btw sets CF to
  // the tested bit, so the Jcc polarity mirrors the previous Btl-on-register
  // form exactly.
  void EmitJumpIfCondNotMet(Decoder::Condition cond, const Assembler::Label& not_met) {
    const int32_t f = offsetof(ThreadState, cpu.flags);
    // (N xor V) in CF, then jump to not_met with the given polarity. Used by
    // the signed comparisons; needs flags in a scratch for the XOR.
    auto emit_n_xor_v = [&](Condition jump_when) {
      Register flags_reg = AllocTempReg();
      as_.Movzxwl(flags_reg, {.base = Assembler::rbp, .disp = f});
      Register tmp = AllocTempReg();
      as_.Movl(tmp, flags_reg);
      as_.Shrl(tmp, kFlagNegativeBit);  // N -> bit 0
      as_.Xorl(tmp, flags_reg);                // bit 0 = N ^ V
      as_.Btl(tmp, kFlagOverflowBit);    // CF = N ^ V
      as_.Jcc(jump_when, not_met);
    };
    switch (cond) {
      case Decoder::Condition::kEq:  // Z==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kNe:  // Z==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kCs:  // C==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kCc:  // C==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kMi:  // N==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagNegativeBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kPl:  // N==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagNegativeBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kVs:  // V==1
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagOverflowBit);
        as_.Jcc(Condition::kNotCarry, not_met);
        break;
      case Decoder::Condition::kVc:  // V==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagOverflowBit);
        as_.Jcc(Condition::kCarry, not_met);
        break;
      case Decoder::Condition::kHi:  // C==1 && Z==0
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kNotCarry, not_met);  // C==0 -> not met
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, not_met);     // Z==1 -> not met
        break;
      case Decoder::Condition::kLs: {  // C==0 || Z==1
        Assembler::Label* met = as_.MakeLabel();
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagCarryBit);
        as_.Jcc(Condition::kNotCarry, *met);     // C==0 -> met
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kNotCarry, not_met);  // C==1 && Z==0 -> not met
        as_.Bind(met);
        break;
      }
      case Decoder::Condition::kGe:  // N==V
        emit_n_xor_v(Condition::kCarry);         // N!=V -> not met
        break;
      case Decoder::Condition::kLt:  // N!=V
        emit_n_xor_v(Condition::kNotCarry);      // N==V -> not met
        break;
      case Decoder::Condition::kGt:  // Z==0 && N==V
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, not_met);     // Z==1 -> not met
        emit_n_xor_v(Condition::kCarry);         // N!=V -> not met
        break;
      case Decoder::Condition::kLe: {  // Z==1 || N!=V
        Assembler::Label* met = as_.MakeLabel();
        as_.Btw({.base = Assembler::rbp, .disp = f}, kFlagZeroBit);
        as_.Jcc(Condition::kCarry, *met);        // Z==1 -> met
        emit_n_xor_v(Condition::kNotCarry);      // Z==0 && N==V -> not met
        as_.Bind(met);
        break;
      }
      case Decoder::Condition::kAl:
      case Decoder::Condition::kNv:
        // Always met: emit nothing.
        break;
    }
  }

  // emit ARM FP-compare NZCV from x86 UCOMIS flags.
  //
  // UCOMISS/UCOMISD set ZF/PF/CF and leave SF/OF untouched, so the integer
  // EmitStoreArmNZCV path (which copies SF into ARM N and OF into ARM V)
  // produced random N and V.  Map the four ordered outcomes by jump-table:
  //   x86 ZF PF CF   ARM NZCV (bit15 N, bit14 Z, bit8 C, bit0 V)   value
  //   gt:  0 0 0  -> 0 0 1 0                                       0x0100
  //   lt:  0 0 1  -> 1 0 0 0                                       0x8000
  //   eq:  1 0 0  -> 0 1 1 0                                       0x4100
  //   uo:  1 1 1  -> 0 0 1 1                                       0x0101
  // The Movl-imm sequence below preserves EFLAGS (MOV doesn't touch them),
  // so the Jcc reads UCOMISS's flags directly.
  void EmitStoreArmFpNZCV() {
    Assembler::Label* uo_label = as_.MakeLabel();
    Assembler::Label* eq_label = as_.MakeLabel();
    Assembler::Label* lt_label = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();

    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpGreater));  // gt (default)
    as_.Jcc(Condition::kParityEven, *uo_label);  // PF=1 -> unordered (NaN)
    as_.Jcc(Condition::kEqual, *eq_label);       // ZF=1 (PF=0) -> equal
    as_.Jcc(Condition::kBelow, *lt_label);       // CF=1 -> less
    as_.Jmp(*done);                              // else gt

    as_.Bind(lt_label);
    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpLess));
    as_.Jmp(*done);

    as_.Bind(eq_label);
    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpEqual));
    as_.Jmp(*done);

    as_.Bind(uo_label);
    as_.Movl(Assembler::rax, static_cast<int32_t>(kFlagsFpUnordered));

    as_.Bind(done);
    int32_t flags_offset = offsetof(ThreadState, cpu.flags);
    as_.Movw({.base = Assembler::rbp, .disp = flags_offset}, Assembler::rax);
  }

  // Helper: emit shift of src into dst by a compile-time constant amount.
  void EmitShift(Register dst, Register src, Decoder::ShiftType shift_type,
                 uint8_t shift_amount, bool is_64bit) {
    if (is_64bit) {
      as_.Movq(dst, src);
      if (shift_amount == 0) return;
      switch (shift_type) {
        case Decoder::ShiftType::kLsl:
          as_.Shlq(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kLsr:
          as_.Shrq(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kAsr:
          as_.Sarq(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kRor:
          as_.Rorq(dst, static_cast<int8_t>(shift_amount));
          break;
      }
    } else {
      as_.Movl(dst, src);
      if (shift_amount == 0) return;
      switch (shift_type) {
        case Decoder::ShiftType::kLsl:
          as_.Shll(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kLsr:
          as_.Shrl(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kAsr:
          as_.Sarl(dst, static_cast<int8_t>(shift_amount));
          break;
        case Decoder::ShiftType::kRor:
          as_.Rorl(dst, static_cast<int8_t>(shift_amount));
          break;
      }
    }
  }

  Assembler as_;
  bool success_;
  GuestAddr pc_;
  const GuestAddr start_pc_;
  GpRegAllocator gp_allocator_;
  // Indexed by x86-64 GPR number. Unknown on allocation and on copied writes.
  std::array<std::optional<GuestAddr>, 16> known_addresses_{};
  RegisterFileMaintainer<Register, kNumGuestRegs> gp_maintainer_;
  Allocator<SimdRegister> simd_allocator_;
  struct LastFpResult {
    GuestAddr next_pc;
    uint32_t end_offset;
    unsigned guest;
    unsigned bytes;
    SimdRegister xmm;
    size_t fma_path;  // One-based index, stable across vector reallocations.
  };
  LastFpResult last_fp_{0, 0, 32, 0, no_simd_register, 0};
  const LiteTranslateParams params_;
  bool is_region_end_reached_;
  // see constructor comment.
  bool fp_dirty_;
  // Set while a NonRaisingSimdScope is open.
  bool in_non_raising_simd_insn_ = false;
  // Fault exits deferred by AddRecoveryExit, with the state captured at the
  // faulting access, and the interpreter exits of the FP NaN guards.
  struct RecoveryExit {
    AssemblerBase::Label* label;
    GuestAddr pc;
    RegisterSnapshot modified;
    bool fp_dirty;
    bool interpret = false;
  };
  // Out-of-line stubs of FpNaNGuardResult, with two free temporaries.
  struct NaNSignFix {
    AssemblerBase::Label* label;
    AssemblerBase::Label* resume;
    SimdRegister t1, t2;
    uint8_t v;
    bool is_double;
  };
  std::vector<NaNSignFix> nan_sign_fixes_;
  struct FmaSlowPath {
    AssemblerBase::Label* entry;
    AssemblerBase::Label* resume;
    uint32_t args;
    CallerSavedRegs saved;
    SimdRegister reload = no_simd_register;
  };
  std::vector<FmaSlowPath> fma_slow_paths_;

  std::vector<RecoveryExit> recovery_exits_;
  // In-region loop state (see LoopEntryState).
  Assembler::Label* loop_head_ = nullptr;
  bool mapped_after_loop_head_ = false;
  bool saw_self_back_edge_ = false;
};

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_ARM64_TO_X86_64_H_
