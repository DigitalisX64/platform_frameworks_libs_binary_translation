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

#include "lite_translator.h"

#include <cstddef>

#include "berberis/base/checks.h"
#include "berberis/base/macros.h"
#include "berberis/code_gen_lib/code_gen_lib.h"
#include "berberis/guest_state/guest_state.h"

namespace berberis {

using Register = LiteTranslator::Register;
using Condition = LiteTranslator::Condition;

//
// Region exit methods.
//

// Capture host MXCSR cumulative exception bits and OR-mirror them into
// emulated_fpsr at ARM FPSR bit positions, before exiting the JIT region.
//
// Why at region exit, not per FP op: the System V x86_64 ABI treats MXCSR
// exception bits 0-5 as caller-saved status flags, so the C++ runtime in the
// dispatch path (berberis_HandleInterpret, InterpretBatch, ...) is permitted
// to clobber them. A lazy mirror in the interpreter MRS-FPSR handler reads
// MXCSR after that C++ has already run and may have wiped the bits set by
// JIT-emitted DIVSS/MULSS/SQRTSS/etc. Capturing here, while still in JIT
// context, preserves the cumulative state for the interpreter to read out
// of emulated_fpsr.
//
//   MXCSR[0] IE (invalid)   -> FPSR[0] IOC
//   MXCSR[1] DE is raised for an input processed without DAZ, the
//   opposite of Arm IDC (an input flushed under FPCR.FZ). Do not
//   report it. The software FMA path records IDC before the operation.
//   MXCSR[2] ZE (div-zero)  -> FPSR[1] DZC
//   MXCSR[3] OE (overflow)  -> FPSR[2] OFC
//   MXCSR[4] UE (underflow) -> FPSR[3] UFC
//   MXCSR[5] PE (inexact)   -> FPSR[4] IXC
//
// (ARM ARM C5.2.8 / Intel SDM 11.6.6.)
//
// The translated code below uses rax/rdx as scratches (caller-saved at the
// region boundary) and a 4-byte slot at [rsp] inside the JIT region's
// kFrameSizeAtTranslatedCode-byte frame (already reserved by
// berberis_RunGeneratedCode).
void LiteTranslator::EmitMxcsrToFpsrMirror() {
  // skip mirror entirely if no SIMD/FP op was emitted in
  // the region: MXCSR cannot have been dirtied by this region, so the mirror
  // would only OR in already-stale bits (which are no-ops) at significant
  // host cost. Integer-only hot loops like CdEntryMapZip32::AddToMap probe
  // hit 9+ region exits per iteration; this elides the ~12-insn mirror per
  // exit. Correctness: any earlier region's MXCSR bits were already mirrored
  // into emulated_fpsr at *its* exit, and the dispatch-loop C++ between
  // regions can only clear MXCSR exception bits (caller-saved per SysV
  // x86_64 ABI 3.2.1), not set them.
  if (!fp_dirty_) {
    return;
  }
  // stmxcsr [rsp]
  as_.Stmxcsr({.base = as_.rsp, .disp = 0});
  // Keep IE in bit 0 and shift ZE, OE, UE and PE down by one.
  as_.Movzxbl(as_.rax, {.base = as_.rsp, .disp = 0});
  as_.Movl(as_.rdx, as_.rax);
  as_.Andl(as_.rdx, int32_t{1});
  as_.Shrl(as_.rax, int8_t{1});
  as_.Andl(as_.rax, int32_t{0x1e});
  as_.Orl(as_.rdx, as_.rax);
  // or [rbp + offsetof(cpu.emulated_fpsr)], edx
  int32_t fpsr_off = offsetof(ThreadState, cpu.emulated_fpsr);
  as_.Orl({.base = as_.rbp, .disp = fpsr_off}, as_.rdx);
}

// Process two S lanes at a time as exact binary64 products. Both pairs
// are checked before narrowing: a single exceptional lane takes the slow
// path with all inputs (even an aliased multiplier) still intact.
void LiteTranslator::EmitFmaVectorSingle(uint32_t args) {
  const unsigned rd = args & 31;
  const unsigned rn = (args >> 5) & 31;
  const unsigned rm = (args >> 10) & 31;
  const unsigned lane = (args >> 22) & 3;
  const bool four = ((args >> 24) & 3) == 2;
  const bool indexed = args & (1u << 26);
  const bool subtract = args & (1u << 20);
  auto first = AllocTempSimdReg();
  auto second = AllocTempSimdReg();
  auto n = AllocTempSimdReg();
  auto m = AllocTempSimdReg();
  auto test = AllocTempSimdReg();
  auto constant = AllocTempSimdReg();
  if (!success()) return;
  auto* slow = as_.MakeLabel();
  auto* resume = as_.MakeLabel();
  fma_slow_paths_.push_back({slow, resume, args, CaptureCallerSavedRegs()});
  as_.Movl(as_.rax, {.base = as_.rbp, .disp = offsetof(ThreadState, cpu.cached_fpcr)});
  as_.Testl(as_.rax, int32_t{1 << 24});
  as_.Jcc(Condition::kNotZero, *slow);

  // CVTPS2PD reads exactly the low 64 bits. For .2S, never convert
  // the unused upper half: it may contain signalling NaNs.
  if (indexed) {
    as_.Movss(m, {.base = as_.rbp, .disp = VRegOffset(rm) + static_cast<int32_t>(lane * 4)});
    as_.Pshufd(m, m, int8_t{0});
    as_.Cvtps2pd(m, m);
  }
  auto pair = [&](SimdRegister acc, int32_t offset) {
    as_.Cvtps2pd(n, {.base = as_.rbp, .disp = VRegOffset(rn) + offset});
    if (!indexed) {
      as_.Cvtps2pd(m, {.base = as_.rbp, .disp = VRegOffset(rm) + offset});
    }
    as_.Mulpd(n, m);
    as_.Cvtps2pd(acc, {.base = as_.rbp, .disp = VRegOffset(rd) + offset});
    if (subtract)
      as_.Subpd(acc, n);
    else
      as_.Addpd(acc, n);
  };
  pair(first, 0);
  if (four) pair(second, 8);

  // Group the low and high words of each sum respectively. For .2S
  // duplicate the two active lanes for the integer tests only.
  as_.Movdqa(n, first);
  as_.Shufps(n, four ? second : first, static_cast<int8_t>(0x88));
  as_.Movdqa(m, first);
  as_.Shufps(m, four ? second : first, static_cast<int8_t>(0xdd));
  // A midpoint is a 1 followed by 28 zeroes in the low 29 bits.
  as_.Pslld(n, int8_t{3});
  as_.Pcmpeqd(constant, constant);
  as_.Pslld(constant, int8_t{31});
  as_.Pcmpeqd(n, constant);

  // Exponents 898..1150 (and exact zero) are safe to narrow.
  // Subtract 898 and toggle the sign bit for an unsigned comparison.
  // Any nonzero sum of three finite binary32 operands is a normal double.
  as_.Pslld(m, int8_t{1});
  as_.Psrld(m, int8_t{21});
  as_.Pxor(test, test);
  as_.Pcmpeqd(test, m);
  auto splat = [&](uint32_t value) {
    as_.Movl(as_.rax, static_cast<int32_t>(value));
    as_.Movd(constant, as_.rax);
    as_.Pshufd(constant, constant, int8_t{0});
  };
  splat(0x80000000u - 898);
  as_.Paddd(m, constant);
  splat(0x80000000u + 1150 - 898);
  as_.Pcmpgtd(m, constant);
  as_.Pandn(test, m);
  as_.Por(test, n);
  as_.Movmskps(as_.rax, test);
  as_.Testl(as_.rax, as_.rax);
  as_.Jcc(Condition::kNotZero, *slow);

  as_.Cvtpd2ps(first, first);
  if (four) {
    as_.Cvtpd2ps(second, second);
    as_.Punpcklqdq(first, second);
  }
  StoreVReg(rd, first);
  as_.Bind(resume);
}

// A binary32 product always fits exactly in binary64. With round-to-nearest,
// narrowing its binary64 sum is safe for normal binary32 results except at a
// binary32 midpoint. With directed rounding, rounding twice in the same
// direction is exact. Route ties and exceptional cases through the full
// implementation before modifying any input. Zero from exact cancellation
// needs no adjustment (including the sign under directed rounding).
void LiteTranslator::EmitFmaSingle(uint32_t args) {
  const unsigned size = (args >> 24) & 3;
  const bool negate_addend = args & (1u << 21);
  if (size != 0) {
    EmitFmaVectorSingle(args);
    return;
  }
  if (negate_addend) {
    CallFmaSingle(args, CaptureCallerSavedRegs());
    return;
  }

  const unsigned rd = args & 31;
  const unsigned rn = (args >> 5) & 31;
  const unsigned rm = (args >> 10) & 31;
  const unsigned ra = (args >> 15) & 31;
  const unsigned rm_lane = (args >> 22) & 3;
  const bool subtract = args & (1u << 20);

  auto n = AllocTempSimdReg();
  auto m = AllocTempSimdReg();
  auto a = AllocTempSimdReg();
  auto bits = AllocTempReg();
  if (!success()) return;
  auto* slow = as_.MakeLabel();
  auto* resume = as_.MakeLabel();
  auto* narrow = as_.MakeLabel();
  fma_slow_paths_.push_back({slow, resume, args, CaptureCallerSavedRegs()});

  // Consume at most one forwarded low lane, before changing any XMM.
  // Aliased operands still have their original values in ThreadState.
  SimdRegister forwarded = no_simd_register;
  if (CanForwardFp(rn, 16))
    forwarded = n;
  else if (rm_lane == 0 && CanForwardFp(rm, 16))
    forwarded = m;
  else if (CanForwardFp(ra, 16))
    forwarded = a;

  // DAZ discards inputs silently. Let the helper set IDC, handle
  // underflow before rounding and preserve sticky flags under FPCR.FZ.
  as_.Movl(as_.rax, {.base = as_.rbp, .disp = offsetof(ThreadState, cpu.cached_fpcr)});
  as_.Testl(as_.rax, int32_t{1 << 24});
  as_.Jcc(Condition::kNotZero, *slow);

  if (forwarded != no_simd_register) as_.Cvtss2sd(forwarded, ForwardedFp());
  if (forwarded != n) as_.Cvtss2sd(n, {.base = as_.rbp, .disp = VRegOffset(rn)});
  if (rn == rm && rm_lane == 0) {
    as_.Mulsd(n, n);
  } else {
    if (forwarded != m) {
      as_.Cvtss2sd(m,
                   {.base = as_.rbp, .disp = VRegOffset(rm) + static_cast<int32_t>(rm_lane * 4)});
    }
    as_.Mulsd(n, m);
  }
  if (forwarded != a) as_.Cvtss2sd(a, {.base = as_.rbp, .disp = VRegOffset(ra)});
  if (subtract)
    as_.Subsd(a, n);
  else
    as_.Addsd(a, n);

  // 53 - 24 = 29 discarded bits. At a midpoint these are 1 followed
  // by 28 zeroes. Also check that the exponent fits a normal single.
  as_.Movq(bits, a);
  as_.Movl(as_.rax, bits);
  as_.Andl(as_.rax, int32_t{0x1fffffff});
  as_.Cmpl(as_.rax, int32_t{0x10000000});
  as_.Jcc(Condition::kZero, *slow);
  as_.Shlq(bits, int8_t{1});
  as_.Jcc(Condition::kZero, *narrow);
  as_.Shrq(bits, int8_t{53});
  // Also exclude the smallest normal exponent. A negative residual
  // at its lower boundary may need to raise underflow before rounding.
  as_.Subl(bits, int32_t{1023 - 125});
  as_.Cmpl(bits, int32_t{127 + 125});
  as_.Jcc(Condition::kAbove, *slow);
  as_.Bind(narrow);
  as_.Pxor(m, m);
  as_.Cvtsd2ss(m, a);
  StoreFpResult(rd, m, 4, fma_slow_paths_.size());
  as_.Bind(resume);
}

// A later instruction may promote a different temporary to the same guest
// register. Record the physical caller-saved registers at the FMA, including
// read-only inputs, before deferring the helper call to the end of the region.
LiteTranslator::CallerSavedRegs LiteTranslator::CaptureCallerSavedRegs() {
  CallerSavedRegs saved;
  for (unsigned i = 0; i < kNumGuestRegs; ++i) {
    if (!gp_maintainer_.IsMapped(i)) continue;
    Register reg = gp_maintainer_.GetMapped(i);
    if (reg != as_.rbx && reg != as_.r12 && reg != as_.r13 && reg != as_.r14 && reg != as_.r15) {
      saved.set(reg.GetPhysicalIndex());
    }
  }
  return saved;
}

void LiteTranslator::CallFmaSingle(uint32_t args, CallerSavedRegs saved) {
  for (auto reg : kAllocatableRegisters<Register>) {
    if (saved.test(reg.GetPhysicalIndex())) as_.Push(reg);
  }
  // RSP is aligned for a SysV call at JIT entry. The mirror writes to
  // [rsp], so keep a scratch slot below all spills, even with an even count.
  const int32_t scratch = (saved.count() & 1) ? 8 : (fp_dirty_ && saved.any() ? 16 : 0);
  if (scratch != 0) as_.Subq(as_.rsp, scratch);
  EmitMxcsrToFpsrMirror();
  as_.Movq(as_.rdi, as_.rbp);
  as_.Movl(as_.rsi, static_cast<int32_t>(args));
  as_.Call(reinterpret_cast<const void*>(RunFmaSingle));
  if (scratch != 0) as_.Addq(as_.rsp, scratch);
  for (unsigned i = GpRegAllocator::kNumRegister; i-- > 0;) {
    const auto reg = kAllocatableRegisters<Register>[i];
    if (saved.test(reg.GetPhysicalIndex())) as_.Pop(reg);
  }
  MarkFpDirty();
}

void LiteTranslator::ExitGeneratedCode(GuestAddr target) {
  StoreMappedRegs();
  EmitMxcsrToFpsrMirror();
  as_.Movq(as_.rax, target);
  EmitExitGeneratedCode(&as_, as_.rax);
}

void LiteTranslator::Svc(uint16_t imm) {
  UNUSED(imm);
  // Translate the syscall inline rather than bailing to the interpreter. A
  // success_=false bail would end the region BEFORE the SVC, mark the SVC PC
  // kInterpreted, and route every syscall through a dispatcher round-trip plus
  // an interpreter batch — costly on the hot path since real apps issue
  // syscalls constantly (futex, ioctl, binder, IO).
  //
  // RunGuestSyscall reads and writes the guest register file in ThreadState
  // directly (x8 = number, x0-x5 = args, x0 = result) and may run a guest
  // signal handler, so flush the mapped guest registers and mirror the FP
  // status first, exactly as a region exit does. EmitSyscall then stamps
  // insn_addr, calls RunGuestSyscall, and direct-dispatches to pc+4, so this
  // ends the region (like Branch). It does NOT exit to the SVC's own PC, which
  // is what made an earlier attempt loop forever.
  StoreMappedRegs();
  EmitMxcsrToFpsrMirror();
  is_region_end_reached_ = true;
  EmitSyscall(&as_, GetInsnAddr());
}

void LiteTranslator::EmitRecoveryExits() {
  // Later instructions can rename guest registers or change the FP state.
  // Emit each exit using the mappings and FP state captured at that instruction.
  bool fp_dirty = fp_dirty_;
  for (const auto& exit : recovery_exits_) {
    as_.Bind(exit.label);
    StoreMappedRegs(exit.modified);
    fp_dirty_ = exit.fp_dirty;
    EmitMxcsrToFpsrMirror();
    if (exit.interpret) {
      EmitInterpretInsn(&as_, exit.pc);
    } else {
      as_.Movq(as_.rax, exit.pc);
      EmitExitGeneratedCode(&as_, as_.rax);
    }
  }
  fp_dirty_ = fp_dirty;
  recovery_exits_.clear();
  for (const auto& fix : nan_sign_fixes_) {
    as_.Bind(fix.label);
    const int32_t v = VRegOffset(fix.v);
    // t1 = lanes equal to x86's default NaN (FP32 0xFFC00000, FP64 0xFFF8000000000000).
    as_.Pcmpeqd(fix.t1, fix.t1);
    if (fix.is_double) {
      as_.Psllq(fix.t1, int8_t{51});
      as_.Pcmpeqd(fix.t1, {.base = as_.rbp, .disp = v});
      as_.Pshufd(fix.t2, fix.t1, static_cast<int8_t>(0b10'11'00'01));  // both dwords of a lane must match
      as_.Pand(fix.t1, fix.t2);
      as_.Psllq(fix.t1, int8_t{63});
    } else {
      as_.Pslld(fix.t1, int8_t{22});
      as_.Pcmpeqd(fix.t1, {.base = as_.rbp, .disp = v});
      as_.Pslld(fix.t1, int8_t{31});
    }
    as_.Pandn(fix.t1, {.base = as_.rbp, .disp = v});  // their sign cleared: Arm's default NaN
    as_.Movdqu({.base = as_.rbp, .disp = v}, fix.t1);
    as_.Jmp(*fix.resume);
  }
  nan_sign_fixes_.clear();
  for (const auto& path : fma_slow_paths_) {
    as_.Bind(path.entry);
    CallFmaSingle(path.args, path.saved);
    if (path.reload != no_simd_register) LoadVReg(path.reload, path.args & 31);
    as_.Jmp(*path.resume);
  }
  fma_slow_paths_.clear();
}

void LiteTranslator::FpNaNGuardSources(std::initializer_list<uint8_t> srcs,
                                       bool is_double,
                                       int lanes) {
  SimdRegister any = AllocTempSimdReg();
  SimdRegister x = AllocTempSimdReg();
  Register mask = AllocTempReg();
  if (!success()) return;
  bool first = true;
  for (uint8_t src : srcs) {
    SimdRegister dst = first ? any : x;
    LoadVReg(dst, src);
    if (is_double) {
      as_.Cmpunordpd(dst, dst);
    } else {
      as_.Cmpunordps(dst, dst);
    }
    if (!first) as_.Por(any, x);
    first = false;
  }
  if (is_double) {
    as_.Movmskpd(mask, any);
  } else {
    as_.Movmskps(mask, any);
  }
  as_.Testl(mask, (1 << lanes) - 1);
  Assembler::Label* exit = as_.MakeLabel();
  as_.Jcc(Assembler::Condition::kNotZero, *exit);
  recovery_exits_.push_back(
      {exit, GetInsnAddr(), CaptureModifiedRegs(), fp_dirty_, /*interpret=*/true});
  FreeTempRegs();
}

void LiteTranslator::FpNaNGuardResult(uint8_t rd, bool is_double) {
  if (!success()) return;
  // Only a freshly committed scalar has zeroes outside the inspected
  // lane. UCOMIS is a quiet NaN test like CMPUNORD, without destroying
  // the value or reloading a just-stored guest register.
  if (last_fp_.guest == rd && last_fp_.next_pc == pc_ + 4 && last_fp_.end_offset == as_.pc() &&
      last_fp_.bytes == (is_double ? 8u : 4u) && !last_fp_.fma_path) {
    const auto value = last_fp_.xmm;
    auto scratch = no_simd_register;
    if (is_double) {
      // FSQRT can inherit a different temporary from the previous producer.
      scratch = AllocTempSimdReg();
      if (scratch == value) scratch = AllocTempSimdReg();
      if (!success()) return;
      as_.Ucomisd(value, value);
    } else {
      as_.Ucomiss(value, value);
    }
    auto* fix = as_.MakeLabel();
    auto* resume = as_.MakeLabel();
    as_.Jcc(Condition::kParityEven, *fix);
    as_.Bind(resume);
    // The stub leaves its corrected result in t1 and in Vd. Both paths
    // therefore agree on the register forwarded to the next instruction.
    nan_sign_fixes_.push_back({fix, resume, value, scratch, rd, is_double});
    last_fp_.end_offset = as_.pc();
    return;
  }
  SimdRegister x = AllocTempSimdReg();
  SimdRegister t2 = AllocTempSimdReg();  // for the stub only
  Register mask = AllocTempReg();
  if (!success()) return;
  LoadVReg(x, rd);
  if (is_double) {
    as_.Cmpunordpd(x, x);
    as_.Movmskpd(mask, x);
  } else {
    as_.Cmpunordps(x, x);
    as_.Movmskps(mask, x);
  }
  as_.Testl(mask, mask);
  Assembler::Label* fix = as_.MakeLabel();
  Assembler::Label* resume = as_.MakeLabel();
  as_.Jcc(Assembler::Condition::kNotZero, *fix);
  as_.Bind(resume);
  nan_sign_fixes_.push_back({fix, resume, x, t2, rd, is_double});
}

void LiteTranslator::ExitRegion(GuestAddr target) {
  StoreMappedRegs();
  EmitMxcsrToFpsrMirror();
  if (params_.allow_dispatch) {
    EmitDirectDispatch(&as_, target, /* check_pending_signals */ true);
  } else {
    as_.Movq(as_.rax, target);
    EmitExitGeneratedCode(&as_, as_.rax);
  }
}

void LiteTranslator::EmitLoopHead(const LoopEntryState& state) {
  CHECK(loop_head_ == nullptr);
  for (unsigned i = 0; i < kNumGuestRegs; i++) {
    if (!state.mapped[i]) {
      continue;
    }
    // The first pass held all these mappings at once, at its end, with no
    // temps live, so the pool fits them here too.
    auto [mapped_reg, is_new_mapping] = GetMappedRegisterOrMap(i);
    CHECK(success());
    CHECK(is_new_mapping);
    int32_t offset = offsetof(ThreadState, cpu.x[0]) + i * 8;
    as_.Movq(mapped_reg, {.base = Assembler::rbp, .disp = offset});
    if (state.modified[i]) {
      gp_maintainer_.NoticeModified(i);
    }
  }
  fp_dirty_ = state.fp_dirty;
  loop_head_ = as_.MakeLabel();
  as_.Bind(loop_head_);
}

void LiteTranslator::ExitRegionOrLoop(GuestAddr target) {
  if (params_.allow_in_region_loops && target == start_pc_) {
    saw_self_back_edge_ = true;
    if (loop_head_ != nullptr && !mapped_after_loop_head_) {
      // Same check as the dispatch's (EmitDirectDispatch): with a signal
      // pending, fall through to the region exit, which returns to the
      // dispatcher to handle it.
      const int32_t offset = offsetof(ThreadState, pending_signals_status);
      as_.Cmpb({.base = Assembler::rbp, .disp = offset}, kPendingSignalsPresent);
      as_.Jcc(Condition::kNotEqual, *loop_head_);
    }
  }
  ExitRegion(target);
}

void LiteTranslator::ExitRegionIndirect(Register target) {
  StoreMappedRegs();
  // Only the branch target is live after writeback. Keep it in a register
  // across the mirror, which uses RAX, RCX, RDX and the existing [rsp] slot.
  if (fp_dirty_ && (target == as_.rax || target == as_.rcx || target == as_.rdx)) {
    as_.Movq(as_.rsi, target);
    target = as_.rsi;
  }
  EmitMxcsrToFpsrMirror();
  // Dispatch copies the guest PC to RAX and can reuse target for the lookup.
  if (params_.allow_dispatch) {
    EmitIndirectDispatch(&as_, target);
  } else {
    EmitExitGeneratedCode(&as_, target);
  }
}

//
// BranchCond: evaluate ARM64 condition code from stored NZCV flags.
//
// ARM64 NZCV flags are stored in ThreadState.cpu.flags as a uint16_t.
// On x86_64 host, the bit positions are:
//   N = bit 15 (CPUState::kFlagNegative)
//   Z = bit 14 (CPUState::kFlagZero)
//   C = bit 8  (CPUState::kFlagCarry)
//   V = bit 0  (CPUState::kFlagOverflow)
//
void LiteTranslator::BranchCond(Decoder::Condition cond, int32_t offset) {
  Assembler::Label* cont = as_.MakeLabel();

  // Jump over the branch-taken path (to cont) when the condition is not
  // satisfied. EmitJumpIfCondNotMet tests cpu.flags in memory directly.
  EmitJumpIfCondNotMet(cond, *cont);

  // forward branch extension with back-edge detection
  GuestAddr target = GetInsnAddr() + offset;
  if (offset <= 0) {
    // Backward branch (or self-loop): end region to prevent infinite loops.
    is_region_end_reached_ = true;
  }
  // Taken path: exit to the branch target, or loop to the region start.
  ExitRegionOrLoop(target);
  // Fall-through: continue translating if forward branch (is_region_end_reached_ not set).
  as_.Bind(cont);
  if (is_region_end_reached_) {
    ExitRegion(GetInsnAddr() + 4);
  }
}

//
// CCMP/CCMN: Conditional Compare.
// If condition is true: compare rn with rm (CMP or CMN) and set NZCV flags.
// If condition is false: set NZCV flags to the immediate nzcv value.
//
void LiteTranslator::ConditionalCompare(bool is_neg, bool is_64bit, Register rn, Register rm,
                                         Decoder::Condition cond, uint8_t nzcv) {
  // We need to evaluate the condition from the current flags, then either
  // do a CMP/CMN (updating flags) or set flags to the nzcv immediate.

  int32_t flags_offset = offsetof(ThreadState, cpu.flags);

  Assembler::Label* cond_false = as_.MakeLabel();
  Assembler::Label* done = as_.MakeLabel();

  // Evaluate condition — jump to cond_false if NOT met. Tests cpu.flags in
  // memory directly (shared with BranchCond / CSEL); flags_offset is still
  // used below to write the immediate-nzcv result on the false path.
  EmitJumpIfCondNotMet(cond, *cond_false);

  // Condition is true: perform CMP (is_neg=false) or CMN (is_neg=true).
  // CMN is non-destructive (it only sets NZCV from rn+rm), but x86 has no
  // non-destructive add, so the sum must go to a scratch register — never into
  // rn. With register mapping enabled, rn is the live x86 register for the
  // guest source register, so adding into it would silently corrupt that guest
  // register for the rest of the JIT region (CMP's Cmpq is genuinely
  // non-destructive, so only the CMN path is affected). ADD sets the same
  // EFLAGS regardless of where the result lands, so the scratch copy preserves
  // the flag semantics.
  if (is_64bit) {
    if (is_neg) {
      Register tmp_cmn = AllocTempReg();
      as_.Movq(tmp_cmn, rn);
      as_.Addq(tmp_cmn, rm);  // CMN: add into scratch, only flags matter
    } else {
      as_.Cmpq(rn, rm);  // CMP: subtract and check flags
    }
  } else {
    if (is_neg) {
      Register tmp_cmn = AllocTempReg();
      as_.Movl(tmp_cmn, rn);
      as_.Addl(tmp_cmn, rm);
    } else {
      as_.Cmpl(rn, rm);
    }
  }
  // Store the resulting x86 flags as ARM64 NZCV.
  EmitStoreArmNZCV(/*is_sub=*/!is_neg);
  as_.Jmp(*done);

  // Condition is false: set NZCV to the immediate value.
  as_.Bind(cond_false);
  {
    // ARM64 nzcv immediate: bit3=N, bit2=Z, bit1=C, bit0=V
    // Map to x86_64 flag positions: N=bit15, Z=bit14, C=bit8, V=bit0
    uint16_t flags_val = 0;
    if (nzcv & 0x8) flags_val |= CPUState::kFlagNegative;
    if (nzcv & 0x4) flags_val |= CPUState::kFlagZero;
    if (nzcv & 0x2) flags_val |= CPUState::kFlagCarry;
    if (nzcv & 0x1) flags_val |= CPUState::kFlagOverflow;
    Register imm_reg = AllocTempReg();
    as_.Movl(imm_reg, static_cast<int32_t>(flags_val));
    as_.Movw({.base = Assembler::rbp, .disp = flags_offset}, imm_reg);
  }
  as_.Bind(done);
}

}  // namespace berberis
