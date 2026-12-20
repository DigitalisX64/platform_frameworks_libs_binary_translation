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

#include "berberis/interpreter/arm64/interpreter.h"

#include <bit>
#include <cmath>
#include <cstring>
#include <utility>

#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

#include "../faulty_memory_accesses.h"

#include "interpreter.h"

namespace berberis {

void InitInterpreter() {
  AddFaultyMemoryAccessRecoveryCode();
}

void InterpretInsn(ThreadState* state) {
  GuestAddr pc = state->cpu.insn_addr;
  Interpreter interpreter(state);
  SemanticsPlayer sem_player(&interpreter);
  Decoder decoder(&sem_player);
  uint8_t insn_len = decoder.Decode(ToHostAddr<const uint16_t>(pc));
  interpreter.FinalizeInsn(insn_len);
}

#if defined(__x86_64__)
// Do not use host libm for infinities: some software fmaf implementations
// evaluate an infinity subtraction when testing for a rounding correction.
// It raises invalid even for an exact infinite result.
float Interpreter::SpecialFmaSingle(float n, float m, float a) {
  constexpr uint32_t kSign = 0x8000'0000u;
  constexpr uint32_t kInf = 0x7f80'0000u;
  constexpr uint32_t kQuiet = 0x0040'0000u;
  constexpr uint32_t kDefault = kInf | kQuiet;
  const auto x = std::bit_cast<uint32_t>(n);
  const auto y = std::bit_cast<uint32_t>(m);
  const auto z = std::bit_cast<uint32_t>(a);
  const auto fpcr = state_->cpu.cached_fpcr;
  auto zero = [fpcr](uint32_t v) {
    return (v & ~kSign) < ((fpcr & (1u << 24)) ? 0x0080'0000u : 1u);
  };
  auto nan = [&](uint32_t v, bool invalid) {
    if (invalid) state_->cpu.emulated_fpsr |= 1u;
    return std::bit_cast<float>((fpcr & (1u << 25)) ? kDefault : v | kQuiet);
  };
  // Process signalling NaNs first, then inf * 0 (even with a quiet
  // NaN addend), then quiet NaNs in addend, first, second order.
  for (auto u : {z, x, y}) {
    if ((u & ~kSign) > kInf && !(u & kQuiet)) return nan(u, true);
  }
  const bool inf_x = (x & ~kSign) == kInf;
  const bool inf_y = (y & ~kSign) == kInf;
  if ((inf_x && zero(y)) || (inf_y && zero(x))) return nan(kDefault, true);
  for (auto u : {z, x, y}) {
    if ((u & ~kSign) > kInf) return nan(u, false);
  }
  if (!inf_x && !inf_y) return a;
  const uint32_t product = kInf | ((x ^ y) & kSign);
  if ((product ^ z) == kSign) return nan(kDefault, true);
  return std::bit_cast<float>(product);
}

float Interpreter::FiniteFmaSingle(float n, float m, float a) {
  const uint32_t fpcr = state_->cpu.cached_fpcr;
  auto& fpsr = state_->cpu.emulated_fpsr;
  // The product has at most 48 significant bits. Even the smallest
  // nonzero product (2^-298) and the largest sum fit in normal binary64.
  const double product = static_cast<double>(n) * static_cast<double>(m);
  const double addend = static_cast<double>(a);
  constexpr uint32_t kFlush = 1u << 24;
  constexpr uint32_t kUnderflow = 1u << 3;
  auto flush = [&](double value) {
    fpsr |= kUnderflow;
    return std::signbit(value) ? -0.0f : 0.0f;
  };
  // FZ flushes a tiny exact result before rounding. An inexact ADDSD
  // would already set IXC, even when the rounded double is normal.
  // Only the smallest normal addend binade can do this: a zero addend
  // is exact, and cancellation below 2^-126 with |a| >= 2^-125 is exact
  // by Sterbenz. For a smaller opposite product, compare it with the
  // exact excess of |a| over 2^-126, in units of 2^-149.
  const auto a_bits = std::bit_cast<uint32_t>(a);
  if ((fpcr & kFlush) && (a_bits & 0x7f80'0000u) == 0x0080'0000u &&
      std::signbit(product) != std::signbit(addend) && std::fabs(product) < 0x1p-126 &&
      std::fabs(product) > (a_bits & 0x007f'ffffu) * 0x1p-149) {
    return flush(addend);
  }
  double sum = product;
  // Honor the active MXCSR and its sticky flags. Android's software fmaf
  // can consult the x87 control word, which guest MSR FPCR does not update.
  asm volatile("addsd %1, %0" : "+x"(sum) : "x"(addend));
  auto bits = std::bit_cast<uint64_t>(sum);
  constexpr uint64_t kMinNormal = uint64_t{1023 - 126} << 52;
  const uint64_t magnitude = bits & 0x7fff'ffff'ffff'ffffULL;
  // Directed rounding twice in the same direction is exact. Under RN,
  // only a midpoint needs correction for a normal binary32 result. For
  // tiny results in *all* modes, also preserve inexactness when the
  // rounded sum happens to be an exact subnormal. The conversion must
  // still signal underflow. An even low bit lets us move one double ulp
  // toward the exact result without crossing a single-precision grid point.
  const bool midpoint = (bits & 0x1fff'ffffu) == 0x1000'0000u;
  const bool tiny = magnitude != 0 && magnitude <= kMinNormal;
  if (tiny || (midpoint && !(fpcr & (3u << 22)))) {
    if (magnitude < kMinNormal && (fpcr & kFlush)) {
      return flush(sum);
    }
    if (!(bits & 1)) {
      double hi = product;
      double lo = addend;
      if (std::fabs(hi) < std::fabs(lo)) std::swap(hi, lo);
      // FastTwoSum recovers the exact residual. Round to odd by stepping
      // one binary64 ulp toward the exact value only for an inexact sum.
      // The correction is integer-only and does not raise extra FP flags.
      const double error = lo - (sum - hi);
      if (error != 0.0) {
        if ((bits ^ std::bit_cast<uint64_t>(error)) >> 63) {
          --bits;
        } else {
          ++bits;
        }
        sum = std::bit_cast<double>(bits);
      }
    }
    // AArch64 detects tininess before rounding. In the open interval
    // (largest subnormal, smallest normal), x86 can round to a normal
    // without raising underflow. The corrected sum preserves this boundary.
    constexpr auto kMaxSubnormal = std::bit_cast<uint64_t>(0x1p-126 - 0x1p-149);
    const auto corrected = bits & 0x7fff'ffff'ffff'ffffULL;
    if (corrected > kMaxSubnormal && corrected < kMinNormal) fpsr |= kUnderflow;
  }
  float result;
  asm volatile("cvtsd2ss %1, %0" : "=x"(result) : "x"(sum));
  return result;
}
#endif

void RunFmaSingle(ThreadState* state, uint32_t args) {
  Interpreter interpreter(state);
  const unsigned rd = args & 31;
  const unsigned rn = (args >> 5) & 31;
  const unsigned rm = (args >> 10) & 31;
  const unsigned ra = (args >> 15) & 31;
  const bool negate_product = args & (1u << 20);
  const bool negate_addend = args & (1u << 21);
  const unsigned rm_lane = (args >> 22) & 3;
  const unsigned size = (args >> 24) & 3;
  const bool broadcast = args & (1u << 26);

  auto load = [&](unsigned reg, unsigned lane) {
    float value;
    std::memcpy(&value, reinterpret_cast<const uint8_t*>(&state->cpu.v[reg]) + lane * 4, 4);
    return value;
  };
  auto compute = [&](unsigned lane, unsigned m_lane) {
    const float n = load(rn, lane);
    const float m = load(rm, m_lane);
    const float a = load(ra, lane);
    const float lhs = negate_product ? -n : n;
    const float addend = negate_addend ? -a : a;
    return interpreter.FpMulAdd(addend, lhs, m);
  };

  // No general decoder, PC update or cache lookup. Keep the scalar path
  // free of lane loops, and read all aliased inputs before replacing Vd.
  if (size == 0) {
    state->cpu.v[rd] = std::bit_cast<uint32_t>(compute(0, rm_lane));
    return;
  }
  float result[4] = {};
  const unsigned lanes = size == 1 ? 2 : 4;
  for (unsigned i = 0; i < lanes; ++i) {
    result[i] = compute(i, broadcast ? rm_lane : i);
  }
  std::memcpy(&state->cpu.v[rd], result, sizeof(result));
}

void InterpretBatch(ThreadState* state, int max_insns, TranslationCache* cache) {
  // Create interpreter/decoder ONCE and reuse across instructions.
  // This eliminates per-instruction construction overhead (~60% of cost).
  Interpreter interpreter(state);
  SemanticsPlayer sem_player(&interpreter);
  Decoder decoder(&sem_player);

  for (int i = 0; i < max_insns; i++) {
    GuestAddr pc = state->cpu.insn_addr;
    if (pc == 0 || ArePendingSignalsPresent(*state)) break;

    interpreter.Reset();
    uint8_t insn_len = decoder.Decode(ToHostAddr<const uint16_t>(pc));
    interpreter.FinalizeInsn(insn_len);

    // If a memory fault occurred, HandleHostSignal queued it as pending.
    // Break so ExecuteGuest can deliver the signal to the guest handler.
    if (interpreter.HasException()) {
      break;
    }

    // always check cache after each instruction
    // Previously only checked on non-sequential PCs (branches). This caused
    // the interpreter to run over JIT'd code at consecutive PCs, executing
    // up to 500 instructions at interpreter speed when JIT'd code was available.
    GuestAddr new_pc = state->cpu.insn_addr;
    if (new_pc == 0) break;
    auto code = cache->GetHostCodePtr(new_pc)->load();
    if (code != kEntryInterpret && code != kEntryNotTranslated &&
        code != kEntryTranslating) {
      break;
    }
  }
}

}  // namespace berberis
