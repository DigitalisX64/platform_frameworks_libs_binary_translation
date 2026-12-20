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

#ifndef BERBERIS_INTERPRETER_ARM64_INTERPRETER_H_
#define BERBERIS_INTERPRETER_ARM64_INTERPRETER_H_

#include <cstdint>

#include "berberis/guest_state/guest_state.h"

namespace berberis { class TranslationCache; }

namespace berberis {

void InitInterpreter();
void InterpretInsn(ThreadState* state);
// A decoded S-precision multiply-add for JITs without host FMA. Size 0, 1,
// and 2 mean scalar, .2S, and .4S. Scalar and by-element forms select
// Vm[rm_lane]. For FMLA/FMLS the addend is Vd (ra == rd).
constexpr uint32_t PackFmaSingleArgs(uint8_t rd,
                                     uint8_t rn,
                                     uint8_t rm,
                                     uint8_t ra,
                                     bool negate_product,
                                     bool negate_addend,
                                     uint8_t rm_lane = 0,
                                     uint8_t size = 0,
                                     bool broadcast = false) {
  return rd | (rn << 5) | (rm << 10) | (ra << 15) | (negate_product << 20) | (negate_addend << 21) |
         (rm_lane << 22) | (size << 24) | (broadcast << 26);
}

// Only touches V registers and FP state. The caller tracks FP work as for
// an inline arithmetic operation and mirrors MXCSR on region exit.
void RunFmaSingle(ThreadState* state, uint32_t args);

// Batch interpreter — reuses Interpreter/Decoder objects across instructions
// to eliminate per-instruction construction overhead (~3x faster).
void InterpretBatch(ThreadState* state, int max_insns, TranslationCache* cache);

}  // namespace berberis

#endif  // BERBERIS_INTERPRETER_ARM64_INTERPRETER_H_
