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

#include "berberis/backend/x86_64/rename_copy_uses.h"

#include "berberis/backend/x86_64/machine_ir.h"

namespace berberis::x86_64 {

// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
namespace {

// CBZ/CBNZ test the same value twice. Treat the two operands as one
// logical use, and always rewrite them together.
bool IsSelfTest(const berberis::MachineInsn* insn) {
  return (insn->opcode() == kMachineOpTestqRegReg || insn->opcode() == kMachineOpTestlRegReg) &&
         insn->RegAt(0) == insn->RegAt(1);
}

}  // namespace

// ARM64 mixes two-address updates and SSA operations. Once LEA and VEX
// selection have made inputs read-only, fold local full-width copies into
// those inputs without globally renaming mutable registers.
void ForwardSingleUseCopies(MachineIR* ir) {
  ArenaVector<unsigned> refs(ir->NumVReg(), 0, ir->arena());
  for (auto* bb : ir->bb_list()) {
    for (MachineReg reg : bb->live_out()) {
      if (reg.IsVReg()) ++refs[reg.GetVRegIndex()];
    }
    for (auto* insn : bb->insn_list()) {
      for (int i = 0; i < insn->NumRegOperands(); ++i) {
        if (i == 1 && IsSelfTest(insn)) continue;
        MachineReg reg = insn->RegAt(i);
        if (reg.IsVReg()) ++refs[reg.GetVRegIndex()];
      }
    }
  }

  for (auto* bb : ir->bb_list()) {
    auto& insns = bb->insn_list();
    for (auto it = insns.begin(); it != insns.end();) {
      auto* copy = *it;
      const bool zero_extend = copy->opcode() == kMachineOpMovlRegReg;
      if (copy->opcode() != kMachineOpPseudoCopy && !zero_extend) {
        ++it;
        continue;
      }
      MachineReg src = copy->RegAt(1);
      MachineReg dst = copy->RegAt(0);
      auto* cls = copy->RegKindAt(0).RegClass();
      if (!dst.IsVReg() || !src.IsVReg() || dst == src || refs[dst.GetVRegIndex()] != 2 ||
          (!zero_extend && cls != &kReg64 && cls != &kXmmReg)) {
        ++it;
        continue;
      }

      // Look through a short run of copies, but never cross a redefinition,
      // a different register class, an early clobber, or a block boundary.
      auto next = it;
      bool folded = false;
      for (int n = 0; n < 4 && ++next != insns.end(); ++n) {
        auto* op = *next;
        // A GPR Copy can read a full 64-bit value even with the 32-bit
        // register class. Its emitter uses MOVQ or coalesces the registers.
        // A real MOVL must still clear the high half for this use.
        if (zero_extend && op->opcode() == kMachineOpPseudoCopy && op->RegAt(1) == dst) break;
        int input = -1;
        bool conflict = false;
        for (int i = 0; i < op->NumRegOperands(); ++i) {
          auto kind = op->RegKindAt(i);
          if (op->RegAt(i) == src && kind.IsDef()) conflict = true;
          if (op->RegAt(i) == dst) {
            // A 32-bit read ignores the high half of a GP copy. Even a
            // zero-extending MOVL can go away if that is its only use.
            // Keep the extension for 64-bit consumers, especially addresses.
            const bool low_word =
                (cls == &kReg64 || zero_extend) && kind.RegClass() == &kGeneralReg32;
            const bool same_width =
                kind.RegClass()->RegSize() == cls->RegSize() &&
                (cls == &kReg64
                     ? (kind.RegClass() == &kGeneralReg64 || kind.RegClass() == &kReg64)
                     : kind.RegClass()->reg_mask == cls->reg_mask);
            if (kind.IsUse() && !kind.IsDef() && (low_word || same_width)) {
              input = i;
            } else {
              conflict = true;
            }
          }
        }
        if (conflict) break;
        if (input >= 0) {
          if (IsSelfTest(op)) {
            op->SetRegAt(0, src);
            op->SetRegAt(1, src);
          } else {
            op->SetRegAt(input, src);
          }
          folded = true;
          break;
        }
        if (op->opcode() != kMachineOpPseudoCopy) break;
      }
      // The only reference to src removed is replaced by the new one.
      if (folded) {
        it = insns.erase(it);
      } else {
        ++it;
      }
    }
  }
}
#endif
// endregion

MachineReg RenameCopyUsesMap::Get(MachineReg reg) {
  MachineReg renamed = RenameDataForReg(reg).renamed;
  if (renamed == kInvalidMachineReg) {
    return kInvalidMachineReg;
  }
  if (RenameDataForReg(renamed).last_def_time > RenameDataForReg(reg).renaming_time) {
    return kInvalidMachineReg;
  }
  return renamed;
}

void RenameCopyUsesMap::RenameUseIfMapped(berberis::MachineInsn* insn, int i) {
  // Narrow type uses may require a copy for register allocator to successfully handle them.
  // TODO(b/200327919): It'd better to make CallImmArg specify the exact narrow class for
  // the corresponding call argument. Then we wouldn't need to special case it.
  if (insn->opcode() == kMachineOpCallImmArg || insn->RegKindAt(i).RegClass()->NumRegs() == 1) {
    return;
  }
  MachineReg reg = insn->RegAt(i);
  if (!reg.IsVReg()) {
    return;
  }
  // Renaming is only possible for USE without DEF.
  MachineReg mapped = Get(reg);
  // region digitalis
  // An early-clobber def is written before the uses are read, so a use must never be renamed
  // to the register it clobbers.
  if (mapped != kInvalidMachineReg) {
    for (int j = 0; j < insn->NumRegOperands(); ++j) {
      if (insn->RegKindAt(j).IsDef() && !insn->RegKindAt(j).IsInput() &&
          insn->RegKindAt(j).IsUse() && insn->RegAt(j) == mapped) {
        return;
      }
    }
  }
  // endregion
  if (mapped != kInvalidMachineReg) {
    insn->SetRegAt(i, mapped);
  }
}

void RenameCopyUsesMap::ProcessDef(berberis::MachineInsn* insn, int i) {
  MachineReg reg = insn->RegAt(i);

  if (!reg.IsVReg()) {
    return;
  }

  RenameDataForReg(reg) = {kInvalidMachineReg, 0, time_};
}

void RenameCopyUsesMap::ProcessCopy(berberis::MachineInsn* copy) {
  auto dst = copy->RegAt(0);
  auto src = copy->RegAt(1);
  if (!dst.IsVReg() || !src.IsVReg()) {
    return;
  }

  if (Contains(bb_->live_out(), dst)) {
    // If dst is a live-out then renaming it to src won't help eliminate the copy. So instead we
    // rename src to dst. In an unlikely event when src is also a live-out it doesn't matter
    // which one we rename.
    RenameDataForReg(src).renamed = dst;
    RenameDataForReg(src).renaming_time = time_;
  } else {
    RenameDataForReg(dst) = {src, time_, time_};
  }
}

void RenameCopyUsesMap::StartBasicBlock(MachineBasicBlock* bb) {
  bb_ = bb;
  for (auto& data : map_) {
    data = {kInvalidMachineReg, 0, 0};
  }
}

void RenameCopyUses(MachineIR* machine_ir) {
  RenameCopyUsesMap map(machine_ir);

  for (auto* bb : machine_ir->bb_list()) {
    map.StartBasicBlock(bb);

    for (berberis::MachineInsn* insn : bb->insn_list()) {
      // region digitalis
      // An instruction reads its uses before it writes its defs, so rename every use first:
      // otherwise a def that comes earlier in the operand list (`pmovsxbw x, x` after
      // `x = copy y`) drops the mapping its own use still needs, and the copy stays.
      for (int i = 0; i < insn->NumRegOperands(); ++i) {
        // Note that Def-Use operands cannot be renamed, so we handle them as Defs.
        if (!insn->RegKindAt(i).IsDef()) {
          map.RenameUseIfMapped(insn, i);
        }
      }  // for use operand in insn
      for (int i = 0; i < insn->NumRegOperands(); ++i) {
        if (insn->RegKindAt(i).IsDef()) {
          map.ProcessDef(insn, i);
        }
      }  // for def operand in insn
      // endregion

      // Note that we intentionally rename copy's use before attempting to create a mapping, so that
      // the existing mappings are applied and propagated further.
      if (insn->is_copy()) {
        map.ProcessCopy(insn);
      }
      map.Tick();
    }  // For insn in bb
  }    // For bb in IR
}

}  // namespace berberis::x86_64
