#include "berberis/backend/x86_64/remove_nop_reg_moves.h"

#include "berberis/backend/x86_64/machine_ir.h"

namespace berberis::x86_64 {

namespace {

bool IsNopRegMove(const berberis::MachineInsn* insn) {
  switch (insn->opcode()) {
    case kMachineOpMovdqaXRegXReg:
    case kMachineOpMovsdXRegXReg:
    case kMachineOpMovssXRegXReg:
    case kMachineOpMovqRegReg:
      break;
    default:
      return false;
  }
  // Before allocation a vreg moved to itself is how a lowering gives a vreg a
  // definition; only an allocated host register moved to itself is a no-op.
  return insn->RegAt(0).IsHardReg() && insn->RegAt(0) == insn->RegAt(1);
}

// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
// At the end of a block EOR/AND/ORR followed by CBZ/CBNZ can use the
// logic instruction's ZF directly. After allocation the copies between
// them are gone. Keep the test for mismatched widths or non-register inputs.
void RemoveRedundantZeroTest(MachineInsnList& insns) {
  if (insns.size() < 3 || insns.back()->opcode() != kMachineOpPseudoCondBranch) return;
  auto test = std::prev(insns.end(), 2);
  auto* op = *std::prev(test);
  if ((*test)->opcode() != kMachineOpTestlRegReg && (*test)->opcode() != kMachineOpTestqRegReg) {
    return;
  }
  switch (op->opcode()) {
    case kMachineOpAndlRegReg:
    case kMachineOpAndlRegImm:
    case kMachineOpOrlRegReg:
    case kMachineOpOrlRegImm:
    case kMachineOpXorlRegReg:
    case kMachineOpXorlRegImm:
      if ((*test)->opcode() != kMachineOpTestlRegReg) return;
      break;
    case kMachineOpAndqRegReg:
    case kMachineOpAndqRegImm:
    case kMachineOpOrqRegReg:
    case kMachineOpOrqRegImm:
    case kMachineOpXorqRegReg:
    case kMachineOpXorqRegImm:
      if ((*test)->opcode() != kMachineOpTestqRegReg) return;
      break;
    default:
      return;
  }
  // Logic and TEST have identical SF/ZF/PF and clear CF and OF.
  auto reg = op->RegAt(0);
  if (reg.IsHardReg() && (*test)->RegAt(0) == reg && (*test)->RegAt(1) == reg &&
      !(*test)->has_side_effects() && (*test)->RegAt(2) == kMachineRegFLAGS &&
      op->RegAt(op->NumRegOperands() - 1) == kMachineRegFLAGS &&
      insns.back()->RegAt(0) == kMachineRegFLAGS) {
    insns.erase(test);
  }
}
#endif
// endregion

}  // namespace

void RemoveNopRegMoves(MachineIR* machine_ir) {
  for (auto* machine_bb : machine_ir->bb_list()) {
    machine_bb->insn_list().remove_if(IsNopRegMove);
    // region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
    RemoveRedundantZeroTest(machine_bb->insn_list());
#endif
    // endregion
  }
}

}  // namespace berberis::x86_64
