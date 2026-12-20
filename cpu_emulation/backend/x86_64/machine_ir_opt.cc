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

// region digitalis
#include <algorithm>
// endregion
#include <bitset>
#include <iterator>
// region digitalis
#include <utility>
// endregion

#include "berberis/backend/x86_64/context_liveness_analyzer.h"
#include "berberis/backend/x86_64/machine_ir.h"
#include "berberis/backend/x86_64/machine_ir_analysis.h"
#include "berberis/backend/x86_64/machine_ir_opt.h"
#include "berberis/backend/x86_64/vreg_bit_set.h"
#include "berberis/base/arena_vector.h"

namespace berberis::x86_64 {

// TODO(b/232598137): Move more code in this file into the anonymous namespace.
namespace {

// Wrapper function for VRegBitSet, to ensure safe behavior of hardware registers - in particular,
// all hardware registers are considered to be used (and thus not dead). Hardware registers are not
// optimized, for efficiency's sake.
class RegUsageBitSet {
 public:
  RegUsageBitSet(const MachineIR* machine_ir)
      : reg_set_(machine_ir->NumVReg(), machine_ir->arena()) {}

  void Set(MachineReg reg) {
    if (reg.IsVReg()) {
      reg_set_.Set(reg);
    }
  }

  void Reset(MachineReg reg) {
    if (reg.IsVReg()) {
      reg_set_.Reset(reg);
    }
  }

  bool operator[](MachineReg reg) const {
    if (reg.IsVReg()) {
      return reg_set_[reg];
    } else {
      return true;
    }
  }

  void ResetAll() { reg_set_.ResetAll(); }

 private:
  VRegBitSet reg_set_;
};

bool AreResultsUsed(const berberis::MachineInsn* insn, const RegUsageBitSet& is_reg_used) {
  for (int i = 0; i < insn->NumRegOperands(); ++i) {
    if (insn->RegKindAt(i).IsDef() && is_reg_used[insn->RegAt(i)]) {
      return true;
    }
  }
  return false;
}

void SetInsnResultsUnused(const berberis::MachineInsn* insn, RegUsageBitSet& is_reg_used) {
  for (int i = 0; i < insn->NumRegOperands(); ++i) {
    if (insn->RegKindAt(i).IsDef()) {
      is_reg_used.Reset(insn->RegAt(i));
    }
  }
}

// region digitalis
// void SetInsnArgumentsUsed(const berberis::MachineInsn* insn, RegUsageBitSet& is_reg_used) {
void SetInsnArgumentsUsed(const berberis::MachineInsn* insn,
                          RegUsageBitSet& is_reg_used,
                          RegUsageBitSet* inputs = nullptr) {
// endregion
  for (int i = 0; i < insn->NumRegOperands(); ++i) {
    if (insn->RegKindAt(i).IsInput()) {
      is_reg_used.Set(insn->RegAt(i));
      // region digitalis
      if (inputs) {
        inputs->Set(insn->RegAt(i));
      }
      // endregion
    }
  }
}

// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
// On the equality edge of an integer subtraction ZF is set and SF, CF
// and OF are clear. With ARM's inverted borrow the saved NZCV is Z | C.
// Trace the packed value back through the copies inserted by RenameVRegs.
bool IsEqualSubtractionNZCV(const MachineBasicBlock* bb, MachineInsnList::iterator xor_it) {
  if (bb->in_edges().size() != 1 || bb->is_recovery()) {
    return false;
  }
  auto* edge = bb->in_edges().front();
  auto* pred = edge->src();
  if (pred == bb || pred->is_recovery() || !edge->insn_list().empty() ||
      pred->out_edges().size() != 2 || pred->insn_list().size() < 3) {
    return false;
  }
  auto it = pred->insn_list().rbegin();
  if ((*it)->opcode() != kMachineOpCondBranch) {
    return false;
  }
  const auto* branch = static_cast<const CondBranch*>(*it++);
  using Cond = CodeEmitter::Condition;
  if (branch->then_bb() == branch->else_bb() ||
      !((branch->cond() == Cond::kZero && branch->then_bb() == bb) ||
        (branch->cond() == Cond::kNotZero && branch->else_bb() == bb))) {
    return false;
  }
  const auto* read = *it++;
  const auto* sub = *it;
  if (read->opcode() != kMachineOpReadFlagsWithOverflow || read->has_side_effects() ||
      read->RegAt(1) != branch->RegAt(0)) {
    return false;
  }
  switch (sub->opcode()) {
    case kMachineOpCmplRegReg:
    case kMachineOpCmpqRegReg:
    case kMachineOpCmplRegImm:
    case kMachineOpCmpqRegImm:
    case kMachineOpSublRegReg:
    case kMachineOpSubqRegReg:
    case kMachineOpSublRegImm:
    case kMachineOpSubqRegImm:
      break;
    default:
      return false;
  }
  if (sub->has_side_effects() || sub->RegAt(sub->NumRegOperands() - 1) != read->RegAt(1)) {
    return false;
  }

  auto value = (*xor_it)->RegAt(0);
  auto prev = std::make_reverse_iterator(xor_it);
  if (prev == bb->insn_list().rend() || (*prev)->opcode() != kMachineOpAndlRegImm ||
      (*prev)->RegAt(0) != value || (*prev)->has_side_effects() ||
      AsMachineInsnX86_64(*prev)->imm() != kFlagsNZCVMask) {
    return false;
  }
  for (++prev; prev != bb->insn_list().rend(); ++prev) {
    const auto* insn = *prev;
    // Loop exits may flush other guest registers before packing NZCV.
    if (insn->opcode() == kMachineOpMovqMemBaseDispReg && insn->RegAt(0) == kMachineRegRBP &&
        !insn->recovery_bb() && !insn->recovery_pc()) {
      continue;
    }
    if (insn->opcode() != kMachineOpCopy || insn->has_side_effects()) {
      return false;
    }
    if (insn->RegAt(0) == value) {
      const auto* reg_class = insn->RegKindAt(1).RegClass();
      if (!IsGReg(reg_class) || reg_class->RegSize() < 2) {
        return false;
      }
      value = insn->RegAt(1);
    }
  }
  return value.IsVReg() && value == read->RegAt(0);
}
#endif
// endregion

}  // namespace

// Remove COPY and MOVQ instructions which have identical source and destination operands.
void RemoveNopCopyAndMovq(MachineIR* machine_ir) {
  for (auto* machine_bb : machine_ir->bb_list()) {
    machine_bb->insn_list().remove_if([](berberis::MachineInsn* machine_insn) {
      if (machine_insn->opcode() != kMachineOpCopy &&
          machine_insn->opcode() != kMachineOpMovqRegReg) {
        return false;
      }
      return machine_insn->RegAt(0) == machine_insn->RegAt(1);
    });
  }
}

void RemoveDeadCode(MachineIR* machine_ir) {
  RegUsageBitSet is_reg_used(machine_ir);
// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
  RegUsageBitSet inputs(machine_ir);
  ArenaVector<std::pair<MachineBasicBlock*, MachineInsnList::iterator>> flag_reads(
      machine_ir->arena());
#endif
// endregion

  for (auto* bb : machine_ir->bb_list()) {
    is_reg_used.ResetAll();

    for (auto vreg : bb->live_out()) {
      is_reg_used.Set(vreg);
    }

    // Go from end to begin removing all unused instructions.
    for (auto insn_it = bb->insn_list().rbegin(); insn_it != bb->insn_list().rend();) {
      berberis::MachineInsn* insn = *insn_it++;

      if (!insn->has_side_effects() && !AreResultsUsed(insn, is_reg_used)) {
        // Note non trivial way in which reverse_iterator is erased.
        insn_it = MachineInsnList::reverse_iterator(bb->insn_list().erase(insn_it.base()));
        SetInsnResultsUnused(insn, is_reg_used);
        continue;
      }

// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
      // Replace only the final XOR when its own host flags are dead. The
      // ordinary reverse walk retains any independently used AND or COPY.
      if (insn->opcode() == kMachineOpXorlRegImm && !insn->has_side_effects() &&
          AsMachineInsnX86_64(insn)->imm() == CPUState::kFlagCarry &&
          !is_reg_used[insn->RegAt(1)] && insn->RegAt(0).IsVReg() &&
          bb != machine_ir->bb_list().front() && IsEqualSubtractionNZCV(bb, insn_it.base())) {
        insn = machine_ir->NewInsn<MovlRegImm>(insn->RegAt(0),
                                               CPUState::kFlagZero | CPUState::kFlagCarry);
        *insn_it.base() = insn;
      }
#endif
// endregion
      SetInsnResultsUnused(insn, is_reg_used);
// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
      SetInsnArgumentsUsed(insn, is_reg_used, &inputs);
      if (insn->opcode() == kMachineOpReadFlagsWithOverflow && !insn->has_side_effects()) {
        flag_reads.emplace_back(bb, insn_it.base());
      }
#else
// endregion
      SetInsnArgumentsUsed(insn, is_reg_used);
// region digitalis
#endif
// endregion
    }  // For insn in bb
  }    // For bb in IR
// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
  // Fused B.cond materializes NZCV in both successors. If DCE removed
  // both consumers, the old live_out still keeps LAHF/SETO in the
  // predecessor. Only remove captures with no remaining input anywhere
  // in the region, including recovery paths and use-def operands.
  if (flag_reads.empty()) {
    return;
  }
  auto& dead_flags = is_reg_used;
  dead_flags.ResetAll();
  bool removed = false;
  for (auto [bb, it] : flag_reads) {
    MachineReg raw = (*it)->RegAt(0);
    if (!inputs[raw]) {
      dead_flags.Set(raw);
      bb->insn_list().erase(it);
      removed = true;
    }
  }
  if (removed) {
    auto prune = [&](MachineRegVector& regs) {
      auto dead = [&](MachineReg reg) { return reg.IsVReg() && dead_flags[reg]; };
      regs.erase(std::remove_if(regs.begin(), regs.end(), dead), regs.end());
    };
    for (auto* bb : machine_ir->bb_list()) {
      prune(bb->live_in());
      prune(bb->live_out());
    }
  }
#endif
// endregion
}

void ChangeBranchTarget(MachineBasicBlock* bb,
                        MachineBasicBlock* old_dst,
                        MachineBasicBlock* new_dst) {
  CHECK_GT(bb->insn_list().size(), 0);
  auto last_insn = bb->insn_list().back();

  // The branch instruction can either be CondBranch or Branch.
  // When removing critical edges, the branch instruction is Branch if
  // and only if bb has an outedge to a recovery block.
  if (last_insn->opcode() == kMachineOpBranch) {
    auto insn = static_cast<Branch*>(last_insn);
    CHECK_EQ(insn->then_bb(), old_dst);
    insn->set_then_bb(new_dst);
    return;
  }

  CHECK(last_insn->opcode() == kMachineOpCondBranch);
  auto insn = static_cast<CondBranch*>(last_insn);
  if (insn->then_bb() == old_dst) {
    insn->set_then_bb(new_dst);
  } else if (insn->else_bb() == old_dst) {
    insn->set_else_bb(new_dst);
  }
}

void InsertNodeOnEdge(MachineIR* ir, MachineEdge* edge, int in_edge_index) {
  MachineBasicBlock* pred_bb = edge->src();
  MachineBasicBlock* succ_bb = edge->dst();
  MachineBasicBlock* new_bb = ir->NewBasicBlock();
  ir->bb_list().push_back(new_bb);

  // Create a new edge between new_bb and bb.
  MachineEdge* new_edge = NewInArena<MachineEdge>(ir->arena(), ir->arena(), new_bb, succ_bb);
  new_bb->out_edges().push_back(new_edge);
  succ_bb->in_edges()[in_edge_index] = new_edge;

  // Reuse edge but change dst to new_bb.
  edge->set_dst(new_bb);
  new_bb->in_edges().push_back(edge);

  ChangeBranchTarget(pred_bb, succ_bb, new_bb);
  new_bb->insn_list().push_back(ir->NewInsn<Branch>(succ_bb));
}

void RemoveCriticalEdges(MachineIR* machine_ir) {
  for (auto bb : machine_ir->bb_list()) {
    if (bb->in_edges().size() < 2) {
      continue;
    }
    for (size_t i = 0; i < bb->in_edges().size(); i++) {
      MachineEdge* edge = bb->in_edges()[i];
      MachineBasicBlock* pred_bb = edge->src();
      if (pred_bb->out_edges().size() >= 2) {
        // This is a critical edge!
        InsertNodeOnEdge(machine_ir, edge, i);
      }
    }
  }
}

MachineInsnList::reverse_iterator RemovePutIfDead(const ContextLivenessAnalyzer* analyzer,
                                                  MachineBasicBlock* bb,
                                                  MachineInsnList::reverse_iterator insn_it,
                                                  const std::bitset<sizeof(CPUState)> seen_get) {
  CHECK_NE(bb->out_edges().size(), 0);
  auto* insn = AsMachineInsnX86_64(*insn_it);
  auto disp = insn->disp();

  if (seen_get.test(disp)) {
    return ++insn_it;
  }

  for (auto out_edge : bb->out_edges()) {
    auto dst = out_edge->dst();
    if (analyzer->IsLiveIn(dst, disp)) {
      return ++insn_it;
    }
  }

  // The instruction writes to dead context.
  auto forward_it = --(insn_it.base());
  auto next_it = bb->insn_list().erase(forward_it);
  std::reverse_iterator<MachineInsnList::iterator> rev_it(next_it);
  return rev_it;
}

void RemoveRedundantPut(MachineIR* ir) {
  ContextLivenessAnalyzer analyzer(ir);
  analyzer.Init();
  std::bitset<sizeof(CPUState)> seen_get;
  for (auto* bb : ir->bb_list()) {
    if (bb->out_edges().size() == 0) {
      // We are only looking for PUTs that are dead due to other PUTs in
      // sucessor basic blocks, because RemoveLocalGuestContextAccesses ensures
      // that there is at most one PUT to each guest reg in a basic block.
      continue;
    }

    seen_get.reset();
    for (auto insn_it = bb->insn_list().rbegin(); insn_it != bb->insn_list().rend();) {
      if (ir->IsCPUStatePut(*insn_it)) {
        insn_it = RemovePutIfDead(&analyzer, bb, insn_it, seen_get);
      } else {
        if (ir->IsCPUStateGet(*insn_it)) {
          auto* insn = AsMachineInsnX86_64(*insn_it);
          seen_get.set(insn->disp(), true);
        }
        insn_it++;
      }
    }
  }
}

bool IsForwarderBlock(MachineBasicBlock* bb) {
  if (bb->insn_list().size() != 1) {
    return false;
  }

  // Don't remove the entry block.
  if (bb->in_edges().size() == 0) {
    return false;
  }

  // Don't remove self-loop. We don't need to check for loops formed by
  // a sequence of forwarders since we can remove all of them but the
  // last one, which will be excluded by this condition.
  if (bb->out_edges().size() == 1 && bb->out_edges()[0]->dst() == bb) {
    return false;
  }

  const berberis::MachineInsn* last_insn = bb->insn_list().back();
  return last_insn->opcode() == Branch::kOpcode;
}

void UnlinkForwarderBlock(MachineBasicBlock* bb) {
  CHECK_EQ(bb->out_edges().size(), 1);
  auto dst = bb->out_edges()[0]->dst();
  for (auto edge : bb->in_edges()) {
    edge->set_dst(dst);
    dst->in_edges().push_back(edge);
    ChangeBranchTarget(edge->src(), bb, dst);
  }

  auto* edge = bb->out_edges()[0];
  auto dst_in_edge_it = std::find(dst->in_edges().begin(), dst->in_edges().end(), edge);
  CHECK(dst_in_edge_it != dst->in_edges().end());
  dst->in_edges().erase(dst_in_edge_it);
}

void RemoveForwarderBlocks(MachineIR* ir) {
  for (auto bb_it = ir->bb_list().begin(); bb_it != ir->bb_list().end();) {
    auto* bb = *bb_it;
    if (!IsForwarderBlock(bb)) {
      bb_it++;
      continue;
    }

    UnlinkForwarderBlock(bb);
    bb_it = ir->bb_list().erase(bb_it);
  }
}

void ReorderBasicBlocksInReversePostOrder(MachineIR* ir) {
  ir->bb_list() = GetReversePostOrderBBList(ir);
  ir->set_bb_order(MachineIR::BasicBlockOrder::kReversePostOrder);
}

}  // namespace berberis::x86_64
