// RenameCopyUses on instructions that define a register they also read
// through a separate operand: the use is read before the def is written, so
// it still sees the copy, unless the def is early-clobber.

#include "gtest/gtest.h"

#include <iterator>
#include <string>

#include "berberis/backend/code_emitter.h"
#include "berberis/backend/x86_64/machine_ir.h"
#include "berberis/backend/x86_64/machine_ir_builder.h"
#include "berberis/backend/x86_64/machine_ir_check.h"
#include "berberis/backend/x86_64/machine_ir_opt.h"
#include "berberis/backend/x86_64/rename_copy_uses.h"
#include "berberis/base/arena_alloc.h"
#include "berberis/guest_state/guest_addr.h"

namespace berberis::x86_64 {

namespace {

// Reads operand 0 and writes operand 1 before it has read operand 0, like an
// intrinsic whose scratch output is written early.
class EarlyClobberTestInsn : public MachineInsnX86_64 {
 public:
  EarlyClobberTestInsn(MachineReg use, MachineReg clobber) : MachineInsnX86_64(&kInfo) {
    SetRegAt(0, use);
    SetRegAt(1, clobber);
  }
  EarlyClobberTestInsn(const EarlyClobberTestInsn& other) : MachineInsnX86_64(other) {}

  std::string GetDebugString() const override { return "EARLY_CLOBBER_TEST"; }
  void Emit(CodeEmitter*) const override {}
  MachineInsn* Clone(Arena* arena) const override {
    return NewInArena<EarlyClobberTestInsn>(arena, *this);
  }

 private:
  static constexpr MachineInsnInfo kInfo = MachineInsnInfo(
      {kMachineOpAddqRegReg,
       2,
       {{&kGeneralReg64, MachineRegKind::kUse}, {&kGeneralReg64, MachineRegKind::kDefEarlyClobber}},
       kMachineInsnDefault});
};

int CountCopies(MachineBasicBlock* bb) {
  int copies = 0;
  for (auto* insn : bb->insn_list()) {
    if (insn->is_copy()) {
      copies++;
    }
  }
  return copies;
}

// region digitalis
#if defined(NATIVE_BRIDGE_GUEST_ARCH_ARM64)
TEST(MachineIRForwardCopiesTest, VexInputsUseOriginalValues) {
  Arena arena;
  MachineIR ir(&arena);
  MachineIRBuilder builder(&ir);
  auto* bb = ir.NewBasicBlock();
  builder.StartBasicBlock(bb);
  auto lhs = ir.AllocVReg(), rhs = ir.AllocVReg();
  auto a = ir.AllocVReg(), b = ir.AllocVReg();
  builder.Gen<PseudoCopy>(a, lhs, 16);
  builder.Gen<PseudoCopy>(b, rhs, 16);
  auto* mul = builder.Gen<VmulpsXRegXRegXReg>(ir.AllocVReg(), a, b);
  builder.Gen<PseudoJump>(kNullGuestAddr);
  ForwardSingleUseCopies(&ir);
  EXPECT_EQ(CountCopies(bb), 0);
  EXPECT_EQ(mul->RegAt(1), lhs);
  EXPECT_EQ(mul->RegAt(2), rhs);
}

TEST(MachineIRForwardCopiesTest, KeepZeroExtensionOnlyWhenUpperBitsAreUsed) {
  Arena arena;
  MachineIR ir(&arena);
  MachineIRBuilder builder(&ir);
  auto* bb = ir.NewBasicBlock();
  builder.StartBasicBlock(bb);
  auto src = ir.AllocVReg(), tmp = ir.AllocVReg(), low = ir.AllocVReg(), wide = ir.AllocVReg();
  builder.Gen<PseudoCopy>(tmp, src, 8);
  builder.Gen<MovlRegReg>(low, tmp);
  auto* narrow_cmp = builder.Gen<CmplRegImm>(low, 42, kMachineRegFLAGS);
  auto* extend = builder.Gen<MovlRegReg>(wide, src);
  auto* wide_cmp = builder.Gen<CmpqRegImm>(wide, 42, kMachineRegFLAGS);
  builder.Gen<PseudoJump>(kNullGuestAddr);
  ForwardSingleUseCopies(&ir);
  EXPECT_EQ(narrow_cmp->RegAt(0), src);
  EXPECT_EQ(wide_cmp->RegAt(0), wide);
  EXPECT_EQ(extend->RegAt(1), src);
  EXPECT_EQ(bb->insn_list().size(), 4u);
}

TEST(MachineIRForwardCopiesTest, ForwardBothZeroTestInputsTogether) {
  Arena arena;
  MachineIR ir(&arena);
  MachineIRBuilder builder(&ir);
  auto* bb = ir.NewBasicBlock();
  builder.StartBasicBlock(bb);
  auto src = ir.AllocVReg(), tmp = ir.AllocVReg(), wide = ir.AllocVReg(), live = ir.AllocVReg();
  builder.Gen<PseudoCopy>(tmp, src, 8);
  auto* test = builder.Gen<TestlRegReg>(tmp, tmp, kMachineRegFLAGS);
  builder.Gen<MovlRegReg>(wide, src);
  auto* high = builder.Gen<TestqRegReg>(wide, wide, kMachineRegFLAGS);
  builder.Gen<PseudoCopy>(live, src, 8);
  auto* keep = builder.Gen<TestqRegReg>(live, live, kMachineRegFLAGS);
  bb->live_out().push_back(live);
  builder.Gen<PseudoJump>(kNullGuestAddr);
  ForwardSingleUseCopies(&ir);
  EXPECT_EQ(CountCopies(bb), 1);
  for (int i = 0; i < 2; ++i) {
    EXPECT_EQ(test->RegAt(i), src);
    EXPECT_EQ(high->RegAt(i), wide);
    EXPECT_EQ(keep->RegAt(i), live);
  }
}

TEST(MachineIRForwardCopiesTest, KeepZeroExtensionBeforeGeneralReg32Copy) {
  Arena arena;
  MachineIR ir(&arena);
  MachineIRBuilder builder(&ir);
  auto* bb = ir.NewBasicBlock();
  builder.StartBasicBlock(bb);
  auto src = ir.AllocVReg(), low = ir.AllocVReg(), other = ir.AllocVReg();
  auto* extend = builder.Gen<MovlRegReg>(low, src);
  auto* narrow = builder.Gen<PseudoCopy>(other, low, 4);
  builder.Gen<CmpqRegImm>(other, 0, kMachineRegFLAGS);
  builder.Gen<PseudoJump>(kNullGuestAddr);
  ForwardSingleUseCopies(&ir);
  ASSERT_EQ(bb->insn_list().size(), 4u);
  EXPECT_EQ(extend->RegAt(0), low);
  EXPECT_EQ(narrow->RegAt(1), low);
}

TEST(MachineIRForwardCopiesTest, PreserveCopyWhenSourceChanges) {
  Arena arena;
  MachineIR ir(&arena);
  MachineIRBuilder builder(&ir);
  auto* bb = ir.NewBasicBlock();
  builder.StartBasicBlock(bb);
  auto src = ir.AllocVReg(), tmp = ir.AllocVReg();
  builder.Gen<PseudoCopy>(tmp, src, 8);
  builder.Gen<PseudoCopy>(src, ir.AllocVReg(), 8);
  auto* mov = builder.Gen<MovqRegReg>(ir.AllocVReg(), tmp);
  builder.Gen<PseudoJump>(kNullGuestAddr);
  ForwardSingleUseCopies(&ir);
  EXPECT_EQ(mov->RegAt(1), tmp);
}

TEST(MachineIRForwardCopiesTest, PreserveEarlyClobberAndLiveOut) {
  Arena arena;
  MachineIR ir(&arena);
  MachineIRBuilder builder(&ir);
  auto* bb = ir.NewBasicBlock();
  builder.StartBasicBlock(bb);
  auto src = ir.AllocVReg(), tmp = ir.AllocVReg(), live = ir.AllocVReg();
  builder.Gen<PseudoCopy>(tmp, src, 8);
  auto* early = builder.Gen<EarlyClobberTestInsn>(tmp, src);
  builder.Gen<PseudoCopy>(live, src, 8);
  auto* mov = builder.Gen<MovqRegReg>(ir.AllocVReg(), live);
  builder.Gen<PseudoJump>(kNullGuestAddr);
  bb->live_out().push_back(live);
  ForwardSingleUseCopies(&ir);
  EXPECT_EQ(CountCopies(bb), 2);
  EXPECT_EQ(early->RegAt(0), tmp);
  EXPECT_EQ(mov->RegAt(1), live);
}

// Model the copies RenameVRegs inserts for the two paths of a fused B.cond.
void CheckFlagCaptureAfterDCE(bool keep_store) {
  Arena arena;
  MachineIR ir(&arena);
  MachineIRBuilder builder(&ir);
  auto* pred = ir.NewBasicBlock();
  auto* taken = ir.NewBasicBlock();
  auto* fallthrough = ir.NewBasicBlock();
  auto flags = ir.AllocVReg(), raw = ir.AllocVReg();
  builder.StartBasicBlock(pred);
  auto* cmp = builder.Gen<CmpqRegImm>(MachineRegs::kRBX, 1, flags);
  auto* read = builder.Gen<PseudoReadFlags>(PseudoReadFlags::kWithOverflow, raw, flags);
  auto* branch = builder.Gen<PseudoCondBranch>(CodeEmitter::Condition::kZero, taken, fallthrough, flags);
  pred->live_out().push_back(raw);
  for (auto* succ : {taken, fallthrough}) {
    ir.AddEdge(pred, succ);
    builder.StartBasicBlock(succ);
    succ->live_in().push_back(raw);
    auto copy = ir.AllocVReg();
    builder.Gen<PseudoCopy>(copy, raw, 4);
    if (keep_store && succ == fallthrough) {
      builder.Gen<MovwOpReg>({.base = kMachineRegRBP}, copy);
    }
    builder.Gen<PseudoJump>(kNullGuestAddr);
  }
  ASSERT_EQ(CheckMachineIR(ir), kMachineIRCheckSuccess);
  RemoveDeadCode(&ir);
  EXPECT_EQ(CheckMachineIR(ir), kMachineIRCheckSuccess);
  EXPECT_EQ(CountCopies(taken), 0);
  EXPECT_EQ(CountCopies(fallthrough), keep_store ? 1 : 0);
  ASSERT_EQ(pred->insn_list().size(), keep_store ? 3u : 2u);
  EXPECT_EQ(pred->insn_list().front(), cmp);
  EXPECT_EQ(pred->insn_list().back(), branch);
  if (keep_store) {
    EXPECT_EQ(*std::next(pred->insn_list().begin()), read);
    ASSERT_EQ(pred->live_out().size(), 1u);
    ASSERT_EQ(fallthrough->live_in().size(), 1u);
    EXPECT_EQ(pred->live_out().front(), raw);
    EXPECT_EQ(fallthrough->live_in().front(), raw);
  } else {
    EXPECT_TRUE(pred->live_out().empty());
    EXPECT_TRUE(taken->live_in().empty());
    EXPECT_TRUE(fallthrough->live_in().empty());
  }
}

TEST(MachineIRForwardCopiesTest, DropFlagCaptureAfterBothSuccessorCopiesDie) {
  CheckFlagCaptureAfterDCE(false);
}

TEST(MachineIRForwardCopiesTest, KeepFlagCaptureWhenOneSuccessorReadsIt) {
  CheckFlagCaptureAfterDCE(true);
}

TEST(MachineIRForwardCopiesTest, FoldNZCVOnlyOnUniqueIntegerEqualityEdge) {
  using Cond = CodeEmitter::Condition;
  enum Case { kTaken, kFallthrough, kNotEqual, kAlsoUsed, kOtherEntry, kLiveFlags, kAdd, kFault };
  for (auto test :
       {kTaken, kFallthrough, kNotEqual, kAlsoUsed, kOtherEntry, kLiveFlags, kAdd, kFault}) {
    SCOPED_TRACE(test);
    Arena arena;
    MachineIR ir(&arena);
    MachineIRBuilder builder(&ir);
    auto* pred = ir.NewBasicBlock();
    auto* save = ir.NewBasicBlock();
    auto* other = ir.NewBasicBlock();
    auto flags = ir.AllocVReg(), raw = ir.AllocVReg();
    builder.StartBasicBlock(pred);
    if (test == kAdd) {
      builder.Gen<AddlRegImm>(MachineRegs::kRBX, 1, flags);
    } else if (test == kFallthrough) {
      builder.Gen<SublRegImm>(MachineRegs::kRBX, 1, flags);
    } else {
      builder.Gen<CmpqRegImm>(MachineRegs::kRBX, 1, flags);
    }
    auto* read = builder.Gen<PseudoReadFlags>(PseudoReadFlags::kWithOverflow, raw, flags);
    if (test == kFallthrough) {
      builder.Gen<PseudoCondBranch>(Cond::kNotZero, other, save, flags);
    } else {
      builder.Gen<PseudoCondBranch>(test == kNotEqual ? Cond::kNotZero : Cond::kZero, save, other, flags);
    }
    ir.AddEdge(pred, save);
    ir.AddEdge(pred, other);
    pred->live_out().push_back(raw);
    builder.StartBasicBlock(other);
    if (test == kAlsoUsed || test == kOtherEntry) {
      other->live_in().push_back(raw);
      builder.Gen<MovwOpReg>({.base = kMachineRegRBP}, raw);
    }
    if (test == kOtherEntry) {
      other->live_out().push_back(raw);
      ir.AddEdge(other, save);
      builder.Gen<PseudoBranch>(save);
    } else {
      builder.Gen<PseudoJump>(kNullGuestAddr);
    }

    builder.StartBasicBlock(save);
    save->live_in().push_back(raw);
    auto packed = ir.AllocVReg(), scratch = ir.AllocVReg();
    builder.Gen<PseudoCopy>(packed, raw, 4);
    auto* flush = builder.Gen<MovqOpReg>({.base = kMachineRegRBP}, MachineRegs::kRBX);
    if (test == kFault) {
      flush->set_recovery_pc(4);
    }
    builder.Gen<AndlRegImm>(packed, kFlagsNZCVMask, scratch);
    builder.Gen<XorlRegImm>(packed, CPUState::kFlagCarry, scratch);
    builder.Gen<MovwOpReg>({.base = kMachineRegRBP}, packed);
    if (test == kLiveFlags) {
      auto extra = ir.AllocVReg();
      builder.Gen<PseudoReadFlags>(PseudoReadFlags::kWithOverflow, extra, scratch);
      builder.Gen<MovwOpReg>({.base = kMachineRegRBP}, extra);
    }
    builder.Gen<PseudoJump>(kNullGuestAddr);
    ASSERT_EQ(CheckMachineIR(ir), kMachineIRCheckSuccess);
    RemoveDeadCode(&ir);
    ASSERT_EQ(CheckMachineIR(ir), kMachineIRCheckSuccess);
    bool folded = test == kTaken || test == kFallthrough || test == kAlsoUsed;
    bool needs_raw = !folded || test == kAlsoUsed;
    EXPECT_EQ(pred->live_out().size(), needs_raw ? 1u : 0u);
    EXPECT_EQ(*std::next(pred->insn_list().begin()) == read, needs_raw);
    EXPECT_EQ(CountCopies(save), folded ? 0 : 1);
    if (folded) {
      ASSERT_EQ(save->insn_list().size(), 4u);
      EXPECT_EQ(save->insn_list().front(), flush);
      auto* mov = *std::next(save->insn_list().begin());
      ASSERT_EQ(mov->opcode(), kMachineOpMovlRegImm);
      EXPECT_EQ(mov->RegAt(0), packed);
      EXPECT_EQ(AsMachineInsnX86_64(mov)->imm(),
                uint64_t{CPUState::kFlagZero | CPUState::kFlagCarry});
    }
  }
}
#endif
// endregion

TEST(MachineIRRenameCopyUsesOrderTest, UseOfRegisterTheSameInsnRedefines) {
  Arena arena;
  MachineIR machine_ir(&arena);
  auto* bb = machine_ir.NewBasicBlock();
  MachineIRBuilder builder(&machine_ir);

  MachineReg src = machine_ir.AllocVReg();
  MachineReg copy = machine_ir.AllocVReg();
  MachineReg out = machine_ir.AllocVReg();

  builder.StartBasicBlock(bb);
  builder.Gen<MovdqaXRegXReg>(src, src);
  builder.Gen<PseudoCopy>(copy, src, 16);
  // pmovsxbw copy, copy: widens in place, as the frontend's narrow-to-wide lowerings do.
  auto* widen = builder.Gen<PmovsxbwXRegXReg>(copy, copy);
  builder.Gen<PmullwXRegXReg>(copy, src);
  builder.Gen<MovdqaXRegXReg>(out, copy);
  builder.Gen<PseudoJump>(kNullGuestAddr);
  ASSERT_EQ(CheckMachineIR(machine_ir), kMachineIRCheckSuccess);

  RenameCopyUses(&machine_ir);
  RemoveDeadCode(&machine_ir);

  EXPECT_EQ(widen->RegAt(0), copy);
  EXPECT_EQ(widen->RegAt(1), src);
  EXPECT_EQ(CountCopies(bb), 0);
  EXPECT_EQ(CheckMachineIR(machine_ir), kMachineIRCheckSuccess);
}

TEST(MachineIRRenameCopyUsesOrderTest, UseNotRenamedToRegisterTheSameInsnRedefinesLater) {
  Arena arena;
  MachineIR machine_ir(&arena);
  auto* bb = machine_ir.NewBasicBlock();
  MachineIRBuilder builder(&machine_ir);

  MachineReg src = machine_ir.AllocVReg();
  MachineReg copy = machine_ir.AllocVReg();
  MachineReg sum = machine_ir.AllocVReg();

  builder.StartBasicBlock(bb);
  builder.Gen<PseudoCopy>(copy, src, 8);
  builder.Gen<SubqRegImm>(src, 1, kMachineRegFLAGS);
  // The copy's source changed after the copy: the old value lives only in `copy`.
  auto* add = builder.Gen<AddqRegReg>(sum, copy, kMachineRegFLAGS);
  builder.Gen<PseudoJump>(kNullGuestAddr);

  RenameCopyUses(&machine_ir);

  EXPECT_EQ(add->RegAt(1), copy);
}

TEST(MachineIRRenameCopyUsesOrderTest, UseNotRenamedToEarlyClobberDef) {
  Arena arena;
  MachineIR machine_ir(&arena);
  auto* bb = machine_ir.NewBasicBlock();
  MachineIRBuilder builder(&machine_ir);

  MachineReg src = machine_ir.AllocVReg();
  MachineReg copy = machine_ir.AllocVReg();

  builder.StartBasicBlock(bb);
  builder.Gen<PseudoCopy>(copy, src, 8);
  // The clobber is written before `copy` is read, so `copy` must not become `src`.
  auto* insn = builder.Gen<EarlyClobberTestInsn>(copy, src);
  builder.Gen<PseudoJump>(kNullGuestAddr);

  RenameCopyUses(&machine_ir);

  EXPECT_EQ(insn->RegAt(0), copy);
  EXPECT_EQ(insn->RegAt(1), src);
}

}  // namespace

}  // namespace berberis::x86_64
