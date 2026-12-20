/*
 * Copyright (C) 2026 Digitalis Team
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

#include "gtest/gtest.h"

#include "berberis/backend/common/reg_alloc.h"
#include "berberis/backend/x86_64/machine_ir.h"
#include "berberis/backend/x86_64/machine_ir_builder.h"
#include "berberis/base/arena_alloc.h"

namespace berberis::x86_64 {
namespace {

// Use preassigned registers to make the allocator's final spill cleanup
// independent of its choices of spill victims and physical registers.
class RegAllocSpillTest : public ::testing::Test {
 protected:
  Arena arena;
  MachineIR ir{&arena};
  MachineIRBuilder builder{&ir};
  MachineBasicBlock* bb = ir.NewBasicBlock();

  void SetUp() override {
    ir.ReserveArgs(32);
    builder.StartBasicBlock(bb);
  }

  MachineReg SpillSlot() {
    return MachineReg::CreateSpilledRegFromIndex(ir.SpillSlotOffset(ir.AllocSpill()));
  }

  Copy* Move(MachineReg dst, MachineReg src) {
    return builder.Gen<Copy>(dst, src, kMeta<&kGeneralReg64>);
  }
};

TEST_F(RegAllocSpillTest, ForwardsTwoIndependentSpillsWithoutChangingConsumers) {
  const auto a = SpillSlot(), b = SpillSlot();
  Move(a, MachineRegs::kR8);
  Move(b, MachineRegs::kR9);
  builder.Gen<MovqRegImm>(MachineRegs::kRCX, 56);
  auto* reload_a = Move(MachineRegs::kRAX, a);
  auto* mask = builder.Gen<BzhiqRegRegReg>(
      MachineRegs::kRCX, MachineRegs::kRAX, MachineRegs::kRCX, kMachineRegFLAGS);
  auto* reload_b = Move(MachineRegs::kRAX, b);
  builder.Gen<Jump>(kNullGuestAddr);
  AllocRegs(&ir);
  EXPECT_EQ(bb->insn_list().size(), 5u);
  EXPECT_EQ(reload_a->RegAt(1), MachineRegs::kR8);
  EXPECT_EQ(reload_b->RegAt(1), MachineRegs::kR9);
  EXPECT_EQ(reload_a->RegAt(0), MachineRegs::kRAX);
  EXPECT_EQ(reload_b->RegAt(0), MachineRegs::kRAX);
  EXPECT_EQ(mask->RegAt(1), MachineRegs::kRAX);
}

TEST_F(RegAllocSpillTest, PreservesImplicitAndPartialClobbers) {
  const auto a = SpillSlot(), b = SpillSlot();
  Move(a, MachineRegs::kRDX);
  builder.Gen<CqoRegReg>(MachineRegs::kRAX, MachineRegs::kRDX);
  auto* reload_a = Move(MachineRegs::kRAX, a);
  Move(b, MachineRegs::kRCX);
  builder.Gen<MovlRegImm>(MachineRegs::kRCX, 1);
  auto* reload_b = Move(MachineRegs::kRAX, b);
  builder.Gen<Jump>(kNullGuestAddr);
  AllocRegs(&ir);
  EXPECT_EQ(reload_a->RegAt(1), a);
  EXPECT_EQ(reload_b->RegAt(1), b);
  EXPECT_EQ(bb->insn_list().size(), 7u);
}

TEST_F(RegAllocSpillTest, PreservesRecoveryPointsAndSharedSlots) {
  const auto a = SpillSlot(), b = SpillSlot(), c = SpillSlot();
  Move(a, MachineRegs::kR8);
  auto* guarded = builder.Gen<MovqRegImm>(MachineRegs::kRCX, 7);
  guarded->set_recovery_pc(0x1000);
  auto* reload_a = Move(MachineRegs::kRAX, a);
  Move(b, MachineRegs::kR9);
  auto* reload_b = Move(MachineRegs::kRAX, b);
  Move(c, MachineRegs::kR8);
  auto* other = ir.NewBasicBlock();
  builder.Gen<Branch>(other);
  ir.AddEdge(bb, other);
  builder.StartBasicBlock(other);
  auto* reload_c = Move(MachineRegs::kRAX, c);
  auto* second_b = Move(MachineRegs::kRCX, b);
  builder.Gen<Jump>(kNullGuestAddr);
  AllocRegs(&ir);
  EXPECT_EQ(guarded->recovery_pc(), 0x1000u);
  EXPECT_EQ(reload_a->RegAt(1), a);
  EXPECT_EQ(reload_b->RegAt(1), b);
  EXPECT_EQ(reload_c->RegAt(1), c);
  EXPECT_EQ(second_b->RegAt(1), b);
}
}  // namespace
}  // namespace berberis::x86_64
