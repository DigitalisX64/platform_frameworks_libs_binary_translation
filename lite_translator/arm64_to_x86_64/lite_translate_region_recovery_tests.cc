// Fault recovery of lite-translated memory accesses: a faulting load or store
// must exit to its own guest instruction with every guest register modified
// before it flushed to ThreadState, and the recovery stubs must sit out of line
// so the fault-free path never jumps over them.

#include "gtest/gtest.h"

#include <ucontext.h>
#include <csignal>
#include <cstdint>
#include <cstring>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/mmap.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/test_utils/testing_run_generated_code.h"

namespace berberis {

namespace {

constexpr uint32_t kAddX1X1Imm1 = 0x91000421;  // add x1, x1, #1
constexpr uint32_t kAddX5X5Imm1 = 0x910004a5;  // add x5, x5, #1
constexpr uint32_t kLdrX2X0 = 0xf9400002;      // ldr x2, [x0]
constexpr uint32_t kLdrX4X3 = 0xf9400064;      // ldr x4, [x3]
constexpr uint32_t kStrX2X3 = 0xf9000062;      // str x2, [x3]

// Never mapped: the first page.
constexpr uint64_t kFaultingAddr = 0x10;

uintptr_t g_fault_rip;
uintptr_t g_recovery_rip;

// Does what the runtime's guest signal handler does for a fault inside
// generated code: continue at the access's recovery code.
void RecoverySegvHandler(int, siginfo_t*, void* raw_context) {
  auto* context = static_cast<ucontext_t*>(raw_context);
  g_fault_rip = context->uc_mcontext.gregs[REG_RIP];
  g_recovery_rip = GetDefaultCodePoolInstance()->FindRecoveryCode(g_fault_rip);
  if (g_recovery_rip == 0) {
    signal(SIGSEGV, SIG_DFL);
    return;
  }
  context->uc_mcontext.gregs[REG_RIP] = g_recovery_rip;
}

class Arm64LiteRecoveryTest : public ::testing::Test {
 protected:
  void SetUp() override {
    struct sigaction sa = {};
    sa.sa_sigaction = RecoverySegvHandler;
    sa.sa_flags = SA_SIGINFO;
    sigemptyset(&sa.sa_mask);
    ASSERT_EQ(sigaction(SIGSEGV, &sa, &old_sa_), 0);
  }

  void TearDown() override { sigaction(SIGSEGV, &old_sa_, nullptr); }

  template <size_t N>
  HostCode Translate(const uint32_t (&code)[N]) {
    GuestAddr start = ToGuestAddr(code);
    MachineCode machine_code;
    auto [success, stop_pc] = TryLiteTranslateRegion(
        start, &machine_code, LiteTranslateParams{.end_pc = start + N * 4, .allow_dispatch = false});
    EXPECT_TRUE(success);
    EXPECT_EQ(stop_pc, start + N * 4);
    return AsHostCode(GetDefaultCodePoolInstance()->Add(&machine_code));
  }

  void RunUntil(HostCode host_code, GuestAddr stop_pc) {
    g_fault_rip = 0;
    g_recovery_rip = 0;
    TestingRunGeneratedCode(&state_, host_code, stop_pc);
    EXPECT_EQ(state_.cpu.insn_addr, stop_pc);
  }

  ThreadState state_{};
  struct sigaction old_sa_ = {};
};

TEST_F(Arm64LiteRecoveryTest, FaultingLoadsExitWithModifiedRegistersFlushed) {
  static const uint32_t code[] = {kAddX1X1Imm1, kLdrX2X0, kAddX5X5Imm1, kLdrX4X3};
  HostCode host_code = Translate(code);
  alignas(8) static uint64_t cell = 0x1234'5678'9abc'def0ULL;

  // The first load faults: only x1 was modified before it.
  state_.cpu.x[0] = kFaultingAddr;
  state_.cpu.x[1] = 41;
  state_.cpu.x[2] = 2;
  state_.cpu.x[3] = ToGuestAddr(&cell);
  state_.cpu.x[5] = 5;
  RunUntil(host_code, ToGuestAddr(&code[1]));
  uintptr_t first_fault_rip = g_fault_rip;
  uintptr_t first_recovery_rip = g_recovery_rip;
  ASSERT_NE(first_recovery_rip, 0u);
  EXPECT_EQ(state_.cpu.x[1], 42u);
  EXPECT_EQ(state_.cpu.x[2], 2u);
  EXPECT_EQ(state_.cpu.x[5], 5u);

  // The second load faults: x1, x2 and x5 were modified before it.
  state_.cpu.x[0] = ToGuestAddr(&cell);
  state_.cpu.x[1] = 41;
  state_.cpu.x[3] = kFaultingAddr;
  state_.cpu.x[4] = 4;
  RunUntil(host_code, ToGuestAddr(&code[3]));
  uintptr_t second_fault_rip = g_fault_rip;
  ASSERT_NE(g_recovery_rip, 0u);
  EXPECT_EQ(state_.cpu.x[1], 42u);
  EXPECT_EQ(state_.cpu.x[2], cell);
  EXPECT_EQ(state_.cpu.x[4], 4u);
  EXPECT_EQ(state_.cpu.x[5], 6u);

  // Out of line: the first load's stub comes after the second load, so the
  // fault-free path runs from one access to the next without a jump.
  EXPECT_LT(first_fault_rip, second_fault_rip);
  EXPECT_GT(first_recovery_rip, second_fault_rip);
}

TEST_F(Arm64LiteRecoveryTest, RenamedAddressDerivedFromTaggedStackPointer) {
  alignas(16) uint64_t words[] = {123, 456};
  static const uint32_t code[] = {
      0x9100001f,  // mov sp, x0
      0xf94003e2,  // ldr x2, [sp]
      0x910023e1,  // add x1, sp, #8
      0xf9400023,  // ldr x3, [x1]
  };
  state_.cpu.x[0] = ToGuestAddr(words) | (0xabULL << 56);
  RunUntil(Translate(code), ToGuestAddr(code) + sizeof(code));
  ASSERT_EQ(g_recovery_rip, 0u);
  EXPECT_EQ(state_.cpu.sp, state_.cpu.x[0]);
  EXPECT_EQ(state_.cpu.x[1], state_.cpu.x[0] + 8);
  EXPECT_EQ(state_.cpu.x[2], 123u);
  EXPECT_EQ(state_.cpu.x[3], 456u);
}

TEST_F(Arm64LiteRecoveryTest, FaultingExclusivePairPreservesRenamedState) {
  static const uint32_t code[] = {
      0xd2800164,  // mov x4, #11
      0xd28002c5,  // mov x5, #22
      0xc87f0801,  // ldxp x1, x2, [x0]
  };
  HostCode host_code = Translate(code);
  state_.cpu.x[0] = kFaultingAddr;
  state_.cpu.x[1] = 101;
  state_.cpu.x[2] = 102;
  RunUntil(host_code, ToGuestAddr(&code[2]));
  ASSERT_NE(g_recovery_rip, 0u);
  EXPECT_EQ(state_.cpu.x[1], 101u);
  EXPECT_EQ(state_.cpu.x[2], 102u);
  EXPECT_EQ(state_.cpu.x[4], 11u);
  EXPECT_EQ(state_.cpu.x[5], 22u);
}

TEST_F(Arm64LiteRecoveryTest, FaultBeforeSecondWriteUsesEarlierRegisterHome) {
  static const uint32_t code[] = {kAddX1X1Imm1, kLdrX2X0, kAddX1X1Imm1};
  HostCode host_code = Translate(code);
  state_.cpu.x[0] = kFaultingAddr;
  state_.cpu.x[1] = 41;
  RunUntil(host_code, ToGuestAddr(&code[1]));
  ASSERT_NE(g_recovery_rip, 0u);
  EXPECT_EQ(state_.cpu.x[1], 42u);
}

TEST_F(Arm64LiteRecoveryTest, FaultingStoreExitsWithModifiedRegistersFlushed) {
  static const uint32_t code[] = {kAddX1X1Imm1, kStrX2X3};
  HostCode host_code = Translate(code);

  state_.cpu.x[1] = 41;
  state_.cpu.x[2] = 2;
  state_.cpu.x[3] = kFaultingAddr;
  RunUntil(host_code, ToGuestAddr(&code[1]));
  ASSERT_NE(g_recovery_rip, 0u);
  EXPECT_GT(g_recovery_rip, g_fault_rip);
  EXPECT_EQ(state_.cpu.x[1], 42u);
  EXPECT_EQ(state_.cpu.x[2], 2u);
}

TEST_F(Arm64LiteRecoveryTest, SimdAccessPreservesStateOnFault) {
  static constexpr uint32_t cases[][2] = {
      {kAddX1X1Imm1, 0x3d800002},  // str q2, [x0]
      {kAddX1X1Imm1, 0x7d400002},  // ldr h2, [x0]
      {kAddX1X1Imm1, 0x3c646802},  // ldr b2, [x0, x4]
      {kAddX1X1Imm1, 0xfc246802},  // str d2, [x0, x4]
  };
  for (const auto& code : cases) {
    SCOPED_TRACE(code[1]);
    HostCode host_code = Translate(code);
    state_.cpu.x[0] = kFaultingAddr;
    state_.cpu.x[1] = 41;
    state_.cpu.x[4] = 0;
    state_.cpu.v[2] = ~__uint128_t{0};
    RunUntil(host_code, ToGuestAddr(&code[1]));
    ASSERT_NE(g_recovery_rip, 0u);
    EXPECT_EQ(state_.cpu.x[1], 42u);
    EXPECT_EQ(state_.cpu.v[2], ~__uint128_t{0});
  }
}

TEST_F(Arm64LiteRecoveryTest, SimdAccessAcrossPagesFaultsBeforeWriteback) {
  ScopedMmap pages(2 * kPageSize);
  auto* guard = static_cast<uint8_t*>(pages.data()) + kPageSize;
  MprotectOrDie(guard, kPageSize, PROT_NONE);
  static constexpr uint32_t cases[][2] = {
      {kAddX1X1Imm1, 0xac810c02},  // stp q2, q3, [x0], #32
      {kAddX1X1Imm1, 0xacc10c02},  // ldp q2, q3, [x0], #32
      {kAddX1X1Imm1, 0x4c9fa002},  // st1 {v2.16b, v3.16b}, [x0], #32
      {kAddX1X1Imm1, 0x4cdfa002},  // ld1 {v2.16b, v3.16b}, [x0], #32
      {kAddX1X1Imm1, 0x4c9f8002},  // st2 {v2.16b, v3.16b}, [x0], #32
      {kAddX1X1Imm1, 0x4cdf8002},  // ld2 {v2.16b, v3.16b}, [x0], #32
  };
  for (const auto& code : cases) {
    SCOPED_TRACE(code[1]);
    HostCode host_code = Translate(code);
    const __uint128_t kV2Init = (__uint128_t{0x1111222233334444ULL} << 64) | 0x5555666677778888ULL;
    const __uint128_t kV3Init = (__uint128_t{0x9999aaaabbbbccccULL} << 64) | 0xddddeeeeffff0001ULL;
    // At offset 31, LD2 reads all even bytes before the last odd byte faults.
    for (int offset : {0, 16, 31}) {
      SCOPED_TRACE(offset);
      // A prior store may have left the initial vector values in the readable page.
      std::memset(guard - 32, 0xa5, 32);
      state_.cpu.x[0] = ToGuestAddr(guard - offset);
      state_.cpu.x[1] = 41;
      state_.cpu.v[2] = kV2Init;
      state_.cpu.v[3] = kV3Init;
      RunUntil(host_code, ToGuestAddr(&code[1]));
      ASSERT_NE(g_recovery_rip, 0u);
      EXPECT_EQ(state_.cpu.x[0], ToGuestAddr(guard - offset));
      EXPECT_EQ(state_.cpu.x[1], 42u);
      EXPECT_EQ(state_.cpu.v[2], kV2Init);
      EXPECT_EQ(state_.cpu.v[3], kV3Init);
    }
  }
}

TEST_F(Arm64LiteRecoveryTest, TaggedPairFaultsAtEitherAccessBeforeWriteback) {
  ScopedMmap pages(2 * kPageSize);
  auto* guard = static_cast<uint8_t*>(pages.data()) + kPageSize;
  MprotectOrDie(guard, kPageSize, PROT_NONE);
  const uint64_t tagged_guard = ToGuestAddr(guard) | 0xab00'0000'0000'0000ULL;
  static constexpr uint32_t kLdpPost = 0xa8c10c02;  // ldp x2, x3, [x0], #16
  static constexpr uint32_t kStpPost = 0xa8810c02;  // stp x2, x3, [x0], #16
  static constexpr uint32_t pairs[][2] = {{kAddX1X1Imm1, kLdpPost}, {kAddX1X1Imm1, kStpPost}};
  for (const auto& code : pairs) {
    SCOPED_TRACE(code[1]);
    HostCode host_code = Translate(code);
    state_.cpu.x[0] = tagged_guard;
    state_.cpu.x[1] = 41;
    state_.cpu.x[2] = 2;
    state_.cpu.x[3] = 3;
    RunUntil(host_code, ToGuestAddr(&code[1]));
    ASSERT_NE(g_recovery_rip, 0u);
    const uintptr_t first_fault = g_fault_rip;
    EXPECT_EQ(state_.cpu.x[0], tagged_guard);
    EXPECT_EQ(state_.cpu.x[1], 42u);
    EXPECT_EQ(state_.cpu.x[2], 2u);
    EXPECT_EQ(state_.cpu.x[3], 3u);

    // Only the second access faults. The first store stands, but neither
    // load destination nor the post-index update may have been committed.
    uint64_t cell = 99;
    std::memcpy(guard - sizeof(cell), &cell, sizeof(cell));
    state_.cpu.x[0] = tagged_guard - sizeof(cell);
    RunUntil(host_code, ToGuestAddr(&code[1]));
    ASSERT_NE(g_recovery_rip, 0u);
    EXPECT_EQ(state_.cpu.x[0], tagged_guard - sizeof(cell));
    EXPECT_EQ(state_.cpu.x[1], 43u);
    EXPECT_EQ(state_.cpu.x[2], 2u);
    EXPECT_EQ(state_.cpu.x[3], 3u);
    std::memcpy(&cell, guard - sizeof(cell), sizeof(cell));
    EXPECT_EQ(cell, code[1] == kStpPost ? 2u : 99u);

    // The two fault sites are adjacent: one MOV r64, [base] or its reverse
    // (REX, opcode, ModRM, optional SIB or disp8), no second TBI sequence.
    EXPECT_GT(g_fault_rip, first_fault);
    EXPECT_LE(g_fault_rip - first_fault, 4u);
  }
}

}  // namespace

}  // namespace berberis
