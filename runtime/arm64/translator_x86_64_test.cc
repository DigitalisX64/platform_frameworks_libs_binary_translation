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

#include "gtest/gtest.h"

#include <fcntl.h>
#include <unistd.h>
#include <xmmintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <thread>
#include <tuple>

#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_guest_exec_region.h"
#include "berberis/test_utils/testing_run_generated_code.h"
#include "berberis/test_utils/translation_test.h"

namespace berberis {

// runtime/arm64/translator_x86_64.cc defines these in namespace berberis with
// external linkage ("Exported for testing only") but has no companion header
// (unlike runtime/riscv64/translator_x86_64.h). Forward-declare them here with
// the exact signatures so the linker resolves them against libberberis_runtime_arm64.
std::tuple<bool, HostCodePiece, size_t, GuestCodeEntry::Kind> TryLiteTranslateAndInstallRegion(
    GuestAddr pc,
    LiteTranslateParams params = LiteTranslateParams());
std::tuple<bool, HostCodePiece, size_t, GuestCodeEntry::Kind> HeavyOptimizeAndInstallRegion(
    GuestAddr pc);

namespace {

class Arm64RuntimeTranslator : public TranslationTest {};

// A branch around ISB must not let the optimizer link its fall-through back
// into the same region. Stop at the dispatch and inspect the state there.
TEST_F(Arm64RuntimeTranslator, IsbEndsRegionEvenAtForwardTarget) {
  // Pad to the runtime's default 20-instruction gear-up threshold.
  uint32_t code[22];
  std::fill_n(code, 17, 0xd503201fu);
  code[17] = 0xf100041f;  // cmp x0, #1
  code[18] = 0x54000041;  // b.ne next
  code[19] = 0xd5033fdf;  // isb
  code[20] = 0xd2800004;  // next: mov x4, #0
  code[21] = 0xd65f03c0;  // ret
  const GuestAddr pc = ToGuestAddr(code);
  const GuestAddr next = ToGuestAddr(&code[20]);
  ScopedGuestExecRegion exec(pc, sizeof(code));
  for (bool heavy : {false, true}) {
    SCOPED_TRACE(heavy);
    auto [ok, piece, size, kind] = heavy ? HeavyOptimizeAndInstallRegion(pc)
                                         : TryLiteTranslateAndInstallRegion(pc);
    ASSERT_TRUE(ok);
    EXPECT_EQ(size, next - pc);
    ThreadState state{};
    state.cpu.insn_addr = pc;
    state.cpu.x[0] = 1;
    state.cpu.x[4] = 7;
    state.cpu.x[30] = next;
    TestingRunGeneratedCode(&state, AsHostCode(piece.code), next);
    EXPECT_EQ(state.cpu.insn_addr, next);
    EXPECT_EQ(state.cpu.x[4], 7u);
    EXPECT_NE(state.cpu.flags & CPUState::kFlagZero, 0);
  }
}

// Keep the host entry that a reader has already fetched when the writer
// changes the code. Re-entering at the guest PC would look up a new entry,
// missing the bug whenever the writer finishes before the reader starts.
TEST_F(Arm64RuntimeTranslator, IsbSeesCodePublishedByAnotherThread) {
  // Pad the region before LDAR to reach the heavy tier's minimum size.
  alignas(128) static uint32_t reader[33];
  std::fill_n(reader, 16, 0xd503201fu);
  reader[16] = 0x88dffc03;  // ldar w3, [x0]
  reader[17] = 0x7100047f;  // cmp w3, #1
  reader[18] = 0x540001c1;  // b.ne done
  reader[19] = 0xd5033fdf;  // isb
  reader[21] = 0x1400000b;  // b done (reader[32], outside the invalidated line)
  alignas(64) static const uint32_t writer[] = {
      0xb9000041,  // str w1, [x2]
      0xd50b7b22,  // dc cvau, x2
      0xd5033b9f,  // dsb ish
      0xd50b7522,  // ic ivau, x2
      0xd5033b9f,  // dsb ish
      0x889ffc03,  // stlr w3, [x0]
      0x14000001,  // b .+4
      0xd503201f,  // stop
  };
  const GuestAddr pc = ToGuestAddr(reader);
  const GuestAddr target = ToGuestAddr(&reader[20]);
  const GuestAddr done = ToGuestAddr(&reader[32]);
  const GuestAddr published = ToGuestAddr(&writer[7]);
  ScopedGuestExecRegion read_region(pc, sizeof(reader));
  ScopedGuestExecRegion write_region(ToGuestAddr(writer), sizeof(writer));
  auto* cache = TranslationCache::GetInstance();
  auto* state = GetCurrentGuestThread()->state();
  for (bool heavy : {false, true}) {
    SCOPED_TRACE(heavy);
    reader[20] = 0x52800004;
    cache->InvalidateGuestRange(pc, done + 4);
    auto [ok, piece, size, kind] = heavy ? HeavyOptimizeAndInstallRegion(pc)
                                         : TryLiteTranslateAndInstallRegion(pc);
    ASSERT_TRUE(ok);
    EXPECT_EQ(size, target - pc);
    ASSERT_TRUE(cache->SetStop(done));
    ASSERT_TRUE(cache->SetStop(published));
    // The writer must invalidate an existing translation of the target.
    state->cpu.insn_addr = target;
    state->cpu.x[4] = 42;
    ExecuteGuest(state);
    EXPECT_EQ(state->cpu.x[4], 0u);
    EXPECT_NE(cache->GetHostCodePtr(target)->load(), kEntryNotTranslated);
    EXPECT_NE(cache->GetHostCodePtr(target)->load(), kEntryInterpret);
    for (uint32_t i = 1; i <= 16; ++i) {
      uint32_t ready = 0;
      std::thread publisher([&] {
        auto* other = GetCurrentGuestThread()->state();
        other->cpu.insn_addr = ToGuestAddr(writer);
        other->cpu.x[0] = ToGuestAddr(&ready);
        other->cpu.x[1] = 0x52800004 | (i << 5);  // mov w4, #i
        other->cpu.x[2] = target;
        other->cpu.x[3] = 1;
        ExecuteGuest(other);
      });
      auto run = [&] {
        state->cpu.insn_addr = pc;
        state->cpu.x[0] = ToGuestAddr(&ready);
        berberis_RunGeneratedCode(state, AsHostCode(piece.code));
        ExecuteGuest(state);
      };
      run();
      publisher.join();
      // If the first LDAR preceded publication, retry the same entry once.
      if (state->cpu.x[3] == 0) run();
      EXPECT_EQ(state->cpu.x[3], 1u);
      EXPECT_EQ(state->cpu.x[4], i);
    }
    cache->TestingClearStop(published);
    cache->TestingClearStop(done);
  }
}

// A region the lite translator fully handles installs a kLiteTranslated entry.
TEST_F(Arm64RuntimeTranslator, LiteTranslateSupportedRegion) {
  static const uint32_t code[] = {
      0x8b020023,  // add x3, x1, x2
      0x14000001,  // b .+4  (unconditional branch ends the region)
  };
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      TryLiteTranslateAndInstallRegion(ToGuestAddr(code));

  EXPECT_TRUE(success);
  EXPECT_NE(host_code_piece.code, kNullHostCodeAddr);
  EXPECT_GT(host_code_piece.size, 0U);
  EXPECT_EQ(guest_size, 8U);
  EXPECT_EQ(kind, GuestCodeEntry::Kind::kLiteTranslated);
}

// A region whose very first instruction the lite translator cannot handle (BRK
// is delivered by the interpreter, which raises the synchronous SIGTRAP) fails
// to translate at all — nothing to install. Mirrors the riscv64 `ecall` case.
TEST_F(Arm64RuntimeTranslator, LiteTranslateUnsupportedRegion) {
  static const uint32_t code[] = {
      0xd4200000,  // brk #0
  };
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      TryLiteTranslateAndInstallRegion(ToGuestAddr(code));

  EXPECT_FALSE(success);
}

// A supported prefix followed by an unsupported instruction installs the prefix
// only: the region is truncated at the bail point (here, after the single ADD).
TEST_F(Arm64RuntimeTranslator, LiteTranslatePartiallySupportedRegion) {
  static const uint32_t code[] = {
      0x8b020023,  // add x3, x1, x2
      0xd4200000,  // brk #0  (interpreter-only, bails the lite translator)
  };
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      TryLiteTranslateAndInstallRegion(ToGuestAddr(code));

  EXPECT_TRUE(success);
  EXPECT_NE(host_code_piece.code, kNullHostCodeAddr);
  EXPECT_GT(host_code_piece.size, 0U);
  EXPECT_EQ(guest_size, 4U);
  EXPECT_EQ(kind, GuestCodeEntry::Kind::kLiteTranslated);
}

// The heavy optimizer bails on BRK exactly like the lite tier; with no prefix
// translated and no in-region back-edge, the install wrapper reports failure so
// the runtime re-lite-translates (and ultimately interprets) the region.
TEST_F(Arm64RuntimeTranslator, HeavyOptimizeUnsupportedRegion) {
  static const uint32_t code[] = {
      0xd4200000,  // brk #0
  };
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      HeavyOptimizeAndInstallRegion(ToGuestAddr(code));

  EXPECT_FALSE(success);
  EXPECT_EQ(guest_size, 0U);
}

// A region the heavy optimizer fully translates but that is smaller than the
// gear-up threshold (GetGearUpMinInsns, default 20) is declined: gearing up a
// tiny region cannot recoup the optimizing tier's codegen overhead, so the
// wrapper returns failure and the runtime keeps the lite region. This exercises
// runtime/arm64/translator_x86_64.cc's gear-up policy, which riscv64 lacks.
TEST_F(Arm64RuntimeTranslator, HeavyOptimizeDeclinesSmallSupportedRegion) {
  static const uint32_t code[] = {
      0xd2800220,  // movz x0, #0x11
      0xd2800441,  // movz x1, #0x22
      0xd65f03c0,  // ret  (indirect branch: definitively ends the region)
  };
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      HeavyOptimizeAndInstallRegion(ToGuestAddr(code));

  // Fully heavy-translatable, but 3 < 20 instructions -> gear-up declined.
  EXPECT_FALSE(success);
}

// A region above the gear-up threshold that the heavy optimizer fully translates
// installs a kHeavyOptimized entry.
TEST_F(Arm64RuntimeTranslator, HeavyOptimizeLargeSupportedRegion) {
  static const uint32_t code[] = {
      0x91000400, 0x91000400, 0x91000400, 0x91000400, 0x91000400,  // add x0, x0, #1
      0x91000400, 0x91000400, 0x91000400, 0x91000400, 0x91000400,  // (x24)
      0x91000400, 0x91000400, 0x91000400, 0x91000400, 0x91000400,
      0x91000400, 0x91000400, 0x91000400, 0x91000400, 0x91000400,
      0x91000400, 0x91000400, 0x91000400, 0x91000400,
      0xd65f03c0,  // ret  (indirect branch: definitively ends the region)
  };
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      HeavyOptimizeAndInstallRegion(ToGuestAddr(code));

  EXPECT_TRUE(success);
  EXPECT_NE(host_code_piece.code, kNullHostCodeAddr);
  EXPECT_GT(host_code_piece.size, 0U);
  EXPECT_EQ(guest_size, sizeof(code));
  EXPECT_EQ(kind, GuestCodeEntry::Kind::kHeavyOptimized);
}

// Runs the installed region at `code` until it dispatches to `stop_pc`. The
// caller supplies a ThreadState with a guest thread attached: RunGuestSyscall
// disables pending signals on it around the host syscall.
void RunInstalledRegionWithSyscall(ThreadState* state,
                                   HostCodePiece piece,
                                   GuestAddr code,
                                   GuestAddr stop_pc) {
  // The translation cache is process-global; clear this window so SetStop
  // installs cleanly even if an earlier test left an entry at stop_pc.
  TranslationCache::GetInstance()->InvalidateGuestRange(code, stop_pc + 4);
  state->cpu.insn_addr = code;
  TestingRunGeneratedCode(state, AsHostCode(piece.code), stop_pc);
}

// A hot region that ends in SVC gears up. The heavy optimizer lowers SVC as a
// syscall region exit (store insn_addr, call RunGuestSyscall, direct-dispatch to
// pc+4 -- the sequence the lite tier ends its region with) rather than bailing,
// which sent every such region back to the lite tier. Running the installed code
// checks what the syscall saw: the length and the syscall number are computed
// inside the region, so write(2) only writes the whole message if X2 and X8
// reached ThreadState before the call.
TEST_F(Arm64RuntimeTranslator, HeavyOptimizeRegionEndingInSvc) {
  // clang-format off
  static const uint32_t code[] = {
      0x91000442, 0x91000442, 0x91000442, 0x91000442, 0x91000442,  // add x2, x2, #1
      0x91000442, 0x91000442, 0x91000442, 0x91000442, 0x91000442,  // (x10)
      0x91000463, 0x91000463, 0x91000463, 0x91000463, 0x91000463,  // add x3, x3, #1
      0x91000463, 0x91000463, 0x91000463, 0x91000463, 0x91000463,  // (x10)
      0xd2800808,  // movz x8, #64  (__NR_write)
      0xd4000001,  // svc #0
  };
  // clang-format on
  const char message[] = "digitalis";  // 10 bytes with the NUL, one per add
  static_assert(sizeof(message) == 10);
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      HeavyOptimizeAndInstallRegion(ToGuestAddr(code));

  ASSERT_TRUE(success);
  EXPECT_EQ(guest_size, sizeof(code));
  EXPECT_EQ(kind, GuestCodeEntry::Kind::kHeavyOptimized);

  ThreadState state{};
  std::unique_ptr<GuestThread, decltype(&GuestThread::Destroy)> guest_thread(
      GuestThread::CreateForTest(&state), GuestThread::Destroy);
  ASSERT_NE(guest_thread, nullptr);
  state.thread = guest_thread.get();
  // Non-blocking, so a region that never reaches the syscall fails the read
  // below instead of hanging the test.
  int pipefd[2];
  ASSERT_EQ(0, pipe2(pipefd, O_NONBLOCK));
  state.cpu.x[0] = static_cast<uint64_t>(pipefd[1]);
  state.cpu.x[1] = reinterpret_cast<uint64_t>(message);
  // A stale X8 in memory would make this getppid instead of write.
  state.cpu.x[8] = 173;

  GuestAddr stop_pc = ToGuestAddr(code) + sizeof(code);
  RunInstalledRegionWithSyscall(&state, host_code_piece, ToGuestAddr(code), stop_pc);

  EXPECT_EQ(state.cpu.insn_addr, stop_pc);     // resumed right after the SVC
  EXPECT_EQ(state.cpu.x[0], sizeof(message));  // write(2) result
  EXPECT_EQ(state.cpu.x[2], sizeof(message));
  EXPECT_EQ(state.cpu.x[3], 10u);
  EXPECT_EQ(state.cpu.x[8], 64u);
  char buf[sizeof(message)] = {};
  EXPECT_EQ(read(pipefd[0], buf, sizeof(buf)), static_cast<ssize_t>(sizeof(message)));
  EXPECT_EQ(memcmp(buf, message, sizeof(message)), 0);
  close(pipefd[0]);
  close(pipefd[1]);
}

// The same exit taken out of an in-region loop. RemoveLoopGuestContextAccesses
// keeps the loop's guest registers in host registers and stores them back on the
// loop-exit edge; that store has to land before the syscall exit, or write(2)
// sees the pre-loop X2 of 0 and writes nothing.
TEST_F(Arm64RuntimeTranslator, HeavyOptimizeLoopExitingIntoSvc) {
  // clang-format off
  static const uint32_t code[] = {
      0xd2800149,  // movz x9, #10
      // loop:
      0x91000442,  // add x2, x2, #1
      0x91000463, 0x91000463, 0x91000463, 0x91000463, 0x91000463,  // add x3, x3, #1
      0x91000463, 0x91000463, 0x91000463, 0x91000463, 0x91000463,  // (x15)
      0x91000463, 0x91000463, 0x91000463, 0x91000463, 0x91000463,
      0xf1000529,  // subs x9, x9, #1
      0x54fffde1,  // b.ne loop  (-68: back to the add x2)
      0xd2800808,  // movz x8, #64  (__NR_write)
      0xd4000001,  // svc #0
  };
  // clang-format on
  const char message[] = "digitalis";
  static_assert(sizeof(message) == 10);
  ScopedGuestExecRegion exec_region(ToGuestAddr(code), sizeof(code));

  auto [success, host_code_piece, guest_size, kind] =
      HeavyOptimizeAndInstallRegion(ToGuestAddr(code));

  ASSERT_TRUE(success);
  EXPECT_EQ(guest_size, sizeof(code));
  EXPECT_EQ(kind, GuestCodeEntry::Kind::kHeavyOptimized);

  ThreadState state{};
  std::unique_ptr<GuestThread, decltype(&GuestThread::Destroy)> guest_thread(
      GuestThread::CreateForTest(&state), GuestThread::Destroy);
  ASSERT_NE(guest_thread, nullptr);
  state.thread = guest_thread.get();
  int pipefd[2];
  ASSERT_EQ(0, pipe2(pipefd, O_NONBLOCK));
  state.cpu.x[0] = static_cast<uint64_t>(pipefd[1]);
  state.cpu.x[1] = reinterpret_cast<uint64_t>(message);

  GuestAddr stop_pc = ToGuestAddr(code) + sizeof(code);
  RunInstalledRegionWithSyscall(&state, host_code_piece, ToGuestAddr(code), stop_pc);

  EXPECT_EQ(state.cpu.insn_addr, stop_pc);
  EXPECT_EQ(state.cpu.x[0], sizeof(message));
  EXPECT_EQ(state.cpu.x[2], 10u);
  EXPECT_EQ(state.cpu.x[3], 150u);
  EXPECT_EQ(state.cpu.x[9], 0u);
  char buf[sizeof(message)] = {};
  EXPECT_EQ(read(pipefd[0], buf, sizeof(buf)), static_cast<ssize_t>(sizeof(message)));
  EXPECT_EQ(memcmp(buf, message, sizeof(message)), 0);
  close(pipefd[0]);
  close(pipefd[1]);
}

TEST_F(Arm64RuntimeTranslator, FpRoundingAndExceptions) {
  auto check = [](uint32_t insn, uint64_t input, uint64_t expected, uint32_t exceptions) {
    SCOPED_TRACE(insn);
    // Reach the heavy tier's default minimum region size.
    uint32_t code[21];
    code[0] = insn;
    std::fill_n(code + 1, 18, 0xd503201fu);
    code[19] = 0xd65f03c0;  // ret
    code[20] = 0xd503201f;  // stop
    const GuestAddr pc = ToGuestAddr(code);
    ScopedGuestExecRegion exec(pc, sizeof(code));
    for (int tier : {0, 1, 2}) {
      SCOPED_TRACE(tier);
      ThreadState state{};
      state.cpu.insn_addr = pc;
      state.cpu.v[1] = (static_cast<__uint128_t>(0x7f8000017f800001ULL) << 64) | input;
      state.cpu.cached_fpcr = 1u << 22;  // round toward positive infinity
      HostCode entry = nullptr;
      if (tier != 0) {
        auto [ok, piece, size, kind] = tier == 1 ? TryLiteTranslateAndInstallRegion(pc)
                                                 : HeavyOptimizeAndInstallRegion(pc);
        ASSERT_TRUE(ok);
        ASSERT_EQ(size, 80u);
        state.cpu.x[30] = ToGuestAddr(&code[20]);
        entry = AsHostCode(piece.code);
      }
      const auto saved = _mm_getcsr();
      _mm_setcsr(_MM_MASK_MASK | _MM_ROUND_UP);
      if (tier == 0) {
        InterpretInsn(&state);
      } else {
        TestingRunGeneratedCode(&state, entry, ToGuestAddr(&code[20]));
      }
      const auto flags = _mm_getcsr() & _MM_EXCEPT_MASK;
      _mm_setcsr(saved);
      EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[0]), expected);
      EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[0] >> 64), 0u);
      EXPECT_EQ(state.cpu.emulated_fpsr | (flags & 1u) | ((flags >> 1) & 0x1eu), exceptions);
    }
  };
  // Scalar 2.5 with an unused sNaN above it, and a pair of 2.5s.
  constexpr uint64_t kScalar = 0x7f80000140200000;
  constexpr uint64_t kPair = 0x4020000040200000;
  check(0x1e244020, kScalar, 0x40000000, 0);  // FRINTN
  check(0x1e264020, kScalar, 0x40400000, 0);  // FRINTA
  check(0x1e274020, kScalar, 0x40400000, 16);  // FRINTX
  check(0x1e27c020, kScalar, 0x40400000, 0);  // FRINTI
  check(0x2e218820, kPair, 0x4040000040400000, 0);  // FRINTA V
  check(0x2e219820, kPair, 0x4040000040400000, 16);  // FRINTX V
  check(0x2ea19820, kPair, 0x4040000040400000, 0);  // FRINTI V
  check(0x1e202028, 0x7fc00000, 0, 0);  // FCMP S1, #0.0 with qNaN
  check(0x1e202038, 0x7fc00000, 0, 1);  // FCMPE S1, #0.0 with qNaN
  check(0x1e202028, 0x7f800001, 0, 1);  // FCMP S1, #0.0 with sNaN
}

}  // namespace

}  // namespace berberis
