#include "Machine.h"
#include "PipeBarrierOpt.h"
#include <cassert>
#include <iostream>
#include <string>

using namespace a5;

static unsigned countBarAll(const MachineFunction& fn) {
  unsigned n = 0;
  for (const auto& inst : fn.body) {
    if (!inst.symbolic && inst.helper < 0 && inst.opcode == "BAR" &&
        inst.args.size() == 1 && !inst.args[0].virt && inst.args[0].value == 6)
      ++n;
  }
  return n;
}

static unsigned countBarPipe(const MachineFunction& fn, int64_t pipe) {
  unsigned n = 0;
  for (const auto& inst : fn.body) {
    if (!inst.symbolic && inst.helper < 0 && inst.opcode == "BAR" &&
        inst.args.size() == 1 && !inst.args[0].virt && inst.args[0].value == pipe)
      ++n;
  }
  return n;
}

static bool hasOpcode(const MachineFunction& fn, const std::string& op) {
  for (const auto& inst : fn.body) {
    if (inst.opcode == op) return true;
  }
  return false;
}

// 1. Elide redundant BAR.ALL when inFlight == 0 (entry, after BAR.ALL across LABEL, after P->S wait).
static void testElideRedundant() {
  MachineFunction fn;
  auto r0 = fn.temp();
  fn.emit("MOVI", {r0, 42});
  fn.emit("BAR", {6}); // entry: inFlight == 0 -> elide
  fn.emit("MOV_OUT_TO_L1_ALIGN_V2", {r0, r0, r0, r0});
  fn.emit("SET_FLAGI", {4, 0, 0});
  fn.emit("WAIT_FLAGI", {4, 0, 0});
  fn.emit("BAR", {6}); // MTE2 already drained to S -> elide
  fn.label(1);
  fn.emit("BAR", {6}); // still drained across label -> elide
  fn.emit("END");

  BarDowngradeStats st;
  downgradeBarAll(fn, &st);
  assert(st.barAllTotal == 3);
  assert(st.barAllElided == 3);
  assert(st.barAllKept == 0);
  assert(countBarAll(fn) == 0);
}

// 2. Single-pipe BAR.ALL -> BAR <P> (MTE3 and FIX) including transitive SET/WAIT chain.
static void testSinglePipeDowngrade() {
  MachineFunction fn;
  auto r0 = fn.temp();
  // Transitive chain: MTE2 -> V -> MTE3 -> BAR.ALL -> SET_INTRA_BLOCK(MTE3) -> BAR.ALL -> END
  fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {r0, r0, r0, r0});
  fn.emit("SET_FLAGI", {4, 1, 0});
  fn.emit("WAIT_FLAGI_V", {4, 0});
  fn.emit("PUSH_PB", {r0, 0, 0, 0}, 0);
  fn.emit("VF", {0});
  fn.emit("SET_FLAGI_V", {5, 0});
  fn.emit("WAIT_FLAGI", {1, 5, 0});
  fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {r0, r0, r0, r0});
  fn.emit("BAR", {6}); // in={MTE3}, out={MTE3} -> BAR 5 (BAR.MTE3)
  fn.emit("SET_INTRA_BLOCKI", {5, 12});
  fn.emit("BAR", {6}); // guards END with in={MTE3} -> KEEP BAR.ALL
  fn.emit("END");

  BarDowngradeStats st;
  downgradeBarAll(fn, &st);
  assert(st.barAllTotal == 2);
  assert(st.barAllToSinglePipe == 1);
  assert(st.barAllToScalarFlag == 1); // second BAR.ALL drains MTE3->S before END
  assert(countBarPipe(fn, 5) == 1);
  assert(countBarAll(fn) == 0);
  assert(countBarPipe(fn, 1) == 0); // never emit BAR.V

  // FIX -> BAR.ALL -> FIX -> BAR.ALL -> END
  MachineFunction fn2;
  auto r1 = fn2.temp();
  fn2.emit("FIX_L0C_TO_OUT", {r1, r1, r1, r1, 0});
  fn2.emit("BAR", {6}); // -> BAR 10 (BAR.F)
  fn2.emit("FIX_L0C_TO_OUT", {r1, r1, r1, r1, 0});
  fn2.emit("BAR", {6}); // guards END -> KEEP
  fn2.emit("END");

  BarDowngradeStats st2;
  downgradeBarAll(fn2, &st2);
  assert(st2.barAllToSinglePipe == 1);
  assert(st2.barAllKept == 1);
  assert(countBarPipe(fn2, 10) == 1);
}

// 3. Cross-pipe downgrade: BAR.ALL -> SET_FLAGI(P->Q) + WAIT_FLAGI(P->Q), respecting used flag IDs.
static void testCrossPipeFlagDowngrade() {
  MachineFunction fn;
  auto r0 = fn.temp();
  // Occupy flag ID 0 for MTE2->MTE1 (4->3)
  fn.emit("MOV_OUT_TO_L1_ALIGN_V2", {r0, r0, r0, r0});
  fn.emit("SET_FLAGI", {4, 3, 0});
  fn.emit("WAIT_FLAGI", {4, 3, 0});
  fn.emit("LOAD_L1_TO_L0A_2DV2", {r0, r0, r0, r0});
  fn.emit("BAR", {6}); // in={MTE1}, out={M} -> SET_FLAGI(3,2,0) + WAIT_FLAGI(3,2,0)
  fn.emit("MMAD", {r0, r0, r0, r0});
  fn.emit("BAR", {6}); // guards END -> KEEP
  fn.emit("END");

  BarDowngradeStats st;
  downgradeBarAll(fn, &st);
  assert(st.barAllToPipeFlag == 1);
  assert(st.barAllToScalarFlag == 1); // second BAR.ALL drains M->S before END
  assert(countBarAll(fn) == 0);
}

// 4. Scalar drain downgrade: MTE2 -> BAR.ALL -> WAIT_INTRA_BLOCK.S, and V -> BAR.ALL -> LD (never BAR.V!).
static void testScalarFlagDowngrade() {
  MachineFunction fn;
  auto r0 = fn.temp();
  fn.emit("MOV_OUT_TO_L1_MULTI_ND2NZ", {r0, r0, r0, r0});
  fn.emit("BAR", {6}); // in={MTE2}, out={kPipeSync} -> SET_FLAGI(4,0,0) + WAIT_FLAGI(4,0,0)
  fn.emit("WAIT_INTRA_BLOCKI", {0, 12});
  fn.emit("END");

  BarDowngradeStats st;
  downgradeBarAll(fn, &st);
  assert(st.barAllToScalarFlag == 1);
  assert(countBarAll(fn) == 0);

  // V -> BAR.ALL -> LD: MUST NOT emit BAR 1 (BAR.V); must emit SET_FLAGI_V(0,id)+WAIT_FLAGI(1,0,id).
  MachineFunction fnV;
  auto r1 = fnV.temp();
  fnV.emit("PUSH_PB", {r1, 0, 0, 0}, 0);
  fnV.emit("VF", {0});
  fnV.emit("BAR", {6});
  fnV.emit("LD", {r1, r1, r1, 0});
  fnV.emit("END");

  BarDowngradeStats stV;
  downgradeBarAll(fnV, &stV);
  assert(countBarPipe(fnV, 1) == 0);
  assert(stV.barAllToScalarFlag == 1);
  assert(hasOpcode(fnV, "SET_FLAGI_V"));
  assert(hasOpcode(fnV, "WAIT_FLAGI"));
  assert(countBarAll(fnV) == 0);
}

// 5. Double BAR.ALL interaction: MTE3 -> BAR.ALL #1 -> BAR.ALL #2 -> MTE2 -> BAR.ALL -> END.
//    #2 is elided in Phase 1; #1 is downgraded to MTE3->MTE2 in Phase 2. NEVER both elided!
static void testDoubleBarAllSafety() {
  MachineFunction fn;
  auto r0 = fn.temp();
  fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {r0, r0, r0, r0});
  fn.emit("BAR", {6}); // #1
  fn.emit("BAR", {6}); // #2
  fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {r0, r0, r0, r0});
  fn.emit("BAR", {6}); // #3 guards END
  fn.emit("END");

  BarDowngradeStats st;
  downgradeBarAll(fn, &st);
  assert(st.barAllElided == 1);
  assert(st.barAllToPipeFlag == 1);
  assert(st.barAllToScalarFlag == 1); // #3 drains MTE2->S before END
  assert(countBarAll(fn) == 0);
}

// 6. Negative safety tests: MUST KEEP BAR.ALL!
static void testSafetyMustKeep() {
  // 6a. Two concurrent in-flight pipes (MTE2 + MTE3)
  {
    MachineFunction fn;
    auto r0 = fn.temp();
    fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {r0, r0, r0, r0});
    fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {r0, r0, r0, r0});
    fn.emit("BAR", {6});
    fn.emit("WAIT_INTRA_BLOCKI", {0, 12});
    fn.emit("END");
    BarDowngradeStats st;
    downgradeBarAll(fn, &st);
    assert(st.barAllKept == 1);
    assert(countBarAll(fn) == 1);
  }
  // 6b. CFG diamond with MTE2 on left branch and MTE3 on right branch
  {
    MachineFunction fn;
    auto r0 = fn.temp();
    fn.jump(1, true);
    fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {r0, r0, r0, r0});
    fn.jump(2, false);
    fn.label(1);
    fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {r0, r0, r0, r0});
    fn.label(2);
    fn.emit("BAR", {6}); // join inFlight = {MTE2, MTE3} -> MUST KEEP
    fn.emit("WAIT_INTRA_BLOCKI", {0, 12});
    fn.emit("END");
    BarDowngradeStats st;
    downgradeBarAll(fn, &st);
    assert(st.barAllKept == 1);
    assert(countBarAll(fn) == 1);
  }
  // 6c. Guarding ST_DEV / LD_DEV / DCCI (before or after)
  for (const char* devOp : {"ST_DEV", "LD_DEV", "DCCI"}) {
    MachineFunction fn;
    auto r0 = fn.temp();
    fn.emit("BAR", {6}); // right before DEV -> MUST KEEP
    fn.emit(devOp, {r0, r0, r0, r0});
    fn.emit("BAR", {6}); // right after DEV -> MUST KEEP
    fn.emit("END");
    BarDowngradeStats st;
    downgradeBarAll(fn, &st);
    assert(st.barAllKept == 2);
    assert(countBarAll(fn) == 2);
  }
  // 6d. Scalar store ST before BAR.ALL -> MUST KEEP
  {
    MachineFunction fn;
    auto r0 = fn.temp();
    fn.emit("ST", {r0, r0, r0, 0});
    fn.emit("BAR", {6});
    fn.emit("WAIT_INTRA_BLOCKI", {0, 12});
    fn.emit("END");
    BarDowngradeStats st;
    downgradeBarAll(fn, &st);
    assert(st.barAllKept == 1);
    assert(countBarAll(fn) == 1);
  }
  // 6e. SET_INTRA_BLOCK.S after BAR.ALL with inFlight != 0:
  //     MUST NOT downgrade to BAR <P> (must drain to PIPE_S via P->S flag or keep BAR.ALL).
  {
    MachineFunction fn;
    auto r0 = fn.temp();
    fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {r0, r0, r0, r0});
    fn.emit("BAR", {6});
    fn.emit("SET_INTRA_BLOCKI", {0, 12});
    fn.emit("END");
    BarDowngradeStats st;
    downgradeBarAll(fn, &st);
    assert(countBarPipe(fn, 5) == 0); // NEVER downgrade to intra-pipe BAR.MTE3
    assert(st.barAllToScalarFlag == 1 || st.barAllKept == 1);
  }
  // 6f. Dynamic register-based SET_FLAG occupies all flag IDs -> MUST KEEP
  {
    MachineFunction fn;
    auto r0 = fn.temp();
    fn.emit("MOV_OUT_TO_L1_ALIGN_V2", {r0, r0, r0, r0});
    fn.emit("SET_FLAG", {4, 0, r0}); // marks all 4->0 IDs used
    fn.emit("BAR", {6});
    fn.emit("WAIT_INTRA_BLOCKI", {0, 12});
    fn.emit("END");
    BarDowngradeStats st;
    downgradeBarAll(fn, &st);
    assert(st.barAllKept == 1);
    assert(countBarAll(fn) == 1);
  }
}

// 7. --opt-narrow-mte3-bar Phase 3: narrow MTE3-only BAR.ALL before
//    SET_INTRA_BLOCK.MTE3 / SET_CROSS_CORE.MTE3 / BAR.MTE3, and elide duplicate
//    BAR.MTE3 after BAR.ALL (strictly opt-in!).
static void testNarrowMte3Bar() {
  // 7a. MOV_UB_TO_OUT_ALIGN_V2 -> BAR.ALL -> SET_INTRA_BLOCK.MTE3 -> VF
  {
    MachineFunction fn;
    auto r0 = fn.temp(), r1 = fn.temp();
    fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {r0, r0, r0, r0});
    fn.emit("SET_FLAG", {5, 0, r1}); // occupy all MTE3->S IDs so Rule 4 cannot fire
    fn.emit("BAR", {6});
    fn.emit("MOVI", {r1, 12});
    fn.emit("SET_INTRA_BLOCK", {5, r1});
    fn.emit("VF", {0});
    fn.emit("END");
    // Default (narrowMte3Bar=false): must keep BAR.ALL.
    MachineFunction fnDefault = fn;
    BarDowngradeStats stDef;
    downgradeBarAll(fnDefault, &stDef, false);
    assert(countBarAll(fnDefault) == 1);
    assert(countBarPipe(fnDefault, 5) == 0);
    // Opt-in (narrowMte3Bar=true): downgrades BAR.ALL -> BAR.MTE3.
    BarDowngradeStats stOpt;
    downgradeBarAll(fn, &stOpt, true);
    assert(countBarAll(fn) == 0);
    assert(countBarPipe(fn, 5) == 1);
  }
  // 7b. MOV_UB_TO_OUT_ALIGN_V2 -> BAR.ALL -> BAR.MTE3 -> VF
  {
    MachineFunction fn;
    auto r0 = fn.temp(), r1 = fn.temp();
    fn.emit("MOV_UB_TO_OUT_ALIGN_V2", {r0, r0, r0, r0});
    fn.emit("SET_FLAG", {5, 0, r1});
    fn.emit("BAR", {6});
    fn.emit("BAR", {5});
    fn.emit("VF", {0});
    fn.emit("END");
    BarDowngradeStats stOpt;
    downgradeBarAll(fn, &stOpt, true);
    assert(countBarAll(fn) == 0);
    assert(countBarPipe(fn, 5) == 1); // BAR.ALL -> BAR.MTE3 and duplicate BAR.MTE3 elided!
  }
}

int main() {
  testElideRedundant();
  testSinglePipeDowngrade();
  testCrossPipeFlagDowngrade();
  testScalarFlagDowngrade();
  testDoubleBarAllSafety();
  testSafetyMustKeep();
  testNarrowMte3Bar();
  std::cout << "PipeBarrierOptTest: ALL PASS\n";
  return 0;
}
