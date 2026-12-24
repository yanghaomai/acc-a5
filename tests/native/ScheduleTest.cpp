#include "Machine.h"
#include "Schedule.h"
#include <algorithm>
#include <array>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace a5;

namespace {

size_t findOpcode(const MachineFunction& fn, const std::string& op, size_t from = 0) {
  for (size_t i = from; i < fn.body.size(); ++i)
    if (fn.body[i].opcode == op) return i;
  return fn.body.size();
}

void require(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

// 1. Generalized scalar-wait overlap on Cube MTE2->MTE1 wait:
//    independent pure scalar ALU + read-only frame LD_IO hoist ahead of WAIT_FLAGI,
//    while SET_FLAGI stays before them and LOAD_L1_TO_L0A_2DV2 stays after WAIT_FLAGI.
void testScalarWaitOverlapCube() {
  MachineFunction fn;
  auto gm = fn.temp(), l1 = fn.temp(), d0 = fn.temp(), d1 = fn.temp();
  auto a0 = fn.temp(), a1 = fn.temp(), a2 = fn.temp(), arg = fn.temp();

  fn.emit("MOV_OUT_TO_L1_MULTI_ND2NZ", {l1, gm, d0, d1, 0});
  fn.emit("SET_FLAGI", {4, 3, 0});
  fn.emit("WAIT_FLAGI", {4, 3, 0});
  fn.emit("MOVI", {a0, 128});
  fn.emit("MOVK", {a0, 4, 1});
  fn.emit("LD_IO", {arg, 0, 16, 3});
  fn.body.back().frameArgument = true;
  fn.emit("SHLI", {a0, 2});
  fn.emit("ADD", {a1, a0, arg});
  fn.emit("MOVI", {a2, 64});
  fn.emit("LOAD_L1_TO_L0A_2DV2", {a0, a1, a2, d1, 0});

  std::vector<unsigned> regs = {1, 2, 3, 4, 5, 6, 7, 8};

  // With default options (overlapScalarWaits=false), WAIT_FLAGI stays at index 2.
  MachineFunction off = fn;
  schedule(off, regs, ScheduleOptions{});
  require(findOpcode(off, "WAIT_FLAGI") == 2,
          "WAIT_FLAGI moved when overlapScalarWaits=false");

  // With overlapScalarWaits=true, all 6 scalar/frame-load ops hoist ahead of WAIT_FLAGI.
  ScheduleOptions opts;
  opts.overlapScalarWaits = true;
  ScheduleStats stats;
  schedule(fn, regs, opts, &stats);

  size_t setIdx = findOpcode(fn, "SET_FLAGI");
  size_t waitIdx = findOpcode(fn, "WAIT_FLAGI");
  size_t loadIdx = findOpcode(fn, "LOAD_L1_TO_L0A_2DV2");
  size_t frameIdx = findOpcode(fn, "LD_IO");
  require(setIdx == 1, "SET_FLAGI must stay immediately after MTE2 op");
  require(waitIdx == 8, "expected all 6 independent scalar/frame-load ops hoisted ahead of WAIT_FLAGI");
  require(loadIdx == 9, "LOAD_L1_TO_L0A_2DV2 must remain after WAIT_FLAGI");
  require(frameIdx < waitIdx && frameIdx > setIdx, "frame LD_IO must hoist ahead of WAIT_FLAGI");
  require(stats.scalarWaitHoists == 6, "expected 6 scalarWaitHoists");
}

// 2. Generalized scalar-wait overlap on cross-core WAIT_FLAG_DEV / WAIT_INTRA_BLOCK:
//    respects register dependency on the wait's event-ID register.
void testScalarWaitOverlapDevAndCrossCore() {
  MachineFunction fn;
  auto ev = fn.temp(), indep = fn.temp(), clobber = fn.temp();

  fn.emit("MOVI", {ev, 2});
  fn.emit("SET_CROSS_CORE", {10, ev});
  fn.emit("WAIT_FLAG_DEV", {0, ev});
  fn.emit("MOVI", {indep, 42});
  fn.emit("ADDI", {indep, indep, 8});
  fn.emit("MOVI", {clobber, 99}); // shares physical reg with ev!
  fn.emit("WAIT_INTRA_BLOCK", {0, clobber});
  fn.emit("MOVI", {indep, 7});

  // Physical regs: ev=1, indep=2, clobber=1 (WAR hazard with WAIT_FLAG_DEV reading reg 1!).
  std::vector<unsigned> regs = {1, 2, 1};
  ScheduleOptions opts;
  opts.overlapScalarWaits = true;
  ScheduleStats stats;
  schedule(fn, regs, opts, &stats);

  size_t waitDev = findOpcode(fn, "WAIT_FLAG_DEV");
  size_t waitIntra = findOpcode(fn, "WAIT_INTRA_BLOCK");
  // All 3 indep ops (MOVI 42, ADDI 8, MOVI 7) hoist before WAIT_FLAG_DEV in order,
  // while clobber (reg 1) MUST stay after WAIT_FLAG_DEV!
  require(waitDev == 5, "expected 3 independent ops hoisted ahead of WAIT_FLAG_DEV");
  require(fn.body[waitDev + 1].opcode == "MOVI" && fn.body[waitDev + 1].args[1].value == 99,
          "clobber of WAIT_FLAG_DEV register must not hoist across WAIT_FLAG_DEV");
  require(waitIntra == fn.body.size() - 1,
          "WAIT_INTRA_BLOCK should remain last after clobber");
  require(stats.scalarWaitHoists >= 3, "expected >= 3 scalarWaitHoists");
}

// 3. Legality: mutable LD_IO, ST_IO, CMP, SEL, MOV_X2SPR, BAR, LABEL, JUMPI, PipeOp,
//    and PC-relative VF call groups must NEVER hoist ahead of WAIT_*.
void testScalarWaitLegalityNoUnsafeHoist() {
  for (int kind = 0; kind < 9; ++kind) {
    MachineFunction fn;
    auto r0 = fn.temp(), r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp();
    fn.emit("WAIT_FLAGI", {4, 3, 0});
    if (kind == 0) {
      fn.emit("LD_IO", {r0, 0, 16, 3}); // frameArgument == false (mutable!)
    } else if (kind == 1) {
      fn.emit("ST_IO", {r0, r1, 0, 3});
    } else if (kind == 2) {
      fn.emit("CMP", {r0, r1, 0, 3});
    } else if (kind == 3) {
      fn.emit("SEL", {r0, r1, r2});
    } else if (kind == 4) {
      fn.emit("MOV_X2SPR", {70, r0});
    } else if (kind == 5) {
      fn.emit("BAR", {6});
      fn.emit("MOVI", {r0, 5}); // must not cross BAR
    } else if (kind == 6) {
      fn.label(1);
      fn.emit("MOVI", {r0, 5}); // must not cross LABEL
    } else if (kind == 7) {
      fn.emit("MOV_SPR2X", {r0, 0}, 0); // helper >= 0 PC-relative call group
      fn.emit("ADDI", {r0, r0, 0});
      fn.emit("VF", {r0, 1});
    } else if (kind == 8) {
      fn.emit("LOAD_L1_TO_L0A_2DV2", {r0, r1, r2, r3, 0});
    }
    std::vector<unsigned> regs = {1, 2, 3, 4};
    ScheduleOptions opts;
    opts.overlapScalarWaits = true;
    schedule(fn, regs, opts);
    require(fn.body[0].opcode == "WAIT_FLAGI",
            "unsafe instruction hoisted ahead of WAIT_FLAGI");
  }
}

// 4. Early pipe signals & Cube pipe interleaving:
//    - Independent SET_FLAGI / SET_CROSS_CORE hoists ahead of unrelated scalar/pipe work.
//    - Long-latency frameArgument LD_IO and MTE2 prioritized ahead of short scalar work.
void testEarlyPipeSignalsAndCubeInterleaving() {
  // Case A: SET_FLAGI(MTE1->MTE2) after MMAD + scalar work hoists right after MTE1 load.
  {
    MachineFunction fn;
    auto r0 = fn.temp(), r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp();
    auto m0 = fn.temp(), m1 = fn.temp(), s0 = fn.temp(), s1 = fn.temp();

    fn.emit("LOAD_L1_TO_L0A_2DV2", {r0, r1, r2, r3, 0}); // MTE1
    fn.emit("MOVI", {s0, 10});
    fn.emit("ADDI", {s1, s0, 20});
    fn.emit("MMAD", {m0, m1, r2, r3, 0});                // M (independent of MTE1)
    fn.emit("SET_FLAGI", {3, 4, 0});                     // MTE1 -> MTE2 signal!

    std::vector<unsigned> regs = {1, 2, 3, 4, 5, 6, 7, 8};
    ScheduleOptions opts;
    opts.earlyPipeSignals = true;
    ScheduleStats stats;
    schedule(fn, regs, opts, &stats);

    size_t loadIdx = findOpcode(fn, "LOAD_L1_TO_L0A_2DV2");
    size_t setIdx = findOpcode(fn, "SET_FLAGI");
    size_t mmadIdx = findOpcode(fn, "MMAD");
    require(loadIdx < setIdx, "SET_FLAGI must stay after its producer MTE1 load");
    require(setIdx < mmadIdx || setIdx == loadIdx + 1,
            "SET_FLAGI should hoist immediately after MTE1 load");
    require(stats.earlySignalHoists >= 1, "expected earlySignalHoists >= 1");
  }

  // Case B: SET_CROSS_CORE(FIX, ev) hoists ahead of unrelated scalar tail work.
  {
    MachineFunction fn;
    auto f0 = fn.temp(), f1 = fn.temp(), f2 = fn.temp(), f3 = fn.temp();
    auto ev = fn.temp(), t0 = fn.temp(), t1 = fn.temp();

    fn.emit("FIX_L0C_TO_OUT", {f0, f1, f2, f3, 0}); // FIX (pipe 10)
    fn.emit("MOVI", {t0, 1});
    fn.emit("ADDI", {t0, t0, 2});
    fn.emit("ADDI", {t1, t0, 3});
    fn.emit("SET_CROSS_CORE", {10, ev});            // FIX -> cross-core wakeup

    std::vector<unsigned> regs = {1, 2, 3, 4, 5, 6, 7};
    ScheduleOptions opts;
    opts.earlyPipeSignals = true;
    ScheduleStats stats;
    schedule(fn, regs, opts, &stats);

    size_t fixIdx = findOpcode(fn, "FIX_L0C_TO_OUT");
    size_t ccIdx = findOpcode(fn, "SET_CROSS_CORE");
    require(fixIdx < ccIdx, "SET_CROSS_CORE must stay after FIX_L0C_TO_OUT");
    require(ccIdx == fixIdx + 1, "SET_CROSS_CORE should issue immediately after FIX_L0C_TO_OUT");
    require(stats.earlySignalHoists >= 1, "expected earlySignalHoists >= 1");
  }

  // Case C: Long-latency frameArgument LD_IO prioritized ahead of short independent scalar ALU.
  {
    MachineFunction fn;
    auto s0 = fn.temp(), s1 = fn.temp(), arg = fn.temp();

    fn.emit("MOVI", {s0, 1});
    fn.emit("ADDI", {s1, s0, 2});
    fn.emit("LD_IO", {arg, 0, 24, 3});
    fn.body.back().frameArgument = true;

    std::vector<unsigned> regs = {1, 2, 3};
    ScheduleOptions opts;
    opts.earlyPipeSignals = true;
    schedule(fn, regs, opts);

    require(fn.body[0].opcode == "LD_IO",
            "frameArgument LD_IO should be scheduled first to hide scalar load latency");
  }
}

// 5. Strict pipe/event legality:
//    - Never reorder MTE2 -> SET(MTE2,MTE1) -> WAIT(MTE2,MTE1) -> MTE1.
//    - Never reorder WAIT(M,MTE1,0) -> SET(M,MTE1,0) (event reuse anti-dependency).
//    - Never move SET_FLAG before the op defining its register event ID.
void testPipeAndSyncLegality() {
  // Chain: MTE2 -> SET -> WAIT -> MTE1
  {
    MachineFunction fn;
    auto r0 = fn.temp(), r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp();
    fn.emit("MOV_OUT_TO_L1_ALIGN_V2", {r0, r1, r2, r3});
    fn.emit("SET_FLAGI", {4, 3, 1});
    fn.emit("WAIT_FLAGI", {4, 3, 1});
    fn.emit("LOAD_L1_TO_L0A_2DV2", {r0, r1, r2, r3, 0});

    std::vector<unsigned> regs = {1, 2, 3, 4};
    ScheduleOptions opts{false, true, true};
    schedule(fn, regs, opts);
    require(fn.body[0].opcode == "MOV_OUT_TO_L1_ALIGN_V2" &&
            fn.body[1].opcode == "SET_FLAGI" &&
            fn.body[2].opcode == "WAIT_FLAGI" &&
            fn.body[3].opcode == "LOAD_L1_TO_L0A_2DV2",
            "MTE2->MTE1 sync chain was broken");
  }

  // Event-pair reuse anti-dependency: WAIT(2,3,0) before SET(2,3,0)
  {
    MachineFunction fn;
    auto r0 = fn.temp(), r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp();
    fn.emit("WAIT_FLAGI", {2, 3, 0});
    fn.emit("LOAD_L1_TO_L0A_2DV2", {r0, r1, r2, r3, 0});
    fn.emit("SET_FLAGI", {2, 3, 0});

    std::vector<unsigned> regs = {1, 2, 3, 4};
    ScheduleOptions opts{false, true, true};
    schedule(fn, regs, opts);
    require(findOpcode(fn, "WAIT_FLAGI") < findOpcode(fn, "SET_FLAGI"),
            "SET_FLAGI moved before WAIT_FLAGI on same (srcPipe, dstPipe) pair");
  }

  // Dynamic register event ID: SET_FLAG must stay after MOVI defining its event reg.
  {
    MachineFunction fn;
    auto ev = fn.temp(), r0 = fn.temp(), r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp();
    fn.emit("MMAD", {r0, r1, r2, r3, 0});
    fn.emit("MOVI", {ev, 1});
    fn.emit("SET_FLAG", {2, 10, ev});

    std::vector<unsigned> regs = {1, 2, 3, 4, 5};
    ScheduleOptions opts{false, true, true};
    schedule(fn, regs, opts);
    size_t movIdx = findOpcode(fn, "MOVI");
    size_t mmadIdx = findOpcode(fn, "MMAD");
    size_t setIdx = findOpcode(fn, "SET_FLAG");
    require(movIdx < setIdx && mmadIdx < setIdx,
            "SET_FLAG moved before its register producer or MMAD producer");
  }
}

// 6. Randomized equivalence & pipe/sync-FIFO preservation stress test.
struct Trace {
  std::array<uint64_t, 32> regs{};
  std::map<int, std::vector<std::vector<uint64_t>>> pipeFifos;
  std::map<std::pair<int, int>, std::vector<std::string>> syncPairs;
};

int opPipeId(const Instruction& ins) {
  if (ins.opcode == "MOV_OUT_TO_L1_ALIGN_V2") return 4;
  if (ins.opcode == "LOAD_L1_TO_L0A_2DV2") return 3;
  if (ins.opcode == "MMAD") return 2;
  if (ins.opcode == "FIX_L0C_TO_OUT") return 10;
  return -1;
}

Trace simulateCube(const MachineFunction& fn, const std::vector<unsigned>& regs) {
  Trace t;
  // Seed X0..X31 with deterministic initial values.
  for (unsigned r = 0; r < 32; ++r) t.regs[r] = 0x1000ULL + r * 17ULL;
  auto val = [&](Operand a) -> uint64_t {
    return a.virt ? t.regs[regs.at(a.value)] : uint64_t(a.value);
  };
  for (const auto& ins : fn.body) {
    const auto& op = ins.opcode;
    if (op == "BAR") continue;
    if (op == "MOVI") {
      t.regs[regs.at(ins.args[0].value)] = val(ins.args[1]);
    } else if (op == "MOVK") {
      auto& d = t.regs[regs.at(ins.args[0].value)];
      d = (d & 0xffffULL) | (val(ins.args[1]) << 16);
    } else if (op == "ADD") {
      t.regs[regs.at(ins.args[0].value)] = val(ins.args[1]) + val(ins.args[2]);
    } else if (op == "MUL") {
      t.regs[regs.at(ins.args[0].value)] = val(ins.args[1]) * val(ins.args[2]);
    } else if (op == "SHLI") {
      t.regs[regs.at(ins.args[0].value)] <<= (val(ins.args[1]) & 63);
    } else if (op == "LD_IO" && ins.frameArgument) {
      // Deterministic read-only frame memory value indexed by offset.
      uint64_t off = val(ins.args[2]);
      t.regs[regs.at(ins.args[0].value)] = 0xCAFE0000ULL + off * 13ULL;
    } else if (op == "SET_FLAGI") {
      int sp = int(ins.args[0].value), dp = int(ins.args[1].value);
      int id = int(ins.args[2].value);
      t.pipeFifos[sp].push_back({100ULL, uint64_t(dp), uint64_t(id)});
      t.syncPairs[{sp, dp}].push_back("S" + std::to_string(id));
    } else if (op == "WAIT_FLAGI") {
      int sp = int(ins.args[0].value), dp = int(ins.args[1].value);
      int id = int(ins.args[2].value);
      t.pipeFifos[dp].push_back({200ULL, uint64_t(sp), uint64_t(id)});
      t.syncPairs[{sp, dp}].push_back("W" + std::to_string(id));
    } else {
      int pid = opPipeId(ins);
      require(pid >= 0, "unexpected opcode in simulateCube");
      t.pipeFifos[pid].push_back({val(ins.args[0]), val(ins.args[1]),
                                  val(ins.args[2]), val(ins.args[3])});
    }
  }
  return t;
}

void testRandomizedCubeScheduleLegality() {
  std::mt19937 rng(0xB2310);
  ScheduleStats totalStats;
  unsigned changed = 0;

  for (unsigned trial = 0; trial < 256; ++trial) {
    MachineFunction fn;
    std::vector<Operand> pool;
    for (int r = 0; r < 10; ++r) pool.push_back(fn.temp());
    std::vector<unsigned> regs = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    for (int step = 0; step < 48; ++step) {
      if (step == 24) {
        fn.emit("BAR", {6});
        continue;
      }
      unsigned kind = rng() % 10;
      auto dst = pool[rng() % pool.size()];
      auto s1 = pool[rng() % pool.size()];
      auto s2 = pool[rng() % pool.size()];
      auto s3 = pool[rng() % pool.size()];
      if (kind < 2) {
        fn.emit("MOVI", {dst, int64_t(rng() % 1024)});
      } else if (kind == 2) {
        fn.emit("MOVK", {dst, int64_t(rng() % 1024), 1});
      } else if (kind == 3) {
        fn.emit("ADD", {dst, s1, s2});
      } else if (kind == 4) {
        fn.emit("MUL", {dst, s1, s2});
      } else if (kind == 5) {
        fn.emit("SHLI", {dst, int64_t(1 + (rng() % 4))});
      } else if (kind == 6) {
        fn.emit("LD_IO", {dst, 0, int64_t((rng() % 8) * 8), 3});
        fn.body.back().frameArgument = true;
      } else if (kind == 7) {
        static const char* pipeOps[] = {
          "MOV_OUT_TO_L1_ALIGN_V2", "LOAD_L1_TO_L0A_2DV2", "MMAD", "FIX_L0C_TO_OUT"
        };
        const char* pop = pipeOps[rng() % 4];
        if (std::string(pop) == "MOV_OUT_TO_L1_ALIGN_V2")
          fn.emit(pop, {dst, s1, s2, s3});
        else
          fn.emit(pop, {dst, s1, s2, s3, 0});
      } else if (kind == 8) {
        static const std::pair<int64_t, int64_t> pairs[] = {
          {4, 3}, {3, 2}, {2, 10}, {3, 4}, {2, 3}
        };
        auto [sp, dp] = pairs[rng() % 5];
        fn.emit("SET_FLAGI", {sp, dp, int64_t(rng() % 2)});
      } else {
        static const std::pair<int64_t, int64_t> pairs[] = {
          {4, 3}, {3, 2}, {2, 10}, {3, 4}, {2, 3}
        };
        auto [sp, dp] = pairs[rng() % 5];
        fn.emit("WAIT_FLAGI", {sp, dp, int64_t(rng() % 2)});
      }
    }

    auto before = fn.body;
    auto want = simulateCube(fn, regs);

    ScheduleOptions opts{false, true, true};
    schedule(fn, regs, opts, &totalStats);

    auto got = simulateCube(fn, regs);
    require(want.regs == got.regs, "randomized schedule altered scalar register state");
    require(want.pipeFifos == got.pipeFifos, "randomized schedule altered per-pipe FIFO order or operands");
    require(want.syncPairs == got.syncPairs, "randomized schedule altered sync pair order");
    require(fn.body[24].opcode == "BAR", "BAR barrier moved");

    bool diff = false;
    for (size_t i = 0; i < before.size(); ++i) {
      if (before[i].opcode != fn.body[i].opcode) { diff = true; break; }
    }
    changed += diff;
  }

  require(changed > 100, "expected randomized Cube scheduler to reschedule >100 trials");
  require(totalStats.scalarWaitHoists > 0, "expected scalarWaitHoists > 0");
  require(totalStats.earlySignalHoists > 0, "expected earlySignalHoists > 0");
  require(totalStats.pipeReorders > 0, "expected pipeReorders > 0");
  std::cout << "ScheduleTest passed (" << changed << "/256 random Cube blocks rescheduled, "
            << "scalarWaitHoists=" << totalStats.scalarWaitHoists
            << ", earlySignalHoists=" << totalStats.earlySignalHoists
            << ", pipeReorders=" << totalStats.pipeReorders << ")\n";
}

// Test 7: Pipe-aware BAR scheduling (--pipe-aware-bar):
// - Single-pipe BAR 2 (PIPE_M) allows MTE1/PureScalar/SetSync overlap while keeping MMAD ordered.
// - BAR 6 (PIPE_ALL) remains a hard region wall.
void testPipeAwareBar() {
  // 7a. BAR 2 allows MTE1 load + scalar setup after BAR 2 to overlap ahead of BAR 2,
  //     while keeping MMAD #1 < BAR 2 < MMAD #2 strictly ordered.
  {
    MachineFunction fn;
    auto r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp(), r4 = fn.temp();
    auto s1 = fn.temp(), s2 = fn.temp(), s3 = fn.temp(), s4 = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6, 7, 8};

    fn.emit("MMAD", {r1, r2, r3, r4, 0});
    fn.emit("BAR", {2}); // PIPE_M only
    fn.emit("MMAD", {r1, r2, r3, r4, 1});
    fn.emit("LOAD_L1_TO_L0A_2DV2", {s1, s2, s3, s4, 0}); // MTE1: independent of PIPE_M!
    fn.emit("MOVI", {s1, 99}); // writes s1 -> must stay AFTER LOAD_L1_TO_L0A_2DV2

    auto want = simulateCube(fn, regs);
    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true};
    ScheduleStats stats;
    schedule(fn, regs, opts, &stats);
    auto got = simulateCube(fn, regs);

    require(want.regs == got.regs, "pipeAwareBar altered scalar regs");
    require(want.pipeFifos == got.pipeFifos, "pipeAwareBar altered pipe FIFOs");

    // Verify MMAD #1 < BAR 2 < MMAD #2
    size_t mmad1 = 999, bar2 = 999, mmad2 = 999, mte1 = 999;
    for (size_t i = 0; i < fn.body.size(); ++i) {
      if (fn.body[i].opcode == "MMAD" && fn.body[i].args[4].value == 0) mmad1 = i;
      if (fn.body[i].opcode == "BAR") bar2 = i;
      if (fn.body[i].opcode == "MMAD" && fn.body[i].args[4].value == 1) mmad2 = i;
      if (fn.body[i].opcode == "LOAD_L1_TO_L0A_2DV2") mte1 = i;
    }
    require(mmad1 < bar2 && bar2 < mmad2, "MMAD ordering across BAR 2 violated");
    require(mte1 < bar2, "expected MTE1 load to overlap ahead of single-pipe BAR 2");
  }

  // 7b. BAR 6 (PIPE_ALL) remains a hard wall even with pipeAwareBar=true.
  {
    MachineFunction fn;
    auto r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp(), r4 = fn.temp();
    auto s1 = fn.temp(), s2 = fn.temp(), s3 = fn.temp(), s4 = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6, 7, 8};

    fn.emit("MMAD", {r1, r2, r3, r4, 0});
    fn.emit("BAR", {6}); // PIPE_ALL: hard wall
    fn.emit("LOAD_L1_TO_L0A_2DV2", {s1, s2, s3, s4, 0});
    fn.emit("MOVI", {s1, 42});

    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true};
    schedule(fn, regs, opts);
    require(fn.body[1].opcode == "BAR" && fn.body[1].args[0].value == 6,
            "BAR 6 (PIPE_ALL) must remain a hard barrier");
    require(fn.body[0].opcode == "MMAD", "nothing may cross BAR 6");
  }
}

// Test 8 (Direction #2): Multi-pipe latency-aware scheduling + cycle-accurate scalar
// load-to-use / mul-to-use shadow filling:
// - MTE2 (MOV_OUT_TO_UB_ALIGN_V2) and its scalar address setup fire BEFORE an
//   independent shorter-latency scalar/MTE3 chain.
// - FrameLoad (10c) and MUL (4c) shadows are filled by ready independent scalar ops.
void testMultiPipeLatencyAndScalarShadow() {
  // 8a. MTE2 + its descriptor prep prioritized ahead of independent MTE3 + prep.
  {
    MachineFunction fn;
    auto a0 = fn.temp(), a1 = fn.temp(), a2 = fn.temp(), a3 = fn.temp();
    auto b0 = fn.temp(), b1 = fn.temp(), b2 = fn.temp(), b3 = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6, 7, 8};

    fn.emit("MOVI", {a0, 100});
    fn.emit("ADDI", {a1, a0, 16});
    fn.emit("MOV_UB_TO_UB", {a0, a1, a2});                 // MTE3 local (lat 14)
    fn.emit("MOVI", {b0, 200});
    fn.emit("ADDI", {b1, b0, 32});
    fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {b0, b1, b2, b3});   // MTE2 GM->UB (lat 48)

    ScheduleOptions opts{false, true, true, true, /*optPipeSched=*/true};
    schedule(fn, regs, opts);

    size_t mte2Idx = findOpcode(fn, "MOV_OUT_TO_UB_ALIGN_V2");
    size_t mte3Idx = findOpcode(fn, "MOV_UB_TO_UB");
    require(mte2Idx < mte3Idx,
            "long-latency MTE2 (MOV_OUT_TO_UB_ALIGN_V2) must fire before independent MTE3");
  }

  // 8b. Cycle-accurate readyCycle fills FrameLoad (10c) shadow with multiple
  //     independent scalar ops instead of stalling after 1 instruction.
  {
    MachineFunction fn;
    auto arg = fn.temp(), dep = fn.temp();
    auto t0 = fn.temp(), t1 = fn.temp(), t2 = fn.temp(), t3 = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6};

    fn.emit("LD_IO", {arg, 0, 32, 3});
    fn.body.back().frameArgument = true;
    fn.emit("ADDI", {dep, arg, 8}); // depends on arg (10c load-to-use!)
    fn.emit("MOVI", {t0, 1});
    fn.emit("MOVI", {t1, 2});
    fn.emit("MOVI", {t2, 3});
    fn.emit("MOVI", {t3, 4});

    ScheduleOptions opts{false, true, true, true, /*optPipeSched=*/true};
    schedule(fn, regs, opts);

    size_t ldIdx = findOpcode(fn, "LD_IO");
    size_t depIdx = findOpcode(fn, "ADDI");
    require(ldIdx == 0, "FrameLoad must fire first");
    require(depIdx >= 4, "independent scalar ops must fill FrameLoad load-to-use shadow");
  }
}

// Test 9 (Direction #4): Pipe-aware wait-window hoisting across single-pipe BAR <p>
// and pre-DAG hoisting ahead of hard-wall WAIT_FLAG_DEV (1-RTT wait), while
// strictly respecting BAR 6 (PIPE_ALL), BAR 0 (PIPE_S), and mutable memory ops.
void testWaitWindowHoistingAndBarSafety() {
  // 9a. Single-pipe BAR 4 (MTE2) allows independent scalar/FrameLoad prep behind
  //     a Barrier (MOV_X2SPR) to hoist ahead of BAR 4, while keeping MTE2 ops ordered.
  {
    MachineFunction fn;
    auto m0 = fn.temp(), m1 = fn.temp(), m2 = fn.temp(), m3 = fn.temp();
    auto s0 = fn.temp(), arg = fn.temp(), spr = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6, 7};

    fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {m0, m1, m2, m3});
    fn.emit("BAR", {4}); // single-pipe MTE2 drain
    fn.emit("MOV_X2SPR", {70, spr}); // barrier that stops DAG, but overlapScalarWaits looks past it
    fn.emit("LD_IO", {arg, 0, 48, 3});
    fn.body.back().frameArgument = true;
    fn.emit("MOVI", {s0, 77});

    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true, /*optPipeSched=*/true};
    ScheduleStats stats;
    schedule(fn, regs, opts, &stats);

    size_t barIdx = findOpcode(fn, "BAR");
    size_t ldIdx = findOpcode(fn, "LD_IO");
    size_t movIdx = findOpcode(fn, "MOVI");
    size_t sprIdx = findOpcode(fn, "MOV_X2SPR");
    require(ldIdx < barIdx && movIdx < barIdx,
            "independent FrameLoad and PureScalar must hoist ahead of single-pipe BAR 4");
    require(barIdx < sprIdx, "MOV_X2SPR must stay after BAR 4");
    require(stats.scalarWaitHoists >= 2, "expected >= 2 wait-window hoists across BAR 4");
  }

  // 9b. Pre-DAG hoist across hard-wall WAIT_FLAG_DEV co-schedules FrameLoad with
  //     preceding pipe region so FrameLoad fires early before MTE2/WAIT_FLAG_DEV.
  {
    MachineFunction fn;
    auto m0 = fn.temp(), m1 = fn.temp(), m2 = fn.temp(), m3 = fn.temp();
    auto ev = fn.temp(), arg = fn.temp(), use = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6, 7};

    fn.emit("MOV_OUT_TO_UB_ALIGN_V2", {m0, m1, m2, m3});
    fn.emit("SET_FLAGI", {4, 0, 0});
    fn.emit("WAIT_FLAG_DEV", {0, ev}); // hard-wall 1-RTT cross-core/rank wait
    fn.emit("LD_IO", {arg, 0, 64, 3}); // read-only frame arg
    fn.body.back().frameArgument = true;
    fn.emit("ADDI", {use, arg, 16});

    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true, /*optPipeSched=*/true};
    schedule(fn, regs, opts);

    size_t waitIdx = findOpcode(fn, "WAIT_FLAG_DEV");
    size_t ldIdx = findOpcode(fn, "LD_IO");
    size_t addIdx = findOpcode(fn, "ADDI");
    require(ldIdx < addIdx && addIdx < waitIdx,
            "independent FrameLoad + ADDI must hoist ahead of WAIT_FLAG_DEV");
    require(waitIdx == fn.body.size() - 1,
            "WAIT_FLAG_DEV should sink after hoisted independent scalar prep");
  }

  // 9c. BAR 0 (PIPE_S) and mutable LD_IO must NEVER be crossed.
  {
    MachineFunction fn;
    auto r0 = fn.temp(), r1 = fn.temp();
    std::vector<unsigned> regs{1, 2};
    fn.emit("BAR", {0}); // PIPE_S hard barrier
    fn.emit("MOVI", {r0, 11});
    fn.emit("LD_IO", {r1, 0, 16, 3}); // frameArgument=false (mutable!)

    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true, /*optPipeSched=*/true};
    schedule(fn, regs, opts);
    require(fn.body[0].opcode == "BAR" && fn.body[0].args[0].value == 0,
            "BAR 0 (PIPE_S) must remain a hard barrier");
  }

  // 9d. Mutable MemLoad MLP: back-to-back LayerMeta LD_IOs issue in parallel ahead
  //     of dependent scalar uses, while NEVER crossing ST_IO or WAIT_FLAGI.
  {
    MachineFunction fn;
    auto base = fn.temp(), v0 = fn.temp(), u0 = fn.temp(), v1 = fn.temp(), u1 = fn.temp(), stv = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6};

    fn.emit("LD_IO", {v0, base, 0, 3});
    fn.emit("ADDI", {u0, v0, 16});
    fn.emit("LD_IO", {v1, base, 8, 3});
    fn.emit("ADDI", {u1, v1, 32});
    fn.emit("ST_IO", {stv, base, 16, 3});
    fn.emit("LD_IO", {v0, base, 24, 3}); // must NEVER cross ST_IO!

    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true, /*optPipeSched=*/true};
    schedule(fn, regs, opts);

    require(fn.body[0].opcode == "LD_IO" && fn.body[1].opcode == "LD_IO",
            "independent MemLoads should issue back-to-back for MLP before dependent ADDIs");
    size_t stIdx = findOpcode(fn, "ST_IO");
    size_t lastLd = findOpcode(fn, "LD_IO", 2);
    require(stIdx < lastLd, "MemLoad after ST_IO must NEVER hoist across ST_IO");
  }
}

void testMergeAdjacentBarAll() {
  // 10a. Consecutive BAR.ALL with nothing or pure scalar ALU between them collapse to 1.
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp();
    std::vector<unsigned> regs{1, 2};
    fn.emit("BAR", {6});
    fn.emit("BAR", {6});
    fn.emit("MOVI", {a, 42});
    fn.emit("ADDI", {b, a, 8});
    fn.emit("BAR", {6});
    fn.emit("END", {});

    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true, /*optPipeSched=*/true};
    schedule(fn, regs, opts);
    unsigned barCount = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "BAR" && ins.args.size() == 1 && !ins.args[0].virt && ins.args[0].value == 6)
        ++barCount;
    require(barCount == 1, "consecutive BAR.ALL with only pure scalar ALU between them must collapse to 1");
  }

  // 10b. Intervening LABEL, PipeOp, MemLoad, or Sync MUST preserve both BAR.ALLs.
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), c = fn.temp(), d = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4};
    fn.emit("BAR", {6});
    fn.label(10);
    fn.emit("BAR", {6}); // separated by LABEL: must stay!
    fn.emit("LD_IO", {a, b, 0, 3});
    fn.emit("BAR", {6}); // separated by LD_IO: must stay!
    fn.emit("MMAD", {a, b, c, d});
    fn.emit("BAR", {6}); // separated by MMAD: must stay!
    fn.emit("SET_FLAGI", {4, 1, 0});
    fn.emit("BAR", {6}); // separated by SET_FLAGI: must stay!
    fn.emit("END", {});

    ScheduleOptions opts{false, true, true, /*pipeAwareBar=*/true, /*optPipeSched=*/true};
    schedule(fn, regs, opts);
    unsigned barCount = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "BAR" && ins.args.size() == 1 && !ins.args[0].virt && ins.args[0].value == 6)
        ++barCount;
    require(barCount == 5, "BAR.ALL separated by LABEL/LD_IO/MMAD/SET_FLAGI must NEVER be merged");
  }
}

} // namespace

int main() {
  testScalarWaitOverlapCube();
  testScalarWaitOverlapDevAndCrossCore();
  testScalarWaitLegalityNoUnsafeHoist();
  testEarlyPipeSignalsAndCubeInterleaving();
  testPipeAndSyncLegality();
  testRandomizedCubeScheduleLegality();
  testPipeAwareBar();
  testMultiPipeLatencyAndScalarShadow();
  testWaitWindowHoistingAndBarSafety();
  testMergeAdjacentBarAll();
  return 0;
}
