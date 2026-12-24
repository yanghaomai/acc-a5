#include "BlockLayout.h"
#include "Machine.h"

#include <cassert>
#include <cstdint>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace a5;

namespace {

// Minimal scalar VM for verifying exact semantic equivalence of MachineFunction
// before and after BlockLayout (supports MOVI, ADDI, SUBI, CMPI, CMP, SEL,
// NOP, LABEL, JUMPI, JUMPCI, END).
struct VmResult {
  std::vector<int64_t> regs;
  unsigned steps = 0;
  unsigned takenBranches = 0;
};

VmResult runScalarVm(const MachineFunction& fn,
                     const std::vector<unsigned>& physRegs,
                     const std::vector<int64_t>& initPhys) {
  std::vector<int64_t> R = initPhys;
  R.resize(32, 0);
  std::map<int64_t, size_t> lblIdx;
  for (size_t i = 0; i < fn.body.size(); ++i) {
    if (fn.body[i].opcode == "LABEL") {
      auto ok = lblIdx.emplace(fn.body[i].args.at(0).value, i).second;
      if (!ok) throw std::runtime_error("duplicate label in VM");
    }
  }
  auto regIdx = [&](Operand o) -> unsigned {
    return o.virt ? physRegs.at(o.value) : static_cast<unsigned>(o.value);
  };
  bool condFlag = false;
  size_t pc = 0;
  unsigned steps = 0;
  unsigned taken = 0;
  while (pc < fn.body.size()) {
    if (++steps > 100000) throw std::runtime_error("VM infinite loop");
    const auto& ins = fn.body[pc];
    const auto& op = ins.opcode;
    if (op == "LABEL" || op == "NOP") {
      ++pc;
    } else if (op == "END") {
      break;
    } else if (op == "MOVI") {
      R[regIdx(ins.args[0])] = ins.args[1].value;
      ++pc;
    } else if (op == "ADDI") {
      R[regIdx(ins.args[0])] = R[regIdx(ins.args[1])] + ins.args[2].value;
      ++pc;
    } else if (op == "SUBI") {
      R[regIdx(ins.args[0])] = R[regIdx(ins.args[1])] - ins.args[2].value;
      ++pc;
    } else if (op == "CMPI") {
      int64_t a = R[regIdx(ins.args[0])];
      int64_t b = ins.args[1].value;
      int c = static_cast<int>(ins.args[2].value);
      switch (c) {
        case 0: condFlag = (a == b); break;
        case 1: condFlag = (a != b); break;
        case 2: condFlag = (a < b); break;
        case 3: condFlag = (a > b); break;
        case 4: condFlag = (a >= b); break;
        case 5: condFlag = (a <= b); break;
        default: throw std::runtime_error("bad CMPI cond");
      }
      ++pc;
    } else if (op == "CMP") {
      int64_t a = R[regIdx(ins.args[0])];
      int64_t b = R[regIdx(ins.args[1])];
      int c = static_cast<int>(ins.args[2].value);
      int ty = static_cast<int>(ins.args[3].value);
      if (ty == 0) {
        switch (c) {
          case 0: condFlag = (a == b); break;
          case 2: condFlag = (a < b); break;
          case 4: condFlag = (a >= b); break;
          default: throw std::runtime_error("bad signed CMP cond");
        }
      } else if (ty == 1) {
        uint64_t ua = static_cast<uint64_t>(a), ub = static_cast<uint64_t>(b);
        switch (c) {
          case 0: condFlag = (ua == ub); break;
          case 2: condFlag = (ua < ub); break;
          case 4: condFlag = (ua >= ub); break;
          default: throw std::runtime_error("bad unsigned CMP cond");
        }
      } else {
        throw std::runtime_error("unsupported CMP type in VM");
      }
      ++pc;
    } else if (op == "SEL") {
      R[regIdx(ins.args[0])] =
          condFlag ? R[regIdx(ins.args[1])] : R[regIdx(ins.args[2])];
      ++pc;
    } else if (op == "JUMPI") {
      pc = lblIdx.at(ins.args[0].value);
      ++taken;
    } else if (op == "JUMPCI") {
      if (condFlag) {
        pc = lblIdx.at(ins.args[0].value);
        ++taken;
      } else {
        ++pc;
      }
    } else {
      throw std::runtime_error("unsupported VM opcode: " + op);
    }
  }
  return {R, steps, taken};
}

size_t labelByteOffset(const MachineFunction& fn, int64_t labelId) {
  size_t pc = 0;
  for (const auto& ins : fn.body) {
    if (ins.opcode == "LABEL") {
      if (ins.args[0].value == labelId) return pc;
      continue;
    }
    if (ins.symbolic) { pc += 4; continue; }
    if (ins.opcode == "PC_TABLE") { pc += 8; continue; }
    if (ins.helper >= 0 && (pc % 8)) pc += 4;
    pc += (ins.opcode == "VF") ? 8 : 4;
  }
  throw std::runtime_error("label not found");
}

// Test 1: Hot loop split by a cold early-exit block (`if (keep == 0) return;`)
// plus branch inversion so hot path falls through.
void testHotLoopContiguityAndColdSink() {
  MachineFunction fn;
  // Physical regs: r1 = acc, r2 = i, r3 = keep, r4 = limit
  fn.registers = 5;
  std::vector<unsigned> regs = {0, 1, 2, 3, 4};

  const int64_t L_HDR = 1, L_HOT_CONT = 2, L_EXIT = 3;
  // Preheader (block 0): acc = 0, i = 0
  fn.emit("MOVI", {Operand::reg(1), 0});
  fn.emit("MOVI", {Operand::reg(2), 0});

  // Loop header (L_HDR): if keep != 0 jump to L_HOT_CONT, else fallthrough to cold early-exit
  fn.label(L_HDR);
  fn.emit("CMPI", {Operand::reg(3), 0, 1}); // NE 0 -> hot
  fn.jump(L_HOT_CONT, true);

  // Cold early-exit block sitting right in the MIDDLE of the loop!
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 77});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("END");

  // Hot loop continuation (L_HOT_CONT): acc += 3; i += 1; if i < 10 goto L_HDR
  fn.label(L_HOT_CONT);
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 3});
  fn.emit("ADDI", {Operand::reg(2), Operand::reg(2), 1});
  fn.emit("CMPI", {Operand::reg(2), 10, 2}); // LT 10
  fn.jump(L_HDR, true);

  // Normal exit
  fn.label(L_EXIT);
  fn.emit("END");

  MachineFunction before = fn;
  BlockLayoutStats st = layoutBlocks(fn, regs);
  assert(st.applied);
  assert(st.loopCount == 1);
  assert(st.hotSpanAfterBytes < st.hotSpanBeforeBytes);
  assert(st.invertedBranches >= 1);

  // Verify cold END block was sunk AFTER L_HOT_CONT (past the hot loop).
  size_t offHdr = labelByteOffset(fn, L_HDR);
  size_t offHotCont = labelByteOffset(fn, L_HOT_CONT);
  assert(offHotCont > offHdr);
  // Hot loop header + hot continuation must be contiguous (no END between them).
  bool sawEndInLoop = false;
  bool inLoop = false;
  for (const auto& ins : fn.body) {
    if (ins.opcode == "LABEL" && ins.args[0].value == L_HDR) inLoop = true;
    if (inLoop && ins.opcode == "END") sawEndInLoop = true;
    if (ins.opcode == "LABEL" && ins.args[0].value == L_HOT_CONT) break;
  }
  assert(!sawEndInLoop);

  // Semantic equivalence for keep = 1 (hot path) and keep = 0 (early exit).
  for (int64_t keep : {0, 1}) {
    std::vector<int64_t> init(32, 0);
    init[3] = keep;
    auto rBefore = runScalarVm(before, regs, init);
    auto rAfter = runScalarVm(fn, regs, init);
    assert(rBefore.regs[1] == rAfter.regs[1]);
    assert(rBefore.regs[2] == rAfter.regs[2]);
    if (keep == 1) {
      // Branch inversion eliminated 10 taken branches on the hot path!
      assert(rAfter.takenBranches < rBefore.takenBranches);
    }
  }

  // Must assemble cleanly into valid machine bytes.
  auto bytes = assemble(fn, regs, true);
  assert(!bytes.empty() && bytes.size() % 4 == 0);
}

// Test 2: Cold rare constant-equality branch inside a loop (`if (layer == 14)`)
void testColdRareBranchInLoop() {
  MachineFunction fn;
  fn.registers = 4;
  std::vector<unsigned> regs = {0, 1, 2, 3};
  // r1 = acc, r2 = layer

  const int64_t L_HDR = 1, L_RARE = 2, L_MERGE = 3;
  fn.emit("MOVI", {Operand::reg(1), 0});
  fn.emit("MOVI", {Operand::reg(2), 0});

  fn.label(L_HDR);
  fn.emit("CMPI", {Operand::reg(2), 14, 0}); // EQ 14
  fn.jump(L_RARE, true);
  fn.jump(L_MERGE, false);

  // Rare block (layer == 14) sitting inside loop
  fn.label(L_RARE);
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 100});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 10});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.jump(L_MERGE, false);

  fn.label(L_MERGE);
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(2), Operand::reg(2), 1});
  fn.emit("CMPI", {Operand::reg(2), 40, 2}); // LT 40
  fn.jump(L_HDR, true);
  fn.emit("END");

  MachineFunction before = fn;
  BlockLayoutStats st = layoutBlocks(fn, regs);
  assert(st.applied);
  assert(st.hotSpanAfterBytes < st.hotSpanBeforeBytes);

  // L_RARE must be placed AFTER L_MERGE (sunk to cold tail).
  assert(labelByteOffset(fn, L_RARE) > labelByteOffset(fn, L_MERGE));

  std::vector<int64_t> init(32, 0);
  auto rBefore = runScalarVm(before, regs, init);
  auto rAfter = runScalarVm(fn, regs, init);
  assert(rBefore.regs[1] == rAfter.regs[1]);
  assert(rAfter.regs[1] == 40 + 114);
  assert(rBefore.regs[2] == rAfter.regs[2]);
  assert(rAfter.takenBranches < rBefore.takenBranches);

  auto bytes = assemble(fn, regs, true);
  assert(!bytes.empty());
}

// Test 3: 64-byte hot-loop header alignment (pads when pad <= 32B, skips when > 32B)
void testLoopHeaderAlignment() {
  // Case A: 9 instructions before loop header = 36 bytes -> pad 28 bytes (7 NOPs) -> offset 64
  {
    MachineFunction fn;
    fn.registers = 3;
    std::vector<unsigned> regs = {0, 1, 2};
    for (int i = 0; i < 9; ++i) fn.emit("MOVI", {Operand::reg(1), i});
    fn.label(1);
    fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
    fn.emit("CMPI", {Operand::reg(1), 20, 2});
    fn.jump(1, true);
    fn.emit("END");

    BlockLayoutStats st = layoutBlocks(fn, regs);
    assert(st.applied);
    assert(st.alignedHeaders == 1);
    assert(st.paddingNops == 7);
    assert(labelByteOffset(fn, 1) == 64);
    auto bytes = assemble(fn, regs, true);
    assert(!bytes.empty());
  }

  // Case B: 3 instructions before loop header = 12 bytes -> pad would be 52B > 32B -> skip
  {
    MachineFunction fn;
    fn.registers = 3;
    std::vector<unsigned> regs = {0, 1, 2};
    for (int i = 0; i < 3; ++i) fn.emit("MOVI", {Operand::reg(1), i});
    fn.label(1);
    fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
    fn.emit("CMPI", {Operand::reg(1), 20, 2});
    fn.jump(1, true);
    fn.emit("END");

    BlockLayoutStats st = layoutBlocks(fn, regs);
    assert(st.applied);
    assert(st.alignedHeaders == 0);
    assert(st.paddingNops == 0);
    assert(labelByteOffset(fn, 1) == 12);
    auto bytes = assemble(fn, regs, true);
    assert(!bytes.empty());
  }
}

// Test 4: SEL sharing COND with JUMPCI must NOT be inverted!
void testCondSharedWithSelNotInverted() {
  MachineFunction fn;
  fn.registers = 5;
  std::vector<unsigned> regs = {0, 1, 2, 3, 4};

  const int64_t L_HDR = 1, L_HOT = 2;
  fn.emit("MOVI", {Operand::reg(1), 0});
  fn.emit("MOVI", {Operand::reg(2), 10});
  fn.emit("MOVI", {Operand::reg(3), 20});

  fn.label(L_HDR);
  fn.emit("CMPI", {Operand::reg(4), 0, 1}); // NE 0
  fn.emit("SEL", {Operand::reg(1), Operand::reg(2), Operand::reg(3)});
  fn.jump(L_HOT, true);

  // Cold early exit
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 5});
  fn.emit("END");

  fn.label(L_HOT);
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("SUBI", {Operand::reg(4), Operand::reg(4), 1});
  fn.emit("CMPI", {Operand::reg(4), 0, 3}); // GT 0
  fn.jump(L_HDR, true);
  fn.emit("END");

  MachineFunction before = fn;
  BlockLayoutStats st = layoutBlocks(fn, regs);
  assert(st.applied);
  // The CMPI before SEL+JUMPCI must NOT have been inverted!
  assert(st.invertedBranches == 0);

  for (int64_t n : {0, 1, 5}) {
    std::vector<int64_t> init(32, 0);
    init[4] = n;
    auto rBefore = runScalarVm(before, regs, init);
    auto rAfter = runScalarVm(fn, regs, init);
    assert(rBefore.regs[1] == rAfter.regs[1]);
    assert(rBefore.regs[4] == rAfter.regs[4]);
  }
  auto bytes = assemble(fn, regs, true);
  assert(!bytes.empty());
}

// Test 5: Nested loops with cold block in outer loop -> both loops contiguous
void testNestedLoopsContiguous() {
  MachineFunction fn;
  fn.registers = 5;
  std::vector<unsigned> regs = {0, 1, 2, 3, 4};
  // r1=acc, r2=outer, r3=inner, r4=keep

  const int64_t L_OUTER = 1, L_INNER = 2, L_OUTER_CONT = 3;
  fn.emit("MOVI", {Operand::reg(1), 0});
  fn.emit("MOVI", {Operand::reg(2), 0});

  fn.label(L_OUTER);
  fn.emit("CMPI", {Operand::reg(4), 0, 1});
  fn.jump(L_INNER, true);
  // Cold early exit inside outer loop
  fn.emit("MOVI", {Operand::reg(1), 999});
  fn.emit("END");

  fn.label(L_INNER);
  fn.emit("MOVI", {Operand::reg(3), 0});
  fn.label(10);
  fn.emit("ADDI", {Operand::reg(1), Operand::reg(1), 1});
  fn.emit("ADDI", {Operand::reg(3), Operand::reg(3), 1});
  fn.emit("CMPI", {Operand::reg(3), 4, 2});
  fn.jump(10, true);
  fn.jump(L_OUTER_CONT, false);

  fn.label(L_OUTER_CONT);
  fn.emit("ADDI", {Operand::reg(2), Operand::reg(2), 1});
  fn.emit("CMPI", {Operand::reg(2), 5, 2});
  fn.jump(L_OUTER, true);
  fn.emit("END");

  MachineFunction before = fn;
  BlockLayoutStats st = layoutBlocks(fn, regs);
  assert(st.applied);
  assert(st.loopCount == 2);
  assert(st.hotSpanAfterBytes < st.hotSpanBeforeBytes);

  for (int64_t keep : {0, 1}) {
    std::vector<int64_t> init(32, 0);
    init[4] = keep;
    auto rBefore = runScalarVm(before, regs, init);
    auto rAfter = runScalarVm(fn, regs, init);
    assert(rBefore.regs[1] == rAfter.regs[1]);
  }
  auto bytes = assemble(fn, regs, true);
  assert(!bytes.empty());
}

} // namespace

int main() {
  testHotLoopContiguityAndColdSink();
  testColdRareBranchInLoop();
  testLoopHeaderAlignment();
  testCondSharedWithSelNotInverted();
  testNestedLoopsContiguous();
  std::cout << "BlockLayoutTest: ALL PASSED\n";
  return 0;
}
