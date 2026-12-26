#include "Machine.h"
#include "Isa.h"
#include <algorithm>
#include <array>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace a5;
using State = std::array<uint64_t,32>;

State simulate(const MachineFunction& fn, const std::vector<unsigned>& regs) {
  State x{};
  for (const auto& op : fn.body) {
    auto arg = [&](unsigned i) -> uint64_t {
      auto a = op.args.at(i);
      return a.virt ? x.at(regs.at(a.value)) : uint64_t(a.value);
    };
    if (op.opcode == "BAR") continue;
    auto& dst = x.at(regs.at(op.args[0].value));
    if (op.opcode == "MOVI") dst = arg(1);
    else if (op.opcode == "ADDI") dst = arg(1) + arg(2);
    else if (op.opcode == "ADD") dst = arg(1) + arg(2);
    else if (op.opcode == "MUL") dst = arg(1) * arg(2);
    else if (op.opcode == "ZEROEXT" && arg(2)==2) dst = uint32_t(arg(1));
    else if (op.opcode == "SIGNEXT" && arg(2)==2)
      dst = (uint64_t(uint32_t(arg(1))) ^ 0x80000000ULL) - 0x80000000ULL;
    else if (op.opcode == "MOVK") dst = (dst & 65535) | (arg(1) << 16);
    else if (op.opcode == "SHLI") dst = dst << arg(1);
    else throw std::runtime_error("unexpected test instruction");
  }
  return x;
}

static void checkBranch(const Bytes& code, size_t pc, bool conditional, int64_t words) {
  auto jump = decode(Bytes(code.begin()+pc, code.begin()+pc+4), Domain::Scalar);
  if (jump.opcode != (conditional ? "JUMPCI" : "JUMPI") || jump.operands.at(0) != words)
    throw std::runtime_error("incorrect branch fixup");
}

static void testBranches() {
  MachineFunction fn;
  auto pc = fn.temp();
  fn.helpers.emplace_back("vec", Bytes(4));
  fn.label(90000);
  fn.jump(7,true);
  // The aligned VF bundle gets a four-byte NOP and includes an eight-byte VF.
  fn.emit("MOV_SPR2X", {pc,0}, 0);
  fn.emit("ADDI", {pc,pc,0});
  fn.emit("VF", {pc,1});
  fn.label(7);
  fn.jump(90000,false);
  simplify(fn);
  auto regs = allocate(fn);
  schedule(fn,regs);
  auto code = assemble(fn,regs);
  if (code.size() != 28 || Bytes(code.begin()+4,code.begin()+8) != encode("NOP",{}))
    throw std::runtime_error("wrong label or VF alignment");
  checkBranch(code,0,true,6);
  checkBranch(code,24,false,-6);
  auto fix = decode(Bytes(code.begin()+12,code.begin()+16),Domain::Scalar);
  if (fix.opcode != "ADDI" || fix.operands.at(2) != 248)
    throw std::runtime_error("branch interferes with helper fixup");

  // A pair of equal literals before the bundle shrinks to one, so no NOP
  // is needed. The symbolic branch and PC fixup must still resolve.
  fn.body.insert(fn.body.begin()+2, {"MOVI",{fn.temp(),123},0});
  fn.body.insert(fn.body.begin()+2, {"MOVI",{fn.temp(),123},0});
  simplify(fn);
  auto shrunk = assemble(fn,allocate(fn));
  if (shrunk.size()!=code.size() ||
      !std::equal(code.begin()+8, code.end(), shrunk.begin()+8))
    throw std::runtime_error("VF alignment changed after simplification");
  checkBranch(shrunk,0,true,6);

  auto reject = [](const MachineFunction& bad) {
    try { assemble(bad,allocate(bad)); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("invalid branch accepted");
  };
  MachineFunction bad;
  bad.jump(0,false);
  reject(bad);
  bad.label(0);
  bad.label(0);
  reject(bad);

  MachineFunction limits;
  limits.label(0);
  limits.jump(1,false);
  for (unsigned i = 0; i < 32766; ++i) limits.emit("NOP");
  limits.label(1);
  limits.emit("NOP");
  limits.jump(0,true);
  auto large = assemble(limits,{});
  checkBranch(large,0,false,32767);
  checkBranch(large,32768*4,true,-32768);
  auto tooFar = limits;
  tooFar.jump(0,false); // -32769
  reject(tooFar);
  limits.body.erase(limits.body.end()-3,limits.body.end());
  limits.emit("NOP");
  limits.label(1); // +32768
  reject(limits);
}

static void testLabelBarrier() {
  MachineFunction fn;
  auto a = fn.temp(), b = fn.temp();
  fn.emit("MOVI",{a,1});
  fn.label(5);
  // The longer chain would be scheduled first without the label barrier.
  fn.emit("MOVI",{b,2});
  fn.emit("ADD",{b,b,b});
  fn.emit("ADD",{b,b,b});
  auto regs = allocate(fn);
  schedule(fn,regs);
  if (fn.body[1].opcode != "LABEL" || fn.body.front().args[0].value != a.value)
    throw std::runtime_error("scheduler crossed zero-width label");
}

static void testLoopRegisters() {
  MachineFunction fn;
  auto outer = fn.temp(), inner = fn.temp(), scratch = fn.temp();
  auto tail = fn.temp(), after = fn.temp();
  fn.emit("MOVI", {outer,11});
  fn.label(3);
  ++fn.group;
  fn.emit("MOVI", {inner,13});
  fn.label(4);
  ++fn.group;
  fn.emit("ADD", {fn.temp(),outer,inner});
  ++fn.group;
  fn.emit("MOVI", {scratch,7});
  fn.jump(4,true);
  ++fn.group;
  fn.emit("MOVI", {tail,5});
  fn.jump(3,false);
  ++fn.group;
  fn.emit("MOVI", {after,9});
  auto regs = allocate(fn);
  auto reg = [&](Operand r) { return regs.at(r.value); };
  if (reg(scratch)==reg(outer) || reg(scratch)==reg(inner) || reg(tail)==reg(outer))
    throw std::runtime_error("loop invariant clobbered before backedge");
  if (reg(tail)!=reg(inner) || reg(after)!=reg(outer))
    throw std::runtime_error("invariant live beyond its loop");
  auto before = fn.body;
  schedule(fn,regs);
  for (size_t i=0; i<before.size(); ++i)
    if (before[i].opcode != fn.body[i].opcode || before[i].group != fn.body[i].group)
      throw std::runtime_error("instruction crossed control flow boundary");
}

static void testSimplify() {
  MachineFunction fn;
  auto a = fn.temp(), b = fn.temp(), copy = fn.temp(), c = fn.temp();
  auto left = fn.temp(), right = fn.temp(), result = fn.temp();
  for (auto x : {a,b,c}) {
    ++fn.group;
    fn.emit("MOVI",{x,3});
    fn.emit("MOVK",{x,x.value == c.value ? 5 : 4,1});
  }
  ++fn.group;
  fn.emit("ADDI",{copy,b,0});
  ++fn.group;
  fn.emit("MUL",{left,a,c});
  ++fn.group;
  fn.emit("MUL",{right,copy,c});
  ++fn.group;
  fn.emit("ADD",{result,left,right});
  fn.liveOut.push_back(result);
  auto regs = allocate(fn);
  auto expected = simulate(fn,regs)[regs.at(result.value)];
  simplify(fn);
  regs = allocate(fn);
  schedule(fn,regs);
  if (fn.body.size()!=6 || simulate(fn,regs)[regs.at(result.value)] != expected)
    throw std::runtime_error("constant bundle, copy or arithmetic CSE failed");

  auto unchanged = [](MachineFunction m) {
    auto size = m.body.size();
    simplify(m);
    if (m.body.size()!=size) throw std::runtime_error("unsafe simplification");
  };
  for (bool label : {false,true}) {
    MachineFunction split;
    split.emit("MOVI",{split.temp(),7});
    if (label) split.label(1);
    else split.emit("PC_TABLE",{split.temp()});
    split.emit("MOVI",{split.temp(),7});
    unchanged(split);
  }
  MachineFunction escape;
  auto x = escape.temp(), y = escape.temp();
  escape.emit("MOVI",{x,7});
  escape.emit("MOVI",{y,7});
  escape.jump(20,true);
  escape.label(20);
  escape.emit("ADD",{escape.temp(),x,y});
  unchanged(escape);
  MachineFunction update;
  auto from = update.temp(), saved = update.temp();
  update.emit("MOVI",{from,3});
  update.emit("ADDI",{saved,from,0});
  update.emit("MOVI",{from,4});
  update.emit("ADD",{update.temp(),from,saved});
  unchanged(update);
  MachineFunction pressure;
  pressure.emit("MOVI",{pressure.temp(),555});
  ++pressure.group;
  for (int i=0;i<28;++i) pressure.emit("MOVI",{pressure.temp(),i});
  ++pressure.group;
  auto dup = pressure.temp();
  pressure.emit("MOVI",{dup,555});
  pressure.emit("ADD",{pressure.temp(),dup,dup});
  allocate(pressure);
  unchanged(pressure);
}

static void testWritebackOverlap() {
  // Model post-allocation register reuse. The PAD write cannot move
  // across a redefinition even if a different virtual register is used.
  for (int kind=0; kind<7; ++kind) {
    MachineFunction fn;
    auto pad = fn.temp(), addr = fn.temp(), desc = fn.temp();
    fn.emit("VF",{addr,6});
    fn.emit("SET_FLAGI_V",{5,0});
    fn.emit("WAIT_FLAGI",{1,5,kind==1 ? 1 : 0});
    fn.emit("MOVI",{pad,0});
    if (kind!=6) fn.emit("MOV_X2SPR",{kind==2 ? 3 : 70,pad});
    if (kind==3) fn.label(8);
    if (kind==4) fn.emit("BAR",{6});
    fn.emit("SHLI",{addr,13});
    fn.emit("MOVI",{desc,8192});
    fn.emit("MOV_UB_TO_OUT_ALIGN_V2",{addr,pad,desc,desc});
    std::vector<unsigned> regs = {1,2,kind==5 ? 1u : 3u};
    schedule(fn,regs);
    size_t wait = kind==0 ? fn.body.size()-3 : kind==6 ? fn.body.size()-2 : 2;
    if (fn.body.at(wait).opcode!="WAIT_FLAGI" || fn.body.at(1).opcode!="SET_FLAGI_V" ||
        fn.body.back().opcode!="MOV_UB_TO_OUT_ALIGN_V2" ||
        (kind==0 && fn.body.at(wait+1).opcode!="MOV_X2SPR"))
      throw std::runtime_error("incorrect VF writeback ordering");
  }
}

static void testParameterOverlap() {
  for (unsigned kind=0; kind<12; ++kind) {
    MachineFunction fn;
    auto x = fn.temp();
    fn.emit("SET_FLAGI", {kind==1 ? 3 : 4, kind==2 ? 2 : 1, 3});
    fn.emit("WAIT_FLAGI_V", {kind==3 ? 5 : 4, kind==4 ? 0 : 3});
    fn.emit("MOVI", {x,14});
    if (kind==5) fn.label(4);
    if (kind==6) fn.emit("BAR", {6});
    if (kind==7) fn.emit("LD_IO", {x,x,8,3});
    if (kind==8) fn.emit("ADDI", {x,x,1});
    fn.emit("MOVK", {x,4096,2}, kind==9 ? 0 : -1);
    if (kind!=10) fn.emit("PUSH_PB", {x,x,x,x});
    fn.emit("MOV_SPR2X", {x,0}, 0);
    fn.emit("VF", {x,6});
    auto before = fn.body;
    schedule(fn, {1}, kind!=11);
    if (kind==0) std::rotate(before.begin()+1,before.begin()+2,before.begin()+4);
    for (size_t i=0; i<before.size(); ++i)
      if (before[i].opcode != fn.body[i].opcode || before[i].helper != fn.body[i].helper)
        throw std::runtime_error("incorrect VF parameter ordering");
  }
}

static void testWordDemand() {
  for (unsigned variant=0;variant<7;++variant) {
    MachineFunction fn;
    auto a=fn.temp(), b=fn.temp(), x=fn.temp(), y=fn.temp(), result=fn.temp();
    fn.emit("MOVI",{a,65535});
    fn.emit("MOVI",{b,65534});
    fn.emit("SUB",{x,b,a});
    fn.emit("ZEROEXT",{x,x,2});
    if (variant==2) fn.emit("SHRI",{x,1,1});
    if (variant==3) fn.liveOut.push_back(x);
    if (variant==4) fn.label(9);
    if (variant==5) fn.emit("CMP",{x,b,0,3});
    fn.emit(variant==6 ? "MAX" : "MUL",{y,x,a});
    if (variant==1) fn.liveOut.push_back(y);
    fn.emit("SIGNEXT",{result,y,2});
    fn.liveOut.push_back(result);
    simplify(fn);
    bool kept=std::any_of(fn.body.begin(),fn.body.end(),[](const Instruction& op) {
      return op.opcode=="ZEROEXT";
    });
    if (kept!=(variant!=0)) throw std::runtime_error("wrong word demand");
  }
}

void testWave2CPasses() {
  // 1. Known-bits LD_IO.b32 -> ZEROEXT.u32 elision & SHLI+ZEROEXT+SHLI chain folding
  {
    MachineFunction fn;
    auto ptr = fn.temp(), mask = fn.temp(), idx = fn.temp(), tmp = fn.temp();
    auto val = fn.temp(), ext = fn.temp(), out = fn.temp();
    fn.emit("MOVI", {mask, 7});
    fn.emit("AND", {idx, ptr, mask});          // known <= 7
    fn.emit("SHLI", {idx, 3, 3});              // known <= 56
    fn.emit("ZEROEXT", {tmp, idx, 2});         // provably no-op!
    fn.emit("SHLI", {tmp, 2, 3});              // folds with SHLI #3 -> SHLI #5!
    fn.emit("ADD", {tmp, ptr, tmp});
    fn.emit("LD_IO", {val, tmp, 0, 2});        // LD_IO.b32 zero-extends
    fn.emit("ZEROEXT", {ext, val, 2});         // provably no-op!
    fn.emit("ADD", {out, ext, ptr});
    fn.emit("END");
    fn.liveOut = {out};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    int zextCnt = 0, shliCnt = 0;
    bool hasShli5 = false, hasIndexedLd = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ZEROEXT") ++zextCnt;
      if (ins.opcode == "LD") hasIndexedLd = true;
      if (ins.opcode == "SHLI") {
        ++shliCnt;
        if (ins.args.size() >= 2 && ins.args[1].value == 5) hasShli5 = true;
      }
    }
    if (zextCnt != 0) throw std::runtime_error("expected 0 ZEROEXT after known-bits pruning");
    if (shliCnt != 1 || (!hasShli5 && !hasIndexedLd))
      throw std::runtime_error("expected SHLI #3 + SHLI #2 to fold to SHLI #5 or scaled LD");
  }

  // 2. MIR LICM for loop-invariant PARA_BASE LD_IO and redundant MOV_X2SPR
  {
    MachineFunction fn;
    auto iv = fn.temp(), lim = fn.temp(), sprVal = fn.temp();
    auto arg = fn.temp(), acc = fn.temp(), e1 = fn.temp(), e2 = fn.temp();
    fn.emit("MOVI", {iv, 0});
    fn.emit("MOVI", {lim, 8});
    fn.emit("MOVI", {sprVal, 16});
    fn.emit("MOVI", {e1, 99});
    fn.emit("MOVI", {e2, 42});
    fn.emit("ADD", {acc, e1, e2}); // e1, e2 die before loop -> free physical reg for LICM
    fn.label(1);
    {
      Instruction ld{"LD_IO", {arg, 0, 64, 3}, ++fn.group};
      ld.frameArgument = true;
      fn.body.push_back(std::move(ld));
    }
    fn.emit("MOV_X2SPR", {127, sprVal}); // MTE2_NZ_PARA in loop header
    fn.emit("ADD", {acc, acc, arg});
    fn.emit("MOV_X2SPR", {127, sprVal}); // duplicate MTE2_NZ_PARA
    fn.emit("ADDI", {iv, iv, 1});
    fn.emit("CMP", {iv, lim, 2, 1});
    fn.jump(1, true);
    fn.emit("END");
    fn.liveOut = {acc};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    int ldInLoop = 0, sprInLoop = 0, sprTotal = 0;
    bool inLoop = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "LABEL" && !ins.args.empty() && ins.args[0].value == 1) inLoop = true;
      if (ins.opcode == "MOV_X2SPR") {
        ++sprTotal;
        if (inLoop) ++sprInLoop;
      }
      if (ins.opcode == "LD_IO" && inLoop) ++ldInLoop;
      if (ins.symbolic && ins.args[0].value == 1) inLoop = false;
    }
    if (ldInLoop != 0) throw std::runtime_error("expected PARA_BASE LD_IO hoisted out of loop");
    if (sprInLoop != 0 || sprTotal != 1)
      throw std::runtime_error("expected loop-invariant MOV_X2SPR hoisted & deduplicated to 1");
  }
}

void testLdpStpPairing() {
  // 1. Pair adjacent and window-separated LD_IO.b64 into LDP.b64 and assemble cleanly.
  {
    MachineFunction fn;
    auto base = fn.temp(), a = fn.temp(), b = fn.temp(), c = fn.temp(), d = fn.temp(), sum = fn.temp();
    fn.emit("LD_IO", {base, 0, 0, 3});
    fn.emit("LD_IO", {a, base, 0, 3});
    fn.emit("ADDI", {sum, base, 1}); // independent ALU op between loads
    fn.emit("LD_IO", {b, base, 8, 3});
    fn.emit("LD_IO", {d, base, 24, 3}); // reversed order (+24 then +16)
    fn.emit("LD_IO", {c, base, 16, 3});
    fn.emit("ADD", {sum, a, b});
    fn.emit("ADD", {sum, sum, c});
    fn.emit("ADD", {sum, sum, d});
    fn.emit("END");
    fn.liveOut = {sum};
    auto regs = allocate(fn);
    pairLdpStp(fn, regs);
    int ldpCnt = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "LDP") ++ldpCnt;
    if (ldpCnt != 2) throw std::runtime_error("expected 2 LDP pairs, got " + std::to_string(ldpCnt));
    auto bytes = assemble(fn, regs);
    if (bytes.empty()) throw std::runtime_error("assemble failed for LDP");
  }
  // 2. Pair ST_IO.b64 (+0, +8) and ST_IO.b32 (-8, -4) into STP, and do NOT pair
  //    out-of-range offsets (> 31) or across intervening memory ops.
  {
    MachineFunction fn;
    auto base = fn.temp(), x = fn.temp(), y = fn.temp(), z = fn.temp();
    fn.emit("LD_IO", {base, 0, 0, 3});
    fn.emit("MOVI", {x, 1});
    fn.emit("MOVI", {y, 2});
    fn.emit("ST_IO", {x, base, 0, 3});
    fn.emit("ST_IO", {y, base, 8, 3});
    // Out-of-range (+32, +40) must NOT pair (6-bit signed byte offset max is 31).
    fn.emit("ST_IO", {x, base, 32, 3});
    fn.emit("ST_IO", {y, base, 40, 3});
    // Negative in-range b32 (-8, -4) MUST pair.
    fn.emit("ST_IO", {x, base, -8, 2});
    fn.emit("ST_IO", {y, base, -4, 2});
    // Intervening load blocks pairing.
    fn.emit("ST_IO", {x, base, 16, 3});
    fn.emit("LD_IO", {z, base, 0, 3});
    fn.emit("ST_IO", {y, base, 24, 3});
    fn.emit("END");
    fn.liveOut = {z};
    auto regs = allocate(fn);
    pairLdpStp(fn, regs);
    int stpCnt = 0, stIoCnt = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "STP") ++stpCnt;
      if (ins.opcode == "ST_IO") ++stIoCnt;
    }
    if (stpCnt != 2 || stIoCnt != 4)
      throw std::runtime_error("unexpected STP/ST_IO counts: stp=" + std::to_string(stpCnt) + " st_io=" + std::to_string(stIoCnt));
    auto bytes = assemble(fn, regs);
    if (bytes.empty()) throw std::runtime_error("assemble failed for STP");
  }
  // 3. Do NOT pair LD_IO when first load overwrites base register (RAW hazard).
  {
    MachineFunction fn;
    auto p = fn.temp(), q = fn.temp();
    fn.emit("LD_IO", {p, 0, 0, 3});
    fn.emit("LD_IO", {p, p, 0, 3});
    fn.emit("LD_IO", {q, p, 8, 3});
    fn.emit("END");
    fn.liveOut = {q};
    auto regs = allocate(fn);
    pairLdpStp(fn, regs);
    for (const auto& ins : fn.body)
      if (ins.opcode == "LDP") throw std::runtime_error("must not pair LD_IO when first load overwrites base");
  }
}

void testWave14DPostRAOpts() {
  // 1. Known-bits through BLOCKID + SHLI + redundant 32-bit AND mask elimination.
  {
    MachineFunction fn;
    auto b = fn.temp(), m = fn.temp(), r = fn.temp();
    fn.emit("MOV_SPR2X", {b, 1});       // BLOCKID (<= 0xffff)
    fn.emit("SHLI", {b, 9, 3});         // <= 0x1fffe00
    fn.emit("MOVI", {m, 0xfe00});
    fn.emit("MOVK", {m, 0xffff, 1});    // 0xfffffe00
    fn.emit("AND", {r, b, m});          // no-op!
    fn.emit("END");
    fn.liveOut = {r};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    for (const auto& ins : fn.body) {
      if (ins.opcode == "AND" || ins.opcode == "MOVK")
        throw std::runtime_error("expected redundant 32-bit AND/MOVK on BLOCKID<<9 to be eliminated");
    }
  }
  // 2. Global constant-to-immediate folding: ADD/SUB/MUL/CMP -> ADDI/SUBI/MULI/CMPI.
  {
    MachineFunction fn;
    auto x = fn.temp(), c1 = fn.temp(), c2 = fn.temp(), c3 = fn.temp();
    auto a = fn.temp(), s = fn.temp(), m = fn.temp(), out = fn.temp();
    fn.emit("LD_IO", {x, 0, 0, 3});
    fn.emit("MOVI", {c1, 16});
    fn.emit("MOVI", {c2, 7});
    fn.emit("MOVI", {c3, 3});
    fn.emit("ADD", {a, x, c1});
    fn.emit("SUB", {s, a, c2});
    fn.emit("MUL", {m, s, c3});
    fn.emit("CMP", {m, c1, 0, 0});
    fn.emit("SEL", {out, m, x});
    fn.emit("END");
    fn.liveOut = {out};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    bool hasAddi = false, hasSubi = false, hasMuli = false, hasCmpi = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ADDI" && ins.args[2].value == 16) hasAddi = true;
      if (ins.opcode == "SUBI" && ins.args[2].value == 7) hasSubi = true;
      if (ins.opcode == "MULI" && ins.args[2].value == 3) hasMuli = true;
      if (ins.opcode == "CMPI" && ins.args[1].value == 16) hasCmpi = true;
      if (ins.opcode == "MOVI")
        throw std::runtime_error("expected dead MOVI constants to be eliminated after immediate folding");
    }
    if (!hasAddi || !hasSubi || !hasMuli || !hasCmpi)
      throw std::runtime_error("expected ADD/SUB/MUL/CMP to fold into ADDI/SUBI/MULI/CMPI");
  }
  // 3. Redundant X29 spill-slot ST_IO elimination.
  {
    MachineFunction fn;
    auto x = fn.temp();
    fn.emit("LD_IO", {x, 0, 0, 3});
    fn.emit("ST_IO", {x, 29, 64, 3});
    fn.emit("ST_IO", {x, 29, 64, 3});
    fn.emit("END");
    fn.liveOut = {x};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    int stCnt = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "ST_IO") ++stCnt;
    if (stCnt != 1)
      throw std::runtime_error("expected duplicate X29 ST_IO to be eliminated, got " + std::to_string(stCnt));
  }
  // 4. Local redundant CMPI CSE (and non-elimination when source is modified).
  {
    MachineFunction fn;
    auto x = fn.temp(), a = fn.temp(), b = fn.temp(), r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp();
    fn.emit("LD_IO", {x, 0, 0, 3});
    fn.emit("LD_IO", {a, 0, 8, 3});
    fn.emit("LD_IO", {b, 0, 16, 3});
    fn.emit("CMPI", {x, 0, 0});
    fn.emit("SEL", {r1, a, b});
    fn.emit("CMPI", {x, 0, 0}); // redundant!
    fn.emit("SEL", {r2, b, a});
    fn.emit("ADDI", {x, x, 1}); // modifies x
    fn.emit("CMPI", {x, 0, 0}); // NOT redundant!
    fn.emit("SEL", {r3, r1, r2});
    fn.emit("END");
    fn.liveOut = {r1, r2, r3};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    int cmpiCnt = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "CMPI") ++cmpiCnt;
    if (cmpiCnt != 2)
      throw std::runtime_error("expected exactly 2 CMPIs after CSE, got " + std::to_string(cmpiCnt));
  }
  // 5. ADDI Xd, Xs, #0; SHLI Xd, #1 -> ADD Xd, Xs, Xs when Xs remains live.
  {
    MachineFunction fn;
    auto x = fn.temp(), y = fn.temp();
    fn.emit("LD_IO", {x, 0, 0, 3});
    fn.emit("ADDI", {y, x, 0});
    fn.emit("SHLI", {y, 1, 3});
    fn.emit("END");
    fn.liveOut = {x, y};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    bool hasAdd = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ADD" && ins.args.size() == 3) hasAdd = true;
      if (ins.opcode == "SHLI" || ins.opcode == "ADDI")
        throw std::runtime_error("expected ADDI #0 + SHLI #1 to fold into ADD Xd, Xs, Xs");
    }
    if (!hasAdd) throw std::runtime_error("expected ADD Xd, Xs, Xs from ADDI #0 + SHLI #1");
  }
}

int main() {
  testWordDemand();
  testParameterOverlap();
  testWritebackOverlap();
  testSimplify();
  testBranches();
  testLabelBarrier();
  testLoopRegisters();
  testWave2CPasses();
  testLdpStpPairing();
  testWave14DPostRAOpts();
  std::mt19937 random(0x310);
  std::mt19937 widths(0x32);
  unsigned folded = 0;
  unsigned changed = 0;
  for (unsigned trial = 0; trial < 512; ++trial) {
    MachineFunction fn;
    std::vector<Operand> active;
    for (int i = 0; i < 120; ++i) {
      fn.group++;
      auto dst = fn.temp();
      if (active.size() < 6 || random()%3 == 0) {
        fn.emit("MOVI", {dst,random()%1024});
        fn.emit("MOVK", {dst,random()%1024,1});
      } else {
        fn.emit(random()%2 ? "ADD" : "MUL", {dst, active[random()%6], active[random()%6]});
        if (trial>=256 && widths()%2)
          fn.emit(widths()%2 ? "ZEROEXT" : "SIGNEXT", {dst,dst,2});
      }
      if (active.size() < 6) active.push_back(dst);
      else active[random()%6] = dst;
      if (i == 60) fn.emit("BAR", {6});
    }
    auto regs = allocate(fn);
    auto original = assemble(fn,regs);
    auto want = simulate(fn,regs);
    auto simplified = fn;
    simplified.liveOut = active;
    simplify(simplified);
    if (trial>=256) {
      auto extensions=[](const MachineFunction& m) {
        return std::count_if(m.body.begin(),m.body.end(),[](const Instruction& op) {
          return op.opcode=="ZEROEXT" || op.opcode=="SIGNEXT";
        });
      };
      folded += extensions(fn)>extensions(simplified);
    }
    auto newRegs = allocate(simplified);
    schedule(simplified,newRegs);
    auto got = simulate(simplified,newRegs);
    // Compare only actual outputs, since temporaries can be renumbered.
    auto baseline = fn;
    baseline.liveOut = active;
    auto oldRegs = allocate(baseline);
    auto expected = simulate(baseline,oldRegs);
    for (auto r : active)
      if (expected[oldRegs[r.value]] != got[newRegs[r.value]])
        throw std::runtime_error("simplification changed output");
    auto before = fn.body;
    schedule(fn,regs);
    if (want != simulate(fn,regs)) throw std::runtime_error("register dependency lost");
    for (size_t i = 0; i < before.size(); ++i)
      if ((before[i].group <= 61) != (fn.body[i].group <= 61) ||
          (before[i].opcode == "BAR") != (fn.body[i].opcode == "BAR"))
        throw std::runtime_error("barrier moved");
    changed += original != assemble(fn,regs);
  }
  if (!changed) throw std::runtime_error("no scheduling exercised");
  if (!folded) throw std::runtime_error("no random word extensions eliminated");

  // Regression test: negative-offset direct X29 spill slots when stackFrameSize > 2040.
  {
    MachineFunction fn;
    std::vector<Operand> live;
    for (int k = 0; k < 32; ++k) {
      ++fn.group;
      auto v = fn.temp();
      fn.emit("LD_IO", {v, 0, int64_t(k * 8), 3});
      live.push_back(v);
    }
    ++fn.group;
    auto acc = fn.temp();
    fn.emit("MOVI", {acc, 0});
    for (auto v : live) {
      ++fn.group;
      fn.emit("ADD", {acc, acc, v});
    }
    fn.liveOut = {acc};
    uint64_t frameSize = 2304;
    uint64_t spillBelow = 0;
    auto regs = spillAndAllocate(fn, frameSize, true, true, &spillBelow);
    if (spillBelow == 0) throw std::runtime_error("expected negative spill slots when frameSize > 2040");
    bool sawNegSpill = false;
    for (const auto& ins : fn.body) {
      if ((ins.opcode == "LD_IO" || ins.opcode == "ST_IO") && ins.args.size() >= 4 &&
          !ins.args[1].virt && ins.args[1].value == 29 &&
          !ins.args[2].virt && ins.args[2].value < 0 && ins.args[2].value >= -2048) {
        sawNegSpill = true;
      }
    }
    if (!sawNegSpill) throw std::runtime_error("expected direct negative-offset X29 LD_IO/ST_IO");
    if (assemble(fn, regs).empty()) throw std::runtime_error("failed to assemble negative spill slots");
  }

  // Regression test: enhanced forward dead-src copy coalescing + redundant CFG copy DCE.
  {
    MachineFunction fn;
    auto vSrc = fn.temp();  // phys 8
    auto vDst = fn.temp();  // phys 9
    auto vDup = fn.temp();  // phys 10
    fn.emit("MOVI", {vSrc, 7});
    fn.emit("ADDI", {vDup, vSrc, 0});
    fn.emit("ADDI", {vDup, vSrc, 0});  // redundant duplicate copy
    fn.emit("ADDI", {vDst, vSrc, 0});  // dead-src copy before MOVK -> ZEROEXT into vSrc
    fn.emit("MOVK", {vDst, 1, 1});
    fn.emit("ZEROEXT", {vSrc, vDst, 2});
    fn.emit("ADD", {vSrc, vSrc, vDup});
    fn.liveOut = {vSrc};
    std::vector<unsigned> regs = {8, 9, 10};
    auto want = simulate(fn, regs);
    optimizeScalarPostRA(fn, regs, true);
    auto got = simulate(fn, regs);
    if (want[8] != got[8]) throw std::runtime_error("post-RA copy opt changed result");
    size_t addi0 = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ADDI" && ins.args.size() == 3 && !ins.args[2].virt && ins.args[2].value == 0)
        ++addi0;
    }
    if (addi0 > 1) throw std::runtime_error("expected redundant + dead-src ADDI #0 eliminated");
  }

  // Post-RA scalar peepholes: disjoint OR->ADDI, CFG SIGNEXT.s32 CSE, scaled-index RMW ADD->LD,
  // ADDI displacement fold into LD_IO, and intra-BB dead X29 store overwrite DCE.
  {
    // 1. Disjoint OR with known constant -> ADDI
    MachineFunction fn;
    auto x = fn.temp(), c1 = fn.temp(), r = fn.temp();
    fn.emit("LD_IO", {x, 0, 0, 3});
    fn.emit("SHLI", {x, 3, 3});
    fn.emit("MOVI", {c1, 1});
    fn.emit("OR", {r, x, c1});
    fn.emit("END");
    fn.liveOut = {r};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    bool hasOr = false, hasAddi1 = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "OR") hasOr = true;
      if (ins.opcode == "ADDI" && ins.args.size() == 3 && !ins.args[2].virt && ins.args[2].value == 1)
        hasAddi1 = true;
    }
    if (hasOr || !hasAddi1) throw std::runtime_error("expected disjoint OR #1 to fold to ADDI #1");
  }
  {
    // 2. Global CFG redundant SIGNEXT.s32 elimination across branch
    MachineFunction fn;
    auto x = fn.temp(), sx = fn.temp(), out = fn.temp();
    fn.emit("LD_IO", {x, 0, 0, 2});
    fn.emit("SIGNEXT", {sx, x, 2});
    fn.emit("CMPI", {sx, 0, 2});
    fn.jump(1, true);
    fn.emit("SIGNEXT", {sx, x, 2}); // redundant across fallthrough
    fn.emit("ADDI", {out, sx, 1});
    fn.emit("END");
    fn.label(1);
    fn.emit("MOVI", {out, 0});
    fn.emit("END");
    fn.liveOut = {out};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    int sextCnt = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "SIGNEXT") ++sextCnt;
    if (sextCnt != 1) throw std::runtime_error("expected redundant CFG SIGNEXT.s32 eliminated");
  }
  {
    // 3. ADDI displacement fold into LD_IO + intra-BB dead X29 store overwrite DCE
    MachineFunction fn;
    auto base = fn.temp(), tmp = fn.temp(), v1 = fn.temp(), v2 = fn.temp();
    fn.emit("LD_IO", {base, 0, 0, 3});
    fn.emit("ADDI", {tmp, base, 16});
    fn.emit("LD_IO", {v1, tmp, 8, 3});
    fn.emit("ST_IO", {v1, 29, 400, 3}); // dead overwrite!
    fn.emit("ZEROEXT", {v2, v1, 2});
    fn.emit("ST_IO", {v2, 29, 400, 3});
    fn.emit("END");
    fn.liveOut = {v2};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    int stCnt = 0;
    bool foldedOff24 = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ST_IO") ++stCnt;
      if (ins.opcode == "LD_IO" && ins.args.size() >= 3 && ins.args[1].virt &&
          !ins.args[2].virt && ins.args[2].value == 24)
        foldedOff24 = true;
    }
    if (!foldedOff24) throw std::runtime_error("expected ADDI #16 + LD_IO #8 to fold to LD_IO #24");
    if (stCnt != 1) throw std::runtime_error("expected dead X29 ST_IO overwrite eliminated");
  }
  {
    // 4. Regression test (fused_indexed_moe hang fix):
    //    Duplicate ADDI copy separated by a non-clobbering op followed by an RMW (SHLI)
    //    on the destination MUST NOT delete both copies in the same DCE sweep.
    MachineFunction fn;
    auto base = fn.temp(); // phys 10
    auto idx  = fn.temp(); // phys 11
    auto dst  = fn.temp(); // phys 9
    auto val  = fn.temp(); // phys 5
    fn.emit("MOVI", {base, 100});
    fn.emit("MOVI", {idx, 7});
    fn.emit("MOVI", {val, 42});
    fn.emit("ADDI", {dst, base, 192});   // stale value in X9 before copies
    fn.emit("ADDI", {dst, idx, 0});      // copy #1: liveAfter says dead (overwritten by copy #2)
    fn.emit("ADDI", {val, val, 1});      // intervening op
    fn.emit("ADDI", {dst, idx, 0});      // copy #2: copyIn says redundant (defined by copy #1)
    fn.emit("SHLI", {dst, 3, 3});        // must shift idx (7 << 3 = 56), NOT stale 292 << 3!
    fn.emit("ADD", {dst, dst, val});     // 56 + 43 = 99
    fn.liveOut = {dst};
    std::vector<unsigned> regs = {10, 11, 9, 5};
    auto want = simulate(fn, regs);
    optimizeScalarPostRA(fn, regs, true);
    auto got = simulate(fn, regs);
    if (want[9] != got[9] || got[9] != 99)
      throw std::runtime_error("duplicate ADDI copy + SHLI miscompiled: expected 99, got " +
                               std::to_string(got[9]));
  }
  {
    // 5. SEL known-bits propagation + SIGNEXT known-bits pruning + ZEROEXT CSE
    MachineFunction fn;
    auto x = fn.temp(), c6 = fn.temp(), c7 = fn.temp(), s = fn.temp(),
         se = fn.temp(), ze1 = fn.temp(), ze2 = fn.temp(), out = fn.temp();
    fn.emit("LD_IO", {x, 0, 0, 3});
    fn.emit("MOVI", {c6, 6});
    fn.emit("MOVI", {c7, 7});
    fn.emit("CMPI", {x, 0, 0});
    fn.emit("SEL", {s, c6, c7, 3});
    fn.emit("SIGNEXT", {se, s, 2});    // redundant: s in {6,7}, bit 31..63 == 0
    fn.emit("ZEROEXT", {ze1, x, 2});
    fn.emit("ZEROEXT", {ze2, x, 2});   // redundant CSE with ze1
    fn.emit("ADD", {out, se, ze1});
    fn.emit("ADD", {out, out, ze2});
    fn.emit("END");
    fn.liveOut = {out};
    auto regs = allocate(fn);
    optimizeScalarPostRA(fn, regs, true);
    int sextCnt = 0, zextCnt = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "SIGNEXT") ++sextCnt;
      if (ins.opcode == "ZEROEXT") ++zextCnt;
    }
    if (sextCnt != 0) throw std::runtime_error("expected SEL-bounded SIGNEXT.s32 eliminated");
    if (zextCnt != 1) throw std::runtime_error("expected duplicate ZEROEXT.u32 CSE'd to 1");
  }
  {
    // 6. Interleaved MOVI+MOVK chain reuse + availIn invalidation safety
    MachineFunction fn;
    auto a = fn.temp(); // phys 1
    auto b = fn.temp(); // phys 2
    auto c = fn.temp(); // phys 3
    auto d = fn.temp(); // phys 4
    fn.emit("MOVI", {a, 0});
    fn.emit("MOVK", {a, 2049, 2});     // a = 0x0801_0000_0000
    fn.emit("MOVI", {b, 0});
    fn.emit("MOVI", {c, 5});           // interleaved between b's MOVI and MOVK
    fn.emit("MOVK", {b, 2049, 2});     // b = 0x0801_0000_0000 (duplicate of a!)
    fn.emit("ADD", {d, b, c});
    fn.liveOut = {d};
    std::vector<unsigned> regs = {1, 2, 3, 4};
    auto want = simulate(fn, regs);
    optimizeScalarPostRA(fn, regs, true);
    auto got = simulate(fn, regs);
    if (want[4] != got[4])
      throw std::runtime_error("interleaved MOVI+MOVK reuse miscompiled");
    int movkCnt = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "MOVK") ++movkCnt;
    if (movkCnt != 1) throw std::runtime_error("expected interleaved duplicate MOVI+MOVK eliminated");
  }
  {
    // 7. Intra-BB constant register forwarding for single-instruction MOVI
    MachineFunction fn;
    auto a = fn.temp(); // phys 1
    auto b = fn.temp(); // phys 2
    auto x = fn.temp(); // phys 3
    auto y = fn.temp(); // phys 4
    fn.emit("LD_IO", {x, 0, 0, 3});    // unknown runtime value
    fn.emit("MOVI", {a, 4096});
    fn.emit("ADD", {x, x, a});
    fn.emit("MOVI", {b, 4096});        // duplicates a (still live and unclobbered)
    fn.emit("ADD", {y, x, b});
    fn.emit("END");
    fn.liveOut = {y};
    std::vector<unsigned> regs = {1, 2, 3, 4};
    optimizeScalarPostRA(fn, regs, true);
    int movi4096 = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "MOVI" && ins.args.size() == 2 && ins.args[1].value == 4096) ++movi4096;
    if (movi4096 != 1) throw std::runtime_error("expected duplicate MOVI #4096 forwarded and deleted");
  }

  std::cout << changed << " rescheduled blocks passed\n";
}
