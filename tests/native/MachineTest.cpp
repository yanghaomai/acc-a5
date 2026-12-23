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

int main() {
  testWordDemand();
  testParameterOverlap();
  testWritebackOverlap();
  testSimplify();
  testBranches();
  testLabelBarrier();
  testLoopRegisters();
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
  std::cout << changed << " rescheduled blocks passed\n";
}
