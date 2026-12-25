// Force the fallback with disjoint paths whose linear intervals overlap.
#include "Machine.h"
#include <set>
#include <stdexcept>

using namespace a5;

static void requireAt(bool condition, int line) {
  if (!condition) throw std::runtime_error("invalid CFG register allocation at line " + std::to_string(line));
}
#define require(cond) requireAt((cond), __LINE__)

static void reject(const MachineFunction& fn) {
  try { allocate(fn); }
  catch (const std::runtime_error&) { return; }
  throw std::runtime_error("unsafe register reuse");
}

static void testPaths() {
  MachineFunction fn;
  auto invariant = fn.temp(), result = fn.temp();
  fn.emit("MOVI",{1,37}); // X1 is live through both paths.
  fn.emit("MOVI",{invariant,9});
  fn.emit("MOVI",{result,3});
  fn.liveOut.push_back(result);
  auto define = [&]() {
    std::vector<Operand> vars;
    for (unsigned i=0; i<25; ++i) {
      ++fn.group;
      vars.push_back(fn.temp());
      fn.emit("MOVI",{vars.back(),i});
    }
    return vars;
  };
  auto consume = [&](const std::vector<Operand>& vars) {
    for (auto r : vars) {
      ++fn.group;
      fn.emit("MOVK",{r,1,1});
      fn.emit("ADD",{r,r,1});
    }
  };
  fn.label(1);
  ++fn.group;
  fn.emit("CMPI",{invariant,2,0});
  fn.jump(2,true);
  auto left = define();
  fn.jump(3,false);
  fn.label(2);
  auto right = define();
  consume(right);
  fn.jump(4,false);
  fn.label(3);
  consume(left);
  fn.label(4);
  ++fn.group;
  fn.jump(1,true);
  fn.emit("END");
  auto regs = allocate(fn);
  require(regs==allocate(fn)); // deterministic with equal-degree candidates
  for (const auto* path : {&left,&right}) {
    std::set<unsigned> used{1,regs.at(result.value),regs.at(invariant.value)};
    for (auto r : *path) used.insert(regs.at(r.value));
    require(used.size()==28 && *used.begin()==1 && *used.rbegin()==28);
  }
  require(!assemble(fn,regs).empty());
  // An extra live-through value leaves no legal color.
  auto extra = fn.temp();
  fn.body.insert(fn.body.begin(),{"MOVI",{extra,2},0});
  fn.liveOut.push_back(extra);
  reject(fn);
}

static void testRebuild() {
  // Both operands must still have the value used at the first DIV.
  for (int clobber : {-1,0,1}) {
    MachineFunction pair;
    auto a = pair.temp(), b = pair.temp(), quotient = pair.temp();
    pair.liveOut = {a,b};
    pair.emit("MOVI",{a,15});
    pair.emit("MOVI",{b,3});
    ++pair.group;
    pair.emit("DIV",{quotient,a,b});
    ++pair.group;
    for (int i=0;i<26;++i) pair.emit("MOVI",{pair.temp(),i});
    ++pair.group;
    if (clobber>=0) {
      auto input = clobber ? b : a;
      pair.emit("ADDI",{input,input,1});
    }
    ++pair.group;
    pair.emit("CMPI",{quotient,5,0});
    pair.emit("END");
    reject(pair);
    bool failed = false;
    try { rematerializeScalars(pair); }
    catch (const std::runtime_error&) { failed = true; }
    require(failed==(clobber>=0));
    if (!failed) require(pair.body[pair.body.size()-3].opcode=="DIV");
  }
  MachineFunction fn;
  // The source cannot be cloned, but a private two-instruction
  // expression that depends on it can be computed after the peak.
  auto src = fn.temp(), saved = fn.temp();
  fn.emit("MOV_SPR2X",{src,1});
  ++fn.group;
  fn.emit("ADDI",{saved,src,1});
  fn.emit("SHLI",{saved,3});
  ++fn.group;
  for (int i=0;i<27;++i) fn.emit("MOVI",{fn.temp(),i});
  ++fn.group;
  fn.emit("CMP",{saved,src,0});
  fn.emit("END");
  reject(fn);
  auto changed = fn;
  auto colors = rematerializeScalars(changed);
  require(allocate(changed)==colors);
  auto& body = changed.body;
  auto n = body.size();
  require(n==fn.body.size() && body[n-4].opcode=="ADDI" && body[n-3].opcode=="SHLI");
  require(body[n-4].args[1].value==src.value && body[n-4].args[0].value!=saved.value);
  require(body[n-4].args[0].value==body[n-3].args[0].value &&
          body[n-3].args[0].value==body[n-2].args[0].value);

  // Reject both the explicit update and a path where the update may
  // execute. A failed attempt must leave the original function intact.
  for (bool branch : {false,true}) {
    auto bad = fn;
    auto end = bad.body.end()-2;
    if (branch) {
      end = bad.body.insert(end,{"JUMPCI",{1},3,-1,true})+1;
      end = bad.body.insert(end,{"MOVK",{src,1,1},3})+1;
      bad.body.insert(end,{"LABEL",{1},3});
    } else bad.body.insert(end,{"ADDI",{src,src,2},3});
    auto size = bad.body.size();
    bool failed = false;
    try { rematerializeScalars(bad); }
    catch (const std::runtime_error&) { failed=true; }
    require(failed && bad.body.size()==size && bad.registers==fn.registers);
  }

  // A read of the immutable launch frame is legal; an ordinary load is not.
  for (bool frame : {true,false}) {
    MachineFunction loads;
    auto value = loads.temp();
    loads.emit("MOV_SPR2X",{0,4});
    loads.emit("MOVK",{0,0,3});
    ++loads.group;
    loads.emit("LD_IO",{value,frame ? 0 : 1,16,2});
    ++loads.group;
    for (int i=0;i<28;++i) loads.emit("MOVI",{loads.temp(),i});
    ++loads.group;
    loads.emit("CMPI",{value,3,0});
    loads.emit("END");
    bool failed = false;
    try { rematerializeScalars(loads); }
    catch (const std::runtime_error&) { failed = true; }
    require(failed!=frame);
  }
}

static void testOperandOrder() {
  // Twenty-six pinned values leave room for two inputs. Computing a
  // shallow operand before b+c would need a third register. An intervening
  // barrier makes the same reordering illegal.
  for (bool barrier : {false,true}) {
    MachineFunction fn;
    for (int i=0; i<26; ++i) {
      auto x = fn.temp();
      fn.emit("MOV_SPR2X",{x,1});
      fn.liveOut.push_back(x);
      ++fn.group;
    }
    auto late = fn.temp(), a = fn.temp(), b = fn.temp(), c = fn.temp();
    fn.emit("MOVI",{late,19});
    ++fn.group;
    for (int i=0; i<10; ++i) fn.emit("NOP",{});
    ++fn.group;
    fn.emit("MOVI",{a,1});
    if (barrier) fn.emit("BAR",{6});
    ++fn.group;
    fn.emit("MOVI",{b,2});
    ++fn.group;
    fn.emit("MOVI",{c,3});
    fn.emit("SHLI",{c,1});
    ++fn.group;
    fn.emit("ADD",{b,b,c});
    ++fn.group;
    fn.emit("ADD",{a,a,b});
    ++fn.group;
    fn.emit("CMP",{a,late,0});
    fn.emit("END");
    reject(fn);
    bool failed = false;
    try { rematerializeScalars(fn); }
    catch (const std::runtime_error&) { failed = true; }
    require(failed==barrier);
    if (!failed) {
      std::vector<int64_t> regs(fn.registers);
      for (const auto& ins : fn.body) {
        auto& x = ins.args;
        if (ins.opcode=="MOVI") regs[x[0].value] = x[1].value;
        if (ins.opcode=="SHLI") regs[x[0].value] <<= x[1].value;
        if (ins.opcode=="ADD") regs[x[0].value] = regs[x[1].value]+regs[x[2].value];
        if (ins.opcode=="CMP") require(regs[x[0].value]==9 && regs[x[1].value]==19);
      }
    }
  }
}

static void testCubeDescriptors() {
  auto descriptor = [](MachineFunction& fn, unsigned hi) {
    ++fn.group;
    auto r = fn.temp();
    fn.emit("MOVI",{r,0});
    fn.emit("MOVK",{r,hi,2});
    fn.emit("LOAD_L1_TO_L0A_2DV2",{r,r,r,r,0,0});
    return r;
  };
  MachineFunction fn;
  auto a = descriptor(fn,0x801);
  descriptor(fn,0x801);
  descriptor(fn,0x802);
  fn.label(1);
  descriptor(fn,0x801);
  auto ordinary = fn;
  simplify(ordinary);
  require(ordinary.body.size()==13);
  simplify(fn,true);
  require(fn.body.size()==11 && fn.body[3].opcode=="LOAD_L1_TO_L0A_2DV2");
  for (unsigned i=0;i<4;++i) require(fn.body[3].args[i].value==a.value);
  require(fn.body[5].opcode=="MOVK" && fn.body[5].args[1].value==0x802);
  require(fn.body[7].opcode=="LABEL" && fn.body[8].opcode=="MOVI");

  MachineFunction updated;
  auto dst=descriptor(updated,0x801);
  updated.emit("SHLI",{dst,1});
  descriptor(updated,0x801);
  simplify(updated,true);
  require(updated.body.size()==7);

  // The unoptimized descriptor dies before a block needing all 28 X registers.
  // Keeping it live through that block is unsafe. Keep both definitions.
  MachineFunction crowded;
  descriptor(crowded,0x801);
  std::vector<Operand> pressure;
  for (unsigned i=0;i<28;++i) {
    ++crowded.group;
    pressure.push_back(crowded.temp());
    crowded.emit("MOVI",{pressure.back(),i+1});
  }
  for (auto r : pressure) {
    ++crowded.group;
    crowded.emit("CMP",{r,r,0});
  }
  descriptor(crowded,0x801);
  auto before=crowded.body.size();
  simplify(crowded,true);
  require(crowded.body.size()==before);
  (void)allocate(crowded);
}

static void testWordExtensions() {
  // Demand may propagate through a shift and a multiply, but not a right
  // shift, another block, or any full-width observer of the result.
  for (int mode=0;mode<6;++mode) {
    MachineFunction fn;
    auto x=fn.temp(), y=fn.temp(), z=fn.temp();
    fn.emit("ZEROEXT",{x,x,2});
    if (mode==1) fn.label(1);
    if (mode==2) fn.emit("ST_IO",{x,y,0,3});
    if (mode==3) fn.emit("SHRI",{x,7});
    if (mode==4) fn.jump(1,true);
    fn.emit("SHLI",{x,3});
    fn.emit("MUL",{z,x,y});
    fn.emit("SIGNEXT",{z,z,2});
    if (mode!=5) fn.emit("MOVI",{x,7});
    fn.emit("END");
    pruneWordExtensions(fn,{1,2,3});
    require((fn.body[0].opcode=="SHLI")==(mode==0));
    require(fn.body[fn.body.size()-(mode==5 ? 2 : 3)].opcode=="SIGNEXT");
  }
  MachineFunction copy;
  auto in=copy.temp(), out=copy.temp();
  copy.emit("SIGNEXT",{out,in,2});
  copy.emit("ZEROEXT",{out,out,2});
  copy.emit("END");
  pruneWordExtensions(copy,{1,2});
  require(copy.body.size()==3);
}

static void testRebuiltForwarding() {
  const std::vector<unsigned> regs{3,4,5};
  MachineFunction fn;
  auto a=fn.temp(), b=fn.temp(), c=fn.temp();
  fn.emit("MOVI",{a,1});
  fn.emit("WAIT_FLAGI",{3,4,1});
  fn.emit("MOVI",{b,1});
  fn.emit("AND",{c,c,b});
  fn.emit("ZEROEXT",{c,c,2});
  fn.emit("MOV_X2SPR",{15,c});
  fn.emit("MOVI",{b,2});
  fn.emit("END");
  auto normal=fn;
  forwardRebuilt(normal,regs);
  require(normal.body.size()==8);
  fn.rebuiltGroups=true;
  forwardRebuilt(fn,regs);
  require(fn.body.size()==6 && fn.body[1].opcode=="WAIT_FLAGI" &&
          fn.body[2].opcode=="AND" && fn.body[2].args[2].value==a.value &&
          fn.body[3].opcode=="MOV_X2SPR");

  // Discarding the upper word of one source is permitted at SIGNEXT,
  // but the later 64-bit store must still see its complete MOVK result.
  MachineFunction upper;
  upper.rebuiltGroups=true;
  upper.emit("MOVI",{a,1});
  upper.emit("ADDI",{b,a,0});
  upper.emit("MOVK",{b,7,2});
  upper.emit("SIGNEXT",{c,b,2});
  upper.emit("ST_IO",{b,0,0,3});
  upper.emit("END");
  forwardRebuilt(upper,regs);
  require(upper.body.size()==6 && upper.body[3].args[1].value==a.value &&
          upper.body[4].args[0].value==b.value);
  for (auto barrier:{"LABEL","VF","JUMPCI"}) {
    MachineFunction cut;
    cut.rebuiltGroups=true;
    cut.emit("MOVI",{a,5});
    if (std::string(barrier)=="JUMPCI") cut.jump(1,true);
    else if (std::string(barrier)=="VF") cut.emit("VF",{a,4});
    else cut.label(1);
    cut.emit("MOVI",{b,5});
    cut.emit("MOV_X2SPR",{15,b});
    cut.emit("MOVI",{b,2});
    forwardRebuilt(cut,regs);
    require(cut.body.size()==5 && cut.body[3].args[1].value==b.value);
  }
  MachineFunction masked;
  masked.rebuiltGroups=true;
  masked.emit("MOVI",{a,0});
  masked.emit("MOVK",{a,32768,1});
  masked.emit("SIGNEXT",{a,a,2});
  masked.emit("END");
  forwardRebuilt(masked,regs);
  require(masked.body.size()==4);
}

static void testForwardingBoundaries() {
  const std::vector<unsigned> regs{3,4,5};
  auto fn=[] {
    MachineFunction f;
    f.rebuiltGroups=true;
    f.registers=3;
    return f;
  };
  auto a=Operand::reg(0), b=Operand::reg(1), c=Operand::reg(2);
  // The physical register, not the virtual ID, is the unit of invalidation.
  for (auto patch:{"MOVK","SHLI","SHRI","SHL","SHR","SBITSET0","SBITSET1"}) {
    auto f=fn();
    f.emit("MOVI",{a,1});
    f.emit("MOVI",{b,1});
    std::string op=patch;
    if (op=="MOVK") f.emit(op,{b,1,1});
    else if (op=="SHLI" || op=="SHRI") f.emit(op,{b,1});
    else f.emit(op,{b,c});
    f.emit("MOV_X2SPR",{13,b});
    forwardRebuilt(f,regs);
    require(f.body.size()==4 && f.body[2].args[0].value==b.value &&
            f.body[3].args[1].value==b.value);
  }
  auto fixed=fn();
  fixed.emit("MOVI",{a,9});
  fixed.emit("MOVI",{b,9});
  fixed.emit("MOVK",{3,1,2});
  fixed.emit("MOV_X2SPR",{13,b});
  forwardRebuilt(fixed,regs);
  require(fixed.body[3].args[1].value==b.value);
  auto reuse=fn();
  reuse.emit("MOVI",{a,1});
  reuse.emit("MOVI",{b,1});
  reuse.emit("MOVI",{c,2});
  reuse.emit("MOV_X2SPR",{13,b});
  forwardRebuilt(reuse,{3,4,3});
  require(reuse.body.back().args[1].value==b.value);
  for (auto name:{"LD","ST","LD_IO","ST_IO","STI_IO_B32"}) {
    auto f=fn();
    f.emit("MOVI",{a,32});
    f.emit("MOVI",{b,32});
    std::string op=name;
    if (op=="STI_IO_B32") f.emit(op,{0,b,4,1});
    else if (op=="LD" || op=="ST") f.emit(op,{c,b,a,2,1});
    else f.emit(op,{c,b,4,2,1});
    f.emit("MOV_X2SPR",{13,b});
    forwardRebuilt(f,regs);
    require(f.body.size()==4 && f.body[2].args[1].value==b.value &&
            f.body[3].args[1].value==b.value);
  }
  // A load destination may alias an older address. Do not introduce a
  // base/destination overlap; keep each load and its independent result.
  auto load=fn();
  load.emit("MOVI",{a,128});
  load.emit("MOVI",{b,128});
  load.emit("LD_IO",{a,b,4,2});
  load.emit("LD_IO",{c,b,4,2});
  load.emit("CMP",{a,c,0});
  forwardRebuilt(load,regs);
  require(load.body.size()==4 && load.body[1].args[1].value==b.value &&
          load.body[3].args[0].value!=load.body[3].args[1].value);
  // A differing high half may not feed a right shift, full-width store
  // or comparison, even when a preceding word extension used the alias.
  auto widths=fn();
  widths.emit("MOVI",{a,65535});
  widths.emit("ADDI",{b,a,0});
  widths.emit("MOVK",{b,32768,3});
  widths.emit("ZEROEXT",{c,b,2});
  widths.emit("CMP",{a,b,0});
  widths.emit("SHRI",{b,63,1});
  widths.emit("ST_IO",{b,0,0,3});
  forwardRebuilt(widths,regs);
  require(widths.body.size()==7 && widths.body[3].args[1].value==a.value &&
          widths.body[4].args[1].value==b.value && widths.body[5].args[0].value==b.value &&
          widths.body[6].args[0].value==b.value);
  for (int shift:{0,31,32,63}) {
    auto f=fn();
    f.emit("MOVI",{a,1});
    f.emit("SHLI",{a,shift,3});
    f.emit("ZEROEXT",{a,a,2});
    forwardRebuilt(f,regs);
    require(f.body.size()==(shift>=32 ? 3u : 2u));
  }
  for (auto name:{"SHLI","SHRI","MOVK"}) for (int bad:{-1,64}) {
    auto f=fn();
    if (std::string(name)=="MOVK") f.emit(name,{a,1,bad<0 ? -1 : 4});
    else f.emit(name,{a,bad});
    f.emit("MOVI",{a,0});
    bool rejected=false;
    try { forwardRebuilt(f,regs); }
    catch(const std::invalid_argument&) { rejected=true; }
    require(rejected && f.body.size()==2);
  }
}

static void testLiteralPatches() {
  MachineFunction f;
  auto a=f.temp(),b=f.temp();
  f.emit("MOVI",{a,0x1234});
  f.emit("MOVK",{a,0xabcd,2});
  f.emit("PUSH_PB",{a,a,a,a});
  f.emit("MOVI",{b,0x4321});
  f.emit("MOVK",{b,0xabcd,2});
  f.emit("MOVI",{b,0x4321});
  f.emit("MOVK",{b,0xabcd,2});
  auto separate=f;
  patchLiterals(separate,{1,2});
  require(separate.body.size()==5 && separate.body[3].opcode=="MOVI");
  patchLiterals(f,{1,1});
  require(f.body.size()==4 && f.body[2].opcode=="PUSH_PB" &&
          f.body[3].opcode=="MOVK" && f.body[3].args[1].value==0x4321 &&
          f.body[3].args[2].value==0);
  // Partial overwrites must clear stale upper bits, including a change
  // to zero. Scalar materialization may be shared across virtual names.
  MachineFunction clear;
  clear.emit("MOVI",{a,5});
  clear.emit("MOVK",{a,99,1});
  clear.emit("MOVK",{a,57,3});
  clear.emit("MOVI",{b,5});
  clear.emit("MOVK",{b,57,3});
  patchLiterals(clear,{7,7});
  require(clear.body.size()==4 && clear.body.back().opcode=="MOVK" &&
          !clear.body.back().args[1].value && clear.body.back().args[2].value==1);

  for (int barrier=0;barrier<6;++barrier) {
    MachineFunction fn;
    fn.emit("MOVI",{a,1});
    fn.emit("MOVK",{a,1,2});
    switch (barrier) {
      case 0: fn.label(2); break;
      case 1: fn.emit("ADDI",{a,a,1}); break;
      case 2: fn.emit("MOVK",{a,3,2}); break;
      case 3: fn.emit("VF",{a,1}); break;
      case 4: fn.emit("JUMPI",{1}); break;
      case 5: fn.emit("MOV_SPR2X",{b,0}); break;
    }
    fn.emit("MOVI",{b,1});
    fn.emit("MOVK",{b,1,2});
    patchLiterals(fn,{3,3});
    require(fn.body.size()==5);
  }
}

static void testFrameReuse() {
  auto make=[]() {
    MachineFunction f;
    f.rebuiltGroups=true;
    f.emit("MOV_SPR2X",{0,4});
    f.emit("MOVK",{0,0,3});
    return f;
  };
  auto load=[](MachineFunction& f,unsigned off=16,unsigned width=2) {
    auto v=f.temp();
    ++f.group;
    f.emit("LD_IO",{v,0,off,width});
    f.body.back().frameArgument=true;
    ++f.group;
    f.emit("MOV_X2SPR",{13,v});
    return v;
  };
  auto apply=[](MachineFunction& f) {
    auto regs=allocate(f);
    reuseFrameLoads(f,regs);
    require(regs==allocate(f));
  };
  auto repeated=make();
  auto first=load(repeated);
  repeated.emit("WAIT_FLAGI",{3,4,1});
  load(repeated);
  apply(repeated);
  require(repeated.body.size()==6 && repeated.body[4].opcode=="WAIT_FLAGI" &&
          repeated.body.back().args[1].value==first.value);
  auto global=make();
  load(global);
  global.label(0);
  load(global);
  global.jump(0,true);
  load(global);
  apply(global);
  require(global.body.size()==8 && global.body[2].opcode=="LD_IO" &&
          global.body.back().args[1].value==global.body[2].args[0].value);
  for (unsigned test=0;test<10;++test) {
    auto f=make();
    auto a=load(f);
    if (test==0) f.body[2].frameArgument=false;
    if (test==1) f.emit("MOVK",{a,2,1});
    if (test==2) f.label(0);
    if (test==3) f.emit("LD_IO",{f.temp(),a,4,2,1});
    if (test==4) f.emit("MOVI",{0,8});
    if (test==5) f.rebuiltGroups=false;
    auto b=load(f,test==6 ? 24 : 16,test==7 ? 3 : 2);
    if (test==8) f.liveOut.push_back(b);
    if (test==9) f.body[0].args[1]=5;
    auto n=f.body.size();
    apply(f);
    require(f.body.size()==n && f.body.back().args[1].value==b.value);
  }
  // A global cache would need a 29th register here. Fall back to the
  // original allocation when the block boundaries forbid local reuse.
  auto peak=make();
  load(peak);
  peak.label(1);
  ++peak.group;
  for (int i=0;i<28;++i) peak.emit("MOVI",{peak.temp(),i});
  ++peak.group;
  load(peak);
  peak.label(2);
  load(peak);
  auto n=peak.body.size();
  apply(peak);
  require(peak.body.size()==n);
}

static void testEarlyFrame() {
  for (int test=0;test<9;++test) {
    MachineFunction f;
    f.rebuiltGroups=true;
    auto a=f.temp(), b=f.temp(), c=f.temp();
    f.emit("MOVI",{a,7});
    if (test==0) f.emit("WAIT_FLAGI",{2,3,1});
    if (test==1) f.emit("LD_IO",{c,0,80,2});
    if (test==2) f.emit("MOVK",{c,1,1});
    if (test==3) f.emit("ADD",{a,b,c});
    if (test==4) f.label(1);
    if (test==5) f.emit("MOV_SPR2X",{a,0},0);
    f.emit("SHLI",{a,5});
    f.emit("LD_IO",{b,0,16,2});
    f.body.back().frameArgument=test!=6;
    if (test==7) f.rebuiltGroups=false;
    // c and b can occupy the same physical register.
    prefetchFrameLoads(f,{4,5,5});
    auto expected=test<5 ? 2u : test==5 ? 3u : test==8 ? 0u : 2u;
    require(f.body.at(expected).opcode=="LD_IO" && f.body[expected].args[2].value==16);
  }
}

static void testCoalesceScalarCopies() {
  MachineFunction base;
  auto src=base.temp(), dst=base.temp(), other=base.temp(), alias=base.temp();
  std::vector<unsigned> regs{1,2,3,1};
  base.emit("MOVI",{src,27});
  base.emit("MOVI",{other,9});
  base.emit("ADDI",{dst,src,0});
  base.emit("MOVI",{alias,4});
  auto direct=base;
  coalesceScalarCopies(direct,regs);
  require(direct.body.size()==3 && direct.body[0].args[0].virt &&
          direct.body[0].args[0].value==dst.value);
  auto unchanged=[&](MachineFunction fn) {
    auto before=assemble(fn,regs);
    coalesceScalarCopies(fn,regs);
    require(assemble(fn,regs)==before);
  };
  auto live=base;
  live.body.pop_back();
  unchanged(live);
  live.emit("ADD",{alias,other,src});
  unchanged(live);
  for (auto use:{src,dst,alias,Operand(2)}) {
    auto intervening=base;
    intervening.body[1]={"ADDI",{other,use,1},0};
    unchanged(intervening);
  }
  auto inPlace=base;
  inPlace.body[3]={"SHLI",{alias,1},0};
  unchanged(inPlace);
  auto boundary=base;
  boundary.body[1]={"LABEL",{12},0};
  unchanged(boundary);
  auto pc=base;
  pc.emit("MOV_SPR2X",{other,0});
  unchanged(pc);
  auto self=base;
  self.body[2].args[0]=alias;
  coalesceScalarCopies(self,regs);
  require(self.body.size()==3 && self.body[0].args[0].value==src.value);
}

// Exercise chains and register aliases using physical-register semantics.
// Comparing every live-out slot also catches moves dropped across a later use.
static void testCopyChains() {
  std::vector<unsigned> regs{1,2,3,4,5,1,2,3,4,5};
  auto run=[&](const MachineFunction& fn) {
    std::vector<uint64_t> slot{0,10,20,30,40,50};
    for (const auto& ins:fn.body) {
      const auto& a=ins.args;
      auto val=[&](size_t j) {
        return a[j].virt ? slot.at(regs.at(a[j].value)) : uint64_t(a[j].value);
      };
      slot.at(regs.at(a[0].value)) = ins.opcode=="MOVI" ? val(1) : val(1)+val(2);
    }
    return slot;
  };
  uint32_t seed=117;
  auto next=[&]() { seed=1664525u*seed+1013904223u; return seed>>8; };
  auto reg=[&]() { return Operand::reg(next()%regs.size()); };
  unsigned removed=0;
  for (unsigned trial=0; trial<512; ++trial) {
    MachineFunction fn;
    fn.registers=regs.size();
    for (unsigned i=0; i<64; ++i) {
      switch (next()%4) {
      case 0: fn.emit("MOVI",{reg(),next()%1024}); break;
      case 1: fn.emit("ADD",{reg(),reg(),reg()}); break;
      default: fn.emit("ADDI",{reg(),reg(),0}); break;
      }
    }
    auto before=run(fn);
    coalesceScalarCopies(fn,regs);
    require(run(fn)==before);
    removed+=64-fn.body.size();
  }
  require(removed>0);
}

static void testOptimizeScalarPostRA() {
  // Verify global known-u32 ZEROEXT pruning, frame-load CSE, and forward copy
  // propagation on a MachineFunction with rebuiltGroups == false.
  MachineFunction fn;
  auto a = fn.temp(), b = fn.temp(), c = fn.temp(), d = fn.temp();
  std::vector<unsigned> regs{1, 2, 3, 4};
  fn.emit("LD_IO", {a, 0, 40, 3});
  fn.body.back().frameArgument = true;
  fn.emit("MOVI", {b, 7});
  fn.emit("ZEROEXT", {b, b, 2});     // redundant: MOVI already known-u32
  fn.emit("ZEROEXT", {c, b, 2});     // becomes copy, forwarded into OR & deleted
  fn.emit("OR", {d, c, b});          // OR of two known-u32 -> known-u32
  fn.emit("ZEROEXT", {d, d, 2});     // redundant: OR of two known-u32
  fn.emit("LD_IO", {a, 0, 40, 3});   // redundant frame reload into same reg
  fn.body.back().frameArgument = true;
  fn.emit("ADD", {a, a, d});
  fn.emit("END", {});
  fn.liveOut = {a};
  optimizeScalarPostRA(fn, regs);
  for (const auto& ins : fn.body) require(ins.opcode != "ZEROEXT");
  unsigned ldCount = 0;
  for (const auto& ins : fn.body) if (ins.opcode == "LD_IO") ++ldCount;
  require(ldCount == 1);
  // Expected: LD_IO(a), MOVI(b), OR(d,b,b), ADD(a,a,d), END
  require(fn.body.size() == 5);
}

static void testOptimizeScalarPostRARound2() {
  // 1. Global backward dead-high-half ZEROEXT pruning across BBs + narrow ST_IO + AND(knownU32)
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), c = fn.temp(), d = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4};
    fn.emit("LD_IO", {a, 0, 16, 2});
    fn.body.back().frameArgument = true;
    fn.emit("ZEROEXT", {a, a, 2}); // dead high-half: only feeds narrow ST_IO and AND with MOVI
    fn.emit("MOVI", {b, 255});
    fn.emit("CMPI", {b, 0, 0});
    fn.emit("JUMPCI", {1});
    fn.body.back().symbolic = true;
    fn.emit("AND", {c, a, b});     // b is knownU32 -> high-half of a not needed
    fn.emit("JUMPI", {2});
    fn.body.back().symbolic = true;
    fn.emit("LABEL", {1});
    fn.emit("ST_IO", {a, 29, 0, 2}); // 32-bit store -> high-half of a not needed
    fn.emit("ADDI", {c, b, 0});
    fn.emit("LABEL", {2});
    fn.emit("ADDI", {d, c, 0});
    fn.emit("END", {});
    fn.liveOut = {d};
    optimizeScalarPostRA(fn, regs);
    for (const auto& ins : fn.body)
      require(!(ins.opcode == "ZEROEXT" && ins.args.size() >= 3 && ins.args[2].value == 2));
  }

  // 2. Global forward MOVI+MOVK reuse, algebraic ADD #0 folding, X29 spill-slot forwarding & DCE
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), c = fn.temp(), d = fn.temp(), z = fn.temp(), x = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6};
    fn.emit("MOVI", {a, 0x1234});
    fn.emit("MOVK", {a, 0x5678, 1});
    fn.emit("MOVI", {z, 0});
    fn.emit("LD_IO", {x, 0, 8, 3});   // non-frame runtime value in x
    fn.emit("ST_IO", {x, 29, 32, 3}); // store x to X29+32
    fn.emit("MOVI", {b, 0x1234});     // redundant 2-insn constant rebuild -> ADDI b, a, 0 -> forwarded
    fn.emit("MOVK", {b, 0x5678, 1});
    fn.emit("LD_IO", {c, 29, 32, 3}); // X29 reload -> forwarded from x
    fn.emit("ADD", {d, b, z});        // ADD with known 0 -> ADDI d, b, 0
    fn.emit("ADD", {d, d, c});        // becomes ADD d, a, x
    fn.emit("END", {});
    fn.liveOut = {d};
    optimizeScalarPostRA(fn, regs);
    unsigned movkCount = 0, ldCount = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "MOVK") ++movkCount;
      if (ins.opcode == "LD_IO") ++ldCount;
    }
    require(movkCount == 1);
    require(ldCount == 1); // only the initial LD_IO(x), X29 reload eliminated
  }

  // 3. Forward dead-src RMW copy coalescing (ADDI dst, src, #0; SHLI dst, #3; ADD ...)
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), c = fn.temp();
    std::vector<unsigned> regs{1, 2, 3};
    fn.emit("LD_IO", {a, 0, 8, 3});
    fn.body.back().frameArgument = true;
    fn.emit("LABEL", {1}); // block boundary prevents backward coalescing into LD_IO
    fn.emit("ADDI", {b, a, 0}); // a is dead after this copy!
    fn.emit("SHLI", {b, 3, 3});
    fn.emit("ADD", {c, b, b});
    fn.emit("END", {});
    fn.liveOut = {c};
    optimizeScalarPostRA(fn, regs);
    for (const auto& ins : fn.body) require(ins.opcode != "ADDI");
  }

  // 4. X29 spill-slot alias safety: non-X29 store invalidates X29 reload forwarding
  {
    MachineFunction fn;
    auto a = fn.temp(), ptr = fn.temp(), c = fn.temp();
    std::vector<unsigned> regs{1, 2, 3};
    fn.emit("MOVI", {a, 42});
    fn.emit("ADDI", {ptr, 29, 16});
    fn.emit("ST_IO", {a, 29, 16, 3});
    fn.emit("ST_IO", {a, ptr, 0, 3}); // indirect store may alias X29+16!
    fn.emit("LD_IO", {c, 29, 16, 3}); // MUST NOT be eliminated!
    fn.emit("END", {});
    fn.liveOut = {c};
    optimizeScalarPostRA(fn, regs);
    unsigned ldCount = 0;
    for (const auto& ins : fn.body) if (ins.opcode == "LD_IO") ++ldCount;
    require(ldCount == 1);
  }
}

static void testOptRegallocRound3() {
  // 1. Move-affinity coalescing hints in allocate(..., optRegalloc=true)
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), c = fn.temp();
    ++fn.group; fn.emit("MOVI", {a, 11});
    ++fn.group; fn.emit("ADDI", {b, a, 0}); // a dies here -> coalesce b with a
    ++fn.group; fn.emit("ADDI", {c, b, 0}); // b dies here -> coalesce c with b
    ++fn.group; fn.emit("END", {});
    fn.liveOut = {c};
    auto regs = allocate(fn, /*optRegalloc=*/true);
    require(regs[a.value] == regs[b.value]);
    require(regs[b.value] == regs[c.value]);
  }

  // 2. Rematerialization of 1-inst MOVI, 2-inst MOVI+MOVK, and frame-arg LD_IO X0
  {
    MachineFunction fn;
    // 3 prologue rematerializable values: 1-inst MOVI, 2-inst MOVI+MOVK, and frameArgument LD_IO X0
    auto c1 = fn.temp();
    ++fn.group; fn.emit("MOVI", {c1, 123});
    auto c2 = fn.temp();
    ++fn.group; fn.emit("MOVI", {c2, 0x1111});
    ++fn.group; fn.emit("MOVK", {c2, 0x2222, 1});
    auto fa = fn.temp();
    ++fn.group; fn.emit("LD_IO", {fa, 0, 64, 3});
    fn.body.back().frameArgument = true;
    // 26 non-rematerializable computed values (from LD_IO non-frame)
    std::vector<Operand> live;
    for (int i = 0; i < 26; ++i) {
      auto v = fn.temp();
      ++fn.group;
      fn.emit("LD_IO", {v, 29, i * 8, 3});
      live.push_back(v);
    }
    // All 29 values live simultaneously across a sequence of uses
    auto acc = fn.temp();
    ++fn.group; fn.emit("MOVI", {acc, 0});
    for (auto v : live) { ++fn.group; fn.emit("ADD", {acc, acc, v}); }
    ++fn.group; fn.emit("ADD", {acc, acc, c1});
    ++fn.group; fn.emit("ADD", {acc, acc, c2});
    ++fn.group; fn.emit("ADD", {acc, acc, fa});
    ++fn.group; fn.emit("END", {});
    fn.liveOut = {acc};

    MachineFunction baseFn = fn;
    uint64_t baseFrame = 0;
    (void)spillAndAllocate(baseFn, baseFrame, /*optRegalloc=*/false);

    uint64_t optFrame = 0;
    auto regs = spillAndAllocate(fn, optFrame, /*optRegalloc=*/true);
    require(optFrame < baseFrame); // rematerialization avoids stack slots!
    unsigned stCount = 0;
    for (const auto& ins : fn.body) if (ins.opcode == "ST_IO") ++stCount;
    require(stCount == 0); // all spilled values were rematerialized, 0 ST_IO!
    require(regs.size() == fn.registers);
  }

  // 3. Loop-aware spill cost: hot inner-loop variable is NOT spilled ahead of cold prologue values
  {
    MachineFunction fn;
    auto hot = fn.temp();
    ++fn.group; fn.emit("LD_IO", {hot, 29, 0, 3});
    std::vector<Operand> cold;
    for (int i = 0; i < 29; ++i) {
      auto v = fn.temp();
      ++fn.group; fn.emit("LD_IO", {v, 29, (i + 1) * 8, 3});
      cold.push_back(v);
    }
    // Loop using `hot`
    ++fn.group; fn.label(10);
    ++fn.group; fn.emit("ADDI", {hot, hot, 1});
    ++fn.group; fn.emit("CMPI", {hot, 100, 0});
    ++fn.group; fn.jump(10, true);
    // Cold uses after loop
    auto out = fn.temp();
    ++fn.group; fn.emit("ADDI", {out, hot, 0});
    for (auto v : cold) { ++fn.group; fn.emit("ADD", {out, out, v}); }
    ++fn.group; fn.emit("END", {});
    fn.liveOut = {out};

    uint64_t frame = 0;
    (void)spillAndAllocate(fn, frame, /*optRegalloc=*/true);
    // Verify no ST_IO / LD_IO spill instructions were inserted inside the loop [LABEL 10 .. JUMPCI 10].
    bool inLoop = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "LABEL" && ins.args[0].value == 10) inLoop = true;
      if (inLoop) require(ins.opcode != "ST_IO" && ins.opcode != "LD_IO");
      if (ins.symbolic && ins.opcode == "JUMPCI") inLoop = false;
    }
  }
}

static void testOptConstReuseRound3() {
  // Simulate 64-bit scalar register values for MOVI/MOVK/ADDI/SUBI/ADD/END
  auto simulate64 = [](const MachineFunction& fn, const std::vector<unsigned>& regs) {
    std::array<uint64_t, 32> r{};
    auto getR = [&](Operand o) { return o.virt ? regs.at(o.value) : unsigned(o.value); };
    for (const auto& ins : fn.body) {
      const auto& op = ins.opcode;
      const auto& a = ins.args;
      if (op == "MOVI") r[getR(a[0])] = uint64_t(a[1].value) & 0xffffULL;
      else if (op == "MOVK") {
        unsigned sh = 16u * unsigned(a[2].value);
        r[getR(a[0])] = (r[getR(a[0])] & ~(0xffffULL << sh)) |
                        ((uint64_t(a[1].value) & 0xffffULL) << sh);
      } else if (op == "ADDI") r[getR(a[0])] = r[getR(a[1])] + uint64_t(a[2].value);
      else if (op == "SUBI") r[getR(a[0])] = r[getR(a[1])] - uint64_t(a[2].value);
      else if (op == "ADD") r[getR(a[0])] = r[getR(a[1])] + r[getR(a[2])];
    }
    return r;
  };

  auto emitConst64 = [](MachineFunction& fn, Operand dst, uint64_t v) {
    fn.emit("MOVI", {dst, int64_t(v & 0xffffULL)});
    for (int h = 1; h < 4; ++h) {
      uint16_t part = uint16_t((v >> (16 * h)) & 0xffffULL);
      if (part) fn.emit("MOVK", {dst, int64_t(part), h});
    }
  };

  // 1. ADDI, SUBI, 2-inst ADDI+MOVK, and in-place 1-inst MOVK delta reuse
  {
    MachineFunction fn;
    auto r1 = fn.temp(), r2 = fn.temp(), r3 = fn.temp(), r4 = fn.temp(), acc = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5};
    uint64_t c0 = 0x0001000200031000ULL;
    uint64_t c1 = c0 + 128ULL;             // ADDI r2, r1, #128 (1 inst vs 4)
    uint64_t c2 = c0 - 64ULL;              // SUBI r3, r1, #64  (1 inst vs 4)
    uint64_t c3 = 0x0001000900031000ULL;   // ADDI r4, r1, #0 + MOVK r4, #9, #2 (2 inst vs 4)
    uint64_t c4 = 0x0001000200039999ULL;   // in-place MOVK r1, #0x9999, #0 (1 inst vs 4)
    emitConst64(fn, r1, c0);
    emitConst64(fn, r2, c1);
    emitConst64(fn, r3, c2);
    emitConst64(fn, r4, c3);
    fn.emit("ADD", {acc, r1, r2});
    fn.emit("ADD", {acc, acc, r3});
    fn.emit("ADD", {acc, acc, r4});
    emitConst64(fn, r1, c4);
    fn.emit("ADD", {acc, acc, r1});
    fn.emit("END", {});
    fn.liveOut = {acc};

    size_t beforeCount = fn.body.size();
    auto beforeState = simulate64(fn, regs);
    optimizeScalarPostRA(fn, regs, /*optConstReuse=*/true);
    auto afterState = simulate64(fn, regs);
    require(afterState[5] == beforeState[5]);
    require(fn.body.size() <= beforeCount - 10); // saved 3 + 3 + 2 + 3 = 11 instructions!
  }

  // 2. patchLiterals preserves known constants across ST_IO, CMP, LD_IO(other reg)
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp();
    std::vector<unsigned> regs{1, 2};
    fn.emit("MOVI", {a, 0x1000});
    fn.emit("MOVK", {a, 0x2000, 1});
    fn.emit("ST_IO", {a, 29, 0, 3});
    fn.emit("CMP", {a, b, 0});
    fn.emit("LD_IO", {b, 0, 8, 3});
    fn.emit("MOVI", {a, 0x1000});
    fn.emit("MOVK", {a, 0x3000, 1}); // only halfword 1 differs -> patched to single MOVK!
    patchLiterals(fn, regs);
    unsigned moviCount = 0;
    for (const auto& ins : fn.body) if (ins.opcode == "MOVI") ++moviCount;
    require(moviCount == 1);
  }
}

static void testOptRegallocSplit() {
  // 1. Exact CFG stack-slot reuse across two disjoint over-pressure phases.
  {
    MachineFunction fn;
    auto acc = fn.temp();
    ++fn.group; fn.emit("MOVI", {acc, 0});
    for (int phase = 0; phase < 2; ++phase) {
      if (phase == 1) { ++fn.group; fn.jump(101, false); }
      ++fn.group; fn.label(100 + phase);
      std::vector<Operand> vals;
      for (int i = 0; i < 32; ++i) {
        auto v = fn.temp();
        ++fn.group; fn.emit("LD_IO", {v, 29, i * 8, 3});
        vals.push_back(v);
      }
      for (auto v : vals) { ++fn.group; fn.emit("ADD", {acc, acc, v}); }
    }
    ++fn.group; fn.emit("END", {});
    fn.liveOut = {acc};

    MachineFunction noSplit = fn;
    uint64_t frameNoSplit = 256;
    (void)spillAndAllocate(noSplit, frameNoSplit, /*optRegalloc=*/true, /*optRegallocSplit=*/false);

    uint64_t frameSplit = 256;
    auto regs = spillAndAllocate(fn, frameSplit, /*optRegalloc=*/true, /*optRegallocSplit=*/true);
    require(frameSplit < frameNoSplit);
    require(regs.size() == fn.registers);
  }

  // 2. Immutable MOV_SPR2X (BLOCKID=1, SUBBLOCKID=96) + 3-inst MOVI+MOVK+MOVK rematerialization;
  //    mutable MOV_SPR2X (CTRL=3) is NOT rematerialized.
  {
    MachineFunction fn;
    auto blkId = fn.temp(), subId = fn.temp(), c3 = fn.temp();
    ++fn.group; fn.emit("MOV_SPR2X", {blkId, 1});
    ++fn.group; fn.emit("MOV_SPR2X", {subId, 96});
    ++fn.group; fn.emit("MOVI", {c3, 0x1111});
    ++fn.group; fn.emit("MOVK", {c3, 0x2222, 1});
    ++fn.group; fn.emit("MOVK", {c3, 0x3333, 2});
    std::vector<Operand> live;
    for (int i = 0; i < 26; ++i) {
      auto v = fn.temp();
      ++fn.group; fn.emit("LD_IO", {v, 29, i * 8, 3});
      live.push_back(v);
    }
    auto acc = fn.temp();
    ++fn.group; fn.emit("MOVI", {acc, 0});
    for (auto v : live) { ++fn.group; fn.emit("ADD", {acc, acc, v}); }
    ++fn.group; fn.emit("ADD", {acc, acc, blkId});
    ++fn.group; fn.emit("ADD", {acc, acc, subId});
    ++fn.group; fn.emit("ADD", {acc, acc, c3});
    ++fn.group; fn.emit("END", {});
    fn.liveOut = {acc};

    uint64_t frame = 256;
    auto regs = spillAndAllocate(fn, frame, /*optRegalloc=*/true, /*optRegallocSplit=*/true);
    unsigned stCount = 0;
    for (const auto& ins : fn.body) if (ins.opcode == "ST_IO") ++stCount;
    require(stCount == 0);
    require(frame == 256);
    require(regs.size() == fn.registers);
  }

  // 3. Loop-invariant spill promotion hoists read-only spill LD_IO out of inner loop.
  {
    MachineFunction fn;
    // Prologue: 28 non-remat values live across a peak before the loop.
    std::vector<Operand> vals;
    for (int i = 0; i < 30; ++i) {
      auto v = fn.temp();
      ++fn.group; fn.emit("LD_IO", {v, 29, i * 8, 3});
      vals.push_back(v);
    }
    // High-pressure region using vals[0..28] so vals[29] is spilled (or vice versa).
    auto acc = fn.temp();
    ++fn.group; fn.emit("MOVI", {acc, 0});
    for (int i = 0; i < 29; ++i) {
      ++fn.group; fn.emit("ADD", {acc, acc, vals[i]});
    }
    // Inner loop with low register pressure using vals[29] (read-only inside loop).
    auto idx = fn.temp();
    ++fn.group; fn.emit("MOVI", {idx, 0});
    ++fn.group; fn.label(20);
    ++fn.group; fn.emit("ADD", {acc, acc, vals[29]});
    ++fn.group; fn.emit("ADDI", {idx, idx, 1});
    ++fn.group; fn.emit("CMPI", {idx, 16, 0});
    ++fn.group; fn.jump(20, true);
    ++fn.group; fn.emit("END", {});
    fn.liveOut = {acc};

    uint64_t frame = 256;
    auto regs = spillAndAllocate(fn, frame, /*optRegalloc=*/true, /*optRegallocSplit=*/true);
    require(regs.size() == fn.registers);
    // Inside loop [LABEL 20 .. JUMPCI 20], there must be zero spill LD_IO [X29, >=256].
    bool inLoop = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "LABEL" && ins.args[0].value == 20) inLoop = true;
      if (inLoop && ins.opcode == "LD_IO" && !ins.args[1].virt && ins.args[1].value == 29 &&
          !ins.args[2].virt && ins.args[2].value >= 256) {
        require(false);
      }
      if (ins.symbolic && ins.opcode == "JUMPCI") inLoop = false;
    }
  }

  // 4. spillBase-aware optimizeScalarPostRA forwards compiler spill slots across non-X29 stores,
  //    while still invalidating user alloca slots (< spillBase).
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), ptr = fn.temp(), c1 = fn.temp(), c2 = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5};
    fn.emit("MOV_SPR2X", {a, 1});
    fn.emit("MOV_SPR2X", {b, 16});
    fn.emit("ADDI", {ptr, 29, 16});
    fn.emit("ST_IO", {a, 29, 16, 3});  // user alloca (< spillBase=64)
    fn.emit("ST_IO", {b, 29, 64, 3});  // compiler spill slot (>= spillBase=64)
    fn.emit("ST_IO", {a, ptr, 0, 3});  // indirect store: invalidates 16, NOT 64!
    fn.emit("LD_IO", {c1, 29, 16, 3}); // MUST remain
    fn.emit("LD_IO", {c2, 29, 64, 3}); // MUST be forwarded/eliminated!
    fn.emit("END", {});
    fn.liveOut = {c1, c2};
    optimizeScalarPostRA(fn, regs, /*optConstReuse=*/false, /*spillBase=*/64);
    unsigned ld16 = 0, ld64 = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "LD_IO" && !ins.args[1].virt && ins.args[1].value == 29) {
        if (ins.args[2].value == 16) ++ld16;
        if (ins.args[2].value == 64) ++ld64;
      }
    }
    require(ld16 == 1 && ld64 == 0);
  }
}

void testRound11BMachineLICMAndCopyElim() {
  // 1. Machine-Level LICM: hoist loop-invariant MOVI+MOVK, ADDI X29, and ADDI+SHLI
  //    into loop preheader when free physical regs exist, without clobbering live-across regs.
  {
    MachineFunction fn;
    auto iv = fn.temp();      // X1
    auto acc = fn.temp();     // X2
    auto invSrc = fn.temp();  // X3 (read-only inside loop)
    auto liveAcross = fn.temp(); // X4 (live across loop, MUST NOT be clobbered!)
    auto tmp1 = fn.temp();    // X5
    auto tmp2 = fn.temp();    // X6
    auto tmp3 = fn.temp();    // X7
    auto f1 = fn.temp(), f2 = fn.temp(), f3 = fn.temp(); // X8, X9, X10 (dead in loop -> free!)
    std::vector<unsigned> regs{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};

    fn.emit("MOVI", {iv, 0});
    fn.emit("MOVI", {acc, 0});
    fn.emit("MOVI", {invSrc, 7});
    fn.emit("LD_IO", {liveAcross, 0, 16, 3});
    fn.body.back().frameArgument = true;
    fn.emit("MOVI", {f1, 1});
    fn.emit("MOVI", {f2, 2});
    fn.emit("MOVI", {f3, 3});
    fn.emit("ADD", {acc, acc, f1});
    fn.emit("ADD", {acc, acc, f2});
    fn.emit("ADD", {acc, acc, f3});
    fn.label(100);
    // Loop-invariant 2-inst MOVI+MOVK chain
    fn.emit("MOVI", {tmp1, 16384});
    fn.emit("MOVK", {tmp1, 1, 1});
    fn.emit("ADD", {acc, acc, tmp1});
    // Loop-invariant ADDI Xd, X29, #64
    fn.emit("ADDI", {tmp2, 29, 64});
    fn.emit("ADD", {acc, acc, tmp2});
    // Loop-invariant ADDI+SHLI from read-only invSrc
    fn.emit("ADDI", {tmp3, invSrc, 0});
    fn.emit("SHLI", {tmp3, 5, 3});
    fn.emit("ADD", {acc, acc, tmp3});
    // Loop backedge
    fn.emit("ADDI", {iv, iv, 1});
    fn.emit("CMPI", {iv, 16, 0});
    fn.jump(100, true);
    fn.emit("ADD", {acc, acc, liveAcross});
    fn.emit("END", {});
    fn.liveOut = {acc};

    optimizeScalarPostRA(fn, regs, /*optConstReuse=*/true);

    // Verify inside loop [LABEL 100 .. JUMPCI 100] there are zero MOVI/MOVK/ADDI X29/SHLI!
    bool inLoop = false;
    unsigned loopMovi = 0, loopMovk = 0, loopX29 = 0, loopShli = 0;
    bool clobberedX4 = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "LABEL" && ins.args[0].value == 100) inLoop = true;
      if (inLoop) {
        if (ins.opcode == "MOVI") ++loopMovi;
        if (ins.opcode == "MOVK") ++loopMovk;
        if (ins.opcode == "ADDI" && ins.args.size() == 3 && !ins.args[1].virt && ins.args[1].value == 29) ++loopX29;
        if (ins.opcode == "SHLI") ++loopShli;
      } else if (ins.opcode == "MOVI" || ins.opcode == "ADDI" || ins.opcode == "SHLI") {
        // After initial MOVI liveAcross, 99, no preheader instruction may write X4.
        if (!ins.args.empty() && ins.args[0].virt && regs[ins.args[0].value] == 4 &&
            !(ins.opcode == "MOVI" && ins.args[1].value == 99)) {
          clobberedX4 = true;
        }
      }
      if (ins.symbolic && ins.opcode == "JUMPCI") inLoop = false;
    }
    require(loopMovi == 0 && loopMovk == 0 && loopX29 == 0 && loopShli == 0);
    require(!clobberedX4);
  }

  // 2. Reverse-direction copy propagation unlocks loop-counter backward coalescing:
  //    ADDI X9, X7, #1; ADDI X7, X9, #0; CMPI X9, #3 -> ADDI X7, X7, #1; CMPI X7, #3.
  {
    MachineFunction fn;
    auto iv = fn.temp();   // X7
    auto tmp = fn.temp();  // X9
    std::vector<unsigned> regs{7, 9};
    fn.emit("MOVI", {iv, 0});
    fn.label(1);
    fn.emit("ADDI", {tmp, iv, 1});
    fn.emit("ADDI", {iv, tmp, 0});
    fn.emit("CMPI", {tmp, 3, 1});
    fn.jump(1, true);
    fn.emit("END", {});
    fn.liveOut = {iv};

    optimizeScalarPostRA(fn, regs, /*optConstReuse=*/true);
    unsigned addi0 = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ADDI" && ins.args.size() == 3 && ins.args[2].value == 0) ++addi0;
    }
    require(addi0 == 0);
  }

  // 3. Global CFG forward copy propagation across branch + DCE deletes ADDI #0.
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), c = fn.temp(), d = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4};
    fn.emit("MOV_SPR2X", {a, 1});
    fn.emit("MOV_SPR2X", {c, 16});
    fn.emit("ADDI", {b, a, 0});
    fn.emit("CMPI", {c, 0, 0});
    fn.jump(2, true);
    fn.emit("ADDI", {d, b, 5});
    fn.jump(3, false);
    fn.label(2);
    fn.emit("ADDI", {d, b, 9});
    fn.label(3);
    fn.emit("END", {});
    fn.liveOut = {d};

    optimizeScalarPostRA(fn, regs, /*optConstReuse=*/true);
    unsigned addi0 = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ADDI" && ins.args.size() == 3 && ins.args[2].value == 0) ++addi0;
    }
    require(addi0 == 0);
  }

  // 4. Regression: reverse copy prop MUST stop at an instruction that both reads
  //    and writes src (e.g. ADDI X13, X15, #0; ADD X15, X16, X15; ST_IO X14, [X15])
  //    so subsequent uses of the NEW src are never rewritten to dst!
  {
    MachineFunction fn;
    auto base = fn.temp(); // X16
    auto idx = fn.temp();  // X15
    auto copy = fn.temp(); // X13
    auto val = fn.temp();  // X14
    std::vector<unsigned> regs{16, 15, 13, 14};
    fn.emit("ADDI", {base, 29, 664});
    fn.emit("MOV_SPR2X", {idx, 1});
    fn.emit("MOV_SPR2X", {val, 16});
    fn.emit("ADDI", {copy, idx, 0});
    fn.emit("ADD", {idx, base, idx});
    fn.emit("ST_IO", {val, idx, 0, 0});
    fn.emit("END", {});
    fn.liveOut = {copy};

    optimizeScalarPostRA(fn, regs, /*optConstReuse=*/true);
    bool foundAdd = false, foundStWithIdx = false;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "ADD") foundAdd = true;
      if (ins.opcode == "ST_IO" && ins.args.size() >= 2 && regs[ins.args[1].value] == 15)
        foundStWithIdx = true;
    }
    require(foundAdd && foundStWithIdx);
  }
}

static void testWave15BScalarPasses() {
  // 1. Redundant X29 + imm materialization elimination (Avail::kind = 6)
  {
    MachineFunction fn;
    auto a = fn.temp(), b = fn.temp(), c = fn.temp();
    std::vector<unsigned> regs{1, 2, 3};
    fn.emit("ADDI", {a, 29, 1800});
    fn.emit("LD_IO", {b, a, 0, 3});
    fn.emit("ADDI", {a, 29, 1800}); // redundant: X1 already holds X29 + 1800
    fn.emit("ADD", {c, b, a});
    fn.emit("END", {});
    fn.liveOut = {c};
    optimizeScalarPostRA(fn, regs, true, 2048);
    unsigned x29Addi = 0;
    for (const auto& ins : fn.body)
      if (ins.opcode == "ADDI" && ins.args.size() == 3 && !ins.args[1].virt && ins.args[1].value == 29)
        ++x29Addi;
    require(x29Addi == 1);
  }

  // 2. Scaled indexed LD formation: ADDI tmp, idx, 0; SHLI tmp, #3; ADD addr, base, tmp; LD_IO dst, [addr], #0, 3
  //    -> LD dst, [base], idx, 3 (with SHLI + ADD deleted by DCE!)
  {
    MachineFunction fn;
    auto base = fn.temp(), idx = fn.temp(), tmp = fn.temp(), addr = fn.temp(), dst = fn.temp();
    std::vector<unsigned> regs{1, 2, 3, 4, 5};
    fn.emit("LD_IO", {base, 0, 8, 3});
    fn.body.back().frameArgument = true;
    fn.emit("LD_IO", {idx, 0, 16, 3});
    fn.body.back().frameArgument = true;
    fn.emit("ADDI", {tmp, idx, 0});
    fn.emit("SHLI", {tmp, 3, 3});
    fn.emit("ADD", {addr, base, tmp});
    fn.emit("LD_IO", {dst, addr, 0, 3});
    fn.emit("END", {});
    fn.liveOut = {dst};
    optimizeScalarPostRA(fn, regs, true, 2048);
    unsigned ldCount = 0, shliCount = 0, addCount = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "LD") ++ldCount;
      if (ins.opcode == "SHLI") ++shliCount;
      if (ins.opcode == "ADD") ++addCount;
    }
    require(ldCount == 1 && shliCount == 0 && addCount == 0);
  }

  // 3. Post-RA SHRI #32 + SHLI #32 + OR -> single INSERT 0, 31
  {
    MachineFunction fn;
    auto hi = fn.temp(), lo = fn.temp();
    std::vector<unsigned> regs{1, 2};
    fn.emit("LD_IO", {hi, 0, 8, 3});
    fn.body.back().frameArgument = true;
    fn.emit("LD_IO", {lo, 0, 16, 2}); // 32-bit load -> upper 32 bits known 0
    fn.body.back().frameArgument = true;
    fn.emit("SHRI", {hi, 32, 1});
    fn.emit("SHLI", {hi, 32, 3});
    fn.emit("OR", {hi, hi, lo});
    fn.emit("END", {});
    fn.liveOut = {hi};
    optimizeScalarPostRA(fn, regs, true, 2048);
    unsigned insCount = 0, shCount = 0;
    for (const auto& ins : fn.body) {
      if (ins.opcode == "INSERT") ++insCount;
      if (ins.opcode == "SHRI" || ins.opcode == "SHLI") ++shCount;
    }
    require(insCount == 1 && shCount == 0);
  }

  // 4. Global CFG dead spill-store elimination (spillBase = 64; slot 128 written twice without read)
  {
    MachineFunction fn;
    auto x = fn.temp(), y = fn.temp(), z = fn.temp();
    std::vector<unsigned> regs{1, 2, 3};
    fn.emit("LD_IO", {x, 0, 8, 3});
    fn.body.back().frameArgument = true;
    fn.emit("LD_IO", {y, 0, 16, 3});
    fn.body.back().frameArgument = true;
    fn.emit("ST_IO", {x, 29, 128, 3}); // dead: overwritten before any read
    fn.emit("ST_IO", {y, 29, 128, 3}); // dead: never read before END
    fn.emit("ADD", {z, x, y});
    fn.emit("END", {});
    fn.liveOut = {z};
    optimizeScalarPostRA(fn, regs, true, 64);
    for (const auto& ins : fn.body) require(ins.opcode != "ST_IO");
  }
}

int main() {
  testWave15BScalarPasses();
  testCopyChains();
  testCoalesceScalarCopies();
  testOptimizeScalarPostRA();
  testOptimizeScalarPostRARound2();
  testOptRegallocRound3();
  testOptRegallocSplit();
  testOptConstReuseRound3();
  testRound11BMachineLICMAndCopyElim();
  testFrameReuse();
  testEarlyFrame();
  testLiteralPatches();
  testRebuiltForwarding();
  testForwardingBoundaries();
  testWordExtensions();
  testCubeDescriptors();
  testPaths();
  testRebuild();
  testOperandOrder();
  MachineFunction same;
  for (unsigned i=0; i<29; ++i) same.emit("MOVI",{same.temp(),i});
  reject(same);
  MachineFunction peak;
  for (unsigned i=0; i<29; ++i) {
    auto r = peak.temp();
    ++peak.group;
    peak.emit("MOVI",{r,i});
    peak.liveOut.push_back(r);
  }
  reject(peak);
  // One virtual PHI may have several definitions. All previous values
  // die at their own last use, before the final batch of definitions.
  MachineFunction phi;
  for (unsigned i=0; i<30; ++i) {
    ++phi.group;
    phi.emit("MOVI",{phi.temp(),i});
  }
  for (unsigned i=0; i<30; ++i) {
    ++phi.group;
    auto r = Operand::reg(i);
    phi.emit("MOVI",{r,i});
    phi.emit("SHLI",{r,2});
  }
  auto regs = allocate(phi);
  for (auto r : regs) require(r==1);
  phi.emit("JUMPI",{0});
  reject(phi);
}
