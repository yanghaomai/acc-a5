// Force the fallback with disjoint paths whose linear intervals overlap.
#include "Machine.h"
#include <set>
#include <stdexcept>

using namespace a5;

static void require(bool condition) {
  if (!condition) throw std::runtime_error("invalid CFG register allocation");
}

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

int main() {
  testCopyChains();
  testCoalesceScalarCopies();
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
