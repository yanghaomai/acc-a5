#include "UBAnalysis.h"
#include <stdexcept>
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

using namespace llvm;

static const char ir[] = R"(
define void @tile(i64 %m, i64 %n, i1 %phase, ptr addrspace(1) %src) {
entry:
  %base = select i1 %phase, ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 251904 to ptr addrspace(6))
  %h = call i64 @llvm.smax.i64(i64 %m, i64 0)
  %rows = call i64 @llvm.smin.i64(i64 %h, i64 2)
  %w = call i64 @llvm.smax.i64(i64 %n, i64 0)
  %cols = call i64 @llvm.smin.i64(i64 %w, i64 512)
  %x = icmp slt i64 %m, 1
  %y = icmp slt i64 %n, 1
  %skip = or i1 %x, %y
  br i1 %skip, label %exit, label %broadcast
broadcast:
  call void @llvm.hivm.SET.PAD.CNT.NDDMA(i64 0)
  call void @llvm.hivm.SET.PAD.VAL.NDDMA(i64 0)
  call void @llvm.hivm.SET.LOOP0.STRIDE.NDDMA(i64 1048577)
  call void @llvm.hivm.SET.LOOP1.STRIDE.NDDMA(i64 512)
  call void @llvm.hivm.SET.LOOP2.STRIDE.NDDMA(i64 0)
  call void @llvm.hivm.SET.LOOP3.STRIDE.NDDMA(i64 0)
  call void @llvm.hivm.SET.LOOP4.STRIDE.NDDMA(i64 0)
  %a = shl i64 %cols, 4
  %b = shl i64 %rows, 24
  %ab = or i64 %a, %b
  %nd = or i64 %ab, 17592186044416
  call void @llvm.hivm.ND.DMA.OUT.TO.UB.b16(ptr addrspace(6) %base, ptr addrspace(1) %src, i64 %nd, i64 1048577)
  %bytes = shl i64 %cols, 1
  %high = shl i64 %cols, 41
  %stride = or i64 %high, %bytes
  %size = shl i64 %cols, 26
  %desc = or i64 %size, 288230376151711760
  br label %outer
outer:
  %i = phi i64 [0, %broadcast], [%next, %latch]
  %offset = shl i64 %i, 10
  %row = getelementptr i8, ptr addrspace(6) %base, i64 %offset
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6) %row, ptr addrspace(1) %src, i64 %desc, i64 %stride)
  br label %inner
inner:
  %j = phi i64 [0, %outer], [%inc, %inner]
  %cell = getelementptr bfloat, ptr addrspace(6) %row, i64 %j
  store i16 1, ptr addrspace(6) %cell, align 2
  %inc = add i64 %j, 1
  %done = icmp eq i64 %inc, %cols
  br i1 %done, label %latch, label %inner
latch:
  %next = add i64 %i, 1
  %end = icmp eq i64 %next, %rows
  br i1 %end, label %exit, label %outer
exit:
  ret void
}
declare i64 @llvm.smin.i64(i64, i64)
declare i64 @llvm.smax.i64(i64, i64)
declare void @llvm.hivm.SET.PAD.CNT.NDDMA(i64)
declare void @llvm.hivm.SET.PAD.VAL.NDDMA(i64)
declare void @llvm.hivm.SET.LOOP0.STRIDE.NDDMA(i64)
declare void @llvm.hivm.SET.LOOP1.STRIDE.NDDMA(i64)
declare void @llvm.hivm.SET.LOOP2.STRIDE.NDDMA(i64)
declare void @llvm.hivm.SET.LOOP3.STRIDE.NDDMA(i64)
declare void @llvm.hivm.SET.LOOP4.STRIDE.NDDMA(i64)
declare void @llvm.hivm.ND.DMA.OUT.TO.UB.b16(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
)";

static bool checkND(StringRef input) {
  LLVMContext context;
  SMDiagnostic err;
  auto module = parseAssemblyString(input,err,context);
  if (!module || verifyModule(*module,&errs())) throw std::runtime_error("invalid test IR");
  for (auto& block : *module->getFunction("tile"))
    for (auto& inst : block)
      if (auto* call = dyn_cast<CallInst>(&inst);
          call && call->getCalledFunction()->getName().starts_with("llvm.hivm.ND.DMA"))
        return a5::proveNDDma(*call);
  throw std::runtime_error("missing test DMA");
}

static uint64_t spanBound(StringRef input) {
  LLVMContext context;
  SMDiagnostic err;
  auto module = parseAssemblyString(input,err,context);
  if (!module || verifyModule(*module,&errs())) throw std::runtime_error("invalid span IR");
  auto& fn = *module->getFunction("span");
  auto* ret = cast<ReturnInst>(fn.front().getNextNode()->getTerminator());
  return a5::ub_analysis::clippedSpan(ret->getReturnValue(),ret->getParent(),DominatorTree(fn));
}

// An unaligned prefix takes a scalar path. Only on the aligned path may
// the negative pointer correction and DMA padding be folded to zero.
static bool checkPrefix(std::string text) {
  text.append(std::string(ir).substr(std::string(ir).find("declare i64 @llvm.smin")));
  LLVMContext context;
  SMDiagnostic err;
  auto module = parseAssemblyString(text,err,context);
  if (!module || verifyModule(*module,&errs())) {
    err.print("prefix",errs());
    throw std::runtime_error("invalid prefix IR");
  }
  auto& fn = *module->getFunction("tile");
  a5::simplifyUBTransfers(fn);
  if (verifyModule(*module,&errs())) throw std::runtime_error("invalid simplified prefix");
  unsigned checked = 0;
  for (auto& block : fn) for (auto& inst : block) {
    if (isa<PtrToIntInst>(inst)) return false;
    if (auto* gep=dyn_cast<GetElementPtrInst>(&inst)) {
      unsigned width = gep->getName()=="cell" ? 2 : 1;
      if (!a5::proveUBIndex(*gep,width,width)) return false;
    }
    auto* call = dyn_cast<CallInst>(&inst);
    if (!call || call->arg_size()!=4) continue;
    auto* dst = dyn_cast<GetElementPtrInst>(call->getArgOperand(0));
    if (!dst || !a5::proveUBDma(*dst,*call)) return false;
    ++checked;
  }
  return checked==2;
}

static void testPrefix() {
  const std::string source=R"(
define void @tile(i64 %arg, i64 %n, i1 %phase, ptr addrspace(1) %src) {
entry:
  %base = select i1 %phase, ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 253856 to ptr addrspace(6))
  %pos = call i64 @llvm.smax.i64(i64 %n, i64 0)
  %rows = call i64 @llvm.smin.i64(i64 %pos, i64 3)
  %frozen = freeze i64 %arg
  %bias = add i64 %frozen, 7
  %skip = call i64 @llvm.smax.i64(i64 %bias, i64 0)
  %left = sub nsw i64 7, %skip
  %count = call i64 @llvm.smax.i64(i64 %left, i64 0)
  %lane = and i64 %skip, 15
  %empty = icmp slt i64 %n, 1
  %outside = icmp ult i64 %frozen, 9223372036854775801
  %either = or i1 %empty, %outside
  br i1 %either, label %exit, label %body
body:
  %start = getelementptr bfloat, ptr addrspace(6) %base, i64 %skip
  %addr = ptrtoint ptr addrspace(6) %start to i64
  %bits = and i64 %addr, 30
  %aligned = icmp eq i64 %bits, 0
  br i1 %aligned, label %dma, label %scalar
scalar:
  %j = phi i64 [ 0, %body ], [ %inc, %latch ]
  %step = shl i64 %j, 5
  %row = getelementptr i8, ptr addrspace(6) %start, i64 %step
  br label %inner
inner:
  %i = phi i64 [ 0, %scalar ], [ %next, %inner ]
  %cell = getelementptr bfloat, ptr addrspace(6) %row, i64 %i
  store i16 0, ptr addrspace(6) %cell, align 2
  %next = add i64 %i, 1
  %done = icmp eq i64 %left, %next
  br i1 %done, label %latch, label %inner
latch:
  %inc = add i64 %j, 1
  %last = icmp eq i64 %inc, %rows
  br i1 %last, label %exit, label %scalar
dma:
  %neg = sub i64 0, %lane
  %dst = getelementptr bfloat, ptr addrspace(6) %start, i64 %neg
  %x = shl i64 %count, 26
  %size = and i64 %x, 70368677068800
  %y = shl i64 %rows, 4
  %fields = or i64 %size, %y
  %desc = or i64 %fields, 288230376151711744
  %pitch = and i64 %arg, 1099511627774
  %stride = or i64 %pitch, 35184372088832
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6) %dst, ptr addrspace(1) %src, i64 %desc, i64 %stride)
  call void @llvm.hivm.SET.PAD.CNT.NDDMA(i64 0)
  call void @llvm.hivm.SET.PAD.VAL.NDDMA(i64 0)
  call void @llvm.hivm.SET.LOOP0.STRIDE.NDDMA(i64 1048577)
  call void @llvm.hivm.SET.LOOP1.STRIDE.NDDMA(i64 16)
  call void @llvm.hivm.SET.LOOP2.STRIDE.NDDMA(i64 0)
  call void @llvm.hivm.SET.LOOP3.STRIDE.NDDMA(i64 0)
  call void @llvm.hivm.SET.LOOP4.STRIDE.NDDMA(i64 0)
  %a = shl i64 %count, 4
  %bounded = and i64 %a, 16777200
  %b = shl i64 %rows, 24
  %ab = or i64 %bounded, %b
  %nd = or i64 %ab, 17592186044416
  call void @llvm.hivm.ND.DMA.OUT.TO.UB.b16(ptr addrspace(6) %start, ptr addrspace(1) %src, i64 %nd, i64 1048577)
  br label %exit
exit:
  ret void
}

)";
  auto replace = [](std::string input, StringRef from, StringRef to) {
    input.replace(input.find(from.str()),from.size(),to.str());
    return input;
  };
  if (!checkPrefix(source)) throw std::runtime_error("guarded prefix");
  struct Change { StringRef from, to; };
  for (auto c : {
       Change{"253856","253888"}, Change{"253856","253854"},
       Change{"9223372036854775801","9223372036854775800"},
       Change{"sub nsw i64 7","sub nsw i64 6"}, Change{"%addr, 30","%addr, 14"},
       Change{"sub i64 0, %lane","sub i64 1, %lane"},
       Change{"%count, 26","%count, 27"}, Change{"%rows, 24","%rows, 23"},
       Change{"35184372088832","70368744177664"}, Change{"16777200","16777184"},
       Change{"%n, 1","%n, 0"}})
    if (checkPrefix(replace(source,c.from,c.to))) throw std::runtime_error(c.from.str());
  auto biased = replace(source,"  %bias = add i64 %frozen, 7",R"(  %lo = add nsw i64 %arg, -9
  %startX = add nsw i64 %lo, %n
  %endX = add nsw i64 %arg, %n
  %clip = call i64 @llvm.smin.i64(i64 %endX, i64 0)
  %bias = sub nsw i64 %clip, %startX)");
  biased = replace(biased,"sub nsw i64 7","sub nsw i64 10");
  biased = replace(biased,"253856","253824");
  if (!checkPrefix(biased) || checkPrefix(replace(biased,"%lo, %n","%lo, %arg")) ||
      checkPrefix(replace(biased,"add nsw i64 %arg, -9","add i64 %arg, -9")))
    throw std::runtime_error("invalid biased span proof");
}

static void testRowBounds() {
  auto replace = [](std::string text, StringRef from, StringRef to) {
    text.replace(text.find(from.str()),from.size(),to.str());
    return text;
  };
  auto check = [](std::string text) {
    LLVMContext context;
    SMDiagnostic err;
    auto module=parseAssemblyString(text,err,context);
    if (!module || verifyModule(*module,&errs())) throw std::runtime_error("invalid row IR");
    for (auto& block : *module->getFunction("tile")) for (auto& inst : block)
      if (auto* gep=dyn_cast<GetElementPtrInst>(&inst)) {
        auto* use=cast<CallInst>(*gep->user_begin());
        return a5::proveUBIndex(*gep,1,1) && a5::proveUBDma(*gep,*use);
      }
    throw std::runtime_error("missing row GEP");
  };
  const std::string direct=R"(
define void @tile(i64 %n, i32 %x, i1 %phase, ptr addrspace(1) %dst) {
  %base = select i1 %phase, ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 253184 to ptr addrspace(6))
  %start = zext i32 %x to i64
  %positive = call i64 @llvm.smax.i64(i64 %n,i64 0)
  %end = call i64 @llvm.smin.i64(i64 %positive,i64 6)
  %ok = icmp ugt i64 %end, %start
  br i1 %ok, label %copy, label %done
copy:
  %nrows = sub i64 %end, %start
  %offset = shl i64 %start, 7
  %ptr = getelementptr i8, ptr addrspace(6) %base, i64 %offset
  %size = shl i64 %nrows, 32
  %desc = or i64 %size, 16
  %hi = shl i64 %nrows, 47
  %lo = shl i64 %nrows, 7
  %stride = or i64 %hi, %lo
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %dst,ptr addrspace(6) %ptr,i64 %desc,i64 %stride)
  br label %done
done:
  ret void
}
declare i64 @llvm.smin.i64(i64,i64)
declare i64 @llvm.smax.i64(i64,i64)
declare void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1),ptr addrspace(6),i64,i64)
)";
  if (!check(direct) || check(replace(direct,"253184","253216")) ||
      check(replace(direct,"%nrows, 47","%nrows, 46")) ||
      check(replace(direct,"%nrows, 32","%start, 32")) ||
      check(replace(direct,"ugt i64","uge i64")) ||
      check(replace(direct,"%start, 7","%start, 8")))
    throw std::runtime_error("invalid fused row bound");

  const std::string fixed=R"(
define void @tile(i32 %x, i1 %phase, ptr addrspace(1) %src) {
  %base = select i1 %phase, ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 253472 to ptr addrspace(6))
  %scaled = shl nsw i32 %x, 3
  %neg = sub i32 0, %scaled
  %pos = call i32 @llvm.smax.i32(i32 %neg,i32 0)
  %wide = zext i32 %pos to i64
  %skip = call i64 @llvm.smin.i64(i64 %wide,i64 5)
  %rows = sub i64 5, %skip
  %ok = icmp sgt i32 %x, -1
  br i1 %ok, label %copy, label %done
copy:
  %offset = mul i64 %skip, 96
  %ptr = getelementptr i8, ptr addrspace(6) %base, i64 %offset
  %size = shl i64 %rows, 4
  %desc = or i64 %size, 288230376353038336
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6) %ptr,ptr addrspace(1) %src,i64 %desc,i64 105553116266504)
  br label %done
done:
  ret void
}
declare i64 @llvm.smin.i64(i64,i64)
declare i32 @llvm.smax.i32(i32,i32)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6),ptr addrspace(1),i64,i64)
)";
  if (!check(fixed) || check(replace(fixed,"253472","253504")) ||
      check(replace(fixed,"sgt i32 %x","sgt i32 %neg")) ||
      check(replace(fixed,"shl nsw","shl")) ||
      check(replace(fixed,"sub i64 5","sub i64 6")) ||
      check(replace(fixed,"105553116266504","70368744177672")))
    throw std::runtime_error("invalid guarded padded rows");
}

static void testMixedRows() {
  const std::string source=R"(
define i64 @span(i64 %n) {
  %lane = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %raw = shl i64 %lane, 4
  %start = call i64 @llvm.smax.i64(i64 %raw, i64 0)
  %end = call i64 @llvm.smin.i64(i64 %n, i64 48)
  %top = call i64 @llvm.smax.i64(i64 %start, i64 %end)
  %length = sub nsw i64 %top, %start
  %count = freeze i64 %length
  %ok = icmp slt i64 %start, %end
  br i1 %ok, label %active, label %skip
active:
  ret i64 %count
skip:
  %row = mul i64 %start, 96
  %bank = mul i64 %lane, 1536
  %offset = sub i64 %row, %bank
  ret i64 %offset
}
declare i64 @llvm.hivm.GET.SUBBLOCKID()
declare i64 @llvm.smin.i64(i64,i64)
declare i64 @llvm.smax.i64(i64,i64)
)";
  struct Case { StringRef from,to; bool mixed,zero; uint64_t span; };
  for (auto c : {
      Case{"1536","1536",true,true,48},
      Case{"1536","1536",false,false,48},
      Case{"1536","1535",true,false,48},
      Case{"%lane, 1536","%n, 1536",true,false,48},
      Case{"%start, 96","%start, 95",true,false,48},
      Case{"i64 48","i64 33",true,true,33},
      Case{"%raw, i64 0","%raw, i64 -1",true,false,0},
      Case{"slt i64","sle i64",true,true,0},
      Case{"%top, %start","%top, %end",true,true,0},
      Case{"%top = call i64","%top = call range(i64 0, 4) i64",true,true,0}}) {
    auto text=source;
    text.replace(text.find(c.from.str()),c.from.size(),c.to.str());
    if (spanBound(text)!=c.span) throw std::runtime_error("invalid positive span");
    LLVMContext context;
    SMDiagnostic err;
    auto module=parseAssemblyString(text,err,context);
    if (!module || verifyModule(*module,&errs())) throw std::runtime_error("invalid mixed row IR");
    auto* fn=module->getFunction("span");
    a5::simplifyUBTransfers(*fn,c.mixed);
    auto* offset=cast<ReturnInst>(fn->back().getTerminator())->getReturnValue();
    if (verifyModule(*module,&errs()) || a5::ub_analysis::is(offset,0)!=c.zero)
      throw std::runtime_error("invalid mixed row offset");
  }
}

int main() {
  testMixedRows();
  // The largest inner byte index is pitch-1. One more iteration would
  // cross the enclosing row even if the UB allocation had spare space.
  for (unsigned n : {1024u,1025u}) {
    std::string text(ir);
    text.replace(text.find("getelementptr bfloat"),20,"getelementptr i8");
    text.replace(text.find("%inc, %cols"),11,"%inc, "+std::to_string(n));
    LLVMContext context;
    SMDiagnostic err;
    auto module = parseAssemblyString(text,err,context);
    if (!module || verifyModule(*module,&errs())) throw std::runtime_error("invalid byte loop");
    bool found = false;
    for (auto& block : *module->getFunction("tile"))
      for (auto& inst : block)
        if (inst.getName()=="cell") {
          found = true;
          auto& gep = cast<GetElementPtrInst>(inst);
          if (a5::proveUBIndex(gep,1,1)!=(n==1024) || a5::proveUBIndex(gep,2,2)) return 1;
        }
    if (!found) return 1;
  }
  testPrefix();
  testRowBounds();
  // With a fixed ND broadcast, only the UB extent scales by element
  // size. The stride and both lengths are still measured in elements.
  for (unsigned cols : {32u,96u,256u}) {
    auto byteTile = [cols](unsigned offset, unsigned stride, unsigned width) {
      std::string input(ir);
      auto replace = [&](StringRef from, std::string to) {
        input.replace(input.find(from.str()),from.size(),to);
      };
      for (int i=0; i<2; ++i)
        replace("ND.DMA.OUT.TO.UB.b16","ND.DMA.OUT.TO.UB.b"+std::to_string(width));
      replace("251904",std::to_string(offset));
      replace("LOOP1.STRIDE.NDDMA(i64 512","LOOP1.STRIDE.NDDMA(i64 "+std::to_string(stride));
      replace("i64 %nd,","i64 "+std::to_string((1ULL<<44)|(7ULL<<24)|(cols<<4))+",");
      return checkND(input);
    };
    unsigned last = a5::ub_analysis::capacity-7*cols;
    if (!byteTile(last,cols,8) || byteTile(last+32,cols,8) || byteTile(last-1,cols,8) ||
        byteTile(last,cols+1,8) || byteTile(last,cols,16))
      throw std::runtime_error("invalid byte ND broadcast bound");
  }
  const std::string span = R"(
define i64 @span(i32 %x, i32 %y, i32 %other) {
  %start = sext i32 %x to i64
  %high = add nsw i64 %start, 13
  %max = call i32 @llvm.smax.i32(i32 %x, i32 %y)
  %limit = sext i32 %max to i64
  %stop = call i64 @llvm.smin.i64(i64 %high, i64 %limit)
  %len = sub nsw i64 %stop, %start
  %count = freeze i64 %len
  %ok = icmp slt i32 %x, %y
  br i1 %ok, label %copy, label %skip
copy:
  ret i64 %count
skip:
  ret i64 0
}
declare i64 @llvm.smin.i64(i64,i64)
declare i32 @llvm.smax.i32(i32,i32)
)";
  struct SpanCase { StringRef from, to; uint64_t upper; };
  for (auto c : {
       SpanCase{"ret i64 %count","ret i64 %len",13},
       SpanCase{"%start, 13","%start, 127",127},
       SpanCase{"%start, 13","%start, -1",0},
       SpanCase{"add nsw","add nuw",0},
       SpanCase{"sub nsw","sub nuw",0},
       SpanCase{"call i64 @llvm.smin","call range(i64 0, 5) i64 @llvm.smin",0},
       SpanCase{"sext i32 %max","zext i32 %max",0},
       SpanCase{"i32 %x, i32 %y)","i32 %other, i32 %y)",0},
       SpanCase{"slt i32 %x, %y","slt i32 %x, %other",0},
       SpanCase{"label %copy, label %skip","label %skip, label %copy",0}}) {
    std::string input(span);
    input.replace(input.find(c.from.str()),c.from.size(),c.to.str());
    if (spanBound(input)!=c.upper) return 1;
  }
  // After reconvergence the comparison has still observed x and y.
  // The clipped span is nonnegative on both arms, so complete chunks
  // disappear exactly when the span cap is smaller than the divisor.
  for (auto divisor : {13u,14u}) for (bool observed : {false,true}) {
    auto text=span.substr(0,span.find("  ret i64 %count"));
    if (!observed) text.replace(text.find("slt i32 %x, %y"),14,"slt i32 %x, %other");
    text+="  br label %join\nskip:\n  br label %join\njoin:\n  %chunks = sdiv i64 %count, ";
    text+=std::to_string(divisor)+"\n  ret i64 %chunks\n}\n"+span.substr(span.find("declare i64"));
    LLVMContext context;
    SMDiagnostic err;
    auto module=parseAssemblyString(text,err,context);
    if (!module || verifyModule(*module,&errs())) throw std::runtime_error("invalid joined IR");
    auto* fn=module->getFunction("span");
    a5::simplifyUBTransfers(*fn);
    auto* chunks=cast<ReturnInst>(fn->back().getTerminator())->getReturnValue();
    if (a5::ub_analysis::is(chunks,0)!=(observed && divisor>13)) return 1;
  }

  // Independently vary row count, pitch and rank. The last partial
  // block of every fixed-width row is charged to the selected UB bank.
  for (bool volume : {false,true}) for (uint64_t cols : {3u,8u,17u}) {
    auto fit = [&](unsigned offset, unsigned gap) {
      std::string text(ir);
      auto replace = [&](StringRef from, StringRef to) {
        text.replace(text.find(from.str()),from.size(),to.str());
      };
      uint64_t rows = volume ? 5 : 1;
      uint64_t extent = 2*rows*alignTo(cols*2,32);
      replace("251904",std::to_string(a5::ubCapacity-extent+offset));
      uint64_t fields = (cols<<4) | (volume ? rows<<24 : 1ULL<<44);
      replace("%ab, 17592186044416","%b, "+std::to_string(fields));
      uint64_t stride = cols+gap;
      if (volume) {
        replace("i64 %m, i64 %n","i64 %m, i64 %n, i32 %pitch");
        replace("broadcast:",R"(broadcast:
  %narrow = icmp ult i32 %pitch, 96
  br i1 %narrow, label %copy, label %exit
copy:
  %wide = sext i32 %pitch to i64
  %gm = shl i64 %wide, 20
  %plane = or i64 %gm, )"+std::to_string(rows*cols));
        replace("LOOP2.STRIDE.NDDMA(i64 0","LOOP2.STRIDE.NDDMA(i64 %plane");
        replace("%rows, 24","%rows, 44");
        replace("[0, %broadcast]","[0, %copy]");
        stride |= 96ULL<<20;
      }
      replace("LOOP1.STRIDE.NDDMA(i64 512","LOOP1.STRIDE.NDDMA(i64 "+std::to_string(stride));
      return checkND(text);
    };
    if (!fit(0,0) || fit(32,0) || fit(0,1)) return 1;
  }
  struct Case { StringRef from, to; bool scalar, dma, nd; };
  Case cases[] = {
    {"SET.LOOP0.STRIDE.NDDMA(i64 1048577)\n  call void @llvm.hivm.SET.LOOP1.STRIDE.NDDMA(i64 512)",
     "SET.LOOP1.STRIDE.NDDMA(i64 512)\n  %flag = zext i1 %phase to i64\n  call void @llvm.hivm.SET.LOOP0.STRIDE.NDDMA(i64 1048577)", true, true, true},
    {"SET.LOOP2.STRIDE.NDDMA(i64 0)", "SET.LOOP3.STRIDE.NDDMA(i64 0)", true, true, false},
    {"SET.LOOP2.STRIDE.NDDMA(i64 0)", "SET.LOOP2.STRIDE.NDDMA(i64 0)\n  %effect = load volatile i64, ptr addrspace(1) %src", true, true, false},
    {"  call void @llvm.hivm.SET.PAD.CNT.NDDMA(i64 0)", "", true, true, false},
    {"i8, ptr addrspace(6) %base", "i8, ptr addrspace(6) null", true, true, true},
    {"i8, ptr addrspace(6) %base", "i8, ptr addrspace(6) inttoptr (i64 251904 to ptr addrspace(6))", true, true, true},
    {"i8, ptr addrspace(6) %base", "i8, ptr addrspace(6) inttoptr (i64 251906 to ptr addrspace(6))", false, false, true},
    {"i8, ptr addrspace(6) %base", "i8, ptr addrspace(6) inttoptr (i64 126 to ptr addrspace(6))", true, false, true},
    {"i64 %nd,", "i64 17592219607040,", true, true, true},
    {"i64 %nd,", "i64 17592219607041,", true, true, false},
    {"i64 %nd,", "i64 17592236384256,", true, true, false},
    {"i64 %nd,", "i64 17592186052608,", true, true, false},
    {"bfloat", "half", true, true, true},
    {"bfloat", "float", false, true, true},
    {"%inc, %cols", "%inc, 512", true, true, true},
    {"%inc, %cols", "%inc, 0", false, true, true},
    {"i64 %desc, i64 %stride", "i64 288230378299195408, i64 70368744177728", true, true, true},
    {"i64 %desc, i64 %stride", "i64 288230378299195408, i64 69269232549952", true, false, true},
    {"%ab, 17592186044416", "%b, 17592186052608", true, true, true},
    {"%ab, 17592186044416", "%b, 17592186052609", true, true, false},
    {"251904", "251936", false, false, false},
    {"251904", "251888", true, false, false},
    {"or i1", "and i1", false, false, false},
    {"or i1 %x, %y", "select i1 %x, i1 true, i1 %y", true, true, true},
    {"or i1 %x, %y", "select i1 %x, i1 false, i1 %y", false, false, false},
    {"slt i64 %m, 1", "slt i64 %m, 0", false, false, false},
    {"%w, i64 512", "%w, i64 513", false, false, false},
    {"%i, 10", "%i, 9", false, false, true},
    {"[0, %broadcast]", "[1, %broadcast]", false, false, true},
    {"add i64 %i, 1", "add i64 %i, 2", false, false, true},
    {"icmp eq i64 %inc", "icmp ne i64 %inc", false, true, true},
    {"%cols, 41", "%rows, 41", true, false, true},
    {"288230376151711760", "288230376151711776", true, false, true},
    {"LOOP1.STRIDE.NDDMA(i64 512", "LOOP1.STRIDE.NDDMA(i64 1024", true, true, false},
    {"%rows, 24", "%rows, 25", true, true, false},
  };
  // Check both transposed grouped-GEMM layouts against malformed
  // strides, out-of-range banks and a missing lower bound.
  for (bool varyRows : {false,true}) {
    std::string input(ir);
    auto replace = [&](StringRef from, StringRef to) {
      input.replace(input.find(from.str()),from.size(),to.str());
    };
    replace("251904","131072");
    replace("LOOP0.STRIDE.NDDMA(i64 1048577","LOOP0.STRIDE.NDDMA(i64 268435457");
    replace("LOOP1.STRIDE.NDDMA(i64 512",varyRows ?
        "LOOP1.STRIDE.NDDMA(i64 1048832" : "LOOP1.STRIDE.NDDMA(i64 1048704");
    if (varyRows) {
      replace("%h, i64 2","%h, i64 128");
      replace("%ab, 17592186044416","%b, 17592186048512");
    } else {
      replace("%a = shl i64 %cols, 4","%a = shl i64 %cap, 4");
      replace("broadcast:",R"(broadcast:
  %tileEnd = add nsw i64 %n, 128
  %limit = call i64 @llvm.smax.i64(i64 %n, i64 256)
  %edge = call i64 @llvm.smin.i64(i64 %tileEnd, i64 %limit)
  %span = sub nsw i64 %edge, %n
  %cap = call i64 @llvm.smin.i64(i64 %span, i64 128))");
      replace("%ab, 17592186044416","%a, 17596481011712");
    }
    auto check = [&]() { return checkND(input); };
    if (!check()) return 1;
    auto good = input;
    // A non-square 80 x 96 tile in either descriptor orientation. Each
    // dimension is independent of the original 128/256 sample shapes.
    replace("268435457",std::to_string((96ULL<<20)|1));
    if (varyRows) {
      replace("%h, i64 128","%h, i64 96");
      replace("17592186048512",std::to_string((1ULL<<44)|(80ULL<<4)));
      replace("1048832",std::to_string((1ULL<<20)|80));
    } else {
      replace("%n, 128","%n, 80");
      replace("%span, i64 128","%span, i64 80");
      replace("17596481011712",std::to_string((1ULL<<44)|(96ULL<<24)));
      replace("1048704",std::to_string((1ULL<<20)|80));
    }
    auto exactBase=std::to_string(a5::ubCapacity-80*96*2);
    replace("131072",exactBase);
    if (!check()) return 1;
    auto resized=input;
    replace(exactBase,std::to_string(a5::ubCapacity-80*96*2+32));
    if (check()) return 1;
    input=resized;
    replace(std::to_string((1ULL<<20)|80),std::to_string((1ULL<<20)|81));
    if (check()) return 1;
    input=resized;
    replace(std::to_string((96ULL<<20)|1),std::to_string((95ULL<<20)|1));
    if (check()) return 1;
    input=good;
    if (varyRows) {
      // The full 256 x 256 BF16 tile is stored at UB address zero.
      replace("%h, i64 128","%h, i64 256");
      if (check()) return 1;  // second bank exceeds UB
      replace("b16(ptr addrspace(6) %base","b16(ptr addrspace(6) null");
      if (!check()) return 1;
      replace("%h, i64 256","%h, i64 257");
      if (check()) return 1;
      input=good;
    }
    replace("268435457","268435458");
    if (check()) return 1;
    input=good;
    replace("131072","188448");
    if (check()) return 1;
    input=good;
    if (varyRows) replace("or i1 %x, %y","and i1 %x, %y");
    else replace("smax.i64(i64 %n, i64 256)","smax.i64(i64 %m, i64 256)");
    if (check()) return 1;
  }
  // The complete 4080-row loop is unreachable only below the row bound.
  for (unsigned rows : {8u,32u,4079u,4080u}) {
    std::string text=R"(
define i64 @copy(i64 %m, i32 %offset) {
  %count = call i64 @llvm.smax.i64(i64 %m,i64 0)
  %rows = call i64 @llvm.smin.i64(i64 %count,i64 ROWS)
  %wide = zext i32 %offset to i64
  %skip = call i64 @llvm.smin.i64(i64 %wide,i64 %rows)
  %delta = sub nsw i64 %rows,%skip
  %remaining = freeze i64 %delta
  %chunks = sdiv i64 %remaining,4080
  ret i64 %chunks
}
declare i64 @llvm.smin.i64(i64,i64)
declare i64 @llvm.smax.i64(i64,i64)
)";
    text.replace(text.find("ROWS"),4,std::to_string(rows));
    LLVMContext context;
    SMDiagnostic err;
    auto module=parseAssemblyString(text,err,context);
    if (!module || verifyModule(*module,&errs())) return 1;
    auto* fn=module->getFunction("copy");
    a5::simplifyUBTransfers(*fn);
    auto* result=cast<ReturnInst>(fn->front().getTerminator())->getReturnValue();
    if (verifyModule(*module,&errs()) || a5::ub_analysis::is(result,0)!=(rows<4080)) return 1;
  }
  for (unsigned shift : {5u,6u,7u}) for (bool guarded : {true,false}) {
    std::string text=R"(
define i64 @copy(i64 %m, i1 %empty) {
  %id = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %offset = shl i64 %id,7
  %count = call i64 @llvm.smax.i64(i64 %m,i64 0)
  %rows = call i64 @llvm.smin.i64(i64 %count,i64 256)
  %skip = icmp sle i64 %rows,%offset
  %bad = select i1 %skip,i1 true,i1 %empty
  br i1 %bad,label %end,label %run
run:
  %delta = sub i64 %rows,%offset
  %remaining = freeze i64 %delta
  %tile = call i64 @llvm.smin.i64(i64 %remaining,i64 128)
  %chunks = sdiv i64 %tile,4080
  ret i64 %chunks
end:
  ret i64 0
}
declare i64 @llvm.smin.i64(i64,i64)
declare i64 @llvm.smax.i64(i64,i64)
declare i64 @llvm.hivm.GET.SUBBLOCKID()
)";
    if (shift!=7) {
      auto change=[&](std::string from, std::string to) { text.replace(text.find(from),from.size(),to); };
      change("i64 %id,7","i64 %id,"+std::to_string(shift));
      change("i64 256)","i64 "+std::to_string(2u<<shift)+")");
      change("%remaining,i64 128)","%remaining,i64 "+std::to_string(1u<<shift)+")");
      change("i64 %rows,%offset\n  %remaining","i64 %rows,%clipped\n  %remaining");
      change("run:\n","run:\n  %clipped = call i64 @llvm.smin.i64(i64 %offset,i64 %rows)\n");
      change(",4080",",4064");
    }
    if (!guarded) text.replace(text.find("i1 true"),7,"i1 false");
    LLVMContext context;
    SMDiagnostic err;
    auto module=parseAssemblyString(text,err,context);
    if (!module || verifyModule(*module,&errs())) return 1;
    auto* fn=module->getFunction("copy");
    a5::simplifyUBTransfers(*fn);
    auto* result=cast<ReturnInst>(fn->front().getNextNode()->getTerminator())->getReturnValue();
    if (verifyModule(*module,&errs()) || a5::ub_analysis::is(result,0)!=guarded) return 1;
  }
  struct Slice { unsigned stride, tile; int divisor; };
  for (Slice layout : {Slice{128,32,4088}, Slice{96,47,48}, Slice{160,47,47},
                       Slice{47,47,46}, Slice{256,47,0}, Slice{64,47,-51},
                       Slice{a5::ubCapacity,47,79}})
  for (bool mixed : {false,true}) for (bool sameBase : {false,true}) {
    std::string ir=R"(
define i64 @copy(i32 %lo, i32 %hi) {
  %id = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %offset = shl i64 %id,7
  %p = getelementptr i8, ptr addrspace(6) null,i64 %offset
  call void @use(ptr addrspace(6) %p)
  %start = sext i32 %lo to i64
  %end = sext i32 %hi to i64
  %length = sub nsw i64 %end,%start
  %skip = shl i64 %id,5
  %clipped = call i64 @llvm.smin.i64(i64 %skip,i64 %length)
  %base = add i64 %clipped,%start
  %delta = sub i64 %end,%base
  %remaining = freeze i64 %delta
  %tile = call i64 @llvm.smin.i64(i64 %remaining,i64 32)
  %chunks = sdiv i64 %tile,4088
  ret i64 %chunks
}
define internal void @use(ptr addrspace(6) %x) { ret void }
declare i64 @llvm.smin.i64(i64,i64)
declare i64 @llvm.hivm.GET.SUBBLOCKID()
)";
    auto change=[&](std::string src, std::string dst) { ir.replace(ir.find(src),src.size(),dst); };
    if (layout.stride!=128)
      change("shl i64 %id,7","mul i64 %id,"+std::to_string(layout.stride));
    change("shl i64 %id,5","mul i64 %id,"+std::to_string(layout.tile));
    change("i64 32)","i64 "+std::to_string(layout.tile)+")");
    change("4088",std::to_string(layout.divisor));
    if (!sameBase) ir.replace(ir.find("%start",ir.find("%base =")),6,"%end");
    LLVMContext context;
    SMDiagnostic err;
    auto module=parseAssemblyString(ir,err,context);
    if (!module || verifyModule(*module,&errs())) return 1;
    auto* fn=module->getFunction("copy");
    a5::simplifyUBTransfers(*fn,mixed);
    auto* result=cast<ReturnInst>(fn->front().getTerminator())->getReturnValue();
    if (verifyModule(*module,&errs()) || a5::ub_analysis::is(result,0)!=(sameBase && mixed && layout.divisor>int(layout.tile))) return 1;
    auto* use=cast<CallInst>(*module->getFunction("use")->user_begin());
    auto* choice=dyn_cast<SelectInst>(use->getArgOperand(0));
    if ((mixed && layout.stride%32==0 && layout.stride<a5::ubCapacity)!=bool(choice)) return 1;
    if (choice && (!isa<ConstantPointerNull>(choice->getTrueValue()) ||
        !a5::ub_analysis::is(cast<ConstantExpr>(choice->getFalseValue())->getOperand(0),layout.stride))) return 1;
  }
  for (unsigned bits : {1u,3u,7u,15u,31u,63u,127u,5u}) {
    std::string text=R"(
define i64 @clip(i64 %rows, i64 %n) {
  %h = call i64 @llvm.smax.i64(i64 %rows, i64 0)
  %height = call i64 @llvm.smin.i64(i64 %h, i64 96)
  %valid = icmp sgt i64 %rows,95
  br i1 %valid,label %run,label %exit
run:
  %length = mul i64 %height,%n
  %tail = and i64 %length,MASK
  ret i64 %tail
exit:
  ret i64 0
}
declare i64 @llvm.smin.i64(i64,i64)
declare i64 @llvm.smax.i64(i64,i64)
)";
    text.replace(text.find("MASK"),4,std::to_string(bits));
    LLVMContext context;
    SMDiagnostic err;
    auto module=parseAssemblyString(text,err,context);
    if (!module || verifyModule(*module,&errs())) return 1;
    auto* fn=module->getFunction("clip");
    a5::simplifyUBTransfers(*fn);
    auto* tail=cast<ReturnInst>(fn->front().getNextNode()->getTerminator())->getReturnValue();
    if (verifyModule(*module,&errs()) || a5::ub_analysis::is(tail,0)!=(bits<32 && bits!=5)) return 1;
  }
  for (auto test : cases) {
    LLVMContext context;
    SMDiagnostic err;
    std::string text(ir);
    text.replace(text.find(test.from.str()), test.from.size(), test.to.str());
    auto module = parseAssemblyString(text, err, context);
    if (!module) { err.print("test", errs()); return 1; }
    if (verifyModule(*module, &errs())) return 1;
    unsigned checks = 0;
    for (auto& block : *module->getFunction("tile")) {
      for (auto& inst : block) {
        if (inst.getName() == "cell") {
          checks += a5::proveUBIndex(cast<GetElementPtrInst>(inst), 2, 2) == test.scalar;
        }
        auto* call = dyn_cast<CallInst>(&inst);
        if (!call) continue;
        auto name = call->getCalledFunction()->getName();
        if (name.starts_with("llvm.hivm.MOV.OUT"))
          checks += a5::proveUBDma(*cast<GetElementPtrInst>(call->getArgOperand(0)), *call) == test.dma;
        if (name.starts_with("llvm.hivm.ND.DMA"))
          checks += a5::proveNDDma(*call) == test.nd;
      }
    }
    if (checks != 3) { errs() << "failed mutation " << test.from << " -> " << test.to << "\n"; return 1; }
  }
}
