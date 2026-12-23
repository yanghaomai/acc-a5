#include "CubeUnroll.h"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <llvm/Support/raw_ostream.h>

using namespace llvm;

static const char source[] = R"(
define i32 @tile(i1 %barrier, i32 %limit) "cube-only-kernel" {
entry:
  br label %header
header:
  %iv = phi i32 [0, %entry], [%next, %latch]
  %bank = phi i32 [1, %entry], [%toggle, %latch]
  %toggle = xor i32 %bank, 1
  %first = icmp eq i32 %iv, 0
  br i1 %first, label %wait, label %math
wait:
  call void @llvm.hivm.WAIT.FLAG.REG(i64 4, i64 3, i64 0)
  br label %math
math:
  %mode = select i1 %first, i32 7, i32 9
  call void @llvm.hivm.MAD.test(i32 %iv, i32 %toggle, i32 %mode)
  br i1 %barrier, label %sync, label %check
sync:
  call void @llvm.hivm.BARRIER(i64 2)
  br label %check
check:
  %last = icmp eq i32 %iv, 3
  br i1 %last, label %set, label %latch
set:
  call void @llvm.hivm.SET.FLAG.REG(i64 3, i64 4, i64 0)
  br label %latch
latch:
  %next = add nuw i32 %iv, 1
  %done = icmp eq i32 %next, 4
  br i1 %done, label %exit, label %header
exit:
  ret i32 %toggle
}
declare void @llvm.hivm.MAD.test(i32, i32, i32)
declare void @llvm.hivm.BARRIER(i64)
declare void @llvm.hivm.WAIT.FLAG.REG(i64, i64, i64)
declare void @llvm.hivm.SET.FLAG.REG(i64, i64, i64)
)";

static bool trace(Function& fn, bool barrier) {
  auto* block = &fn.front();
  std::string events;
  unsigned phase = 0;
  for (unsigned steps = 0; steps < 64; ++steps) {
    for (auto& inst : *block) {
      auto* call = dyn_cast<CallInst>(&inst);
      if (!call) continue;
      auto name = call->getCalledFunction()->getName();
      if (name.contains("WAIT")) events += 'W';
      else if (name.contains("SET")) events += 'S';
      else if (name.contains("BARRIER")) events += 'B';
      else if (name.contains("MAD")) {
        unsigned expect[] = {phase, phase % 2, phase ? 9u : 7u};
        for (unsigned j = 0; j < 3; ++j) {
          auto* value = dyn_cast<ConstantInt>(call->getArgOperand(j));
          if (!value || value->getZExtValue() != expect[j]) return false;
        }
        events += 'M';
        ++phase;
      } else return false;
    }
    if (auto* ret = dyn_cast<ReturnInst>(block->getTerminator())) {
      auto* bank = dyn_cast<ConstantInt>(ret->getReturnValue());
      return bank && bank->isOne() && events == (barrier ? "WMBMBMBMBS" : "WMMMMS");
    }
    auto* br = dyn_cast<BranchInst>(block->getTerminator());
    if (!br || (br->isConditional() && br->getCondition() != fn.getArg(0))) return false;
    block = br->getSuccessor(br->isConditional() && !barrier);
  }
  return false;
}

static std::string dump(Function& fn) {
  std::string result;
  raw_string_ostream stream(result);
  fn.print(stream);
  return result;
}

// A flag carried across the backedge can prove an exact trip count
// even when the latch itself has no conditional branch.
static bool flagLoop(bool dynamic) {
  LLVMContext context;
  SMDiagnostic err;
  std::string ir = R"(
define void @phase(i1 %runtime) "cube-only-kernel" {
entry:
  br label %header
header:
  %done = phi i1 [false, %entry], [true, %latch]
  %first = phi i1 [true, %entry], [false, %latch]
  br i1 %first, label %wait, label %check
wait:
  call void @llvm.hivm.WAIT.FLAG.REG(i64 4, i64 3, i64 0)
  br label %check
check:
  br i1 %done, label %end, label %latch
latch:
  call void @llvm.hivm.MAD.test()
  br label %header
end:
  call void @llvm.hivm.SET.FLAG.REG(i64 3, i64 4, i64 0)
  ret void
}
declare void @llvm.hivm.MAD.test()
declare void @llvm.hivm.WAIT.FLAG.REG(i64, i64, i64)
declare void @llvm.hivm.SET.FLAG.REG(i64, i64, i64)
)";
  if (dynamic) ir.replace(ir.find("true, %latch"),4,"%runtime");
  auto mod = parseAssemblyString(ir,err,context);
  if (!mod || verifyModule(*mod,&errs())) return false;
  auto& fn = *mod->getFunction("phase");
  auto before = dump(fn);
  a5::unrollCubePhases(fn);
  if (verifyModule(*mod,&errs())) return false;
  if (dynamic) return before==dump(fn);
  std::string trace;
  for (auto& block : fn) {
    if (auto* br=dyn_cast<BranchInst>(block.getTerminator()))
      if (br->isConditional()) return false;
    for (auto& inst : block)
      if (auto* call=dyn_cast<CallInst>(&inst))
        trace += call->getCalledFunction()->getName().drop_front(10).front();
  }
  return trace=="WMS";
}

int main() {
  if (!flagLoop(false) || !flagLoop(true)) return 1;
  struct Case { StringRef before, after; };
  Case cases[] = {
    {"", ""},
    {"%next, 4", "%next, %limit"},
    {"%next, 4", "%next, 32"},
    {"%iv, 1", "%iv, 2"},
    {"cube-only-kernel", "vec-only-kernel"},
    {"declare void @llvm.hivm.BARRIER(i64)", "declare void @llvm.hivm.BARRIER(i64) noduplicate"},
    {"br i1 %barrier, label %sync, label %check", "br i1 %barrier, label %sync, label %exit"}
  };
  for (auto test : cases) {
    LLVMContext context;
    SMDiagnostic err;
    std::string text(source);
    text.replace(text.find(test.before.str()), test.before.size(), test.after.str());
    auto mod = parseAssemblyString(text, err, context);
    if (!mod) { err.print("CubeUnrollTest", errs()); return 1; }
    if (verifyModule(*mod, &errs())) return 1;
    auto& fn = *mod->getFunction("tile");
    auto before = dump(fn);
    a5::unrollCubePhases(fn);
    if (verifyModule(*mod, &errs())) return 1;
    if (test.before.empty() ? !trace(fn, false) || !trace(fn, true) : before != dump(fn)) {
      errs() << "failed case " << test.after << "\n" << fn;
      return 1;
    }
  }
}
