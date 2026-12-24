#include "Isa.h"
#include "Normalize.h"
#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/SourceMgr.h>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <string>
#include <iostream>

uint64_t run(const std::vector<uint8_t>& elf, int count) {
  uint64_t frame[] = {77, 999, uint32_t(count)};
  uint64_t x[32]{};
  bool cond = false;
  // Device ET_EXEC starts with one ELF64 header and two program headers.
  size_t pc = 64 + 2*56;
  for (unsigned step=0; step<2000 && pc+4<=elf.size(); ++step) {
    auto ins = a5::decode({elf.begin()+pc,elf.begin()+pc+4},a5::Domain::Scalar);
    auto& op = ins.opcode;
    ins.operands.resize(3);
    int d = ins.operands[0], n = ins.operands[1], m = ins.operands[2];
    pc += 4;
    if (op=="MOV_SPR2X" || op=="NOP" || op=="DC_PRELOADI") continue;
    if (op=="MOVK") x[d]=(x[d] & ~(0xffffULL<<(16*m))) | (uint64_t(n)<<(16*m));
    else if (op=="MOVI") x[d]=n;
    else if (op=="LD_IO" && n==0 && m>=0 && m<=8) x[d]=frame[m/4];
    else if (op=="ADD") x[d]=x[n]+x[m];
    else if (op=="ADDI") x[d]=x[n]+m;
    else if (op=="SIGNEXT") x[d]=int32_t(x[n]);
    else if (op=="ZEROEXT") x[d]=uint32_t(x[n]);
    else if (op=="CMP") cond=m==2 ? int64_t(x[d])<int64_t(x[n]) : int64_t(x[d])>=int64_t(x[n]);
    else if (op=="JUMPI" || op=="JUMPCI") {
      if (op=="JUMPI" || cond) pc += 4*(d-1);
    } else if (op=="MOV_X2SPR" && d==70) return x[n];
    else throw std::runtime_error("unexpected instruction: "+op);
  }
  throw std::runtime_error("missing result or loop did not terminate");
}

static void checkUnrollCase(const char* name, const char* ir,
                            const char* callPrefix, unsigned expectCalls,
                            bool expectBackedge) {
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic err;
  auto mod = llvm::parseAssemblyString(ir, err, ctx);
  if (!mod) throw std::runtime_error(std::string("parse failed for ") + name);
  auto* fn = mod->getFunction("test_fn");
  if (!fn) throw std::runtime_error(std::string("missing test_fn in ") + name);
  a5::simplifyFrame(*fn);
  if (llvm::verifyFunction(*fn, &llvm::errs()))
    throw std::runtime_error(std::string("verifyFunction failed for ") + name);
  unsigned calls = 0;
  std::unordered_map<llvm::BasicBlock*, unsigned> idx;
  unsigned n = 0;
  for (auto& bb : *fn) idx[&bb] = n++;
  bool hasBackedge = false;
  for (auto& bb : *fn) {
    for (auto& inst : bb) {
      if (auto* c = llvm::dyn_cast<llvm::CallBase>(&inst)) {
        if (auto* f = c->getCalledFunction()) {
          if (f->getName().starts_with(callPrefix)) ++calls;
        }
      }
    }
    for (auto* succ : llvm::successors(&bb)) {
      if (idx[succ] <= idx[&bb]) hasBackedge = true;
    }
  }
  if (calls != expectCalls || hasBackedge != expectBackedge) {
    throw std::runtime_error(std::string("unroll check failed for ") + name +
                             ": calls=" + std::to_string(calls) +
                             " (expect " + std::to_string(expectCalls) +
                             "), hasBackedge=" + std::to_string(hasBackedge) +
                             " (expect " + std::to_string(expectBackedge) + ")");
  }
}

static void testSmallLoopUnroller() {
  // 1. Single-block tc=7 MTE3 MOV.UB.TO.OUT loop -> fully unrolled (7 calls, 0 backedges).
  checkUnrollCase("mte3_tc7", R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1), ptr addrspace(6), i64, i64)
define void @test_fn(ptr %ptrs, i32 %base, i64 %off) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %sum = add i32 %base, %i
  %peer = and i32 %sum, 7
  %pidx = zext i32 %peer to i64
  %gep = getelementptr inbounds ptr addrspace(1), ptr %ptrs, i64 %pidx
  %dst0 = load ptr addrspace(1), ptr %gep, align 8
  %dst = getelementptr inbounds i32, ptr addrspace(1) %dst0, i64 %off
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %dst, ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)), i64 1073741840, i64 0)
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 7
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
)IR", "llvm.hivm.MOV.UB.TO.OUT", 7, false);

  // 2. Half-diamond tc=7 guarded MTE2 MOV.OUT.TO.UB loop with conditional preheader -> unrolled.
  checkUnrollCase("mte2_diamond_tc7", R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
define i8 @test_fn(ptr %ptrs, i32 %mask, i32 %base, i64 %off) {
entry:
  %nz = icmp eq i32 %mask, 0
  br i1 %nz, label %skip, label %hdr
hdr:
  %i = phi i32 [ 0, %entry ], [ %next, %latch ]
  %did = phi i8 [ 0, %entry ], [ %did_m, %latch ]
  %sum = add i32 %base, %i
  %peer = and i32 %sum, 7
  %bit = shl nuw nsw i32 1, %peer
  %hit = and i32 %bit, %mask
  %cond = icmp eq i32 %hit, 0
  br i1 %cond, label %latch, label %body
body:
  %pidx = zext i32 %peer to i64
  %gep = getelementptr inbounds ptr addrspace(1), ptr %ptrs, i64 %pidx
  %src0 = load ptr addrspace(1), ptr %gep, align 8
  %src = getelementptr inbounds i32, ptr addrspace(1) %src0, i64 %off
  %ub = getelementptr inbounds i8, ptr addrspace(6) null, i64 %pidx
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.bf16.DV(ptr addrspace(6) %ub, ptr addrspace(1) %src, i64 16, i64 0)
  br label %latch
latch:
  %did_m = phi i8 [ %did, %hdr ], [ 1, %body ]
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 7
  br i1 %done, label %exit, label %hdr
exit:
  ret i8 %did_m
skip:
  ret i8 0
}
)IR", "llvm.hivm.MOV.OUT.TO.UB", 7, false);

  // 3. Half-diamond tc=8 poll loop with llvm.annotation.i64 -> unrolled & annotation folded.
  checkUnrollCase("poll_diamond_tc8", R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare i64 @llvm.annotation.i64(i64, ptr, ptr, i32)
define i32 @test_fn(ptr addrspace(6) %flags, i64 %self, i32 %want) {
entry:
  br label %hdr
hdr:
  %acc = phi i32 [ 0, %entry ], [ %acc_m, %latch ]
  %i = phi i64 [ 0, %entry ], [ %next, %latch ]
  %is_self = icmp eq i64 %i, %self
  br i1 %is_self, label %latch, label %body
body:
  %ann = call i64 @llvm.annotation.i64(i64 %i, ptr undef, ptr undef, i32 undef)
  %sh = shl i64 %ann, 3
  %p = getelementptr inbounds i32, ptr addrspace(6) %flags, i64 %sh
  %v = load i32, ptr addrspace(6) %p, align 4
  %ne = icmp ne i32 %v, %want
  %z = zext i1 %ne to i32
  %t = trunc i64 %i to i32
  %b = shl nuw i32 %z, %t
  %orv = or i32 %b, %acc
  br label %latch
latch:
  %acc_m = phi i32 [ %acc, %hdr ], [ %orv, %body ]
  %next = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %next, 8
  br i1 %done, label %exit, label %hdr
exit:
  ret i32 %acc_m
}
)IR", "llvm.annotation", 0, false);

  // 4. Negative: tc=7 loop with SET.FLAG.REG / WAIT.FLAG.REG must stay rolled.
  checkUnrollCase("sync_stay_rolled", R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1), ptr addrspace(6), i64, i64)
declare void @llvm.hivm.SET.FLAG.REG(i64, i64, i64)
define void @test_fn(ptr addrspace(1) %dst) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %dst, ptr addrspace(6) null, i64 16, i64 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 5, i64 4, i64 3)
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 7
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
)IR", "llvm.hivm.MOV.UB.TO.OUT", 1, true);

  // 5. Negative: tc=16 (> 8) MTE3 loop must stay rolled.
  checkUnrollCase("tc16_stay_rolled", R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1), ptr addrspace(6), i64, i64)
define void @test_fn(ptr addrspace(1) %dst) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %dst, ptr addrspace(6) null, i64 16, i64 0)
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 16
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
)IR", "llvm.hivm.MOV.UB.TO.OUT", 1, true);

  // 6. Negative: tc=4 loop calling cc 999 VF function must stay rolled.
  checkUnrollCase("vf_stay_rolled", R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
define internal cc 999 void @vf_body(ptr addrspace(6) %p) {
  ret void
}
define void @test_fn(ptr addrspace(6) %p) {
entry:
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  call cc 999 void @vf_body(ptr addrspace(6) %p)
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 4
  br i1 %done, label %exit, label %loop
exit:
  ret void
}
)IR", "vf_body", 1, true);
}

static void testCubeLoopUnroller() {
  // 1. Multi-block tc=10 Cube MMAD_MX K-loop with k==0, k==9, k&1 predicates
  //    and SET.FLAG.REG/WAIT.FLAG.REG -> unrolled to 10 MMADs, 0 backedges,
  //    and every SET.FLAG.REG/WAIT.FLAG.REG flag arg folds to a ConstantInt.
  const char* cubeIr = R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
declare void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e4m3(ptr addrspace(3), ptr addrspace(2), i64, i64, i64)
declare void @llvm.hivm.MMAD.MX.e4m3e4m3(ptr addrspace(5), ptr addrspace(3), ptr addrspace(4), i64)
declare void @llvm.hivm.SET.FLAG.REG(i64, i64, i64)
declare void @llvm.hivm.WAIT.FLAG.REG(i64, i64, i64)
define void @test_fn(ptr addrspace(5) %c, ptr addrspace(2) %a, ptr addrspace(4) %b) {
entry:
  br label %loop
loop:
  %k = phi i64 [ 0, %entry ], [ %kn, %latch ]
  %bank = and i64 %k, 1
  %l0a = select i1 false, ptr addrspace(3) null, ptr addrspace(3) null
  call void @llvm.hivm.WAIT.FLAG.REG(i64 2, i64 3, i64 %bank)
  call void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.e4m3(ptr addrspace(3) %l0a, ptr addrspace(2) %a, i64 16, i64 0, i64 0)
  call void @llvm.hivm.SET.FLAG.REG(i64 3, i64 2, i64 %bank)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 3, i64 2, i64 %bank)
  %kn = add nuw nsw i64 %k, 1
  %is_last = icmp eq i64 %kn, 10
  %is_first = icmp eq i64 %k, 0
  %m0 = select i1 %is_last, i64 200, i64 100
  %m1 = select i1 %is_first, i64 1, i64 0
  %desc = or i64 %m0, %m1
  call void @llvm.hivm.MMAD.MX.e4m3e4m3(ptr addrspace(5) %c, ptr addrspace(3) %l0a, ptr addrspace(4) %b, i64 %desc)
  %more = icmp ult i64 %k, 8
  br i1 %more, label %sig, label %latch
sig:
  call void @llvm.hivm.SET.FLAG.REG(i64 2, i64 3, i64 %bank)
  br label %latch
latch:
  br i1 %is_last, label %exit, label %loop
exit:
  ret void
}
)IR";
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic err;
  auto mod = llvm::parseAssemblyString(cubeIr, err, ctx);
  if (!mod) throw std::runtime_error("parse failed for cube_kloop_tc10");
  auto* fn = mod->getFunction("test_fn");
  a5::simplifyFrame(*fn);
  if (llvm::verifyFunction(*fn, &llvm::errs()))
    throw std::runtime_error("verifyFunction failed for cube_kloop_tc10");
  unsigned mmads = 0, constFlags = 0, dynFlags = 0, constDescs = 0;
  std::unordered_map<llvm::BasicBlock*, unsigned> idx;
  unsigned n = 0;
  for (auto& bb : *fn) idx[&bb] = n++;
  bool hasBackedge = false;
  for (auto& bb : *fn) {
    for (auto& inst : bb) {
      if (auto* c = llvm::dyn_cast<llvm::CallInst>(&inst)) {
        auto name = c->getCalledFunction()->getName();
        if (name.starts_with("llvm.hivm.MMAD.")) {
          ++mmads;
          if (llvm::isa<llvm::ConstantInt>(c->getArgOperand(3))) ++constDescs;
        } else if (name == "llvm.hivm.SET.FLAG.REG" || name == "llvm.hivm.WAIT.FLAG.REG") {
          if (llvm::isa<llvm::ConstantInt>(c->getArgOperand(2))) ++constFlags;
          else ++dynFlags;
        }
      }
    }
    for (auto* succ : llvm::successors(&bb))
      if (idx[succ] <= idx[&bb]) hasBackedge = true;
  }
  if (mmads != 10 || constDescs != 10 || dynFlags != 0 || constFlags == 0 || hasBackedge)
    throw std::runtime_error("cube_kloop_tc10 check failed: mmads=" + std::to_string(mmads) +
                             " constDescs=" + std::to_string(constDescs) +
                             " dynFlags=" + std::to_string(dynFlags));
}

static void testSplitPackedI64Phi() {
  const char* ir = R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
define i32 @test_fn(i32 %a0, i32 %b0, i32 %n) {
entry:
  %za = zext i32 %a0 to i64
  %zb = zext i32 %b0 to i64
  %sb = shl nuw i64 %zb, 32
  %init = or i64 %sb, %za
  br label %loop
loop:
  %i = phi i32 [ 0, %entry ], [ %in, %loop ]
  %pair = phi i64 [ %init, %entry ], [ %next_pair, %loop ]
  %lo = trunc i64 %pair to i32
  %hi64 = lshr i64 %pair, 32
  %hi = trunc i64 %hi64 to i32
  %nlo = add i32 %lo, %hi
  %nhi = add i32 %hi, 1
  %znlo = zext i32 %nlo to i64
  %znhi = zext i32 %nhi to i64
  %snhi = shl nuw i64 %znhi, 32
  %next_pair = or i64 %snhi, %znlo
  %in = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %in, %n
  br i1 %done, label %exit, label %loop
exit:
  %out_lo = trunc i64 %pair to i32
  %out_hi64 = lshr i64 %pair, 32
  %out_hi = trunc i64 %out_hi64 to i32
  %res = add i32 %out_lo, %out_hi
  ret i32 %res
}
)IR";
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic err;
  auto mod = llvm::parseAssemblyString(ir, err, ctx);
  if (!mod) throw std::runtime_error("parse failed for split_packed_phi");
  auto* fn = mod->getFunction("test_fn");
  a5::simplifyFrame(*fn);
  if (llvm::verifyFunction(*fn, &llvm::errs()))
    throw std::runtime_error("verifyFunction failed for split_packed_phi");
  unsigned phi64 = 0, phi32 = 0, lshr32 = 0;
  for (auto& bb : *fn) {
    for (auto& inst : bb) {
      if (auto* p = llvm::dyn_cast<llvm::PHINode>(&inst)) {
        if (p->getType()->isIntegerTy(64)) ++phi64;
        if (p->getType()->isIntegerTy(32)) ++phi32;
      } else if (auto* op = llvm::dyn_cast<llvm::BinaryOperator>(&inst)) {
        if (op->getOpcode() == llvm::Instruction::LShr && op->getType()->isIntegerTy(64)) {
          if (auto* c = llvm::dyn_cast<llvm::ConstantInt>(op->getOperand(1)); c && c->equalsInt(32))
            ++lshr32;
        }
      }
    }
  }
  if (phi64 != 0 || lshr32 != 0 || phi32 < 3)
    throw std::runtime_error("split_packed_phi failed: phi64=" + std::to_string(phi64) +
                             " lshr32=" + std::to_string(lshr32) +
                             " phi32=" + std::to_string(phi32));
}

static void testStrengthReduceRem() {
  const char* ir = R"IR(
target datalayout = "e-m:e-p:64:64-i64:64-f80:128-n8:16:32:64-S128"
define i32 @test_fn(i32 %x, i8 %y) {
entry:
  %r3 = urem i32 %x, 3
  %r5 = urem i32 %x, 5
  %r6 = urem i32 %x, 6
  %r7 = urem i32 %x, 7
  %y7 = urem i8 %y, 7
  %y7z = zext i8 %y7 to i32
  %nn = and i32 %x, 2147483647
  %s3 = srem i32 %nn, 3
  %a0 = add i32 %r3, %r5
  %a1 = add i32 %a0, %r6
  %a2 = add i32 %a1, %r7
  %a3 = add i32 %a2, %y7z
  %a4 = add i32 %a3, %s3
  ret i32 %a4
}
)IR";
  llvm::LLVMContext ctx;
  llvm::SMDiagnostic err;
  auto mod = llvm::parseAssemblyString(ir, err, ctx);
  if (!mod) throw std::runtime_error("parse failed for strength_reduce_rem");
  auto* fn = mod->getFunction("test_fn");
  a5::simplifyFrame(*fn);
  if (llvm::verifyFunction(*fn, &llvm::errs()))
    throw std::runtime_error("verifyFunction failed for strength_reduce_rem");
  unsigned remCnt = 0;
  for (auto& bb : *fn) {
    for (auto& inst : bb) {
      if (inst.getOpcode() == llvm::Instruction::URem ||
          inst.getOpcode() == llvm::Instruction::SRem)
        ++remCnt;
    }
  }
  if (remCnt != 0)
    throw std::runtime_error("strength_reduce_rem left " + std::to_string(remCnt) + " rem ops");

  // Verify bit-exactness of the magic-multiply formulas across boundary values.
  uint32_t samples[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 19, 20, 21, 99, 1000,
                        0x7fffffffu, 0x80000000u, 0xfffffffeu, 0xffffffffu};
  for (uint32_t x : samples) {
    uint64_t x64 = x;
    uint32_t q3 = static_cast<uint32_t>((x64 * 0xAAAAAAABULL) >> 33);
    if (x - q3 * 3u != x % 3u) throw std::runtime_error("mod 3 mismatch");
    uint32_t q5 = static_cast<uint32_t>((x64 * 0xCCCCCCCDULL) >> 34);
    if (x - q5 * 5u != x % 5u) throw std::runtime_error("mod 5 mismatch");
    uint32_t q6 = static_cast<uint32_t>((x64 * 0xAAAAAAABULL) >> 34);
    if (x - q6 * 6u != x % 6u) throw std::runtime_error("mod 6 mismatch");
    uint64_t t7 = (x64 * 0x24924925ULL) >> 32;
    uint32_t q7 = static_cast<uint32_t>((x64 + t7) >> 3);
    if (x - q7 * 7u != x % 7u) throw std::runtime_error("mod 7 mismatch");
  }
}

int main(int argc,char** argv) {
  if (argc!=2) return 1;
  std::ifstream in(argv[1],std::ios::binary);
  std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(in),{});
  for (int n=-1;n<=50;++n)
    if (run(bytes,n) != (n>0 && n%2 ? 999 : 77)) throw std::runtime_error("PHI mismatch");
  testSmallLoopUnroller();
  testCubeLoopUnroller();
  testSplitPackedI64Phi();
  testStrengthReduceRem();
  std::cout << "52 loop cases + 6 small-loop unroller + 3 R12A pass cases passed\n";
}
