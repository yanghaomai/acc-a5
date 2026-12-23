#pragma once

#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

namespace a5::vector_div {

// Match only the complete read-only CANN signed division expansion. In
// particular a change to either carry correction, rounding, tuple order or
// predicate must not silently turn unrelated arithmetic into a division.
inline bool fold(llvm::CallInst& start) {
  using namespace llvm;
  auto& ctx=start.getContext();
  auto* i32=Type::getInt32Ty(ctx);
  auto* f32=Type::getFloatTy(ctx);
  auto* w=FixedVectorType::get(i32,64);
  auto* f=FixedVectorType::get(f32,64);
  auto* wide=FixedVectorType::get(Type::getInt64Ty(ctx),32);
  auto* p=FixedVectorType::get(Type::getInt1Ty(ctx),256);
  auto* pp=StructType::get(ctx,{p,p});
  auto* ww=StructType::get(ctx,{w,w});
  auto integer=[&](uint32_t n) { return ConstantInt::get(i32,n); };
  auto* zero=integer(0);
  auto* one=integer(1);
  auto pure=[](Value* v,StringRef op,Type* ty,unsigned n)->CallInst* {
    auto* c=dyn_cast_or_null<CallInst>(v);
    auto* fn=c ? c->getCalledFunction() : nullptr;
    if (!fn || !fn->isDeclaration() || fn->isVarArg() || fn->getName()!=("llvm.hivm."+op).str() ||
        fn->getFunctionType()!=c->getFunctionType() || fn->getCallingConv()!=CallingConv::C ||
        c->getCallingConv()!=CallingConv::C || c->arg_size()!=n || c->getType()!=ty ||
        c->hasOperandBundles() || !fn->doesNotAccessMemory() || !fn->doesNotThrow() ||
        c->isConvergent() || (isa<FPMathOperator>(c) && c->getFastMathFlags().any())) return nullptr;
    return c;
  };
  auto full=[&](Value* v) {
    auto* c=pure(v,"pge.b32",p,2);
    return c && c->getArgOperand(0)==zero && c->getArgOperand(1)==zero;
  };
  auto* test=pure(&start,"vcmps.eq.s.z.v64i32",p,3);
  if (!test || test->getArgOperand(1)!=zero || !full(test->getArgOperand(2))) return false;
  auto* all=test->getArgOperand(2);
  auto* d=pure(test->getArgOperand(0),"vdups.z.v64i32",w,3);
  if (!d || !full(d->getArgOperand(1)) || d->getArgOperand(2)!=one) return false;
  auto* divisor=dyn_cast<ConstantInt>(d->getArgOperand(0));
  if (!divisor || divisor->getType()!=i32 || !divisor->getValue().isPowerOf2()) return false;
  unsigned shift=divisor->getValue().logBase2();
  if (!shift || shift>9) return false;

  // Walk SSA edges, not a contiguous sequence. Require a unique match
  // for each edge and keep the proof within a single basic block. All
  // matched producers must be private to the expression (checked below).
  SmallVector<llvm::Instruction*,64> chain;
  auto use=[&](Value* source,auto matches)->llvm::Instruction* {
    if (!source) return nullptr;
    llvm::Instruction* found=nullptr;
    for (auto* u:source->users()) {
      auto* i=dyn_cast<llvm::Instruction>(u);
      if (!i || i->getParent()!=start.getParent() || !matches(i)) continue;
      if (found && found!=i) return nullptr;
      found=i;
    }
    return found;
  };
  auto exact=[&](Value* v,StringRef op,Type* ty,ArrayRef<Value*> args)->CallInst* {
    auto* c=pure(v,op,ty,args.size());
    if (!c) return nullptr;
    for (unsigned i=0;i<args.size();++i)
      if (!args[i] || c->getArgOperand(i)!=args[i]) return nullptr;
    return c;
  };
  auto keep=[&](llvm::Instruction* i)->Value* {
    if (i) chain.push_back(i);
    return i;
  };
  auto call=[&](StringRef op,Type* result,ArrayRef<Value*> args) {
    // Prefer a private intermediate to a shared mask or literal.
    Value* source=nullptr;
    for (auto* arg:args) if (isa_and_nonnull<llvm::Instruction>(arg)) {
      source=arg;
      if (arg!=all && arg!=d) break;
    }
    return keep(use(source,[&](llvm::Instruction* i){ return exact(i,op,result,args); }));
  };
  auto castBits=[&](Value* src,Type* dst) {
    return keep(use(src,[&](llvm::Instruction* i) {
      return isa<BitCastInst>(i) && i->getType()==dst;
    }));
  };
  auto part=[&](Value* src,unsigned index) {
    return keep(use(src,[&](llvm::Instruction* i) {
      auto* e=dyn_cast<ExtractValueInst>(i);
      return e && e->getNumIndices()==1 && e->getIndices()[0]==index;
    }));
  };
  auto* empty=keep(test);
  auto* neg=use(empty,[&](llvm::Instruction* i) {
    auto* c=pure(i,"vcmps.lt.s.z.v64i32",p,3);
    return c && c->getArgOperand(0)->getType()==w &&
           c->getArgOperand(1)==zero && c->getArgOperand(2)==empty;
  });
  if (!neg || !isa<llvm::Instruction>(neg->getOperand(0))) return false;
  auto* x=neg->getOperand(0);
  keep(neg);
  auto* fallback=use(neg,[&](llvm::Instruction* i) {
    auto* c=pure(i,"vsel.v64i32",w,3);
    return c && c->getArgOperand(2)==neg &&
      exact(c->getArgOperand(0),"vdups.z.v64i32",w,{integer(0x80000000),all,one}) &&
      exact(c->getArgOperand(1),"vdups.z.v64i32",w,{integer(0x7fffffff),all,one});
  });
  if (!fallback) return false;
  keep(cast<llvm::Instruction>(fallback->getOperand(0)));
  keep(cast<llvm::Instruction>(fallback->getOperand(1)));
  keep(fallback);
  auto* active=call("pnot.z",p,{empty,all});
  auto* a=call("vabs.x.v64i32",w,{x,active});
  auto* b=call("vabs.x.v64i32",w,{d,active});
  auto* sign=call("vxor.x.v64i32",w,{x,d,active});
  auto* positive=call("vcmps.ge.s.z.v64i32",p,{sign,zero,active});
  auto* bf=call("vcvtif.s322f32.x",f,{b,active,zero});
  auto* recip=use(bf,[&](llvm::Instruction* i) {
    auto* c=pure(i,"vdiv.s.x.v64f32",f,3);
    return c && c->getArgOperand(1)==bf && c->getArgOperand(2)==active &&
      exact(c->getArgOperand(0),"vdups.z.v64f32",f,{ConstantFP::get(f32,1.0),all,one});
  });
  if (!recip) return false;
  keep(cast<llvm::Instruction>(recip->getOperand(0)));
  keep(recip);
  auto* bits=castBits(recip,w);
  auto* adjusted=call("vadds.u.x.v64i32",w,{bits,integer(0x0ffffffe),active});
  auto* masks=call("pintlv.b32",pp,{active,UndefValue::get(p)});
  auto* m0=part(masks,0);
  auto* m1=part(masks,1);
  auto* pair=call("vintlv.v64i32",ww,{adjusted,UndefValue::get(w)});
  auto* l=part(pair,0);
  auto* h=part(pair,1);
  auto* fl=castBits(l,f);
  auto* wl=call("vcvtfi.f322s64.x",wide,{fl,m0,integer(2),zero,zero});
  auto* fh=castBits(h,f);
  auto* wh=call("vcvtfi.f322s64.x",wide,{fh,m1,integer(2),zero,zero});
  auto* il=castBits(wl,w);
  auto* ih=castBits(wh,w);
  auto* joined=call("vdintlv.v64i32",ww,{il,ih});
  auto* packed=part(joined,0);
  auto* both=call("pdintlv.b32",pp,{m0,m1});
  auto* pg=part(both,0);
  auto* zeros=call("vdups.z.v64i32",w,{zero,pg,one});
  auto* raw=castBits(adjusted,f);
  auto* lt=call("vcmps.lt.s.z.v64f32",p,{raw,ConstantFP::get(f32,0.0),pg});
  auto* r=call("vsel.v64i32",w,{zeros,packed,lt});
  auto* rd=call("vmul.u.x.v64i32",w,{r,b,pg});
  auto* err=call("vneg.x.v64i32",w,{rd,pg});
  auto* delta=part(call("vmull.v64u32",ww,{r,err,pg}),1);
  auto* refined=call("vadd.u.x.v64i32",w,{r,delta,pg});
  auto* estimate=part(call("vmull.v64u32",ww,{a,refined,pg}),1);
  auto* product=call("vmul.u.x.v64i32",w,{estimate,b,pg});
  auto* rem=call("vsub.u.x.v64i32",w,{a,product,pg});
  auto* ge=call("vcmp.ge.u.z.v64i32",p,{rem,b,pg});
  auto* sub=call("vsub.u.x.v64i32",w,{rem,b,ge});
  auto* rem2=call("vmov.m.v64i32",w,{rem,sub,ge});
  auto increment=[&](Value* q,Value* mask) {
    auto* add=call("vadds.u.x.v64i32",w,{q,one,mask});
    return call("vmov.m.v64i32",w,{q,add,mask});
  };
  auto* q=increment(estimate,ge);
  auto* ge2=call("vcmp.ge.u.z.v64i32",p,{rem2,b,pg});
  auto* result=increment(q,ge2);
  auto* minus=call("vneg.x.v64i32",w,{result,pg});
  auto* signedQ=call("vsel.v64i32",w,{result,minus,positive});
  auto* final=call("vsel.v64i32",w,{fallback,signedQ,empty});
  if (!final || final->use_empty()) return false;
  SmallPtrSet<Value*,32> inside(chain.begin(),chain.end());
  if (inside.size()!=chain.size() || inside.contains(x) || inside.contains(d)) return false;
  for (auto* v:chain) if (v!=final)
    for (auto* user:v->users()) if (!inside.contains(user)) return false;

  // For d=2^k, 1<=k<=9, 1/d is an exact normal f32. Adding
  // (32<<23)-2 to its bits gives the exact positive integer
  // r=(2^32-512)/d. No rounding or saturation in either conversion.
  // -r*d mod 2^32 = 512. Thus r+high32(r*512)=2^(32-k)-1.
  // The high product with A=VABS(x) gives floor(A/d-A/2^32),
  // at most one below floor(A/d). The first remainder test corrects
  // that deficit, the second is false. Keep VABS itself for INT_MIN.
  // With d>=2 the signed negation of the quotient never overflows.
  auto& module=*start.getModule();
  StringRef shr="llvm.hivm.vshrs.u.x.v64i32";
  auto* ty=FunctionType::get(w,{w,Type::getInt16Ty(ctx),p},false);
  if (auto* named=module.getNamedValue(shr)) {
    auto* fn=dyn_cast<Function>(named);
    if (!fn || !fn->isDeclaration() || fn->getFunctionType()!=ty ||
        fn->getCallingConv()!=CallingConv::C) return false;
  }
  IRBuilder<> builder(cast<llvm::Instruction>(final));
  auto emit=[&](Value* ref,ArrayRef<Value*> args) {
    return builder.CreateCall(cast<CallInst>(ref)->getCalledFunction(),args);
  };
  auto* mag=emit(a,{x,all});
  auto* shifted=builder.CreateCall(module.getOrInsertFunction(shr,ty),
                                   {mag,builder.getInt16(shift),all});
  auto* zeroVec=emit(zeros,{zero,all,one});
  auto* negated=emit(rem,{zeroVec,shifted,all});
  auto* nonneg=emit(positive,{x,zero,all});
  auto* replacement=emit(signedQ,{shifted,negated,nonneg});
  final->replaceAllUsesWith(replacement);
  for (auto* c:llvm::reverse(chain)) c->eraseFromParent();
  return true;
}

} // namespace a5::vector_div

namespace a5 {
inline void foldVectorDiv(llvm::Module& module) {
  llvm::SmallVector<llvm::CallInst*,8> candidates;
  for (auto& f:module) if (f.hasInternalLinkage() && f.getCallingConv()==999)
    for (auto& bb:f) for (auto& inst:bb)
      if (auto* c=llvm::dyn_cast<llvm::CallInst>(&inst); c && c->getCalledFunction() &&
          c->getCalledFunction()->getName()=="llvm.hivm.vcmps.eq.s.z.v64i32")
        candidates.push_back(c);
  // Only the anchor tests equality in a matched expression.
  for (auto* c:candidates) vector_div::fold(*c);
}
} // namespace a5
