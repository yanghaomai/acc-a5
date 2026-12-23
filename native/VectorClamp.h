#pragma once
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>

namespace a5 {
// Fold a signed positive-clamp test to a scalar threshold comparison.
// Keep masked comparisons zeroing and preserve the computed sum on overflow.
inline void foldVectorClamp(llvm::Module& module) {
  using namespace llvm;
  auto& ctx=module.getContext();
  auto* i32=Type::getInt32Ty(ctx);
  auto* vec=FixedVectorType::get(i32,64);
  auto* pred=FixedVectorType::get(Type::getInt1Ty(ctx),256);
  auto match=[](Value* v,StringRef name,Type* result,ArrayRef<Type*> types)->CallInst* {
    auto* op=dyn_cast_or_null<CallInst>(v);
    auto* fn=op ? op->getCalledFunction() : nullptr;
    if (!fn || !fn->isDeclaration() || fn->getName()!=name || op->hasOperandBundles() ||
        op->getCallingConv()!=CallingConv::C || op->getFunctionType()!=fn->getFunctionType() ||
        fn->getFunctionType()!=FunctionType::get(result,types,false)) return nullptr;
    return op;
  };
  auto literal=[](Value* v,int n) {
    auto* c=dyn_cast<ConstantInt>(v);
    return c && c->getSExtValue()==n;
  };
  auto full=[&](Value* v) {
    auto* p=match(v,"llvm.hivm.pge.b32",pred,{i32,i32});
    return p && literal(p->getArgOperand(0),0) && literal(p->getArgOperand(1),0);
  };
  auto splat=[&](Value* v)->ConstantInt* {
    auto* d=match(v,"llvm.hivm.vdups.z.v64i32",vec,{i32,pred,i32});
    if (!d || !full(d->getArgOperand(1)) || !literal(d->getArgOperand(2),1)) return nullptr;
    return dyn_cast<ConstantInt>(d->getArgOperand(0));
  };
  SmallVector<CallInst*,8> tests;
  for (auto& f:module)
    if (f.hasInternalLinkage() && f.getCallingConv()==999)
      for (auto& bb:f) for (auto& i:bb)
        if (auto* c=match(&i,"llvm.hivm.vcmp.ne.s.z.v64i32",pred,{vec,vec,pred}))
          tests.push_back(c);
  for (auto* test:tests) {
    // NE and bitwise AND are commutative. Only exchange the data
    // operands, never the predicate or a masked scalar operation.
    Value* value=test->getArgOperand(0);
    Value* target=test->getArgOperand(1);
    auto* zero=splat(target);
    if (!zero || !zero->isZero()) {
      std::swap(value,target);
      zero=splat(target);
    }
    auto* pg=test->getArgOperand(2);
    if (!zero || !zero->isZero() || !match(pg,"llvm.hivm.pge.b32",pred,{i32,i32})) continue;
    auto scalar=[&](Value* v,StringRef name)->CallInst* {
      auto* c=match(v,name,vec,{vec,i32,pred});
      if (!c || !c->hasOneUse()) return nullptr;
      auto* mask=c->getArgOperand(2);
      return mask==pg || full(mask) ? c : nullptr;
    };
    // For cap>0 both min(max(v,0),cap) and max(min(v,cap),0)
    // are nonzero precisely when v>0. Preserve any wrapping in v.
    constexpr auto lower="llvm.hivm.vmaxs.s.x.v64i32";
    constexpr auto upper="llvm.hivm.vmins.s.x.v64i32";
    auto* outer=scalar(value,lower);
    bool maxLast=outer!=nullptr;
    if (!outer) outer=scalar(value,upper);
    if (!outer) continue;
    auto* inner=scalar(outer->getArgOperand(0),maxLast ? upper : lower);
    if (!inner) continue;
    auto* lo=maxLast ? outer : inner;
    auto* hi=maxLast ? inner : outer;
    auto* cap=dyn_cast<ConstantInt>(hi->getArgOperand(1));
    if (!literal(lo->getArgOperand(1),0) || !cap || cap->getSExtValue()<=0) continue;
    value=inner->getArgOperand(0);
    auto* add=scalar(value,"llvm.hivm.vadds.s.x.v64i32");
    auto* delta=add ? dyn_cast<ConstantInt>(add->getArgOperand(1)) : nullptr;
    auto* x=add ? match(add->getArgOperand(0),"llvm.hivm.vand.x.v64i32",vec,{vec,vec,pred}) : nullptr;
    auto* mask=x ? splat(x->getArgOperand(1)) : nullptr;
    if (x && (!mask || mask->isNegative())) mask=splat(x->getArgOperand(0));
    // Only move an add across the comparison when both endpoints of
    // [0,mask] + delta fit in i32 and negating delta is representable.
    bool shift=full(pg) && mask && full(x->getArgOperand(2)) && !mask->isNegative() &&
               delta && delta->getSExtValue()!=INT32_MIN &&
               mask->getSExtValue()+delta->getSExtValue()<=INT32_MAX;
    auto* ty=FunctionType::get(pred,{vec,shift ? static_cast<Type*>(i32) : vec,pred},false);
    StringRef name=shift ? "llvm.hivm.vcmps.gt.s.z.v64i32" : "llvm.hivm.vcmp.gt.s.z.v64i32";
    if (auto* f=module.getFunction(name); f && (!f->isDeclaration() || f->getFunctionType()!=ty)) continue;
    IRBuilder<> b(test);
    auto cmp=module.getOrInsertFunction(name,ty);
    auto* threshold=shift ? ConstantInt::getSigned(i32,-delta->getSExtValue()) : target;
    test->replaceAllUsesWith(b.CreateCall(cmp,{shift ? x : value,threshold,pg}));
    for (auto* c:{test,outer,inner}) c->eraseFromParent();
    if (shift) add->eraseFromParent();
  }
}
} // namespace a5
