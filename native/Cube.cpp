#include "Cube.h"

#include <llvm/ADT/SetVector.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/InstructionSimplify.h>
#include <llvm/IR/ConstantRange.h>
#include <llvm/Analysis/LoopInfo.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/Transforms/Utils/Cloning.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/Transforms/Utils/Local.h>
#include <llvm/Transforms/Utils/PromoteMemToReg.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <vector>

namespace a5 {
// Addressing and transfer widths are identical for FP16 and BF16. Only
// the arithmetic operation interprets the exponent and fraction bits.
CubeOp cubeOp(llvm::StringRef name) {
  if (!name.consume_front("llvm.hivm.")) return CubeOp::Other;
  if (name=="MOV.OUT.TO.L1.MULTI.ND2NZ.F16.V310" ||
      name=="MOV.OUT.TO.L1.MULTI.ND2NZ.BF16.V310") return CubeOp::ND2NZ16;
  if (name=="LOAD.L1.TO.L0A.2Dv2.f16" || name=="LOAD.L1.TO.L0A.2Dv2.bf16") return CubeOp::LoadA16;
  if (name=="LOAD.L1.TO.L0B.2Dv2.f16" || name=="LOAD.L1.TO.L0B.2Dv2.bf16") return CubeOp::LoadB16;
  if (name=="MAD.f162f32.c310") return CubeOp::MadFP16;
  if (name=="MAD.bf162f32.c310") return CubeOp::MadBF16;
  if (name=="MOV.OUT.TO.L1.MULTI.ND2NZ.S8.V310") return CubeOp::ND2NZ8;
  if (name=="LOAD.L1.TO.L0A.2Dv2.e4m3" || name=="LOAD.L1.TO.L0A.2Dv2.e5m2" ||
      name=="LOAD.L1.TO.L0A.2Dv2.s8") return CubeOp::LoadA8;
  if (name=="LOAD.L1.TO.L0B.2Dv2.e4m3" || name=="LOAD.L1.TO.L0B.2Dv2.e5m2" ||
      name=="LOAD.L1.TO.L0B.2Dv2.s8") return CubeOp::LoadB8;
  if (name=="LOAD.L1.TO.L0A.2Dv2.e2m1x2") return CubeOp::LoadA4;
  if (name=="LOAD.L1.TO.L0B.2Dv2.e2m1x2") return CubeOp::LoadB4;
  if (name=="MAD.s8.c310") return CubeOp::MadS8;
  if (name=="FIX.L0C.TO.UB.f32.EXT") return CubeOp::FixToUBFP32;
  return CubeOp::Other;
}

namespace {
using namespace llvm;

void check(bool condition) {
  if (!condition) throw std::invalid_argument("unsupported Cube template state");
}

// A private, zero-initialized array that can only receive zero stores is
// invariant even when the per-core index is unknown. Reject escaping aliases.
void collectZeros(Value* ptr, Function& fn, std::vector<LoadInst*>& loads,
                  std::vector<StoreInst*>& stores) {
  for (auto* user : ptr->users()) {
    auto* inst = dyn_cast<Instruction>(user);
    check(inst && inst->getFunction() == &fn);
    if (auto* gep = dyn_cast<GetElementPtrInst>(user)) {
      check(gep->getPointerOperand() == ptr);
      collectZeros(gep, fn, loads, stores);
    } else if (auto* load = dyn_cast<LoadInst>(user)) {
      check(load->isSimple() && load->getType()->isIntegerTy(8));
      loads.push_back(load);
    } else {
      auto* store = dyn_cast<StoreInst>(user);
      check(store && store->isSimple() && store->getPointerOperand()==ptr &&
            store->getValueOperand()->getType()->isIntegerTy(8));
      auto* val = dyn_cast<ConstantInt>(store->getValueOperand());
      check(val && val->isZero());
      stores.push_back(store);
    }
  }
}

// Phase is internal to the tile. It may select only the matched M -> MTE1
// event and the corresponding L0A/B bank. Never substitute a generic mutable
// global, or a phase that escapes to the output or to a GM address.
void checkSwitch(LoadInst* load, StoreInst* store, Function& fn, ConstantInt* init) {
  check(load && store && load->isSimple() && store->isSimple() &&
        load->getFunction()==&fn && load->getParent()==store->getParent() &&
        load->comesBefore(store) && load->getType()->isIntegerTy(32));
  auto* next = dyn_cast<BinaryOperator>(store->getValueOperand());
  check(next && next->getOpcode()==Instruction::Sub && next->getOperand(1)==load &&
        isa<ConstantInt>(next->getOperand(0)) && cast<ConstantInt>(next->getOperand(0))->isOne());
  check(load->hasNUses(2) && next->hasNUses(2));
  SmallVector<CallInst*,2> sets;
  CallInst* wait = nullptr;
  for (auto* user : load->users()) {
    if (user==next) continue;
    auto* cmp = dyn_cast<ICmpInst>(user);
    check(cmp && cmp->getPredicate()==CmpInst::ICMP_NE && cmp->getOperand(0)==load &&
          cmp->getOperand(1)==init && cmp->hasOneUse());
    auto* ext = dyn_cast<ZExtInst>(*cmp->user_begin());
    check(ext && ext->getType()->isIntegerTy(64) && (ext->hasNUses(2) || ext->hasNUses(3)));
    for (auto* use : ext->users()) {
      auto* c = dyn_cast<CallInst>(use);
      check(c && c->getCalledFunction() && c->getCalledFunction()->isDeclaration() &&
            !c->hasOperandBundles() && c->arg_size()==3 && c->getArgOperand(2)==ext &&
            (c->getCalledFunction()->getName()=="llvm.hivm.SET.FLAG.REG" ||
             c->getCalledFunction()->getName()=="llvm.hivm.WAIT.FLAG.REG") &&
            c->getArgOperand(0)==ConstantInt::get(ext->getType(),2) &&
            c->getArgOperand(1)==ConstantInt::get(ext->getType(),3));
      if (c->getCalledFunction()->getName()=="llvm.hivm.SET.FLAG.REG")
        sets.push_back(c);
      else {
        check(!wait);
        wait = c;
      }
    }
  }
  check(wait && (sets.size()==1 || sets.size()==2));
  for (auto* user : next->users()) {
    if (user==store) continue;
    auto* shift = dyn_cast<BinaryOperator>(user);
    check(shift && shift->getOpcode()==Instruction::Shl && shift->getOperand(0)==next &&
          shift->getOperand(1)==ConstantInt::get(next->getType(),15) && shift->hasOneUse());
    auto* ext = dyn_cast<ZExtInst>(*shift->user_begin());
    // INT8 templates may recreate a bank pointer between LOAD and MAD.
    // Validate all uses of the same offset, regardless of cast sharing.
    check(ext && ext->getType()->isIntegerTy(64));
    DenseMap<CallInst*,unsigned> products;
    unsigned loads = 0, bytes = 0;
    for (auto* use : ext->users()) {
      auto* addr = dyn_cast<IntToPtrInst>(use);
      check(addr && !addr->use_empty());
      unsigned as = addr->getAddressSpace();
      check(as==3 || as==4);
      unsigned bit = 1u << (as-3);
      for (auto* consumer : addr->users()) {
        auto* call = dyn_cast<CallInst>(consumer);
        check(call && call->getCalledFunction() && call->getCalledFunction()->isDeclaration() &&
              !call->hasOperandBundles() && call->arg_size()>=3);
        auto op = cubeOp(call->getCalledFunction()->getName());
        unsigned width = (op==CubeOp::LoadA8 || op==CubeOp::LoadB8 || op==CubeOp::MadS8) ? 1 : 2;
        check(!bytes || bytes==width);
        bytes = width;
        if (op==CubeOp::MadFP16 || op==CubeOp::MadBF16 || op==CubeOp::MadS8) {
          check(!(products[call] & bit) && call->getArgOperand(as-2)==addr);
          products[call] |= bit;
        } else {
          check((op==(as==3 ? CubeOp::LoadA16 : CubeOp::LoadB16) ||
                 op==(as==3 ? CubeOp::LoadA8 : CubeOp::LoadB8)) &&
                !(loads & bit) && call->getArgOperand(0)==addr);
          loads |= bit;
        }
      }
    }
    check(loads==3 && products.size()==sets.size());
    for (auto [mad,operands] : products)
      check(operands==3);
    if (sets.size()==2) {
      // Tail-specialized templates duplicate MAD and its release on the
      // two mutually exclusive successors of one branch.
      auto* a = sets[0]->getParent();
      auto* b = sets[1]->getParent();
      auto* pred = a->getSinglePredecessor();
      check(a!=b && pred && pred==b->getSinglePredecessor() &&
            isa<BranchInst>(pred->getTerminator()));
      for (auto* set : sets) {
        auto* mad = dyn_cast_or_null<CallInst>(set->getPrevNode());
        check(mad && products.count(mad));
      }
    }
  }
}

// Evaluate an unrolled sequence in IR order. The event comparison always
// tests against one, but the incoming bank alternates after each store.
using Switches = SmallVector<std::pair<LoadInst*,StoreInst*>>;

Switches collectBank(GlobalVariable& bank, Function& fn, BasicBlock& bb) {
  auto* init = dyn_cast<ConstantInt>(bank.getInitializer());
  check(bank.hasLinkOnceODRLinkage() && bank.isDSOLocal() && init &&
        init->getBitWidth()==32 && init->isOne());
  Switches switches;
  LoadInst* pending = nullptr;
  for (auto& inst : bb) {
    if (auto* load = dyn_cast<LoadInst>(&inst)) {
      if (load->getPointerOperand()!=&bank) continue;
      check(!pending);
      pending = load;
    } else if (auto* store = dyn_cast<StoreInst>(&inst)) {
      if (store->getPointerOperand()!=&bank) continue;
      checkSwitch(pending, store, fn, init);
      switches.emplace_back(pending, store);
      pending = nullptr;
    }
  }
  check(!pending);
  return switches;
}

void foldBank(const Switches& switches, unsigned phase) {
  for (auto [load,store] : switches) {
    store->eraseFromParent();
    load->replaceAllUsesWith(ConstantInt::get(load->getType(),phase));
    load->eraseFromParent();
    phase ^= 1;
  }
}

// Expose the same checked address choices for L1 and L0C whether the
// template selects pointers or selects integer offsets before inttoptr.
// The selector remains responsible for checking each arm against capacity.
void exposeTileChoices(Function& fn) {
  for (auto& bb : fn) {
    for (auto& inst : make_early_inc_range(bb)) {
      IRBuilder<> b(&inst);
      if (auto* addr = dyn_cast<IntToPtrInst>(&inst)) {
        unsigned space = addr->getAddressSpace();
        if ((space!=2 && space!=5) || !addr->getSrcTy()->isIntegerTy(64)) continue;
        auto* ty = cast<PointerType>(addr->getType());
        auto* src = addr->getOperand(0);
        if (auto* sel = dyn_cast<SelectInst>(src)) {
          auto* on = dyn_cast<ConstantInt>(sel->getTrueValue());
          auto* off = dyn_cast<ConstantInt>(sel->getFalseValue());
          if (on && off)
            addr->replaceAllUsesWith(b.CreateSelect(sel->getCondition(),
              ConstantExpr::getIntToPtr(on,ty),ConstantExpr::getIntToPtr(off,ty)));
        } else if (auto* shift = dyn_cast<BinaryOperator>(src)) {
          auto* bit = dyn_cast<BinaryOperator>(shift->getOperand(0));
          if (shift->getOpcode()==Instruction::Shl && shift->getOperand(1)==b.getInt64(17) &&
              bit && bit->getOpcode()==Instruction::And && bit->getOperand(1)==b.getInt64(1))
            addr->replaceAllUsesWith(b.CreateSelect(b.CreateICmpEQ(bit,b.getInt64(0)),
              ConstantPointerNull::get(ty),ConstantExpr::getIntToPtr(b.getInt64(1<<17),ty)));
        }
      }
      // Invert the short-circuit test and exchange successors. Using an
      // eager AND instead could observe poison on the untaken arm.
      auto* br = dyn_cast<BranchInst>(&inst);
      if (!br || !br->isConditional()) continue;
      auto* guard = dyn_cast<SelectInst>(br->getCondition());
      if (!guard || !guard->hasOneUse() || guard->getFalseValue()!=b.getFalse()) continue;
      auto* a = dyn_cast<ICmpInst>(guard->getCondition());
      auto* c = dyn_cast<ICmpInst>(guard->getTrueValue());
      if (!a || !c) continue;
      auto inverse = [&](ICmpInst* cmp) {
        return b.CreateICmp(cmp->getInversePredicate(),cmp->getOperand(0),cmp->getOperand(1));
      };
      br->setCondition(b.CreateSelect(inverse(a),b.getTrue(),inverse(c)));
      br->swapSuccessors();
    }
  }
}

// Nested reductions can skip tiles or execute several dots per outer trip.
// Carry the exact state through the CFG instead of inferring its value from
// any one counter. As in versionBanks, only a fully private matched bank
// protocol is eligible. No per-core global storage remains in the output.
bool promoteNestedBanks(Function& fn, GlobalVariable& bank) {
  DominatorTree dom(fn);
  LoopInfo loops(dom);
  bool nested = false;
  for (auto* user : bank.users()) {
    auto* inst = dyn_cast<Instruction>(user);
    check(inst && inst->getFunction()==&fn && dom.isReachableFromEntry(inst->getParent()));
    nested |= loops.getLoopDepth(inst->getParent())>1;
  }
  if (!nested) return false;

  Switches switches;
  for (auto& bb : fn)
    switches.append(collectBank(bank,fn,bb));
  check(!switches.empty() && bank.hasNUses(2*switches.size()));

  IRBuilder<> setup(&*fn.getEntryBlock().getFirstInsertionPt());
  auto* slot = setup.CreateAlloca(setup.getInt32Ty(),nullptr,"bank");
  setup.CreateStore(setup.getInt32(1),slot);
  for (auto [load,store] : switches) {
    load->setOperand(0,slot);
    store->setOperand(1,slot);
    auto* next = cast<BinaryOperator>(store->getValueOperand());
    // With initial value one and recurrence 1-old, next is always 0 or 1.
    // Consequently next == (old != 1); the event and both addresses use
    // the very same bit. Insert it before the first possible consumer.
    IRBuilder<> b(load->getNextNode());
    auto* toggle = b.CreateXor(load,b.getInt32(1));
    auto* bit = b.CreateAnd(b.CreateZExt(toggle,b.getInt64Ty()),b.getInt64(1),"bank.bit");
    auto* zero = b.CreateICmpEQ(bit,b.getInt64(0));
    for (auto* use : load->users()) {
      if (auto* cmp = dyn_cast<ICmpInst>(use))
        cast<ZExtInst>(*cmp->user_begin())->replaceAllUsesWith(bit);
    }
    for (auto* use : next->users()) {
      if (use==store) continue;
      auto* ext = cast<ZExtInst>(*use->user_begin());
      for (auto* addr : ext->users()) {
        auto* ty = cast<PointerType>(addr->getType());
        auto* high = ConstantExpr::getIntToPtr(b.getInt64(32768),ty);
        addr->replaceAllUsesWith(b.CreateSelect(zero,ConstantPointerNull::get(ty),high));
      }
    }
    next->replaceAllUsesWith(toggle);
  }
  SmallVector<AllocaInst*> slots{slot};
  // A per-tile scalar alloca is reusable only if it cannot escape and
  // every execution reinitializes it immediately, before any load.
  for (auto& bb : fn) {
    for (auto& inst : bb) {
      auto* local = dyn_cast<AllocaInst>(&inst);
      if (!local || local==slot || local->isArrayAllocation() ||
          !local->getAllocatedType()->isIntegerTy(32) || !isAllocaPromotable(local)) continue;
      auto* init = dyn_cast_or_null<StoreInst>(local->getNextNode());
      if (init && init->isSimple() && init->getPointerOperand()==local &&
          init->getValueOperand()==setup.getInt32(0))
        slots.push_back(local);
    }
  }
  PromoteMemToReg(slots,dom);
  exposeTileChoices(fn);
  return true;
}

// Version the loop body on the low bit of its iteration counter. A branch
// preserves arbitrary trip counts, including partial final waves. Each copy
// exposes constant L1/L0 offsets and immediate event numbers to selection.
void versionBanks(Function& fn, GlobalVariable& bank) {
  DominatorTree dom(fn);
  LoopInfo loops(dom);
  // The front-end may supply an initial dot outside the reduction loop,
  // and extra row-copy loops for strides that do not fit the ND2NZ field.
  Loop* loop = nullptr;
  BasicBlock* bankBlock = nullptr;
  for (auto* user : bank.users()) {
    auto* access = dyn_cast<Instruction>(user);
    check(access && access->getFunction()==&fn);
    if (auto* region = loops.getLoopFor(access->getParent())) {
      check(!region->getParentLoop() && (!loop || loop==region));
      loop = region;
      bankBlock = access->getParent();
    }
  }
  check(loop && bankBlock);
  auto* head = loop->getHeader();
  auto* latch = loop->getLoopLatch();
  auto* edge = dyn_cast<BranchInst>(head->getTerminator());
  check(loop->getExitingBlock()==head && latch && latch!=head &&
        edge && edge->isConditional() && loop->contains(edge->getSuccessor(0)) &&
        !loop->contains(edge->getSuccessor(1)));
  BasicBlock* body = edge->getSuccessor(0);
  BasicBlock* exit = edge->getSuccessor(1);
  check(body->phis().empty());
  auto* pre = loop->getLoopPreheader();
  check(pre && bankBlock!=head && dom.dominates(bankBlock,latch));
  auto initial = collectBank(bank,fn,*pre);
  auto repeated = collectBank(bank,fn,*bankBlock);
  check(!repeated.empty() && bank.hasNUses((initial.size()+repeated.size())*2));

  SmallVector<BasicBlock*> blocks;
  SmallVector<Instruction*> masks;
  PHINode* counter = nullptr;
  for (auto& bb : fn) {
    if (!loop->contains(&bb) || &bb==head) continue;
    blocks.push_back(&bb);
    for (auto& inst : bb) {
      for (auto* user : inst.users()) {
        auto* use = dyn_cast<Instruction>(user);
        check(use && loop->contains(use->getParent()) &&
              (use->getParent()!=head || isa<PHINode>(use)));
      }
      if (inst.getOpcode()!=Instruction::And && inst.getOpcode()!=Instruction::Trunc) continue;
      auto* phi = dyn_cast<PHINode>(inst.getOperand(0));
      if (!phi || phi->getParent()!=head || !phi->getType()->isIntegerTy(64)) continue;
      if (inst.getOpcode()==Instruction::And ?
          inst.getOperand(1)!=ConstantInt::get(phi->getType(),1) : !inst.getType()->isIntegerTy(1)) continue;
      check(!counter || counter==phi);
      counter = phi;
      masks.push_back(&inst);
    }
  }
  check(counter && !blocks.empty() && blocks.front()==body);
  if (repeated.size()%2) {
    // An odd number of switches flips the incoming phase on each trip.
    // Only use counter parity after proving the induction starts at 0
    // and increments by 1 on the unique backedge.
    auto* next = dyn_cast<BinaryOperator>(counter->getIncomingValueForBlock(latch));
    check(counter->getNumIncomingValues()==2 &&
          counter->getIncomingValueForBlock(pre)==ConstantInt::get(counter->getType(),0) &&
          next && next->getOpcode()==Instruction::Add && next->getOperand(0)==counter &&
          next->getOperand(1)==ConstantInt::get(counter->getType(),1));
  }
  ValueToValueMapTy map;
  for (auto* bb : blocks) {
    auto* copy = CloneBasicBlock(bb,map,".odd",&fn);
    copy->moveBefore(exit);
    map[bb] = copy;
  }
  for (auto* bb : blocks)
    for (auto& inst : *cast<BasicBlock>(map.lookup(bb)))
      RemapInstruction(&inst,map,RF_IgnoreMissingLocals|RF_NoModuleLevelChanges);
  Switches oddSwitches;
  for (auto [load,store] : repeated)
    oddSwitches.emplace_back(cast<LoadInst>(map.lookup(load)),cast<StoreInst>(map.lookup(store)));
  unsigned first = 1 ^ (initial.size()%2);
  foldBank(initial,1);
  foldBank(repeated,first);
  foldBank(oddSwitches,first ^ (repeated.size()%2));
  for (auto& phi : head->phis()) {
    auto* val = phi.getIncomingValueForBlock(latch);
    Value* other = map.lookup(val);
    phi.addIncoming(other ? other : val,cast<BasicBlock>(map.lookup(latch)));
  }
  auto* dispatch = BasicBlock::Create(fn.getContext(),"phase",&fn,body);
  edge->setSuccessor(0,dispatch);
  IRBuilder<> b(dispatch);
  auto* bit = b.CreateAnd(counter,b.getInt64(1));
  b.CreateCondBr(b.CreateICmpEQ(bit,b.getInt64(0)),body,cast<BasicBlock>(map.lookup(body)));
  for (auto* mask : masks) {
    auto* odd = cast<Instruction>(map.lookup(mask));
    mask->replaceAllUsesWith(ConstantInt::get(mask->getType(),0));
    odd->replaceAllUsesWith(ConstantInt::get(odd->getType(),1));
    mask->eraseFromParent();
    odd->eraseFromParent();
  }
}

// Contract of --cube-grid-x X: grid=(X,1,1), blockDim=X. Only remove
// a canonical grid-stride loop when every launched block visits one tile.
void specializeGrid(Function& fn, unsigned grid) {
  check(grid <= 32 && fn.arg_size() >= 3);
  for (unsigned i=0; i<3; ++i) {
    auto* arg = fn.getArg(fn.arg_size()-3+i);
    check(arg->getType()->isIntegerTy(32));
    arg->replaceAllUsesWith(ConstantInt::get(arg->getType(),i ? 1 : grid));
  }
  auto& entry = fn.front();
  auto* jump = dyn_cast<BranchInst>(entry.getTerminator());
  check(jump && jump->isUnconditional());
  auto* head = jump->getSuccessor(0);
  auto* branch = dyn_cast<BranchInst>(head->getTerminator());
  check(branch && branch->isConditional());
  auto* cmp = dyn_cast<ICmpInst>(branch->getCondition());
  check(cmp && cmp->getPredicate()==CmpInst::ICMP_SLT && cmp->hasOneUse() &&
        head->getFirstNonPHIIt()==cmp->getIterator() && cmp->getNextNode()==branch);
  auto* index = dyn_cast<PHINode>(cmp->getOperand(0));
  check(index && index->getParent()==head && index->getType()->isIntegerTy(32) &&
        index->getNumIncomingValues()==2);
  auto* id = dyn_cast<TruncInst>(index->getIncomingValueForBlock(&entry));
  auto* get = id ? dyn_cast<CallInst>(id->getOperand(0)) : nullptr;
  check(get && get->getCalledFunction() && get->arg_empty() && get->getType()->isIntegerTy(64) &&
        get->getCalledFunction()->getName()=="llvm.hivm.GET.BLOCK.IDX");
  auto* latch = index->getIncomingBlock(index->getIncomingBlock(0)==&entry ? 1 : 0);
  auto* back = dyn_cast<BranchInst>(latch->getTerminator());
  auto* step = dyn_cast<BinaryOperator>(index->getIncomingValueForBlock(latch));
  check(back && back->isUnconditional() && back->getSuccessor(0)==head &&
        step && step->getOpcode()==Instruction::Add && step->getOperand(0)==index);
  auto* stride = dyn_cast<ConstantInt>(step->getOperand(1));
  check(stride && stride->getSExtValue()>=grid && stride->getSExtValue()<=INT32_MAX-grid+1);
  auto* exit = branch->getSuccessor(1);
  check(exit!=latch && exit!=head && exit->getSinglePredecessor()==head && exit->phis().empty() &&
        isa<ReturnInst>(exit->getTerminator()));
  for (auto& inst : *exit)
    for (auto& op : inst.operands())
      if (auto* def = dyn_cast<Instruction>(op.get()))
        check(def->getParent()==exit || def->getParent()==&entry);

  const auto& dl = fn.getParent()->getDataLayout();
  for (auto& inst : entry)
    if (isa<BinaryOperator>(inst))
      if (auto* c = ConstantFoldInstruction(&inst,dl)) inst.replaceAllUsesWith(c);
  check(cmp->getOperand(1)==ConstantInt::get(index->getType(),grid));
  back->setSuccessor(0,exit);
  head->removePredecessor(latch);
  BranchInst::Create(branch->getSuccessor(0),branch->getIterator());
  branch->eraseFromParent();

  // id is nonnegative and less than grid. Strength-reduce row and column
  // calculations only when that proof applies to their exact dividend.
  for (auto& bb : fn) {
    for (auto& inst : make_early_inc_range(bb)) {
      if (auto* eq = dyn_cast<ICmpInst>(&inst); eq && eq->getPredicate()==CmpInst::ICMP_EQ &&
          eq->getOperand(0)==id && eq->getOperand(1)==id) {
        eq->replaceAllUsesWith(ConstantInt::getTrue(fn.getContext()));
        eq->eraseFromParent();
        continue;
      }
      auto* op = dyn_cast<BinaryOperator>(&inst);
      if (!op || op->getOperand(0)!=id) continue;
      auto* divisor = dyn_cast<ConstantInt>(op->getOperand(1));
      if (!divisor || divisor->getSExtValue()<=0) continue;
      Value* result = nullptr;
      if (op->getOpcode()==Instruction::SRem && divisor->getZExtValue()>=grid)
        result = id;
      else if (divisor->getValue().isPowerOf2()) {
        if (op->getOpcode()==Instruction::SRem)
          result = BinaryOperator::CreateAnd(id,ConstantInt::get(id->getType(),divisor->getZExtValue()-1),"col",op->getIterator());
        if (op->getOpcode()==Instruction::SDiv)
          result = BinaryOperator::CreateLShr(id,ConstantInt::get(id->getType(),divisor->getValue().logBase2()),"row",op->getIterator());
      }
      if (result) {
        op->replaceAllUsesWith(result);
        op->eraseFromParent();
      }
    }
  }
}

void fold(Function& fn) {
  const auto& dl = fn.getParent()->getDataLayout();
  for (auto& block : fn) {
    for (auto& inst : make_early_inc_range(block)) {
      if (!isa<CastInst,BinaryOperator,ICmpInst,SelectInst>(inst)) continue;
      if (auto* constant = ConstantFoldInstruction(&inst,dl)) {
        inst.replaceAllUsesWith(constant);
        inst.eraseFromParent();
      }
    }
    ConstantFoldTerminator(&block);
  }
  removeUnreachableBlocks(fn);
  while (fn.size()>1 && MergeBlockIntoPredecessor(fn.front().getNextNode())) {}
  for (auto& block : fn) {
    for (auto it = block.rbegin(); it != block.rend();) {
      auto& inst = *it++;
      if (!inst.use_empty() || inst.isTerminator()) continue;
      auto* call = dyn_cast<CallInst>(&inst);
      if (isInstructionTriviallyDead(&inst) ||
          (call && call->getCalledFunction() &&
           (call->getCalledFunction()->getName()=="llvm.hivm.GET.BLOCK.IDX" ||
            call->getCalledFunction()->getName()=="llvm.annotation.i64.p0")))
        inst.eraseFromParent();
    }
  }
}
// Propagate a remainder bound through constant scale factors and
// extensions. Model arithmetic at its original bit width. In particular,
// sign extension and zero extension of a negative remainder differ, and
// a wrapped shift cannot be treated as multiplication in an unbounded type.
std::optional<ConstantRange> remainderRange(Value* v, unsigned depth=0) {
  if (depth>8 || !v->getType()->isIntegerTy()) return {};
  unsigned bits=v->getType()->getIntegerBitWidth();
  if (auto* cast=dyn_cast<CastInst>(v)) {
    if (!isa<SExtInst,ZExtInst>(cast)) return {};
    auto range=remainderRange(cast->getOperand(0),depth+1);
    if (!range) return {};
    return isa<SExtInst>(cast) ? range->signExtend(bits) : range->zeroExtend(bits);
  }
  auto* op=dyn_cast<BinaryOperator>(v);
  if (!op) return {};
  auto* rhs=dyn_cast<ConstantInt>(op->getOperand(1));
  if (!rhs) return {};
  ConstantRange c(rhs->getValue());
  switch (op->getOpcode()) {
  case Instruction::SRem:
  case Instruction::URem:
    if (rhs->isZero()) return {};
    return ConstantRange::getFull(bits).binaryOp(op->getOpcode(),c);
  case Instruction::Shl:
    if (rhs->getValue().uge(bits-1)) return {};
    c=ConstantRange(APInt::getOneBitSet(bits,rhs->getZExtValue()));
    [[fallthrough]];
  case Instruction::Mul:
    if (auto input=remainderRange(op->getOperand(0),depth+1))
      return input->smul_fast(c);
    break;
  default: break;
  }
  return {};
}

// Prove signed min/max bounds before lowering transfer descriptors.
// A folded limit often exposes (offset + extent) - offset, allowing
// LLVM to reduce the extent and remove an impossible tail branch.
void simplifyRemainderBounds(Function& fn) {
  SmallSetVector<Instruction*,16> pending;
  auto replace=[&](Instruction* inst, Value* v) {
    for (auto* u:inst->users())
      if (auto* use=dyn_cast<Instruction>(u)) pending.insert(use);
    pending.remove(inst);
    inst->replaceAllUsesWith(v);
    inst->eraseFromParent();
  };
  bool changed=false;
  for (auto& block:fn) for (auto& inst:make_early_inc_range(block)) {
    auto* call=dyn_cast<CallInst>(&inst);
    if (!call || !call->getType()->isIntegerTy() || call->hasOperandBundles()) continue;
    auto id=call->getIntrinsicID();
    if (id!=Intrinsic::smin && id!=Intrinsic::smax) continue;
    for (unsigned i:{0u,1u}) {
      auto* c=dyn_cast<ConstantInt>(call->getArgOperand(i));
      if (!c) continue;
      auto* value=call->getArgOperand(1-i);
      auto range=remainderRange(value);
      if (!range || range->isEmptySet()) continue;
      auto pred=id==Intrinsic::smin ? CmpInst::ICMP_SLE : CmpInst::ICMP_SGE;
      if (!range->icmp(pred,ConstantRange(c->getValue()))) continue;
      replace(call,value);
      changed=true;
      break;
    }
  }
  if (!changed) return;
  const auto& dl=fn.getParent()->getDataLayout();
  while (!pending.empty()) {
    auto& inst=*pending.pop_back_val();
    // Look through an addition even when it is not itself foldable.
    if (inst.getOpcode()==Instruction::Add) {
      for (auto* u:inst.users())
        if (auto* sub=dyn_cast<BinaryOperator>(u); sub && sub->getOpcode()==Instruction::Sub)
          pending.insert(sub);
      continue;
    }
    auto* call=dyn_cast<CallInst>(&inst);
    // A constant tail test can collapse one arm of a short-circuit
    // predicate. Simplify the resulting boolean before branch selection.
    bool predicate=isa<ICmpInst,SelectInst,BinaryOperator>(inst) &&
                   inst.getType()->isIntegerTy(1);
    if (!predicate && inst.getOpcode()!=Instruction::Sub &&
        !(call && !call->hasOperandBundles() &&
          (call->getIntrinsicID()==Intrinsic::smin || call->getIntrinsicID()==Intrinsic::smax))) continue;
    if (auto* simple=simplifyInstruction(&inst,SimplifyQuery(dl))) {
      replace(&inst,simple);
    }
  }
  fold(fn);
}
} // namespace

// Dynamic byte addresses produced by the post-inline Catlass templates.
// Keep the integer PHI and its control edges intact. Prove every incoming
// offset, and only accept users with statically bounded transfer extents.
bool validCubeTileCast(const llvm::IntToPtrInst& addr) {
  using namespace llvm;
  unsigned space = addr.getAddressSpace();
  if ((space != 2 && space != 5) || !addr.getSrcTy()->isIntegerTy(64) || addr.use_empty()) return false;
  uint64_t capacity = space == 2 ? 512*1024 : 256*1024;
  uint64_t alignment = space == 2 ? 32 : 512;
  auto* src = addr.getOperand(0);
  uint64_t high = 0;
  auto includeOffset = [&](const Value* v) {
    auto* offset = dyn_cast<ConstantInt>(v);
    if (!offset || offset->getZExtValue() % alignment) return false;
    high = std::max(high, offset->getZExtValue());
    return true;
  };
  if (auto* phi = dyn_cast<PHINode>(src)) {
    for (Value* v : phi->incoming_values())
      if (!includeOffset(v)) return false;
  } else if (auto* sel = dyn_cast<SelectInst>(src)) {
    if (!includeOffset(sel->getTrueValue()) || !includeOffset(sel->getFalseValue()))
      return false;
  } else if (auto* shift = dyn_cast<BinaryOperator>(src)) {
    auto* bit = dyn_cast<BinaryOperator>(shift->getOperand(0));
    auto* bits = dyn_cast<ConstantInt>(shift->getOperand(1));
    if (shift->getOpcode() != Instruction::Shl || !bits ||
        bits->getZExtValue() >= 64 ||
        !bit || bit->getOpcode() != Instruction::And ||
        bit->getOperand(1) != ConstantInt::get(src->getType(),1)) return false;
    high = uint64_t(1) << bits->getZExtValue();
  } else return false;
  if (high >= capacity || high % alignment) return false;
  auto available = capacity - high;
  for (auto* u : addr.users()) {
    auto* call = dyn_cast<CallInst>(u);
    if (!call || !call->getCalledFunction() || !call->getCalledFunction()->isDeclaration() ||
        call->hasOperandBundles()) return false;
    auto op = cubeOp(call->getCalledFunction()->getName());
    if (space == 2) {
      if ((op != CubeOp::LoadA16 && op != CubeOp::LoadB16) || call->arg_size() != 5 ||
          call->getArgOperand(1) != &addr) return false;
      auto* shape = dyn_cast<ConstantInt>(call->getArgOperand(2));
      auto* strides = dyn_cast<ConstantInt>(call->getArgOperand(3));
      auto* transpose = dyn_cast<ConstantInt>(call->getArgOperand(4));
      if (!shape || !shape->getType()->isIntegerTy(64) || !strides ||
          !strides->getType()->isIntegerTy(64) || !transpose || (!transpose->isZero() && !transpose->isOne())) return false;
      // Zero start coordinates, dense 16x16 tiles of 16-bit elements.
      auto desc = shape->getZExtValue();
      auto m = (desc >> 32) & 255, k = (desc >> 40) & 255;
      if (!m || !k || desc != ((m | (k << 8)) << 32) ||
          strides->getZExtValue() != (m | ((transpose->isZero() ? m : k) << 16)) || m*k*512 > available) return false;
    } else {
      if ((op != CubeOp::MadBF16 && op != CubeOp::MadFP16) || call->arg_size() != 4 ||
          call->getArgOperand(0) != &addr) return false;
      auto fits = [&](const Value* value) {
        auto* desc = dyn_cast<ConstantInt>(value);
        if (!desc || !desc->getType()->isIntegerTy(64)) return false;
        auto word = desc->getZExtValue();
        auto m = word & 4095, n = (word >> 24) & 4095;
        // A dense, whole-fractal FP32 accumulator. Both modes of a
        // first-iteration/accumulate select must fit in the selected bank.
        auto mode = word & ~((uint64_t(1) << 36) - 1);
        return (mode == 0xa000000000000000ULL || mode == 0x2000000000000000ULL ||
                mode == 0xa180000000000000ULL) &&
               m && n && !(m % 16) && !(n % 16) && m*n*4 <= available;
      };
      auto* desc = call->getArgOperand(3);
      if (auto* sel = dyn_cast<SelectInst>(desc)) {
        if (!fits(sel->getTrueValue()) || !fits(sel->getFalseValue())) return false;
      } else if (!fits(desc)) return false;
    }
  }
  return true;
}

void simplifyCubeState(llvm::Function& fn, unsigned grid, bool optimize) {
  if (grid) specializeGrid(fn,grid);
  auto& mod = *fn.getParent();
  SmallVector<GlobalVariable*> zeroArrays;
  std::vector<LoadInst*> loads;
  std::vector<StoreInst*> stores;
  GlobalVariable* bank = nullptr;
  // Discover state before folding any branches. Names, dimensions and the
  // declaration order are immaterial. Never infer a phase from an initial
  // value alone: every access must belong to the checked switch protocol.
  for (auto& g : mod.globals()) {
    if (g.getAddressSpace()!=0 || llvm::none_of(g.users(), [&](const User* user) {
          auto* inst = dyn_cast<Instruction>(user);
          return inst && inst->getFunction()==&fn;
        })) continue;
    auto* ty = g.getValueType();
    if (g.hasLocalLinkage() && ty->isArrayTy()) {
      while (auto* array = dyn_cast<ArrayType>(ty)) ty = array->getElementType();
      if (!ty->isIntegerTy(8)) continue;
      check(!g.isThreadLocal() && !g.isExternallyInitialized() &&
            g.hasInitializer() && g.getInitializer()->isNullValue());
      collectZeros(&g,fn,loads,stores);
      zeroArrays.push_back(&g);
    } else if (g.hasLinkOnceODRLinkage() && ty->isIntegerTy(32)) {
      check(!bank && g.isDSOLocal() && !g.isThreadLocal() && !g.isExternallyInitialized() &&
            !g.isConstant() && g.hasInitializer() && g.getInitializer()==ConstantInt::get(ty,1));
      for (auto* user : g.users()) {
        auto* access = dyn_cast<Instruction>(user);
        check(access && access->getFunction()==&fn);
        if (auto* load = dyn_cast<LoadInst>(access))
          check(load->isSimple() && load->getType()==ty);
        else {
          auto* store = dyn_cast<StoreInst>(access);
          check(store && store->isSimple() && store->getPointerOperand()==&g &&
                store->getValueOperand()->getType()==ty);
        }
      }
      bank = &g;
    }
  }
  if (!zeroArrays.empty()) {
    for (auto* l : loads) {
      l->replaceAllUsesWith(ConstantInt::get(l->getType(),0));
      l->eraseFromParent();
    }
    for (auto* s : stores) s->eraseFromParent();
    fold(fn);
    for (auto* g : zeroArrays)
      if (g->use_empty()) g->eraseFromParent();
  }
  if (auto* g = bank) {
    if (fn.size()==1) {
      auto switches = collectBank(*g,fn,fn.front());
      check(!switches.empty() && g->hasNUses(switches.size()*2));
      foldBank(switches,1);
    } else {
      check(!grid && !g->use_empty());
      for (auto& bb : make_early_inc_range(fn))
        if (&bb!=&fn.front()) MergeBlockIntoPredecessor(&bb);
      if (!promoteNestedBanks(fn,*g)) versionBanks(fn,*g);
    }
    fold(fn);
    if (g->use_empty()) g->eraseFromParent();
  }
  if (optimize) simplifyRemainderBounds(fn);
}
} // namespace a5
