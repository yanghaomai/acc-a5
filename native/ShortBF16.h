#pragma once
#include "Isa.h"
#include "UBLayout.h"
#include "VectorSSA.h"
#include <llvm/IR/Constants.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/Instructions.h>
#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <set>
#include <vector>

namespace a5::short_bf16 {

// The ordinary selector has already checked SSA types, tuple use, modes,
// bounds and stream flushes. Rebuild only disjoint, statically enumerated
// runs of eight BF16 elements. Leave other programs on their original path.
template<class Addresses>
std::optional<StreamBody> lower(const llvm::Function& fn, const std::vector<VFWord>& args,
                                const Addresses& addresses) {
  using V = const llvm::Value*;
  using Call = const llvm::CallInst*;
  using Bytes = std::vector<uint8_t>;
  if (args.empty() || args.size()>7) return {};
  std::vector<unsigned> bases;
  for (const auto& a:args) {
    auto* n=std::get_if<uint32_t>(&a);
    if (!n || *n>=ubCapacity || *n%32 || std::find(bases.begin(),bases.end(),*n)!=bases.end()) return {};
    bases.push_back(*n);
  }
  auto call=[](V v,llvm::StringRef op)->Call {
    auto* c=llvm::dyn_cast_or_null<llvm::CallInst>(v);
    return c && c->getCalledFunction() && c->getCalledFunction()->getName()==op ? c : nullptr;
  };
  auto first=[](V v)->V {
    auto* e=llvm::dyn_cast<llvm::ExtractValueInst>(v);
    return e && e->getNumIndices()==1 && !e->getIndices()[0] ? e->getAggregateOperand() : nullptr;
  };
  auto imm=[](V v,unsigned k) {
    auto* c=llvm::dyn_cast<llvm::ConstantInt>(v);
    return c && c->equalsInt(k);
  };
  auto at=[&](V v) {
    auto it=addresses.find(v);
    if (it==addresses.end() || it->second.delta<0 || it->second.delta>ubCapacity-16 || it->second.delta%16)
      return std::pair<int,int>{-1,-1};
    auto b=std::find(bases.begin(),bases.end(),it->second.base);
    return std::pair<int,int>{b==bases.end() ? -1 : int(b-bases.begin()),int(it->second.delta/16)};
  };
  enum Op { Load, Add, Sub, Mul, Store };
  struct Node { Op op; V lhs, rhs; int port, index; };
  std::map<V,Node> nodes;
  std::set<V> reads, visited;
  // A checked VSTUS.B16 here writes 16 bytes. Its eight active lanes
  // agree with PGE.B32 VL8 on every cast and arithmetic instruction.
  // VINTLV duplicates each input so the low half of each word is the
  // correct BF16. VSTI DIST_PACK_B32 consumes the same low halves as
  // VDINTLV followed by this short store, incrementing in 32-byte units.
  auto vl8=[&](V v) {
    auto* m=call(v,"llvm.hivm.pge.b32");
    return m && imm(m->getArgOperand(0),5) && imm(m->getArgOperand(1),0);
  };
  std::map<int,std::vector<V>> outputs;
  std::vector<unsigned> spans(args.size());
  for (auto& inst:fn.front()) {
    auto* c=llvm::dyn_cast<llvm::CallInst>(&inst);
    if (!c) {
      if (llvm::isa<llvm::GetElementPtrInst,llvm::ExtractValueInst,llvm::ReturnInst>(inst)) continue;
      return {};
    }
    if (call(c,"llvm.hivm.vldus.post.v128bf16")) {
      reads.insert(c);
      continue;
    }
    auto arg=[&](unsigned i){return c->getArgOperand(i);};
    if (call(c,"llvm.hivm.pge.b32") || call(c,"llvm.hivm.pge.b16") ||
        call(c,"llvm.hivm.init.vector.align.data") || call(c,"llvm.hivm.vstas") ||
        call(c,"llvm.hivm.vldas") ||
        call(c,"llvm.hivm.vintlv.v128bf16") || call(c,"llvm.hivm.vdintlv.v128bf16") ||
        call(c,"llvm.hivm.vdups.z.v128bf16") || call(c,"llvm.hivm.vcvtff.f322bf16.x")) continue;
    if (call(c,"llvm.hivm.vstus.post.v128bf16")) {
      auto [port,i]=at(arg(1));
      if (port<0 || !imm(arg(2),16) || int(outputs[port].size())!=i) return {};
      outputs[port].push_back(arg(0));
      spans[port]=16*(i+1);
      continue;
    }
    if (call(c,"llvm.hivm.vcvtff.bf162f32.x")) {
      auto* pair=call(first(arg(0)),"llvm.hivm.vintlv.v128bf16");
      if (!pair || pair->getArgOperand(0)!=pair->getArgOperand(1) || !imm(arg(2),0)) return {};
      auto* load=call(first(pair->getArgOperand(0)),"llvm.hivm.vldus.post.v128bf16");
      if (!load || !imm(load->getArgOperand(2),0) || !vl8(arg(1))) return {};
      reads.erase(load);
      auto [port,i]=at(load->getArgOperand(0));
      if (port<0) return {};
      nodes.emplace(c,Node{Load,nullptr,nullptr,port,i});
      spans[port]=std::max(spans[port],unsigned(16*(i+1)));
      continue;
    }
    Op op;
    if (call(c,"llvm.hivm.vadd.s.x.v64f32")) op=Add;
    else if (call(c,"llvm.hivm.vsub.s.x.v64f32")) op=Sub;
    else if (call(c,"llvm.hivm.vmul.s.x.v64f32")) op=Mul;
    else return {};
    if (!vl8(arg(2))) return {};
    nodes.emplace(c,Node{op,arg(0),arg(1),-1,0});
  }
  if (!reads.empty() || outputs.empty()) return {};
  unsigned count=outputs.begin()->second.size();
  if (!count) return {};
  Bytes code;
  auto emit=[&](const char* op,std::vector<int64_t> args) {
    auto data=encode(op,args);
    code.insert(code.end(),data.begin(),data.end());
  };
  for (auto [v,n]:nodes) if (n.op==Load && outputs.count(n.port)) return {};
  for (unsigned i=0;i<args.size();++i) {
    if (!spans[i] || spans[i]>ubCapacity-bases[i]) return {};
    for (unsigned j=0;j<i;++j)
      if (bases[i]+spans[i]>bases[j] && bases[j]+spans[j]>bases[i]) return {};
  }
  // Coalesce contiguous full-value fills only when the complete run
  // is an integral number of 256-byte vectors.
  if (args.size()==1 && nodes.empty() && !(count%16)) {
    const auto& values=outputs.begin()->second;
    auto* dup=call(values.front(),"llvm.hivm.vdups.z.v128bf16");
    if (!dup || !std::all_of(values.begin(),values.end(),[&](V v){return v==dup;})) return {};
    auto* scalar=llvm::dyn_cast<llvm::ConstantFP>(dup->getArgOperand(0));
    auto* p=call(dup->getArgOperand(1),"llvm.hivm.pge.b16");
    if (!scalar || !scalar->isNullValue() || !p || !imm(p->getArgOperand(0),0) ||
        !imm(dup->getArgOperand(2),1)) return {};
    emit("PSET",{1,0,1});
    emit("VDUPS_B16",{0,0,1});
    emit("SMOV",{1,2,1});
    if (count>16) {
      emit("SMOVI",{0,count/16});
      emit("VLOOPV2",{64,1,1,1});
    }
    emit("VSTI",{0,33,8,1,1,1});
    emit("SEND",{});
    return StreamBody{code,args};
  }

  // The validated short stream has eight BF16 lanes per row. Select the
  // largest exact B32 vector tile with a whole number of 32-byte store
  // steps. Every input may have its own period, but a tile boundary may
  // never cut a repeat group. A single input row can remain stationary.
  constexpr unsigned rowLanes=8, rowBytes=rowLanes*2, vectorRows=64/rowLanes;
  unsigned group=vectorRows;
  while (group>1 && count%group) group/=2;
  if ((group*rowBytes)%32) return {};
  std::vector<unsigned> periods(args.size(),1);
  std::set<unsigned> prefixes;
  for (unsigned p=0;p<args.size();++p) {
    if (outputs.count(p)) {
      if (outputs.at(p).size()!=count) return {};
      continue;
    }
    const unsigned rows=spans[p]/rowBytes;
    if (count%rows) return {};
    periods[p]=count/rows;
    if (rows!=1 && group%periods[p]) return {};
    if (periods[p]>1) prefixes.insert(rows==1 ? 1 : group/periods[p]);
  }
  using Step=std::array<int,3>;
  std::vector<Step> program;
  for (unsigned row=0;row<count;++row) {
    std::vector<Step> ops;
    std::map<V,int> regs;
    std::map<int,int> loads;
    auto visit=[&](auto&& self,V v,unsigned depth)->int {
      if (depth>24 || ops.size()>=24) return -1;
      if (regs.count(v)) return regs.at(v);
      auto it=nodes.find(v);
      if (it==nodes.end()) return -1;
      visited.insert(v);
      auto n=it->second;
      if (n.op==Load) {
        bool repeated=periods[n.port]>1;
        if (n.index!=int(row/periods[n.port])) return -1;
        if (loads.count(n.port)) return loads.at(n.port);
        loads[n.port]=ops.size();
        ops.push_back({Load,n.port,repeated});
      } else {
        int a=self(self,n.lhs,depth+1);
        if (a<0) return -1;
        int b=self(self,n.rhs,depth+1);
        if (b<0 || ops.size()>=24) return -1;
        ops.push_back({n.op,a,b});
      }
      return regs[v]=int(ops.size())-1;
    };
    for (const auto& [p,list]:outputs) {
      auto* pack=call(first(list[row]),"llvm.hivm.vdintlv.v128bf16");
      if (!pack || pack->getArgOperand(0)!=pack->getArgOperand(1)) return {};
      auto* cast=call(pack->getArgOperand(0),"llvm.hivm.vcvtff.f322bf16.x");
      if (!cast || !vl8(cast->getArgOperand(1)) || !imm(cast->getArgOperand(2),0) || !imm(cast->getArgOperand(3),0) ||
          !imm(cast->getArgOperand(4),0)) return {};
      int r=visit(visit,cast->getArgOperand(0),0);
      if (r<0) return {};
      ops.push_back({Store,p,r});
    }
    if (loads.size()+outputs.size()!=args.size()) return {};
    if (!row) program=ops;
    else if (program!=ops) return {};
  }
  if (visited.size()!=nodes.size()) return {};
  auto maskPattern=[](unsigned rows) { return rows==8 ? 0 : rows==4 ? 7 : rows==2 ? 6 : 5; };
  emit("PSET",{1,maskPattern(group),2});
  // Prefixes are 1, 2 or 4 rows. V28 holds the intra-row index and
  // V29 holds lane IDs. Up to two wider indices fit in V30 and V29
  // (reuse the lane IDs only on their last use). V31 is scratch.
  struct Permute { int mask,index; };
  std::map<unsigned,Permute> perms;
  if (!prefixes.empty()) {
    int mask=2;
    for (unsigned prefix:prefixes) {
      if (mask==3) ++mask; // P3 is the full-lane index predicate.
      emit("PSET",{mask,maskPattern(prefix),2});
      perms.emplace(prefix,Permute{mask++,28});
    }
    emit("PSET",{3,0,2});
    emit("SMOVI",{9,rowLanes-1});
    emit("VCI_I32",{29,0,0});
    emit("VBR",{30,82,2});
    emit("VAND",{28,29,30,3});
    int nextIndex=30;
    for (auto& [prefix,perm]:perms) {
      if (prefix>1) {
        // Active lane l reads (l % rowLanes) + rowLanes *
        // floor(l / (rowLanes * repeat)), always below prefix*rowLanes.
        if (perms.size()>1) perm.index=nextIndex--;
        unsigned shift=0;
        for (unsigned stride=rowLanes*group/prefix;stride>1;stride/=2) ++shift;
        emit("VSHRI_U32",{31,29,shift,3});
        emit("VSHLI_B32",{31,31,3,3});
        emit("VOR_B32",{perm.index,28,31,3});
      }
    }
  }
  for (unsigned i=0;i<args.size();++i) emit("SMOV",{1+i,2*(1+i),1});
  if (count>group) emit("SMOVI",{0,count/group});
  Bytes setup=std::move(code);
  code.clear();
  for (unsigned dst=0;dst<program.size();++dst) {
    auto [op,a,b]=program[dst];
    switch (op) {
    case Load: {
      if (!b && group==vectorRows) {
        // Aligned, contiguous 128 bytes. Unpack directly into the
        // even halfwords used by the widening conversion.
        emit("VLDI",{dst,33+a,4,14,1});
        emit("VCVT_BF16_F32",{dst,dst,1,0});
        break;
      }
      const bool stationary=periods[a]==count;
      unsigned prefix=stationary ? 1 : group/periods[a];
      const auto perm=b ? perms.at(prefix) : Permute{1,0};
      emit("VLDAS",{0,33+a});
      emit("VLDUI",{27,0,33+a,stationary ? 0 : int(rowBytes*prefix)});
      emit("VINTLV_B16",{24,27,27});
      emit("VCVT_BF16_F32",{b ? 26 : int(dst),24,perm.mask,0});
      if (b) emit("VSELR_B32",{dst,26,perm.index});
      break;
    }
    case Store:
      emit("VCVT_F32_BF16",{26,b,1,0,0,0});
      emit("VSTI",{26,33+a,group/2,1,7,1});
      break;
    default:
      emit(op==Mul ? "VMUL" : op==Sub ? "VSUB" : "VADD",{dst,a,b,1,7});
      break;
    }
  }
  Bytes body=std::move(code);
  code=std::move(setup);
  if (count>group) emit("VLOOPV2",{64,int64_t(body.size()/4),1,1});
  code.insert(code.end(),body.begin(),body.end());
  emit("SEND",{});
  return StreamBody{code,args};
}

}  // namespace a5::short_bf16
