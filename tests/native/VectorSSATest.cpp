#include "VectorSSA.h"
#include "Isa.h"

#include <llvm/AsmParser/Parser.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/SourceMgr.h>

#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

template <class F>
void rejects(F fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error("invalid argument accepted");
}

void testForwardReloads(llvm::LLVMContext& context) {
  // The store uses PB base 1024 + 256. The reload uses an independently
  // supplied pointer. Equal offsets alone do not establish equal addresses.
  auto lower = [&](const std::string& body, unsigned read, bool enable) {
    llvm::SMDiagnostic diag;
    auto module = llvm::parseAssemblyString(R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <64 x float> @llvm.hivm.vbr.v64f32(float)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @reload(ptr addrspace(6) %x, ptr addrspace(6) %base,
                          ptr addrspace(6) %read, ptr addrspace(6) %out) {
        %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
        %part = call <256 x i1> @llvm.hivm.pge.b32(i32 12, i32 0)
        %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
        %slot = getelementptr i8, ptr addrspace(6) %base, i64 256
    )" + body + "ret void\n}", diag, context);
    check(bool(module), "invalid reload fixture");
    a5::VFOptions options;
    options.forwardReloads = enable;
    return a5::lowerVectorSSAMixed(*module->getFunction("reload"), {0u, 1024u, read, 4096u},
                                   false, false, options);
  };
  auto store = [](std::string value, std::string ptr, std::string mask = "p") {
    return "call void @llvm.hivm.vstsx1.v64f32(<64 x float> %"+value+", ptr addrspace(6) %"+
           ptr+", i32 0, i32 2, i32 0, <256 x i1> %"+mask+")\n";
  };
  auto load = [](std::string name, unsigned dist = 0) {
    return "%"+name+" = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %read, i32 0, i32 "+
           std::to_string(dist)+", i32 0)\n";
  };
  auto add = [](std::string name, std::string x, std::string y, std::string mask = "p") {
    return "%"+name+" = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %"+x+
           ", <64 x float> %"+y+", <256 x i1> %"+mask+")\n";
  };
  auto unchanged = [&](const std::string& body, unsigned read = 1280) {
    check(lower(body,read,false)==lower(body,read,true), "unsafe reload forwarding");
  };
  auto save = store("v","slot");
  auto twice = save + "%other = call <64 x float> @llvm.hivm.vbr.v64f32(float 1.0)\n" +
               load("a") + load("b") + add("sum","a","other") + add("z","sum","b") + store("z","out");
  auto before = lower(twice,1280,false), after = lower(twice,1280,true);
  check(before.second==after.second && before.first.size()==after.first.size()+12,
        "two reloads and one fence should disappear without changing PB");
  std::vector<a5::Decoded> code;
  for (auto it=after.first.begin(); it!=after.first.end(); it+=4)
    code.push_back(a5::decode({it,it+4},a5::Domain::Vector));
  check(code.size()==8 && code[0].opcode=="VLDI" && code[1].opcode=="PSET" &&
        code[2].opcode=="VSTI" && code[3].opcode=="VBR" && code[4].opcode=="VADD" &&
        code[5].opcode=="VADD" && code[6].opcode=="VSTI" && code[7].opcode=="SEND",
        "incorrect forwarded transfer sequence");
  auto address = [&](unsigned i) {
    const auto& fields=code[i].operands;
    return std::get<uint32_t>(after.second.at(fields.at(1)-1)) + 32*fields.at(2);
  };
  check(address(0)==0 && address(2)==1280 && address(6)==4096, "changed observable UB address");
  auto source=code[0].operands.at(0);
  check(code[2].operands.at(0)==source && code[3].operands.at(0)!=source &&
        code[4].operands.at(1)==source && code[4].operands.at(0)!=source &&
        code[5].operands.at(1)==code[4].operands.at(0) && code[5].operands.at(2)==source &&
        code[6].operands.at(0)==code[5].operands.at(0), "clobbered a live reload alias");

  unchanged(twice,1536);
  auto convergent=load("r");
  convergent.insert(convergent.size()-1," convergent");
  unchanged(save + convergent + store("r","out"));
  unchanged(store("v","slot","part") + load("r") + add("z","r","v","part") + store("z","out","part"));
  unchanged(save + load("a") + add("z","a","v") + store("z","slot") + load("b") + store("b","out"));
  auto broadcast = save + load("r",3) + store("r","out");
  unchanged(broadcast,1536);
  for (bool enable : {false,true}) {
    rejects([&] { lower(broadcast,1280,enable); });
    rejects([&] { lower(save+save,1280,enable); });
    rejects([&] { lower(twice,1312,enable); });
  }

  // Both programs fit 32 registers without forwarding. Pinning %v
  // requires one more, so the second case must fall back losslessly.
  for (unsigned count : {31u,32u}) {
    std::string body=save;
    for (unsigned i=0;i<count;++i)
      body+="%c"+std::to_string(i)+" = call <64 x float> @llvm.hivm.vbr.v64f32(float 1.0)\n";
    std::string sum="c0";
    for (unsigned i=1;i<count;++i) {
      auto next="s"+std::to_string(i);
      body+=add(next,sum,"c"+std::to_string(i));
      sum=next;
    }
    body+=load("r")+add("z",sum,"r")+store("z","out");
    if (count==32) unchanged(body);
    else check(lower(body,1280,true).first.size()+8==lower(body,1280,false).first.size(),
               "missed forwarding at exact register capacity");
  }
}
void testWidenedLoads(llvm::LLVMContext& context) {
  // Same effective address reached via a GEP and an independent PB base.
  auto lower = [&](bool enable, bool bf, bool other, unsigned read, unsigned dst,
                   unsigned mask=0, bool convergent=false, unsigned rows=1, bool reverse=false) {
    std::string ir=R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)
      declare <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)
      declare <64 x float> @llvm.hivm.vcvtff.f162f32.x(<128 x half>, <256 x i1>, i32)
      declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @widen(ptr addrspace(6) %x, ptr addrspace(6) %y, ptr addrspace(6) %out) {
    )";
    ir+="%m = call <256 x i1> @llvm.hivm.pge.b32(i32 "+std::to_string(mask)+", i32 0)\n";
    for (unsigned pass=0; pass<2; ++pass) {
      bool b=pass ? other : bf;
      std::string ty=b ? "<128 x bfloat>" : "<128 x half>";
      std::string suffix=b ? "bf16" : "f16";
      for (unsigned i=0; i<rows; ++i) {
        auto id=std::to_string(pass*rows+i);
        std::string base=pass ? "%y" : "%x";
        auto off=std::to_string(128*(i+1-pass));
        ir+="%p"+id+" = getelementptr i8, ptr addrspace(6) "+base+", i64 "+off+"\n";
        ir+="%x"+id+" = call "+ty+" @llvm.hivm.vldsx1.v128"+suffix+
            "(ptr addrspace(6) %p"+id+", i32 0, i32 14, i32 0)"+
            (convergent && pass ? " convergent\n" : "\n");
        ir+="%v"+id+" = call <64 x float> @llvm.hivm.vcvtff."+suffix+"2f32.x("+ty+
            " %x"+id+", <256 x i1> %m, i32 0)\n";
        ir+="%o"+id+" = getelementptr i8, ptr addrspace(6) %out, i64 "+
            std::to_string(256*((reverse ? 1-pass : pass)*rows+i))+"\n";
        ir+="call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v"+id+
            ", ptr addrspace(6) %o"+id+", i32 0, i32 2, i32 0, <256 x i1> %m)\n";
      }
    }
    llvm::SMDiagnostic diag;
    auto module=llvm::parseAssemblyString(ir+"ret void\n}",diag,context);
    check(bool(module),"invalid widening fixture");
    a5::VFOptions options;
    options.reuseWidened=enable;
    return a5::lowerVectorSSAMixed(*module->getFunction("widen"),{0u,read,dst},false,true,options);
  };
  for (bool bf : {false,true}) {
    auto old=lower(false,bf,bf,128,8192);
    auto now=lower(true,bf,bf,128,8192);
    check(old.second==now.second && now.first.size()+8==old.first.size(),"expected one saved load and conversion");
    unsigned loads=0, converts=0, stores=0;
    int64_t source=-1;
    for (auto it=now.first.begin();it<now.first.end();it+=4) {
      auto op=a5::decode({it,it+4},a5::Domain::Vector);
      if (op.opcode=="VLDI") ++loads;
      if (op.opcode==(bf ? "VCVT_BF16_F32" : "VCVT_F16_F32")) {
        ++converts;
        source=op.operands.at(0);
      }
      if (op.opcode=="VSTI") {
        auto base=std::get<uint32_t>(now.second.at(op.operands.at(1)-1));
        check(op.operands.at(0)==source && base+32*op.operands.at(2)==8192+256*stores,
              "bad widened source or store");
        ++stores;
      }
    }
    check(loads==1 && converts==1 && stores==2,"missing widened operations");
    auto unchanged=[&](bool other,unsigned read,unsigned dst,unsigned mask=0,bool convergent=false,unsigned rows=1) {
      check(lower(true,bf,other,read,dst,mask,convergent,rows)==
            lower(false,bf,other,read,dst,mask,convergent,rows),"unsafe widened reuse");
    };
    // The final store overlaps the input, but only after both loads.
    // Conservatively keep the validated, legal in-place program.
    check(lower(true,bf,bf,128,128,0,false,1,true)==lower(false,bf,bf,128,128,0,false,1,true),
          "reused a non-read-only vector");
    unchanged(!bf,128,8192);
    unchanged(bf,160,8192);
    unchanged(bf,128,8192,12);
    unchanged(bf,128,8192,0,true);
    // Spanning both passes would need 33 live vector registers.
    unchanged(bf,128,8192,0,false,33);
    for (bool enable : {false,true}) {
      rejects([&] { lower(enable,bf,bf,128,128); });
      rejects([&] { lower(enable,bf,bf,248*1024-32,8192); });
    }
  }
}

void testPeriodicStreams(llvm::LLVMContext& context) {
  auto lower = [&](unsigned stride, bool irregular, bool enable, bool fold=true) {
    // Two reads per row in reverse order, leaving a gap after both.
    std::string ir=R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
      declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)
      declare <32 x i8> @llvm.hivm.init.vector.align.data()
      declare { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float>, ptr addrspace(6), i32, <32 x i8>)
      declare void @llvm.hivm.vstas(<32 x i8>, ptr addrspace(6), i32, i32)
      define void @rows(ptr addrspace(6) %src, ptr addrspace(6) %dst) {
        %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
        %a0 = call <32 x i8> @llvm.hivm.init.vector.align.data()
    )";
    for (unsigned i=0; i<10; ++i) {
      auto row=std::to_string(i),next=std::to_string(i+1);
      for (int j=0;j<2;++j) {
        auto n=row+"_"+std::to_string(j);
        auto off=i*stride+(1-j)*256+(irregular && i==6 && j ? 32 : 0);
        ir+="%ptr"+n+" = getelementptr i8, ptr addrspace(6) %src, i64 "+std::to_string(off)+"\n";
        ir+="%v"+n+" = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %ptr"+n+", i32 0, i32 0, i32 0)\n";
      }
      ir+="%max"+row+" = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %v"+row+"_0, <64 x float> %v"+row+"_1, <256 x i1> %p)\n";
      ir+="%out"+row+" = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %max"+row+", <256 x i1> %p)\n";
      ir+="%d"+row+" = getelementptr float, ptr addrspace(6) %dst, i64 "+row+"\n";
      ir+="%st"+row+" = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float> %out"+row+", ptr addrspace(6) %d"+row+", i32 4, <32 x i8> %a"+row+")\n";
      ir+="%a"+next+" = extractvalue { <32 x i8>, ptr addrspace(6) } %st"+row+", 0\n";
    }
    ir+=R"(
      %end = extractvalue { <32 x i8>, ptr addrspace(6) } %st9, 1
      call void @llvm.hivm.vstas(<32 x i8> %a10, ptr addrspace(6) %end, i32 0, i32 0)
      ret void
    })";
    llvm::SMDiagnostic diag;
    auto module=llvm::parseAssemblyString(ir,diag,context);
    check(bool(module),"periodic test did not parse");
    a5::VFOptions o;
    o.foldStreams=enable;
    o.strideFold=fold;
    return a5::lowerVectorSSAMixed(*module->getFunction("rows"),{0u,65536u},false,true,o);
  };
  auto baseline=lower(768,false,false);
  auto trial=lower(768,false,true);
  check(trial.first.size()<baseline.first.size(),"periodic trace not folded");
  unsigned lanes=0,loops=0;
  for (auto p=trial.first.begin();p<trial.first.end();p+=4) {
    auto d=a5::decode({p,p+4},a5::Domain::Vector);
    if (d.opcode=="VLDI") {
      check(d.operands[2]==24 && d.operands[4]==1,"bad stride or post bit");
      check(d.operands[1]==33 || d.operands[1]==34,"unexpected lane");
      lanes|=1u<<(d.operands[1]-33);
    }
    if (d.opcode=="VLOOPV2") ++loops;
  }
  check(loops && lanes==3,"missing periodic cursors");
  check(lower(768,false,true,false)==baseline,"stride opt-out ignored");
  check(lower(768,true,true)==lower(768,true,false),"irregular trace folded");
  check(lower(4096,false,true)==lower(4096,false,false),"out-of-range stride truncated");
  rejects([&]{lower(777,false,true);});
}

}  // namespace

int main() try {
  llvm::LLVMContext context;
  testForwardReloads(context);
  testPeriodicStreams(context);
  testWidenedLoads(context);
  llvm::SMDiagnostic diag;
  auto module = llvm::parseAssemblyString(R"(
    declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
    declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
    declare <64 x float> @llvm.hivm.vbr.v64f32(float)
    declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)
    declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)
    declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
    declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
    declare <256 x i1> @llvm.hivm.pge.b16(i32, i32)
    declare <128 x half> @llvm.hivm.vdups.z.v128f16(half, <256 x i1>, i32)
    declare <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6), i32, i32, i32)
    declare <128 x half> @llvm.hivm.vmax.s.x.v128f16(<128 x half>, <128 x half>, <256 x i1>)
    declare void @llvm.hivm.vstsx1.v128f16(<128 x half>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
    define void @halfmax(ptr addrspace(6) %x) {
      %all = call <256 x i1> @llvm.hivm.pge.b16(i32 0, i32 0)
      %a = call <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      %b = call <128 x half> @llvm.hivm.vdups.z.v128f16(half 0xHFC00, <256 x i1> %all, i32 1)
      %r = call <128 x half> @llvm.hivm.vmax.s.x.v128f16(<128 x half> %a, <128 x half> %b, <256 x i1> %all)
      call void @llvm.hivm.vstsx1.v128f16(<128 x half> %r, ptr addrspace(6) %x, i32 0, i32 1, i32 0, <256 x i1> %all)
      ret void
    }
    define void @badwidth(ptr addrspace(6) %x) {
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
      %a = call <128 x half> @llvm.hivm.vldsx1.v128f16(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      call void @llvm.hivm.vstsx1.v128f16(<128 x half> %a, ptr addrspace(6) %x, i32 0, i32 1, i32 0, <256 x i1> %all)
      ret void
    }
    declare void @caller(float, float, i32)
    define void @mixed(ptr addrspace(6) %x, float %scale, float %denom, ptr addrspace(6) %out) {
      %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
      %w = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %v, float %scale, <256 x i1> %all)
      %d = call <64 x float> @llvm.hivm.vbr.v64f32(float %denom)
      %q = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %w, <64 x float> %d, <256 x i1> %all)
      %z = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %q, float 0.0, <256 x i1> %all)
      call void @llvm.hivm.vstsx1.v64f32(<64 x float> %z, ptr addrspace(6) %out, i32 0, i32 2, i32 0, <256 x i1> %all)
      ret void
    }
    define void @copy(ptr addrspace(6) %x, ptr addrspace(6) %out) {
      %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
      call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %out, i32 0, i32 2, i32 0, <256 x i1> %all)
      ret void
    }
  )", diag, context);
  check(bool(module), "invalid fixture");
  const auto& vf = *module->getFunction("mixed");
  const auto& caller = *module->getFunction("caller");
  auto* a = caller.getArg(0);
  auto* b = caller.getArg(1);
  using Words = std::vector<a5::VFWord>;
  auto [left, pb] = a5::lowerVectorSSAMixed(vf, {0u, a, b, 512u}, true);
  auto [right, shifted] = a5::lowerVectorSSAMixed(vf, {768u, a, b, 1280u}, true);
  check(left == right && left.size() == 32, "address-dependent helper");
  check(pb == Words{0u, a, b, 512u, 0u}, "zero address collided with literal");
  check(shifted == Words{768u, a, b, 1280u, 0u}, "incorrect relocated slots");
  check(a5::lowerVectorSSAMixed(vf, {0u, a, a, 512u}).second == Words{0u, a, 512u},
        "failed to share repeated SSA operands");
  rejects([&] { a5::lowerVectorSSAMixed(vf, {a, a, b, 512u}); });
  rejects([&] { a5::lowerVectorSSAMixed(vf, {0u, caller.getArg(2), b, 512u}); });
  rejects([&] { a5::lowerVectorSSA(vf, {0, 1, 2, 512}); });
  auto pack = [&](unsigned part, unsigned mode, unsigned dst) {
    std::string program = R"(
      declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
      declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
      declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)
      declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
      define void @pack(ptr addrspace(6) %x, ptr addrspace(6) %dst) {
        %m = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
        %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
        %b = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %v, <256 x i1> %m, i32 0, i32 0, i32 )";
    program += std::to_string(part)+R"()
        %w = bitcast <128 x bfloat> %b to <64 x i32>
        call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %w, ptr addrspace(6) %dst, i32 0, i32 )";
    program += std::to_string(mode)+", i32 0, <256 x i1> %m)\nret void\n}";
    auto m = llvm::parseAssemblyString(program,diag,context);
    check(bool(m), "invalid pack fixture");
    auto data = a5::lowerVectorSSA(*m->getFunction("pack"),{0,dst}).first;
    auto store = a5::decode({data.end()-8,data.end()-4},a5::Domain::Vector);
    check(store.opcode=="VSTI" && store.operands[4]==7,"wrong packed BF16 store");
  };
  pack(0,7,248*1024-128);
  rejects([&] { pack(1,7,256); });
  rejects([&] { pack(0,2,256); });
  rejects([&] { pack(0,7,248*1024-96); });
  // A separate literal for each offset would exceed even a three-block PB.
  std::string ir = R"(
    declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
    declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
    declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
    define void @far(ptr addrspace(6) %x, ptr addrspace(6) %out) {
      %all = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  )";
  for (int i=0;i<32;i++) {
    auto off = std::to_string(4096+256*i);
    auto name = "%v"+std::to_string(i);
    ir += name+" = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 "+off+", i32 0, i32 0)\n";
    ir += "call void @llvm.hivm.vstsx1.v64f32(<64 x float> "+name+", ptr addrspace(6) %out, i32 "+off+", i32 2, i32 0, <256 x i1> %all)\n";
  }
  auto distant = llvm::parseAssemblyString(ir+"ret void\n}",diag,context);
  check(bool(distant), "invalid rebase fixture");
  auto& far = *distant->getFunction("far");
  auto [program, bases] = a5::lowerVectorSSAMixed(far,{0u,16384u},false,true);
  check(bases==Words{0u,16384u,4096u,20480u,8192u,24576u},"incorrect page bases");
  unsigned loads=0, stores=0;
  for (auto it=program.begin();it!=program.end();it+=4) {
    auto insn = a5::decode({it,it+4},a5::Domain::Vector);
    if (insn.opcode!="VLDI" && insn.opcode!="VSTI") continue;
    auto addr = std::get<uint32_t>(bases.at(insn.operands[1]-1))+32*insn.operands[2];
    auto expected = insn.opcode=="VLDI" ? 4096+256*loads++ : 20480+256*stores++;
    check(addr==expected, "rebased address mismatch");
  }
  check(loads==32 && stores==32, "missing page accesses");
  // Decode every access in the highest legal 4 KiB pages. A truncated
  // page address or displacement cannot reproduce the original byte offset.
  auto [topCode, topBases] = a5::lowerVectorSSAMixed(far,{220u*1024,236u*1024},false,true);
  loads=stores=0;
  for (auto it=topCode.begin();it!=topCode.end();it+=4) {
    auto insn=a5::decode({it,it+4},a5::Domain::Vector);
    if (insn.opcode!="VLDI" && insn.opcode!="VSTI") continue;
    auto offset=insn.operands.at(2);
    check(offset>=-128 && offset<=127, "incorrect displacement width");
    auto addr=std::get<uint32_t>(topBases.at(insn.operands.at(1)-1))+32*offset;
    auto expected=insn.opcode=="VLDI" ? 224*1024+256*loads++ : 240*1024+256*stores++;
    check(addr==expected, "high UB page address mismatch");
  }
  check(loads==32 && stores==32, "missing high page accesses");
  rejects([&] { a5::lowerVectorSSAMixed(far,{236u*1024+32,0u},false,true); });
  const auto& copy = *module->getFunction("copy");
  auto legacy = a5::lowerVectorSSA(copy, {0, 256});
  auto mixed = a5::lowerVectorSSAMixed(copy, {0u, 256u});
  check(legacy.first == mixed.first && legacy.second == std::vector<uint32_t>{0, 256}
        && mixed.second == Words{0u, 256u}, "static API mismatch");
  auto half = a5::lowerVectorSSA(*module->getFunction("halfmax"), {256});
  const auto& body = half.first;
  const auto& slots = half.second;
  check(slots == std::vector<uint32_t>{256, 0xfc00} && body.size()==24, "half PB layout");
  auto word = [&](unsigned i) {
    return a5::decode({body.begin()+4*i, body.begin()+4*i+4}, a5::Domain::Vector);
  };
  check(word(2).opcode=="VDUPS_B16" && word(2).operands.at(1)==4, "half literal index");
  check(word(3).opcode=="VMAX" && word(3).operands.at(4)==6, "half arithmetic type");
  check(word(4).opcode=="VSTI" && word(4).operands.at(4)==1, "half store width");
  rejects([&] { a5::lowerVectorSSA(*module->getFunction("badwidth"), {256}); });
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
