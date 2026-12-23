"""Partial PSET, lane-zero accumulators and contiguous scalar output streams."""
from pathlib import Path
import subprocess
import sys
import tempfile


def module(body):
    return """target triple = "hiipu64-hisilicon-cce"
define void @probe() #0 {
  call ptc_simdvf void @vf(ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)))
  ret void
}
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
define internal ptc_simdvf void @vf(ptr addrspace(6) %x, ptr addrspace(6) %dst) {
  %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
""" + body + """
  ret void
}
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare <32 x i8> @llvm.hivm.vldas(ptr addrspace(6))
declare { <128 x bfloat>, <32 x i8>, ptr addrspace(6) } @llvm.hivm.vldus.post.v128bf16(ptr addrspace(6), <32 x i8>, i32)
declare { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vintlv.v128bf16(<128 x bfloat>, <128 x bfloat>)
declare { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vdintlv.v128bf16(<128 x bfloat>, <128 x bfloat>)
declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)
declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)
declare { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, <32 x i8>)
declare <32 x i8> @llvm.hivm.init.vector.align.data()
declare { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float>, ptr addrspace(6), i32, <32 x i8>)
declare void @llvm.hivm.vstas(<32 x i8>, ptr addrspace(6), i32, i32)
"""


REDUCE = """
  %s = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %v, <256 x i1> %p)
  %r = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %v, <64 x float> %s, <256 x i1> %p)
  %t = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %r, <64 x float> %s, <256 x i1> %p)
"""
STREAM = """
  %init = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %a = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float> %r, ptr addrspace(6) %dst, i32 4, <32 x i8> %init)
  %carry = extractvalue { <32 x i8>, ptr addrspace(6) } %a, 0
  %next = getelementptr float, ptr addrspace(6) %dst, i64 1
  %b = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float> %t, ptr addrspace(6) %next, i32 4, <32 x i8> %carry)
  %last = extractvalue { <32 x i8>, ptr addrspace(6) } %b, 0
  %end = extractvalue { <32 x i8>, ptr addrspace(6) } %b, 1
  call void @llvm.hivm.vstas(<32 x i8> %last, ptr addrspace(6) %end, i32 0, i32 0)
"""
STORE = """
  %m = call <256 x i1> @llvm.hivm.pge.b32(i32 PAT, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %m)
"""


ROTARY = """
  %mask = call <256 x i1> @llvm.hivm.pge.b32(i32 5, i32 0)
  %base = getelementptr bfloat, ptr addrspace(6) %x, i64 8
  %src = call <32 x i8> @llvm.hivm.vldas(ptr addrspace(6) %base)
  %in = call { <128 x bfloat>, <32 x i8>, ptr addrspace(6) } @llvm.hivm.vldus.post.v128bf16(ptr addrspace(6) %base, <32 x i8> %src, i32 0)
  %u = extractvalue { <128 x bfloat>, <32 x i8>, ptr addrspace(6) } %in, 0
  %dup = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vintlv.v128bf16(<128 x bfloat> %u, <128 x bfloat> %u)
  %a = extractvalue { <128 x bfloat>, <128 x bfloat> } %dup, 0
  %w = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %a, <256 x i1> %mask, i32 0)
  %b = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %w, <256 x i1> %mask, i32 0, i32 0, i32 0)
  %pack = call { <128 x bfloat>, <128 x bfloat> } @llvm.hivm.vdintlv.v128bf16(<128 x bfloat> %b, <128 x bfloat> %b)
  %z = extractvalue { <128 x bfloat>, <128 x bfloat> } %pack, 0
  %out = getelementptr bfloat, ptr addrspace(6) %dst, i64 8
  %init = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %stored = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v128bf16(<128 x bfloat> %z, ptr addrspace(6) %out, i32 16, <32 x i8> %init)
  %last = extractvalue { <32 x i8>, ptr addrspace(6) } %stored, 0
  %end = extractvalue { <32 x i8>, ptr addrspace(6) } %stored, 1
  call void @llvm.hivm.vstas(<32 x i8> %last, ptr addrspace(6) %end, i32 0, i32 0)
"""

DUAL = """
  %init2 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %second = getelementptr float, ptr addrspace(6) %dst, i64 8
  %other = call { <32 x i8>, ptr addrspace(6) } @llvm.hivm.vstus.post.v64f32(<64 x float> %s, ptr addrspace(6) %second, i32 4, <32 x i8> %init2)
  %last2 = extractvalue { <32 x i8>, ptr addrspace(6) } %other, 0
  %end2 = extractvalue { <32 x i8>, ptr addrspace(6) } %other, 1
"""


with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "test.ll"
    out = src.with_suffix(".elf")

    def compile_case(body, error=None):
        src.write_text(module(body))
        out.unlink(missing_ok=True)
        run = subprocess.run([sys.argv[1], level, src, "-o", out], capture_output=True)
        if error:
            assert run.returncode == 1 and error in run.stderr and not out.exists(), run
        else:
            assert run.returncode == 0, run.stderr
            return out.read_bytes()

    for level in ("-O0", "-O2"):
        for pattern in (2, 3, 4, 5, 6, 7, 12):
            elf = compile_case(STORE.replace("PAT", str(pattern)))
            assert (0x82040155 | (pattern << 20)).to_bytes(4, "little") in elf
        compile_case(STORE.replace("PAT", "15"), b"unsupported PGE pattern")
        compile_case(REDUCE + STORE.replace("PAT", "0").replace("%v,", "%t,"), b"store reads inactive lanes")
        stream = REDUCE + STREAM
        elf = compile_case(stream)
        assert elf.count((0x4100004A).to_bytes(4, "little")) == 1
        compile_case(stream.replace("i64 1", "i64 2"), b"invalid output stream position")
        compile_case(stream.replace("%carry)", "%init)"), b"invalid scalar output stream")
        compile_case(stream.replace("%end, i32", "%dst, i32"), b"invalid output stream flush")
        compile_case(stream.split("  call void @llvm.hivm.vstas")[0], b"missing output stream flush")
        dual = stream.replace("  %next =", DUAL+"  %next =") + """
  call void @llvm.hivm.vstas(<32 x i8> %last2, ptr addrspace(6) %end2, i32 0, i32 0)
"""
        elf = compile_case(dual)
        for flush in (0x4100004A, 0x4108014A):
            assert elf.count(flush.to_bytes(4, "little")) == 1
        compile_case(dual.replace("%end, i32", "%end2, i32"), b"invalid output stream flush")
        compile_case(dual.replace("%dst, i64 8", "%dst, i64 0"), b"unordered overlap after store")
        elf = compile_case(ROTARY)
        assert (0x410040CE).to_bytes(4, "little") in elf
        compile_case(ROTARY.replace("%dup, 0", "%dup, 1"), b"first BF16 tuple result")
        compile_case(ROTARY.replace("%x, i64 8", "%x, i64 7"), b"invalid BF16 input position")
        compile_case(ROTARY.replace("b32(i32 5", "b32(i32 6"), b"inactive conversion operand")
        compile_case(ROTARY.replace("%out, i32 16", "%out, i32 32"), b"invalid scalar output stream")
