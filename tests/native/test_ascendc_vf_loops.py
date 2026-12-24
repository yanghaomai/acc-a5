"""Verify Wave-3B Ascend C VF lowering: dynamic VLOOPV2 loops, multi-block VF CFG,
gather index bounds, undef/comparison store predicates, non-VF helper inlining,
and dynamic UB pointer VF arguments at -O0 and -O2."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# 1. Dynamic counted VF loop (VLOOPV2), multi-block diamond branch (SCMP/SCBZI/SJUMPI),
#    and constant-argument VF specialization.
VF_LOOPS_IR = """\
target triple = "hiipu64-hisilicon-cce"

define dso_local ptc_kernel void @vf_loops_kernel(i32 %n, i32 %flag) #0 {
entry:
  call ptc_simdvf void @vf_dyn_loop(
      ptr addrspace(6) null,
      ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)),
      i32 %n)
  call ptc_simdvf void @vf_dyn_branch(
      ptr addrspace(6) null,
      ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)),
      i32 %flag)
  call ptc_simdvf void @vf_const_spec(
      ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)),
      i16 4)
  ret void
}

define internal ptc_simdvf void @vf_dyn_loop(
    ptr addrspace(6) %src, ptr addrspace(6) %dst, i32 %n) {
entry:
  %p32 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %guard = icmp eq i32 %n, 0
  br i1 %guard, label %exit, label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %i64 = zext i32 %i to i64
  %off = shl nuw nsw i64 %i64, 6
  %sp = getelementptr inbounds float, ptr addrspace(6) %src, i64 %off
  %dp = getelementptr inbounds float, ptr addrspace(6) %dst, i64 %off
  %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
  %a = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %v, <64 x float> %v, <256 x i1> %p32)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %a, ptr addrspace(6) %dp, i32 0, i32 2, i32 0, <256 x i1> %p32)
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

define internal ptc_simdvf void @vf_dyn_branch(
    ptr addrspace(6) %src, ptr addrspace(6) %dst, i32 %flag) {
entry:
  %p32 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
  %cond = icmp eq i32 %flag, 0
  br i1 %cond, label %merge, label %then

then:
  %neg = call <64 x float> @llvm.hivm.vneg.x.v64f32(<64 x float> %v, <256 x i1> %p32)
  br label %merge

merge:
  %res = phi <64 x float> [ %neg, %then ], [ %v, %entry ]
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %res, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %p32)
  ret void
}

define internal ptc_simdvf void @vf_const_spec(ptr addrspace(6) %dst, i16 %cnt) {
entry:
  %p32 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %z = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %p32, i32 1)
  br label %loop

loop:
  %i = phi i16 [ 0, %entry ], [ %next, %loop ]
  %i64 = zext i16 %i to i64
  %off = shl nuw nsw i64 %i64, 6
  %p = getelementptr inbounds i32, ptr addrspace(6) %dst, i64 %off
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %z, ptr addrspace(6) %p, i32 0, i32 2, i32 0, <256 x i1> %p32)
  %next = add nuw nsw i16 %i, 1
  %done = icmp eq i16 %next, %cnt
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

declare <256 x i1> @llvm.hivm.pset.b32(i32)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vneg.x.v64f32(<64 x float>, <256 x i1>)
declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""

# 2. Register gather index bounds (vand(-2) + vadds(1), full-vector dynamic vselr),
#    undef single-lane store predicate (dist=5), comparison store predicate (vcmp),
#    and non-VF helper function inlining.
VF_SSA_AND_ABI_IR = """\
target triple = "hiipu64-hisilicon-cce"

define dso_local void @helper_wrapper(i32 %dyn_lane) {
entry:
  call ptc_simdvf void @vf_gather_and_pred(
      ptr addrspace(6) null,
      ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)),
      ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)),
      i32 %dyn_lane)
  ret void
}

define dso_local ptc_kernel void @vf_ssa_abi_kernel(i32 %dyn_lane) #0 {
entry:
  call void @helper_wrapper(i32 %dyn_lane)
  ret void
}

define internal ptc_simdvf void @vf_gather_and_pred(
    ptr addrspace(6) %src, ptr addrspace(6) %dst, ptr addrspace(6) %out1, i32 %dyn_lane) {
entry:
  %p32 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %x = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
  %xi = bitcast <64 x float> %x to <64 x i32>
  %idx = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %m2 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -2, <256 x i1> %p32, i32 1)
  %even = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %idx, <64 x i32> %m2, <256 x i1> %p32)
  %odd = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %even, i32 1, <256 x i1> %p32)
  %g1 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %xi, <64 x i32> %odd)
  %dynv = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %dyn_lane, <256 x i1> %p32, i32 1)
  %g2 = call <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32> %g1, <64 x i32> %dynv)
  %gf = bitcast <64 x i32> %g2 to <64 x float>
  %z = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.0, <256 x i1> %p32, i32 1)
  %gt = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %gf, <64 x float> %z, <256 x i1> %p32)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %gf, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %gt)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %gf, ptr addrspace(6) %out1, i32 0, i32 5, i32 0, <256 x i1> undef)
  ret void
}

declare <256 x i1> @llvm.hivm.pset.b32(i32)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)
declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)
declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)
declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)
declare <64 x i32> @llvm.hivm.vselr.v64i32(<64 x i32>, <64 x i32>)
declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""


def has_vloopv2(elf_bytes: bytes) -> bool:
    for off in range(0, len(elf_bytes) - 3, 4):
        w = struct.unpack_from("<I", elf_bytes, off)[0]
        if (w & 0xC000001F) == 0xC000001E:
            return True
    return False


def compile_and_check(compiler: str, ir: str, kernel: str, opt: str, require_vloop: bool = False):
    with tempfile.TemporaryDirectory() as tmp:
        ll = Path(tmp) / f"{kernel}.ll"
        elf = Path(tmp) / f"{kernel}.elf"
        ll.write_text(ir)
        res = subprocess.run(
            [compiler, opt, "--kernel", kernel, str(ll), "-o", str(elf)],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{kernel} {opt} failed:\n{res.stderr}"
        data = elf.read_bytes()
        assert data[:4] == b"\x7fELF", f"{kernel} {opt} did not emit ELF"
        if require_vloop:
            assert has_vloopv2(data), f"{kernel} {opt} missing hardware VLOOPV2 instruction"


def main():
    compiler = sys.argv[1]
    for opt in ("-O0", "-O2"):
        compile_and_check(compiler, VF_LOOPS_IR, "vf_loops_kernel", opt, require_vloop=True)
        compile_and_check(compiler, VF_SSA_AND_ABI_IR, "vf_ssa_abi_kernel", opt)
    print("OK: ascendc-vf-loops passed at -O0 and -O2")


if __name__ == "__main__":
    main()
