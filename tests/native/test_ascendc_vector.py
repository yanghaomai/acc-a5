"""Verify M3 Ascend C UB DMA types, vector VF intrinsics, rotated 3-block VF loops, and SME-aliased VF ABI."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# 1. Aligned GM->UB DMA types: u8/s8/i8 (.b8), u16/s16/i16/bf16/f16 (.b16), u32/s32/i32/f32 (.b32).
DMA_IR = """\
target triple = "hiipu64-hisilicon-cce"

define dso_local ptc_kernel void @dma_types(ptr addrspace(1) %gm) #0 {
entry:
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u8.DV(ptr addrspace(6) null, ptr addrspace(1) %gm, i64 1073741840, i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s8.DV(ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(1) %gm, i64 1073741840, i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u16.DV(ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), ptr addrspace(1) %gm, i64 1073741840, i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s16.DV(ptr addrspace(6) inttoptr (i64 768 to ptr addrspace(6)), ptr addrspace(1) %gm, i64 1073741840, i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u32.DV(ptr addrspace(6) inttoptr (i64 1024 to ptr addrspace(6)), ptr addrspace(1) %gm, i64 1073741840, i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s32.DV(ptr addrspace(6) inttoptr (i64 1280 to ptr addrspace(6)), ptr addrspace(1) %gm, i64 1073741840, i64 0)
  ret void
}

declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u8.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s8.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u16.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s16.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.u32.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.s32.DV(ptr addrspace(6), ptr addrspace(1), i64, i64)

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""

# 2. Float + integer vector VF intrinsics, predicates, gathers, barrier, and SME-aliased VF ABI.
VEC_IR = """\
target triple = "hiipu64-hisilicon-cce"

define dso_local ptc_kernel void @vec_ops() #0 {
entry:
  call aarch64_sme_preservemost_from_x0 void @vf_float_ops(
      ptr addrspace(6) null,
      ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)),
      ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)))
  call ptc_simdvf void @vf_int_ops(
      ptr addrspace(6) inttoptr (i64 1024 to ptr addrspace(6)),
      ptr addrspace(6) inttoptr (i64 1280 to ptr addrspace(6)),
      ptr addrspace(6) inttoptr (i64 1536 to ptr addrspace(6)))
  call ptc_simdvf void @vf_rotated_zero_u16(
      ptr addrspace(6) inttoptr (i64 3840 to ptr addrspace(6)))
  ret void
}

define internal aarch64_sme_preservemost_from_x0 void @vf_float_ops(
    ptr addrspace(6) %src, ptr addrspace(6) %tbl, ptr addrspace(6) %dst) {
entry:
  %p32 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %x = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
  %neg = call <64 x float> @llvm.hivm.vneg.x.v64f32(<64 x float> %x, <256 x i1> %p32)
  %sq = call <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float> %neg, <256 x i1> %p32)
  %ln = call <64 x float> @llvm.hivm.vln.x.v64f32(<64 x float> %sq, <256 x i1> %p32)
  %ramp = call <64 x float> @llvm.hivm.vci.v64f32(float 0.0, i32 0)
  %ge = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float> %ln, <64 x float> %ramp, <256 x i1> %p32)
  %lt = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64f32(<64 x float> %ln, <64 x float> %ramp, <256 x i1> %p32)
  %both = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %ge, <256 x i1> %lt, <256 x i1> %p32)
  %sel = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %ln, <64 x float> %ramp, <256 x i1> %both)
  %mn = call <64 x float> @llvm.hivm.vcmin.s.x.v64f32(<64 x float> %sel, <256 x i1> %p32)
  %dup = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %mn, <256 x i1> %p32, i32 1)
  %idx0 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %idx = call <64 x i32> @llvm.hivm.vmins.u.x.v64i32(<64 x i32> %idx0, i32 23, <256 x i1> %p32)
  %g = call <64 x float> @llvm.hivm.vgather2.v300.v64f32(ptr addrspace(6) %tbl, <64 x i32> %idx, <256 x i1> %p32)
  %out = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %dup, <64 x float> %g, <256 x i1> %p32)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %out, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %p32)
  call void @llvm.hivm.mem.bar.vv.all()
  ret void
}

define internal ptc_simdvf void @vf_int_ops(
    ptr addrspace(6) %src, ptr addrspace(6) %tbl, ptr addrspace(6) %dst) {
entry:
  %p32 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %p8 = call <256 x i1> @llvm.hivm.pset.b8(i32 8)
  %a = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
  %b = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %eq = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32> %a, <64 x i32> %b, <256 x i1> %p32)
  %lt = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %a, <64 x i32> %b, <256 x i1> %p32)
  %sum = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %a, <64 x i32> %b, <256 x i1> %p32)
  %diff = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %sum, <64 x i32> %b, <256 x i1> %p32)
  %shl = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %diff, i16 2, <256 x i1> %p32)
  %ored = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %shl, <64 x i32> %a, <256 x i1> %p32)
  %idx = call <64 x i32> @llvm.hivm.vmins.u.x.v64i32(<64 x i32> %ored, i32 15, <256 x i1> %p32)
  %g = call <64 x i32> @llvm.hivm.vgather2.v300.v64u32(ptr addrspace(6) %tbl, <64 x i32> %idx, <256 x i1> %p32)
  %dup = call <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32> %g, <256 x i1> %p32, i32 1)
  %sel1 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %dup, <64 x i32> %ored, <256 x i1> %eq)
  %sel2 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %sel1, <64 x i32> %g, <256 x i1> %lt)
  %p16 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %sel2, i32 0)
  %p8v = call <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16> %p16, i32 0)
  call void @llvm.hivm.vstsx1.v256i8(<256 x i8> %p8v, ptr addrspace(6) %dst, i32 0, i32 0, i32 0, <256 x i1> %p8)
  ret void
}

define internal ptc_simdvf void @vf_rotated_zero_u16(ptr addrspace(6) %base) {
entry:
  %p32 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %p16 = call <256 x i1> @llvm.hivm.pset.b16(i32 8)
  %z32 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %p32, i32 1)
  %z16 = call <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32> %z32, i32 0)
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %next, %loop ]
  %off = shl i32 %i, 6
  %idx = zext i32 %off to i64
  %ptr = getelementptr inbounds i16, ptr addrspace(6) %base, i64 %idx
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %z16, ptr addrspace(6) %ptr, i32 0, i32 1, i32 0, <256 x i1> %p16)
  %next = add nuw nsw i32 %i, 1
  %done = icmp eq i32 %next, 4
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

declare <256 x i1> @llvm.hivm.pset.b32(i32)
declare <256 x i1> @llvm.hivm.pset.b16(i32)
declare <256 x i1> @llvm.hivm.pset.b8(i32)
declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)
declare <64 x float> @llvm.hivm.vneg.x.v64f32(<64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vsqrt.x.v64f32(<64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vln.x.v64f32(<64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vci.v64f32(float, i32)
declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)
declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
declare <64 x float> @llvm.hivm.vcmin.s.x.v64f32(<64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)
declare <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32>, <256 x i1>, i32)
declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)
declare <64 x i32> @llvm.hivm.vmins.u.x.v64i32(<64 x i32>, i32, <256 x i1>)
declare <64 x float> @llvm.hivm.vgather2.v300.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)
declare <64 x i32> @llvm.hivm.vgather2.v300.v64u32(ptr addrspace(6), <64 x i32>, <256 x i1>)
declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
declare <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)
declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
declare <128 x i16> @llvm.hivm.vpack.x.v64i32(<64 x i32>, i32)
declare <256 x i8> @llvm.hivm.vpack.x.v128i16(<128 x i16>, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare void @llvm.hivm.vstsx1.v256i8(<256 x i8>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare void @llvm.hivm.mem.bar.vv.all()

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""


def text_words(elf_path: Path):
    data = elf_path.read_bytes()
    shoff = struct.unpack_from("<Q", data, 40)[0]
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 58)
    str_off = struct.unpack_from("<Q", data, shoff + shstrndx * shentsize + 24)[0]
    for i in range(shnum):
        off = shoff + i * shentsize
        name_off = struct.unpack_from("<I", data, off)[0]
        end = data.index(b"\0", str_off + name_off)
        if data[str_off + name_off : end] == b".text":
            foff, size = struct.unpack_from("<QQ", data, off + 24)
            return list(struct.unpack_from(f"<{size // 4}I", data, foff))
    raise AssertionError(".text not found")


def main(compiler: str):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "test.ll"
        out = Path(tmp) / "test.elf"

        # 1. Aligned GM->UB DMA width encodings (.b8, .b16, .b32)
        src.write_text(DMA_IR)
        for level in ("-O0", "-O2"):
            r = subprocess.run([compiler, level, str(src), "-o", str(out)], capture_output=True, text=True)
            assert r.returncode == 0, f"DMA {level} failed: {r.stderr}"
            words = text_words(out)
            b8 = [w for w in words if (w & 0xFFC00003) == 0x74800000]
            b16 = [w for w in words if (w & 0xFFC00003) == 0x74800001]
            b32 = [w for w in words if (w & 0xFFC00003) == 0x74800002]
            assert len(b8) == 2, f"expected 2 MOV_OUT_TO_UB_ALIGN_V2.b8, got {len(b8)}"
            assert len(b16) == 2, f"expected 2 MOV_OUT_TO_UB_ALIGN_V2.b16, got {len(b16)}"
            assert len(b32) == 2, f"expected 2 MOV_OUT_TO_UB_ALIGN_V2.b32, got {len(b32)}"

        # 2. Vector VF intrinsics, rotated 3-block loop, and SME-aliased VF ABI
        src.write_text(VEC_IR)
        for level in ("-O0", "-O2"):
            r = subprocess.run([compiler, level, str(src), "-o", str(out)], capture_output=True, text=True)
            assert r.returncode == 0, f"VEC {level} failed: {r.stderr}"
            words = text_words(out)
            checks = [
                ("VNEG.f32", 0xC00FE3FF, 0x800403DC),
                ("VSQRT.f32", 0xC00FE3FF, 0x800003DA),
                ("VLN.f32", 0xC00FE3FF, 0x800003DB),
                ("VCI.f32", 0xC1E01FFF, 0x800003AC),
                ("VCMP.GE.f32", 0xF00C03FF, 0x80040384),
                ("VCMP.LT.f32", 0xF00C03FF, 0x80040382),
                ("PAND", 0xF00C03FF, 0x80040052),
                ("VCMIN.f32", 0xC00FE3FF, 0x800003F4),
                ("VDUP.b32", 0xC00FC3FF, 0x80000164),
                ("VMINS.u32", 0xC00003FF, 0x8000022A),
                ("VGATHER2.b32", 0xC00700FF, 0x00000080),
                ("SMEM_BAR.VV_ALL", 0xFFFFFFFF, 0xC0000018),
                ("PSET.b8 #8", 0xF1FFFFFF, 0x80840055),
                ("PSET.b16 #8", 0xF1FFFFFF, 0x808400D5),
                ("VCMP.EQ.s32", 0xF00C03FF, 0x80040280),
                ("VCMP.LT.s32", 0xF00C03FF, 0x80040282),
                ("VADD.s32", 0xC00C03FF, 0x80080280),
                ("VSUB.s32", 0xC00C03FF, 0x80080281),
                ("VSHLI.b32", 0xC00803FF, 0x80080141),
                ("VOR.b32", 0xC00C03FF, 0x80000151),
            ]
            for name, mask, expected in checks:
                assert any((w & mask) == expected for w in words), f"{level}: missing {name}"


if __name__ == "__main__":
    main(sys.argv[1])
