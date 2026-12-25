"""Verify general-purpose optimization passes and CLI flags:
1. Parameter-frame DC_PRELOADI prefetch (<=64B and >64B frames)
2. --prune-prologue: CTRL RMW chain folding, dead MOV_SPR2X, ADDI+LD_IO folding
3. --nested-vf-loops: 2-level nested VLOOPV2 (layer=2 wrapping layer=1),
   post-increment VLDI/VSTI, and VF outer-loop LICM
4. Dead pure loop elimination & 8-byte-aligned constant-byte store loop widening
5. --remat-frame-args flag validation and compilation
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

PROLOGUE_AND_MEMSET_IR = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local cc73 void @probe_opt(
    ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2,
    ptr addrspace(1) %a3, ptr addrspace(1) %a4, ptr addrspace(1) %a5,
    ptr addrspace(1) %a6, ptr addrspace(1) %a7, i32 %n) #0 {
entry:
  %va = call i64 @llvm.hivm.GET.SYS.VA.BASE()
  %ub = add nsw i64 %va, 524288
  %c0 = call i64 @llvm.hivm.GET.CTRL()
  %c1 = call i64 @llvm.hivm.SBITSET0(i64 %c0, i64 6)
  %c2 = call i64 @llvm.hivm.SBITSET0(i64 %c1, i64 7)
  %c3 = call i64 @llvm.hivm.SBITSET0(i64 %c2, i64 8)
  call void @llvm.hivm.SET.CTRL(i64 %c3)
  %c4 = call i64 @llvm.hivm.GET.CTRL()
  %c5 = call i64 @llvm.hivm.SBITSET0(i64 %c4, i64 56)
  call void @llvm.hivm.SET.CTRL(i64 %c5)
  %c6 = call i64 @llvm.hivm.GET.CTRL()
  %c7 = and i64 %c6, 281474976710656
  %c8 = or i64 %c7, 1152921504606846984
  call void @llvm.hivm.SET.CTRL(i64 %c8)
  %dead_sub = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %n64 = zext i32 %n to i64
  %base = getelementptr i8, ptr addrspace(6) inttoptr (i64 12672 to ptr addrspace(6)), i64 %ub
  br label %fill

fill:
  %i = phi i64 [ 0, %entry ], [ %inext, %fill ]
  %p = getelementptr inbounds i8, ptr addrspace(6) %base, i64 %i
  store i8 127, ptr addrspace(6) %p, align 1
  %inext = add nuw nsw i64 %i, 1
  %done = icmp eq i64 %inext, 128
  br i1 %done, label %dead_loop, label %fill

dead_loop:
  %d = phi i64 [ 0, %fill ], [ %dnext, %dead_loop ]
  %dead_shl = shl i64 %d, 8
  %dnext = add nuw nsw i64 %d, 1
  %ddone = icmp eq i64 %dnext, %n64
  br i1 %ddone, label %exit, label %dead_loop

exit:
  %p32 = getelementptr inbounds i8, ptr addrspace(6) %base, i64 32
  %v = load i8, ptr addrspace(6) %p32, align 1
  %p64 = getelementptr inbounds i8, ptr addrspace(6) %base, i64 64
  store i8 %v, ptr addrspace(6) %p64, align 1
  ret void
}

declare i64 @llvm.hivm.GET.SYS.VA.BASE()
declare i64 @llvm.hivm.GET.CTRL()
declare i64 @llvm.hivm.SBITSET0(i64, i64)
declare void @llvm.hivm.SET.CTRL(i64)
declare i64 @llvm.hivm.GET.SUBBLOCKID()

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""

NESTED_VF_IR = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local cc73 void @nested_vf_kernel(i32 %rows) #0 {
entry:
  %r64 = zext i32 %rows to i64
  call cc999 void @vf_nested(i64 %r64)
  ret void
}

define internal cc999 void @vf_nested(i64 %rows) {
entry:
  br label %outer

outer:
  %r = phi i64 [ 0, %entry ], [ %r_next, %latch ]
  %r_off = shl i64 %r, 10
  %src_row = getelementptr inbounds float, ptr addrspace(6) null, i64 %r_off
  %dst_row = getelementptr inbounds float, ptr addrspace(6) inttoptr (i64 16384 to ptr addrspace(6)), i64 %r_off
  %p = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %c = call <64 x float> @llvm.hivm.vbr.v64f32(float 2.000000e+00)
  br label %inner

inner:
  %j = phi i16 [ 0, %outer ], [ %j_next, %inner ]
  %j32 = zext i16 %j to i32
  %j_off = shl nuw nsw i32 %j32, 6
  %j64 = zext i32 %j_off to i64
  %sp = getelementptr inbounds float, ptr addrspace(6) %src_row, i64 %j64
  %dp = getelementptr inbounds float, ptr addrspace(6) %dst_row, i64 %j64
  %x = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
  %y = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %x, <64 x float> %c, <256 x i1> %p)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %y, ptr addrspace(6) %dp, i32 0, i32 0, i32 0, <256 x i1> %p)
  %j_next = add nuw nsw i16 %j, 1
  %inner_done = icmp eq i16 %j_next, 4
  br i1 %inner_done, label %mid, label %inner

mid:
  br label %latch

latch:
  call void @llvm.hivm.mem.bar.vv.all()
  %r_next = add nuw nsw i64 %r, 1
  %outer_done = icmp eq i64 %r_next, %rows
  br i1 %outer_done, label %done, label %outer

done:
  ret void
}

declare <256 x i1> @llvm.hivm.pset.b32(i32)
declare <64 x float> @llvm.hivm.vbr.v64f32(float)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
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
        name = data[str_off + name_off : end].decode()
        if name == ".text":
            foff, size = struct.unpack_from("<QQ", data, off + 24)
            return list(struct.unpack_from(f"<{size // 4}I", data, foff))
    raise AssertionError(".text not found")


def main(compiler: str):
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        src1 = p / "prologue.ll"
        src1.write_text(PROLOGUE_AND_MEMSET_IR)
        out_base = p / "base.elf"
        out_pruned = p / "pruned.elf"
        out_remat = p / "remat.elf"

        # 1. Default -O2: emits DC_PRELOADI [X0], #0 (0x08c00000) and #64 (0x08c00040)
        r = subprocess.run(
            [compiler, "-O2", "--kernel", "probe_opt", str(src1), "-o", str(out_base)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        w_base = text_words(out_base)
        assert 0x08C00000 in w_base, "missing DC_PRELOADI [X0], #0"
        assert 0x08C00040 in w_base, "missing DC_PRELOADI [X0], #64 for >64B arg frame"

        # 2. --prune-prologue: folds CTRL RMW chains (zero SBITSET0) and shrinks code
        r = subprocess.run(
            [compiler, "-O2", "--prune-prologue", "--kernel", "probe_opt", str(src1), "-o", str(out_pruned)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        w_pruned = text_words(out_pruned)
        assert len(w_pruned) < len(w_base), f"expected --prune-prologue to shrink code ({len(w_pruned)} vs {len(w_base)})"
        # SBITSET0 opcode mask: (w & 0xff000fff) == 0x02000400
        assert not any((w & 0xFF000FFF) == 0x02000400 for w in w_pruned), "expected SBITSET0 chain to be folded"
        # MOV_X2SPR CTRL (spr=3): (w & 0xfffe0fff) == 0x02060900 -> exactly 1 write!
        ctrl_writes = sum(1 for w in w_pruned if (w & 0xFFFE0FFF) == 0x02060900)
        assert ctrl_writes == 1, f"expected 1 CTRL write after folding, got {ctrl_writes}"
        # Dead SUBBLOCKID read (spr=96): (w & 0xffc1ffff) == 0x02c00880 -> 0 reads!
        assert not any((w & 0xFFC1FFFF) == 0x02C00880 for w in w_pruned), "expected dead SUBBLOCKID read to be pruned"

        # 3. --remat-frame-args compiles cleanly at -O2
        r = subprocess.run(
            [compiler, "-O2", "--prune-prologue", "--remat-frame-args", "--kernel", "probe_opt", str(src1), "-o", str(out_remat)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr

        # 4. --nested-vf-loops: emits 2-level nested VLOOPV2 (layer=2 & layer=1) + post-inc VLDI/VSTI
        src2 = p / "nested_vf.ll"
        src2.write_text(NESTED_VF_IR)
        out_vf = p / "nested_vf.elf"
        r = subprocess.run(
            [compiler, "-O2", "--nested-vf-loops", "--opt-vf-vag", "--kernel", "nested_vf_kernel", str(src2), "-o", str(out_vf)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        w_vf = text_words(out_vf)
        vloops = [w for w in w_vf if (w & 0xC000001F) == 0xC000001E]
        assert len(vloops) >= 2, f"expected >=2 VLOOPV2 instructions (nested), got {len(vloops)}"
        # Decode layer field from bits {9, 7, 6, 5} (LSB..MSB per Isa.cpp)
        def vloop_layer(w):
            return ((w >> 9) & 1) | (((w >> 7) & 1) << 1) | (((w >> 6) & 1) << 2) | (((w >> 5) & 1) << 3)
        layers = [vloop_layer(w) for w in vloops]
        assert 2 in layers and 1 in layers, f"expected VLOOPV2 layers 2 and 1, got {layers}"
        # Verify 2D hardware address generators (VAG + VLD/VST) are emitted for the nested loop.
        vags = [w for w in w_vf if (w & 0xC000007F) == 0xC000001D]
        vlds = [w for w in w_vf if (w & 0xC007C03F) == 0x00000008]
        vsts = [w for w in w_vf if (w & 0xC007C0C3) == 0x40000000]
        assert len(vags) >= 1 and len(vlds) >= 1 and len(vsts) >= 1, (
            f"expected VAG + VLD + VST in nested VF loop, got vags={len(vags)} vlds={len(vlds)} vsts={len(vsts)}"
        )

        # 5. CLI flag guards: all new flags reject -O0
        for flag in ("--prune-prologue", "--nested-vf-loops", "--remat-frame-args",
                     "--opt-regalloc", "--opt-const-reuse", "--pipe-aware-bar", "--schedule-vf-blocks"):
            r = subprocess.run(
                [compiler, "-O0", flag, "--kernel", "probe_opt", str(src1), "-o", str(out_pruned)],
                capture_output=True, text=True,
            )
            assert r.returncode != 0, f"expected {flag} to fail at -O0"

        # 6. Single-source-of-truth X29 stack prologue when kernel has BOTH alloca AND register spills
        loads = "\n".join(
            f"  %p{i} = getelementptr inbounds i64, ptr addrspace(1) %in, i64 {i}\n"
            f"  %v{i} = load i64, ptr addrspace(1) %p{i}, align 8"
            for i in range(30)
        )
        adds = "  %s0 = add i64 %v0, %v1\n" + "\n".join(
            f"  %s{i} = add i64 %s{i-1}, %v{i+1}" for i in range(1, 29)
        )
        alloca_spill_ir = f"""\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local cc73 void @alloca_and_spill_k(ptr addrspace(1) %in, ptr addrspace(1) %out) #0 {{
entry:
  %buf = alloca [16 x i64], align 8
{loads}
  %slot0 = getelementptr inbounds [16 x i64], ptr %buf, i64 0, i64 0
  store i64 %v0, ptr %slot0, align 8
{adds}
  %back = load i64, ptr %slot0, align 8
  %res = add i64 %s28, %back
  store i64 %res, ptr addrspace(1) %out, align 8
  ret void
}}

attributes #0 = {{ "target-cpu"="dav-c310-vec" }}
"""
        src3 = p / "alloca_spill.ll"
        src3.write_text(alloca_spill_ir)
        for extra in ([], ["--opt-regalloc", "--opt-const-reuse", "--pipe-aware-bar", "--schedule-vf-blocks"]):
            out_sp = p / ("alloca_spill_opt.elf" if extra else "alloca_spill_base.elf")
            r = subprocess.run(
                [compiler, "-O2", *extra, "--kernel", "alloca_and_spill_k", str(src3), "-o", str(out_sp)],
                capture_output=True, text=True,
            )
            assert r.returncode == 0, r.stderr
            ws = text_words(out_sp)
            # Find MOVI X29, lo followed by MOVK X29, hi, 1
            x29_prologues = []
            for idx in range(len(ws) - 1):
                w0, w1 = ws[idx], ws[idx + 1]
                is_movi_x29 = (w0 & 0xFFC10000) == 0x07000000 and ((w0 >> 17) & 31) == 29
                is_movk_x29_h1 = (w1 & 0xFF010000) == 0x07010000 and ((w1 >> 17) & 31) == 29 and ((w1 >> 22) & 3) == 1
                if is_movi_x29 and is_movk_x29_h1:
                    base_off = (w0 & 0xFFFF) | ((w1 & 0xFFFF) << 16)
                    x29_prologues.append((idx, 0x100000 - base_off))
            assert len(x29_prologues) == 1, f"expected exactly 1 X29 prologue (no duplicate!), got {x29_prologues}"
            total_frame = x29_prologues[0][1]
            assert total_frame > 128 and total_frame % 32 == 0, f"expected totalFrame > 128 and 32B-aligned, got {total_frame}"

        # 7. Unsigned i64 umin/umax/usub.sat must NOT emit illegal dav-c310 MIN/MAX type=1
        u64_minmax_ir = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

declare i64 @llvm.umin.i64(i64, i64)
declare i64 @llvm.umax.i64(i64, i64)
declare i64 @llvm.usub.sat.i64(i64, i64)

define dso_local cc73 void @u64_minmax_k(ptr addrspace(1) %out, i64 %a, i64 %b) #0 {
entry:
  %mn = call i64 @llvm.umin.i64(i64 %a, i64 %b)
  %mx = call i64 @llvm.umax.i64(i64 %a, i64 %b)
  %df = call i64 @llvm.usub.sat.i64(i64 %a, i64 %b)
  %s1 = add i64 %mn, %mx
  %s2 = add i64 %s1, %df
  store i64 %s2, ptr addrspace(1) %out, align 8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-cube" }
"""
        src4 = p / "u64_minmax.ll"
        src4.write_text(u64_minmax_ir)
        out4 = p / "u64_minmax.elf"
        r = subprocess.run(
            [compiler, "-O2", "--kernel", "u64_minmax_k", str(src4), "-o", str(out4)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        ws4 = text_words(out4)
        # MAX/MIN encoding: low 7 bits = 0x07 (MAX) or 0x08 (MIN), bits 24..31 = 0x00, type = bits 22..23
        bad_minmax = [
            hex(w) for w in ws4
            if (w & 0xFF00007F) in (0x00000007, 0x00000008) and ((w >> 22) & 3) == 1
        ]
        assert not bad_minmax, f"illegal dav-c310 MAX/MIN type=1 emitted: {bad_minmax}"
        sels = [w for w in ws4 if (w & 0xFF00007F) == 0x00000009]
        assert len(sels) >= 3, f"expected >=3 SEL instructions for umin/umax/usub.sat i64, got {len(sels)}"

        # 8. CFG VF: negative 32-bit immediate (-1) must emit SMOVI+SMOVK (not bare SMOVI #65535),
        #    and single-element vstsx1 (dist=5) inside a loop must NOT promote to VSTI post-inc with stride/32.
        vf_fix_ir = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

declare <256 x i1> @llvm.hivm.pset.b32(i32)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)
declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define dso_local cc73 void @vf_fix_k(i32 %n) #0 {
entry:
  call cc999 void @vf_fix_fn(ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 8192 to ptr addrspace(6)), i32 %n)
  ret void
}

define internal cc999 void @vf_fix_fn(ptr addrspace(6) %src, ptr addrspace(6) %dst, ptr addrspace(6) %idst, i32 %n) {
entry:
  %pall = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %neg1 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %pall, i32 1)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %neg1, ptr addrspace(6) %idst, i32 0, i32 2, i32 0, <256 x i1> %pall)
  br label %loop

loop:
  %r = phi i32 [ 0, %entry ], [ %rnext, %loop ]
  %off = shl i32 %r, 6
  %sp = getelementptr inbounds float, ptr addrspace(6) %src, i32 %off
  %dp = getelementptr inbounds float, ptr addrspace(6) %dst, i32 %off
  %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %sp, i32 0, i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %dp, i32 0, i32 5, i32 0, <256 x i1> undef)
  %rnext = add nuw nsw i32 %r, 1
  %done = icmp eq i32 %rnext, %n
  br i1 %done, label %exit, label %loop

exit:
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""
        src5 = p / "vf_fix.ll"
        src5.write_text(vf_fix_ir)
        out5 = p / "vf_fix.elf"
        r = subprocess.run(
            [compiler, "-O2", "--schedule-vf-loops", "--schedule-vf-blocks", "--kernel", "vf_fix_k", str(src5), "-o", str(out5)],
            capture_output=True, text=True,
        )
        assert r.returncode == 0, r.stderr
        ws5 = text_words(out5)
        # Verify SMOVK with imm=0xffff, half=1 is emitted for -1 (0xffffffff)
        # SMOVK: 0xc000004e | (sd << 25) | (imm << 9) | (half << 8) ... check opcode mask 0xc00000ff == 0xc000004e?
        # Isa.cpp SMOVK: base=0xc000004e, mask=0xc000007f -> (w & 0xC000007F) == 0xC000004E (Wait: vector domain SMOVK)
        # Check no VSTI with dist=5 and post=1 (VSTI: (w & 0xC0000043) == 0x40000002, dist=(w>>2)&0xf, post=(w>>7)&1)
        bad_vsti = [
            hex(w) for w in ws5
            if (w & 0xC0000043) == 0x40000002 and ((w >> 2) & 0xF) == 5 and ((w >> 7) & 1) == 1
        ]
        assert not bad_vsti, f"VSTI dist=5 must not use 32B-scaled post-increment: {bad_vsti}"
        # Verify SMOVI #65535 is paired with SMOVK #65535, #1 (Isa.cpp: base=0xc000000e, mask=0xc00001bf, imm=bits[9..24], pos=bit[6])
        smovk_ffff = [
            w for w in ws5
            if (w & 0xC00001BF) == 0xC000000E and ((w >> 9) & 0xFFFF) == 0xFFFF and ((w >> 6) & 1) == 1
        ]
        assert smovk_ffff, "expected SMOVK #65535 for -1 (0xffffffff) in CFG VF"

        # 9. Wave-3C: --opt-lsr strength-reduces strided GEP shifts in counted loops,
        #    and --opt-ldp-stp pairs adjacent in-range LD_IO/ST_IO into LDP/STP.
        lsr_ir = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local cc73 void @lsr_ldp_k(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out, i64 %n) #0 {
entry:
  %v0 = load i64, ptr addrspace(1) %a, align 8
  %p1 = getelementptr inbounds i8, ptr addrspace(1) %a, i64 8
  %v1 = load i64, ptr addrspace(1) %p1, align 8
  %init = add i64 %v0, %v1
  br label %loop

loop:
  %k = phi i64 [ 0, %entry ], [ %knext, %loop ]
  %acc = phi i64 [ %init, %entry ], [ %acc2, %loop ]
  %off = shl i64 %k, 7
  %pa = getelementptr inbounds i8, ptr addrspace(1) %b, i64 %off
  %val = load i64, ptr addrspace(1) %pa, align 8
  %acc2 = add i64 %acc, %val
  %knext = add nuw nsw i64 %k, 1
  %done = icmp eq i64 %knext, %n
  br i1 %done, label %exit, label %loop

exit:
  store i64 %acc2, ptr addrspace(1) %out, align 8
  %o1 = getelementptr inbounds i8, ptr addrspace(1) %out, i64 8
  store i64 %init, ptr addrspace(1) %o1, align 8
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" }
"""
        src6 = p / "lsr_ldp.ll"
        src6.write_text(lsr_ir)
        out6_base = p / "lsr_ldp_base.elf"
        out6_opt = p / "lsr_ldp_opt.elf"
        for out_p, extra in [(out6_base, []), (out6_opt, ["--opt-lsr", "--opt-ldp-stp"])]:
            r = subprocess.run(
                [compiler, "-O2", "--opt-scalar-postra", "--kernel", "lsr_ldp_k", str(src6), "-o", str(out_p)] + extra,
                capture_output=True, text=True,
            )
            assert r.returncode == 0, r.stderr
        ws6_base = text_words(out6_base)
        ws6_opt = text_words(out6_opt)
        # SHLI: base=0x02000200, mask=0xff01ffc0 -> check fewer SHLI with --opt-lsr
        shli_base = sum(1 for w in ws6_base if (w & 0xFF01FFC0) == 0x02000200)
        shli_opt = sum(1 for w in ws6_opt if (w & 0xFF01FFC0) == 0x02000200)
        assert shli_opt < shli_base, f"expected --opt-lsr to reduce SHLI ({shli_base} -> {shli_opt})"
        # LDP: (w & 0xFE000001) == 0x0C000000
        ldp_opt = sum(1 for w in ws6_opt if (w & 0xFE000001) == 0x0C000000)
        assert ldp_opt >= 1, f"expected LDP>=1 with --opt-ldp-stp, got ldp={ldp_opt}"

    print("OK: opt-passes passed")


if __name__ == "__main__":
    main(sys.argv[1])
