"""Check the S -> V handoff in generated AIV text without needing an NPU."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

IR = """target triple = "hiipu64-hisilicon-cce"
define void @handoff() #0 {
entry:
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  store float 1.0, ptr addrspace(6) inttoptr (i64 512 to ptr addrspace(6)), align 4
  call void @llvm.hivm.SET.FLAG.IMM(i64 0, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 0, i64 1, i64 0)
  call ptc_simdvf void @copy(ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)))
  store float 0.0, ptr addrspace(6) inttoptr (i64 544 to ptr addrspace(6)), align 4
  call void @llvm.hivm.SET.FLAG.IMM(i64 0, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 0, i64 1, i64 0)
  call ptc_simdvf void @copy(ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)))
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}
define internal ptc_simdvf void @copy(ptr addrspace(6) %src, ptr addrspace(6) %dst) {
  %v = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
  %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %p)
  ret void
}
declare void @llvm.hivm.SET.FLAG.IMM(i64, i64, i64)
declare void @llvm.hivm.WAIT.FLAG.IMM(i64, i64, i64)
declare void @llvm.hivm.BARRIER(i64)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/"in.ll", Path(tmp)/"out.elf"

        def run(text, level="-O2", enable=True, reuse=False, immediate=False):
            src.write_text(text)
            options = ["--merge-ub-init"] if enable else []
            if immediate:
                options.append("--immediate-zero-store")
            if reuse:
                options.append("--reuse-pb-pair")
            subprocess.run([compiler, level, *options, src, "-o", out], check=True)
            elf = out.read_bytes()
            shoff, = struct.unpack_from("<Q", elf, 40)
            base, size = struct.unpack_from("<QQ", elf, shoff+64+24)
            words = struct.unpack_from(f"<{size//4}I", elf, base)
            # DMA signal and wait survive, irrespective of scalar merging.
            assert words.count(0x40A01080) == words.count(0x15E02000) == 1
            assert words.count(0x40A00080) == words.count(0x15E00000)
            return words

        assert run(IR, enable=False).count(0x40A00080) == 2
        assert run(IR, enable=False, reuse=True) != run(IR, enable=False)
        assert run(IR, "-O0", reuse=True) == run(IR, "-O0", enable=False)
        positive = run(IR, immediate=True)
        assert positive.count(0x40A00080) == 1
        assert positive.index(0x40A00080) < positive.index(0x15E02000) < positive.index(0x15E00000)
        def zero_stores(words):
            # STI_IO.b32 selector 0, no post-increment. Offset bits
            # 6:0 and 11:7 are either side of the base register.
            return [(i, ((w >> 5) & 127) | ((w >> 10) & 0xf80))
                    for i,w in enumerate(words) if (w & 0xffc0001f) == 0x0f800000]

        stores = [(i, w & 0xfff) for i, w in enumerate(positive) if (w & 0xef000000) == 0x03000000]
        assert [off for _, off in stores] == [512]
        [(zero_pc, offset)] = zero_stores(positive)
        assert offset == 544 and stores[0][0] < zero_pc < positive.index(0x40A00080)
        assert not zero_stores(run(IR))
        assert not zero_stores(run(IR, "-O0"))
        for literal in ("float -0.0", "float 1.0", "i32 1", "i32 -1"):
            other = run(IR.replace("float 0.0", literal), enable=False, immediate=True)
            assert not zero_stores(other)
            assert any((w & 0xef000fff) == 0x03000220 for w in other)
        for offset in (0, 124, 128, 2044, 2048):
            text = IR.replace("float 0.0", "i32 0").replace("544 to", f"{offset} to")
            assert [off for _,off in zero_stores(run(text, enable=False, immediate=True))] == [
                offset if offset < 2048 else 0]
        assert run(IR, "-O0").count(0x40A00080) == 2
        for offset in (0, 224, 256, 480, 512, 516):
            # Includes the last 32B of each 256B vector load and store.
            assert run(IR.replace("544 to", f"{offset} to")).count(0x40A00080) == 2
        for boundary in ("br label %next\nnext:", "call void @llvm.hivm.BARRIER(i64 6)"):
            changed = IR.replace("  store float 0.0", f"  {boundary}\n  store float 0.0")
            assert run(changed).count(0x40A00080) == 2


if __name__ == "__main__":
    check(sys.argv[1])
