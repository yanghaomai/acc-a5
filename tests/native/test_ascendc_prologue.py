"""Verify Ascend C ptc_kernel entry, --kernel selection, prologue SPRs, DCCI.DST, DSB, and WAIT.FLAG.DEV.PIPE.REG."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

IR = """\
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define weak dso_local void @__init_kfc_workspace_addr(ptr addrspace(1) %0) {
  ret void
}

define dso_local ptc_kernel void @ascendc_probe(ptr addrspace(1) %p, i64 %ev) #0 {
entry:
  %va = call i64 @llvm.hivm.GET.SYS.VA.BASE()
  call void @llvm.hivm.MOVEMASK.V300(i64 1, i64 -1)
  call void @llvm.hivm.MOVEMASK.V300(i64 0, i64 -1)
  call void @llvm.hivm.SET.LOOP.SIZE.UBTOOUT(i64 2097153)
  call void @llvm.hivm.SET.LOOP.SIZE.OUTTOUB(i64 2097153)
  call void @llvm.hivm.SET.ST.ATOMIC.CFG(i64 36)
  call void @llvm.hivm.DCCI.DST(ptr addrspace(1) %p, i64 1, i64 2)
  call void @llvm.hivm.DSB(i64 1)
  call void @llvm.hivm.WAIT.FLAG.DEV.PIPE.REG(i64 0, i64 %ev)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

define dso_local ptc_kernel void @other_kernel() #0 {
entry:
  ret void
}

declare i64 @llvm.hivm.GET.SYS.VA.BASE()
declare void @llvm.hivm.MOVEMASK.V300(i64, i64)
declare void @llvm.hivm.SET.LOOP.SIZE.UBTOOUT(i64)
declare void @llvm.hivm.SET.LOOP.SIZE.OUTTOUB(i64)
declare void @llvm.hivm.SET.ST.ATOMIC.CFG(i64)
declare void @llvm.hivm.DCCI.DST(ptr addrspace(1), i64, i64)
declare void @llvm.hivm.DSB(i64)
declare void @llvm.hivm.WAIT.FLAG.DEV.PIPE.REG(i64, i64)
declare void @llvm.hivm.BARRIER(i64)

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
        src = Path(tmp) / "probe.ll"
        out = Path(tmp) / "probe.elf"
        src.write_text(IR)
        for level in ("-O0", "-O2"):
            r = subprocess.run(
                [compiler, level, "--kernel", "ascendc_probe", str(src), "-o", str(out)],
                capture_output=True,
                text=True,
            )
            assert r.returncode == 0, f"{level} failed: {r.stderr}"
            words = text_words(out)
            # Check exact instruction encodings (ignoring register fields):
            # MOVEMASK MASK[1]: (w & 0xffe0ffff) == 0x15c00033
            assert any((w & 0xFFE0FFFF) == 0x15C00033 for w in words), "missing MOVEMASK[1]"
            # MOVEMASK MASK[0]: (w & 0xffe0ffff) == 0x15c00013
            assert any((w & 0xFFE0FFFF) == 0x15C00013 for w in words), "missing MOVEMASK[0]"
            # MOV LOOP_SIZE_UBTOOUT (spr=112 -> bits 17..21=16, 22..23=3, 0=0 -> 0x02e00900)
            assert any((w & 0xFFFE0FFF) == 0x02E00900 for w in words), "missing LOOP_SIZE_UBTOOUT"
            # MOV LOOP_SIZE_OUTTOUB (spr=105 -> 0x02d20900)
            assert any((w & 0xFFFE0FFF) == 0x02D20900 for w in words), "missing LOOP_SIZE_OUTTOUB"
            # MOV ST_ATOMIC_CFG (spr=90 -> 0x02b40900)
            assert any((w & 0xFFFE0FFF) == 0x02B40900 for w in words), "missing ST_ATOMIC_CFG"
            # DCCI entire=1, dst=2 -> (w & 0xffff0fff) == 0x402e0002
            assert any((w & 0xFFFF0FFF) == 0x402E0002 for w in words), "missing DCCI.DST"
            # DSB #1 -> 0x41c10000
            assert 0x41C10000 in words, "missing DSB #1"
            # WAIT_FLAG_DEV pipe=0 -> (w & 0xffffffe0) == 0x41e40000
            assert any((w & 0xFFFFFFE0) == 0x41E40000 for w in words), "missing WAIT_FLAG_DEV"


if __name__ == "__main__":
    main(sys.argv[1])
