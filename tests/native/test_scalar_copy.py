"""Check guarded bidirectional scalar copies, including the strided row offsets."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


IR = """target triple = "hiipu64-hisilicon-cce"
define void @copy(ptr addrspace(1) %gm, i32 %n) #0 {
entry:
  %positive = icmp sgt i32 %n, 0
  br i1 %positive, label %tile, label %exit
tile:
  %t = phi i64 [0, %entry], [%nt, %end]
  %uboff = shl i64 %t, 6
  %base = getelementptr i8, ptr addrspace(6) null, i64 %uboff
  %gmoff = shl i64 %t, 9
  %start = getelementptr i8, ptr addrspace(1) %gm, i64 %gmoff
  call void @llvm.hivm.SET.FLAG.IMM(i64 5,i64 0,i64 7)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 5,i64 0,i64 7)
  br label %row
row:
  %i = phi i64 [0, %tile], [%ni, %latch]
  %do = shl i64 %i, 7
  %d = getelementptr i8, ptr addrspace(1) %start, i64 %do
  %so = shl i64 %i, 4
  %s = getelementptr i8, ptr addrspace(6) %base, i64 %so
  br label %col
col:
  %j = phi i64 [0, %row], [%nj, %col]
  %x = getelementptr bfloat, ptr addrspace(1) %d, i64 %j
  %y = getelementptr bfloat, ptr addrspace(6) %s, i64 %j
  %w = load i16, ptr addrspace(6) %y, align 2
  %v = zext i16 %w to i64
  call void @llvm.hivm.ST.DEV.u16(i64 %v,ptr addrspace(1) %x,i64 0)
  %nj = add i64 %j, 1
  %done = icmp eq i64 %nj, 8
  br i1 %done, label %latch, label %col
latch:
  %ni = add i64 %i, 1
  %last = icmp eq i64 %ni, 4
  br i1 %last, label %end, label %row
end:
  call void @llvm.hivm.SET.FLAG.IMM(i64 0,i64 5,i64 7)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 0,i64 5,i64 7)
  %nt = add i64 %t, 1
  %stop = icmp eq i64 %nt, 3
  br i1 %stop, label %exit, label %tile
exit:
  ret void
}
declare void @llvm.hivm.SET.FLAG.IMM(i64,i64,i64)
declare void @llvm.hivm.WAIT.FLAG.IMM(i64,i64,i64)
declare void @llvm.hivm.ST.DEV.u16(i64,ptr addrspace(1),i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def run(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp)/"copy.ll"
        out = src.with_suffix(".elf")

        def build(ir, level="-O2", reject=None):
            src.write_text(ir)
            out.unlink(missing_ok=True)
            result = subprocess.run([compiler, level, src, "-o", out], capture_output=True)
            if reject:
                assert result.returncode and reject in result.stderr and not out.exists(), result
                return
            assert not result.returncode, result.stderr
            elf = out.read_bytes()
            headers, = struct.unpack_from("<Q", elf, 40)
            start, size = struct.unpack_from("<QQ", elf, headers+64+24)
            return [v for v, in struct.iter_unpack("<I", elf[start:start+size])]

        def stores(code):
            return sum(v & 0xffc00000 == 0x18400000 for v in code)

        code = build(IR)
        reordered = IR.replace("  %nj = add i64 %j, 1\n", "").replace(
            "  %x = getelementptr", "  %nj = add i64 1, %j\n  %x = getelementptr")
        inverted = reordered.replace("eq i64 %nj, 8", "ne i64 8, %nj").replace(
            "%done, label %latch, label %col", "%done, label %col, label %latch").replace(
            "eq i64 %ni, 4", "ne i64 4, %ni").replace(
            "%last, label %end, label %row", "%last, label %row, label %end")
        assert code == build(reordered) == build(inverted)
        assert stores(build(inverted.replace("ne i64 8, %nj", "ne i64 3, %nj"))) == 12
        build(inverted.replace('ne i64 8, %nj', 'eq i64 8, %nj'),
              reject=b"expected masked i64 UB byte offset")
        # A runtime alignment check guards the wide path. Both paths must
        # fit the original rows, with independent source/destination strides.
        def wide(code):
            return [v & 4095 for v in code if v & 0xffc00000 == 0x18c00000]
        assert wide(code) == [128*r + col for r in range(4) for col in (0, 8)]
        assert [v & 4095 for v in code if v & 0xffc00000 == 0x1cc00000 and v & 0x1f000] == list(range(0,64,8))
        assert not wide(build(IR.replace("%nj, 8", "%nj, 7")))
        assert not wide(build(IR.replace("shl i64 %i, 7", "mul i64 %i, 130")))
        assert not wide(build(IR, "-O0"))
        assert stores(code) == 32
        assert [v & 4095 for v in code if v & 0xffc00000 == 0x1c400000] == list(range(0, 64, 2))
        offsets = [128*r + 2*c for r in range(4) for c in range(8)]
        writes_gm = [v for v in code if v & 0xffc00000 == 0x18400000]
        assert [v & 4095 for v in writes_gm] == offsets
        assert len({(v >> 12) & 31 for v in writes_gm}) == 1
        assert not any(v & 0xffc00000 == 0x08000000 and v & 4095 > 1 for v in code)
        edge = IR.replace("%ni, 4", "%ni, 2").replace("shl i64 %i, 7", "mul i64 %i, 2032")
        def displacements(text):
            return [v & 4095 for v in build(text) if v & 0xffc00000 == 0x18400000]
        row = list(range(0, 16, 2))
        assert displacements(edge) == row + list(range(2032, 2048, 2))
        # At 2048 the displacement would decode as negative. Keep the row loop.
        assert displacements(edge.replace("2032", "2034")) == row
        events = [0x40a41403, 0x40c41403, 0x40a40283, 0x40c40283]
        assert [v for v in code if v in events] == events
        assert sum(v & 0xffff0000 == 0x40200000 for v in code) >= 2
        # Reverse the direction, keeping the same GM and UB row pitches.
        inbound = IR[:IR.index("  %w = load")] + """  %w = load i16, ptr addrspace(1) %x, align 2
  store i16 %w, ptr addrspace(6) %y, align 2
""" + IR[IR.index("  %nj ="):]
        def writes(words):
            return [v & 4095 for v in words if v & 0xffc00000 == 0x03400000]
        loads = build(inbound)
        assert writes(loads) == list(range(0,64,2)), writes(loads)
        assert sum(w & 0xffc0007f == 0x01400000 for w in loads) == 32
        # Verify the actual GM base displacements, not just the load count.
        assert [v & 4095 for v in loads if v & 0xffc00000 == 0x08000000 and v & 4095 > 1] == offsets[1:]
        assert len({(w >> 7) & 31 for w in loads if w & 0xffc0007f == 0x01400000}) == 1
        assert [w for w in loads if w in events] == events
        assert len(writes(build(inbound, "-O0"))) == 1
        # A complete 32-byte row retains the compact scalar loop.
        full = inbound.replace("%t, 6", "%t, 7").replace("%i, 4", "%i, 5")
        assert len(writes(build(full.replace("%nj, 8", "%nj, 16")))) == 1
        assert len(writes(build(full.replace("%nj, 8", "%nj, 15")))) == 15
        assert len(writes(build(inbound.replace("%nj, 8", "%nj, 3")))) == 12
        assert len(writes(build(inbound.replace("load i16", "load volatile i16")))) == 1
        build(inbound.replace("%x, align 2", "%x, align 1"), reject=b"unaligned GM load")
        build(inbound.replace("store i16","store volatile i16"), reject=b"unsupported scalar store")
        build(inbound.replace("%nj, 8", "%nj, 9"), reject=b"expected masked i64 UB byte offset")
        assert stores(build(IR, "-O0")) == 1
        assert stores(build(IR.replace("%nj, 8", "%nj, 3"))) == 12
        # Too many entries for the 2-D budget, still a legal inner loop.
        assert stores(build(IR.replace("%t, 6", "%t, 7").replace("%ni, 4", "%ni, 5"))) == 8
        effect = "  call void @llvm.hivm.ST.DEV.u16(i64 %v,ptr addrspace(1) %x,i64 0)"
        assert stores(build(IR.replace(effect, effect+"\n"+effect))) == 2
        assert stores(build(IR.replace("end:\n", "end:\n"+effect+"\n"))) == 2
        build(IR.replace("load i16", "load volatile i16"), reject=b"unsupported scalar load")
        build(IR.replace("%nj, 8", "%nj, 9"), reject=b"expected masked i64 UB byte offset")
        build(IR.replace("addrspace(6) null", "addrspace(6) inttoptr (i64 253824 to ptr addrspace(6))"),
              reject=b"expected masked i64 UB byte offset")


if __name__ == "__main__":
    run(sys.argv[1])
