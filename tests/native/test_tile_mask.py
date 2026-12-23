"""Usage: python3 tests/native/test_tile_mask.py path/to/acc-a5-native"""
from pathlib import Path
import subprocess
import sys
import tempfile

IR = """target triple = "hiipu64-hisilicon-cce"
define void @tile(i32 %i, i64 %n) #0 {
  %x = zext i32 %i to i64
  %end = add i64 %x, 64
  %lo = call i64 @llvm.smax.i64(i64 %x, i64 %n)
  %hi = call i64 @llvm.smin.i64(i64 %end, i64 %lo)
  %count = sub i64 %hi, %x
  %bytes = shl i64 %count, 2
  MASK
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 RESULT)
  ret void
}
declare void @llvm.hivm.SET.MOV.PAD.VAL(i64)
declare i64 @llvm.smax.i64(i64, i64)
declare i64 @llvm.smin.i64(i64, i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def main(compiler):
    with tempfile.TemporaryDirectory() as work:
        src, out = Path(work)/"tile.ll", Path(work)/"tile.elf"

        def compile_ir(ir, mask, opt):
            stmt = "" if mask is None else f"%masked = and i64 %bytes, {mask}"
            src.write_text(ir.replace("MASK", stmt).replace("RESULT", "%masked" if stmt else "%bytes"))
            subprocess.run([compiler, opt, src, "-o", out], check=True)
            return out.read_bytes()

        for mask in (4294967292, 2097148, 508):
            assert compile_ir(IR, mask, "-O2") == compile_ir(IR, None, "-O2")
            assert compile_ir(IR, mask, "-O0") != compile_ir(IR, None, "-O0")
        # Missing a possible bit, changing the multiplier, permitting overflow,
        # or using different lower endpoints must prevent this fold.
        for ir, mask in [
            (IR, 252), (IR, 504),
            (IR.replace("%count, 2", "%count, 3"), 508),
            (IR.replace("%x, 64", "%x, 128"), 508),
            (IR.replace("i64 %x, i64 %n", "i64 0, i64 %n"), 508),
            (IR.replace("%hi, %x", "%hi, %n"), 508),
            (IR.replace("add i64 %x", "add i64 %n"), 508),
        ]:
            assert compile_ir(ir, mask, "-O2") != compile_ir(ir, None, "-O2")
    print("DMA tile mask checks passed")


if __name__ == "__main__":
    main(sys.argv[1])
