"""Independent lanes may serialize only after proving UB ranges disjoint."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

IR = """target triple = "hiipu64-hisilicon-cce"
define void @probe(ptr addrspace(1) %src) #0 {
entry:
  call void @llvm.hivm.store.vfsimt.info(i64 4295033856)
  call simt_entry void @lanes(ptr addrspace(1) %src, i32 4)
  ret void
}
declare void @llvm.hivm.store.vfsimt.info(i64)
declare i32 @llvm.hivm.get.TID.X()
define internal simt_entry void @lanes(ptr addrspace(1) %src, i32 %size) {
entry:
  %tid = call i32 @llvm.hivm.get.TID.X()
  %ok = icmp ult i32 %tid, %size
  br i1 %ok, label %body, label %done
body:
  %idx = zext i32 %tid to i64
  %p = getelementptr i32, ptr addrspace(1) %src, i64 %idx
  %x = load i32, ptr addrspace(1) %p
  %dst = getelementptr i32, ptr addrspace(6) inttoptr (i64 128 to ptr addrspace(6)), i64 %idx
  store i32 %x, ptr addrspace(6) %dst
  br label %done
done:
  ret void
}
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'test.ll', Path(tmp)/'test.elf'

        def compile_ir(ir, error=None):
            src.write_text(ir)
            run = subprocess.run([compiler, '-O2', src, '-o', out], capture_output=True, text=True)
            if error:
                assert run.returncode and error in run.stderr, run.stderr
                return
            assert run.returncode == 0, run.stderr
            return out.read_bytes()

        for count in [1, 4, 7]:
            ir = IR.replace('i32 4)', f'i32 {count})')
            image = compile_ir(ir)
            assert image == compile_ir(ir.replace('lanes', 'other').replace('%tid', '%worker'))
            sections, = struct.unpack_from('<Q', image, 40)
            start, size = struct.unpack_from('<QQ', image, sections + 64 + 24)
            words = struct.unpack_from(f'<{size//4}I', image, start)
            assert sum(w & 0xffc0007f == 0x01800000 for w in words) == count, list(map(hex, words))

        compile_ir(IR.replace('  store', '''  %keep = icmp ne i32 %x, 0
  br i1 %keep, label %write, label %done
write:
  store'''))
        compile_ir(IR.replace(')), i64 %idx', ')), i64 0'), 'possible dependence')
        single = IR.replace('i32 4)', 'i32 1)')
        back = single.replace(')), i64 %idx', ')), i8 -1')
        assert compile_ir(back) == compile_ir(single.replace('i64 128', 'i64 124'))
        compile_ir(back.replace('i64 128', 'i64 0'), 'UB address overflow')
        compile_ir(back.replace('i8 -1', 'i64 -9223372036854775808'), 'UB address overflow')
        compile_ir(IR.replace('  store', '''  %old = load i32, ptr addrspace(6) inttoptr (i64 132 to ptr addrspace(6))
  store'''), 'possible dependence')
        compile_ir(IR.replace('i64 128', 'i64 129'), 'misaligned')
        compile_ir(IR.replace('i64 128', 'i64 300000'), 'UB address overflow')
        compile_ir(IR.replace('load i32', 'load volatile i32'), 'volatile')
        compile_ir(IR.replace('i32 4)', 'i32 33)'), 'one active warp')
        compile_ir(IR.replace('4295033856', '4295099392'), '1D block')


if __name__ == '__main__':
    check(sys.argv[1])
