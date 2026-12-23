"""Check 04 intra-block encodings in linked AIC/AIV images without executing them."""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def kernel(side, body):
    return f'''target triple = "hiipu64-hisilicon-cce"
define void @handoff_mix_{side}(i64 %phase) "target-cpu"="dav-c310" {{
  %bit = and i64 %phase, 1
{body}
  ret void
}}
declare void @llvm.hivm.SET.INTRA.BLOCKI.mode(i64, i64)
declare void @llvm.hivm.WAIT.INTRA.BLOCKI.mode(i64, i64)
declare void @llvm.hivm.SET.INTRA.BLOCK.mode(i64, i64)
declare void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64, i64)
declare void @llvm.hivm.SET.CROSS.CORE(i64, i64)
declare void @llvm.hivm.WAIT.FLAG.DEV.PIPE.IMM(i64, i64)
'''


CUBE = '''  call void @llvm.hivm.SET.INTRA.BLOCKI.mode(i64 4, i64 17)
  call void @llvm.hivm.WAIT.INTRA.BLOCKI.mode(i64 4, i64 31)
  %ready = add nuw nsw i64 %bit, 19
  %done = or disjoint i64 %bit, 20
  call void @llvm.hivm.SET.INTRA.BLOCK.mode(i64 3, i64 %ready)
  call void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64 10, i64 %done)'''
VECTOR = '''  call void @llvm.hivm.SET.INTRA.BLOCKI.mode(i64 1, i64 3)
  call void @llvm.hivm.WAIT.INTRA.BLOCKI.mode(i64 1, i64 2)
  call void @llvm.hivm.SET.INTRA.BLOCKI.mode(i64 1, i64 15)
  call void @llvm.hivm.WAIT.INTRA.BLOCKI.mode(i64 1, i64 15)
  call void @llvm.hivm.SET.INTRA.BLOCKI.mode(i64 4, i64 4)
  call void @llvm.hivm.WAIT.INTRA.BLOCKI.mode(i64 4, i64 2)
  %ready = xor i64 %bit, 7
  %done = sub nuw nsw i64 4, %bit
  call void @llvm.hivm.SET.INTRA.BLOCK.mode(i64 1, i64 %ready)
  call void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64 1, i64 %ready)
  call void @llvm.hivm.WAIT.INTRA.BLOCK.mode(i64 5, i64 %done)'''


def code_words(elf):
    table, = struct.unpack_from('<Q', elf, 40)
    size, count = struct.unpack_from('<HH', elf, 58)
    for i in range(count):
        _, kind, flags, _, start, length = struct.unpack_from('<IIQQQQ', elf, table+i*size)
        if kind == 1 and flags & 4:
            yield from (w for w, in struct.iter_unpack('<I', elf[start:start+length]))


def check(compiler):
    with TemporaryDirectory() as temp:
        a, v, out = [Path(temp)/n for n in ('a.ll', 'v.ll', 'handoff.elf')]

        def compile_pair(level, cube=CUBE, vector=VECTOR, error=None):
            a.write_text(kernel('aic', cube))
            v.write_text(kernel('aiv', vector))
            out.unlink(missing_ok=True)
            p = subprocess.run([compiler, level, '--mixed', a, v, '-o', out],
                               text=True, capture_output=True)
            if error:
                assert p.returncode == 1 and error in p.stderr and not out.exists(), p.stderr
            else:
                assert p.returncode == 0, p.stderr
                return list(code_words(out.read_bytes()))

        for level in ('-O0', '-O2'):
            words = compile_pair(level)
            # V has a dedicated four-bit immediate field. MTE2 uses the
            # scalar five-bit field, including the peer bit on AIC.
            for expected in (0x15e38002, 0x15e20002, 0x15ef8002, 0x15ef0002,
                             0x42401010, 0x42601008, 0x42401044, 0x4260107c):
                assert words.count(expected) == 1, hex(expected)
            # Match the 04 register forms, ignoring allocator-specific Xn.
            for base, shift in ((0x42420c00, 2), (0x42622800, 2), (0x42621400, 2),
                                (0x15c08002, 16), (0x15c00002, 16)):
                regs = [(w >> shift) & 31 for w in words if w & ~(31 << shift) == base]
                assert len(regs) == 1 and 1 <= regs[0] <= 28, (hex(base), regs)
            for body in (VECTOR.replace('i64 1, i64 3', 'i64 1, i64 16'),
                         VECTOR.replace('i64 4, i64 4', 'i64 4, i64 -1')):
                compile_pair(level, vector=body, error='invalid inter-core event id')
            compile_pair(level, cube=CUBE.replace('i64 4, i64 31', 'i64 4, i64 32'),
                         error='invalid inter-core event id')
            for body in (VECTOR.replace('i64 %bit, 7', 'i64 %bit, 16'),
                         VECTOR.replace('i64 4, %bit', 'i64 0, %bit'),
                         VECTOR.replace('i64 1, i64 %ready', 'i64 1, i64 %phase')):
                compile_pair(level, vector=body, error='unproven inter-core event id')
            compile_pair(level, cube=CUBE.replace('i64 %bit, 19', 'i64 %bit, 31'),
                         error='unproven inter-core event id')
            for op, pipe in [('SET.CROSS.CORE', 4), ('WAIT.FLAG.DEV.PIPE.IMM', 1),
                             ('SET.INTRA.BLOCKI.mode', 3)]:
                compile_pair(level, vector=f'  call void @llvm.hivm.{op}(i64 {pipe}, i64 1)',
                             error='unsupported inter-core pipeline')
            compile_pair(level, cube='  call void @llvm.hivm.SET.INTRA.BLOCKI.mode(i64 1, i64 1)',
                         error='unsupported inter-core pipeline')


if __name__ == '__main__':
    check(sys.argv[1])
