"""Exercise native signed CMPI selection and fallback at both width boundaries."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

IR = """target triple = "hiipu64-hisilicon-cce"
define void @test(TYPE %x) #0 {
entry:
  %cond = icmp PRED TYPE OPERANDS
  br i1 %cond, label %done, label %body
body:
  call void @llvm.hivm.BARRIER(i64 6)
  br label %done
done:
  ret void
}
declare void @llvm.hivm.BARRIER(i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
"""


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'cmp.ll', Path(tmp)/'cmp.elf'

        def compile_ir(pred, n, width, swap=False, invert=False, level='-O2'):
            args = f'{n}, %x' if swap else f'%x, {n}'
            ir = IR.replace('TYPE', f'i{width}').replace('PRED', pred).replace('OPERANDS', args)
            if invert:
                ir = ir.replace('label %done, label %body', 'label %body, label %done')
            src.write_text(ir)
            subprocess.run([compiler, level, src, '-o', out], check=True)
            image = out.read_bytes()
            sections, = struct.unpack_from('<Q', image, 40)
            start, size = struct.unpack_from('<QQ', image, sections + 64 + 24)
            return struct.unpack_from(f'<{size//4}I', image, start)

        # Consecutive byte parameters have independent offsets and
        # trunc i8 -> i1 must preserve bit zero even for noncanonical flags.
        for level in ('-O0', '-O2'):
            text = IR.replace("TYPE %x)", "i64 %pad, i8 %prev, i8 %x, i32 %next)")
            src.write_text(text.replace("icmp PRED TYPE OPERANDS", "trunc i8 %x to i1"))
            subprocess.run([compiler,level,src,"-o",out],check=True)
            image = out.read_bytes()
            sections, = struct.unpack_from("<Q",image,40)
            start, size = struct.unpack_from("<QQ",image,sections+88)
            words = struct.unpack_from(f"<{size//4}I",image,start)
            for x in (0,1,2,3,254,255):
                regs = {}
                for word in words:
                    d,n,m = (word>>17)&31, (word>>12)&31, (word>>7)&31
                    if word & 0xfc000000 == 0x1c000000:
                        assert (word>>22)&3 == 0 and word&4095 == 9
                        regs[d] = x
                    elif word & 0xffc10000 == 0x07000000:
                        regs[d] = word&65535
                    elif word & 0xff00007f == 0x0a:
                        regs[d] = regs[n]&regs[m]
                    elif word & 0xfe3e0000 == 0x0a000000:
                        assert regs[n] == x&1
                        break
                else:
                    raise AssertionError(words)

        # Simulate the emitted FP32 condition and relative control flow,
        # using the barrier as an observable branch destination. LLVM's
        # predicate number is a mask over EQ, GT, LT and unordered.
        predicates = "false oeq ogt oge olt ole one ord uno ueq ugt uge ult ule une true"
        for mask, pred in enumerate(predicates.split()):
            for invert in (False, True):
                text = IR.replace("TYPE","float").replace("float %x)", "float %x, float %y)")
                text = text.replace("icmp PRED","fcmp "+pred).replace("OPERANDS","%x, %y")
                if invert:
                    text = text.replace("label %done, label %body", "label %body, label %done")
                src.write_text(text)
                subprocess.run([compiler,"-O2",src,"-o",out],check=True)
                image = out.read_bytes()
                sections, = struct.unpack_from("<Q",image,40)
                start, size = struct.unpack_from("<QQ",image,sections+88)
                words = struct.unpack_from(f"<{size//4}I",image,start)
                for x,y in [(0.,-0.), (1.,-3.), (-2.,1.), (float('inf'),float('inf')),
                            (float('nan'),0.), (0.,float('nan'))]:
                    relation = 1 if x==y else 2 if x>y else 4 if x<y else 8
                    pc = 0
                    flag = hit = False
                    while pc < len(words):
                        word = words[pc]
                        if word & 0xfffe000f == 0x0080000e:
                            flag = {0:x==y,2:x<y,3:x>y,4:x>=y,5:x<=y}[(word>>4)&7]
                        if word == 0x40e01800:
                            hit = True
                        if word>>16 == 0x4000 or (word>>16 == 0x4020 and flag):
                            assert 0 < (word & 65535) < len(words)
                            pc += word & 65535
                        else:
                            pc += 1
                    assert hit == (bool(mask & relation)==invert), (pred,x,y,invert,words)

        def matches(words):
            return [i for i, w in enumerate(words) if w & 0xfe3e0000 == 0x0a000000]

        for pred, n, width, swap, invert, cond in [
            ('eq', -1, 32, False, False, 0),
            ('ne', 256, 64, False, False, 1),
            ('slt', -2048, 64, False, False, 2),
            ('sgt', 0, 32, False, False, 3),
            ('sge', 2047, 32, False, False, 4),
            ('sle', -1, 32, False, False, 5),
            ('ult', 1024, 32, False, False, 2),
            ('uge', 1, 32, False, False, 4),
            ('slt', 0, 32, True, False, 3),
            ('eq', 32, 32, False, True, 1),
            ('ule', 1, 32, True, True, 2),
        ]:
            words = compile_ir(pred, n, width, swap, invert)
            i, = matches(words)
            # Ignore Xn. The GT-zero form gives 0x0ac03000 for X3 on 04.
            assert words[i] & ~0x1f000 == 0x0a000000 | (cond << 22) | (n & 4095), pred
            assert words[i+1] >> 16 == 0x4020, pred
            assert all(w & 0xffc10000 != 0x07000000 for w in words[:i]), pred
            if width == 32:
                kind = 0x02800980 if pred.startswith('s') or n < 0 else 0x02800a00
                assert words[i-1] & 0xffc00fff == kind, pred
                assert (words[i-1] >> 17) & 31 == (words[i] >> 12) & 31, pred

        for pred, n, width in [('sgt', -2049, 32), ('sle', 2048, 64),
                               ('ult', -1, 32), ('ugt', 0, 64), ('uge', 1, 64)]:
            words = compile_ir(pred, n, width)
            assert not matches(words), (pred, n)
            assert any(w & 0xff3e000f == 0x0e for w in words), pred
        baseline = compile_ir('sgt', 0, 32, level='-O0')
        assert not matches(baseline)
        assert any(w & 0xffc10000 == 0x07000000 for w in baseline[:next(i for i,w in enumerate(baseline)
                                                      if w & 0xff3e000f == 0x0e)])

        # Extension temporaries of a short-circuit chain die at each jump.
        # A single selection group would require over 28 distinct registers.
        args = ', '.join(f'i32 %x{i}' for i in range(8))
        lines = ['  %p0 = icmp eq i32 %x0, 0']
        for i in range(1, 32):
            lines.append(f'  %c{i} = icmp eq i32 %x{i % 8}, {i}')
            op = 'or' if i % 2 else 'and'
            lines.append(f'  %p{i} = {op} i1 %p{i-1}, %c{i}')
        src.write_text(IR.replace('TYPE %x', args)
                       .replace('  %cond = icmp PRED TYPE OPERANDS', '\n'.join(lines))
                       .replace('br i1 %cond', 'br i1 %p31'))
        subprocess.run([compiler, '-O2', src, '-o', out], check=True)
        image = out.read_bytes()
        sections, = struct.unpack_from('<Q', image, 40)
        start, size = struct.unpack_from('<QQ', image, sections + 64 + 24)
        words = struct.unpack_from(f'<{size//4}I', image, start)
        assert len(matches(words)) == 32
        assert all(words[i+1] >> 16 == 0x4020 for i in matches(words))


def check_counter_pairs(compiler, count=28, reverse=False, phase=False):
    # Every backedge swaps both halves of all fourteen pairs. Replay the
    # emitted scalar instructions up to the second comparison, with x=2.
    ty = 'i64' if phase else 'i32'
    phis = '\n'.join(f'  %p{i} = phi {ty} [ {i+1}, %entry ], [ %p{i^1}, %loop ]'
                     for i in (reversed(range(count)) if reverse else range(count)))
    probe = '''%bit = and i64 %p0, 1
  %low = trunc i64 %bit to i32
  %test = icmp eq i32 %x, %low''' if phase else '%test = icmp eq i32 %x, %p0'
    ir = f"""target triple = "hiipu64-hisilicon-cce"
define void @test(i32 %x) "target-cpu"="dav-c310" "cube-only-kernel" {{
entry:
  br label %loop
loop:
{phis}
  {probe}
  br i1 %test, label %done, label %loop
done:
  ret void
}}"""
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'loop.ll', Path(tmp)/'loop.elf'
        src.write_text(ir)
        subprocess.run([compiler, '-O2', src, '-o', out], check=True)
        image = out.read_bytes()
        if phase:
            # Propagate full-width observability around the entire cycle.
            # Pairing would drop the upper word and must not be attempted.
            ring = '\n'.join(f'  %p{i} = phi i64 [ {i+1}, %entry ], [ %p{(i+1)%count}, %loop ]'
                             for i in range(count))
            wide = '%test = icmp eq i64 %p0, 4294967296'
            src.write_text(ir.replace(phis, ring).replace(probe, wide))
            run = subprocess.run([compiler, '-O2', src, '-o', out], capture_output=True)
            assert run.returncode and b'register pressure' in run.stderr, run.stderr
    sections, = struct.unpack_from('<Q', image, 40)
    start, size = struct.unpack_from('<QQ', image, sections + 64 + 24)
    words = struct.unpack_from(f'<{size//4}I', image, start)
    regs, seen, pc = {}, [], 2  # skip the frame setup
    for _ in range(2*len(words)):
        w = words[pc]
        d, n, m = (w >> 17) & 31, (w >> 12) & 31, (w >> 7) & 31
        if w & 0xffc10000 == 0x07000000:
            regs[d] = w & 65535
        elif w & 0xffc00000 == 0x08000000:
            regs[d] = regs[n] + (w & 4095)
        elif w & 0xffc1ffff == 0x02c00220:
            regs[d] = (regs[d] & 0xffffffff) << 32
        elif w & 0xffc1ffff == 0x024002a0:
            regs[d] >>= 32
        elif w & 0xffc00fff == 0x02800a00:
            regs[d] = regs[n] & 0xffffffff
        elif w & 0xff000e00 == 0x02000c00:
            pos = ((w >> 5) & 15) | (((w >> 22) & 3) << 4)
            width = (w & 31) + 1
            mask = ((1 << width) - 1) << pos
            regs[d] = (regs[d] & ~mask) | ((regs[n] & ((1 << width) - 1)) << pos)
        elif w & 0xffc0007f == 0x00c0000b:
            regs[d] = regs[n] | regs[m]
        elif w & 0xff00007f == 0x0000000a:
            regs[d] = regs[n] & regs[m]
        elif w & 0xffc1ffff == 0x1c800000:
            regs[d] = 2
        elif w & 0xff3e000f == 0x0e:
            seen.append((regs[n], regs[m]))
            if len(seen) == 2:
                break
        elif w >> 16 == 0x4000:
            pc += (w & 65535) - 65536
            continue
        else:
            assert w >> 16 == 0x4020, hex(w)
        pc += 1
    assert seen == [(2, 1), (2, 0 if phase else 2)], seen


if __name__ == '__main__':
    check(sys.argv[1])
    check_counter_pairs(sys.argv[1])
    check_counter_pairs(sys.argv[1], 24, True)
    check_counter_pairs(sys.argv[1], phase=True)
