"""Scalar conversion and independently pending alternating event pairs."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def compile_ir(body, error=None):
    ir = '''target triple = "hiipu64-hisilicon-cce"
define void @probe(i32 %x, i64 %i) #0 {
''' + body + '''
  ret void
}
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
'''
    for op in ("SET", "WAIT"):
        for mode in ("IMM", "REG"):
            ir += f"declare void @llvm.hivm.{op}.FLAG.{mode}(i64, i64, i64)\n"
    with tempfile.TemporaryDirectory() as tmp:
        src, elf = Path(tmp)/'probe.ll', Path(tmp)/'probe.elf'
        src.write_text(ir)
        run = subprocess.run([sys.argv[1], '-O2', src, '-o', elf], capture_output=True)
        if error:
            assert run.returncode and error in run.stderr, run.stderr
            return
        assert not run.returncode, run.stderr
        return elf.read_bytes()


def flags(op, mode, ids):
    return ''.join(f'  call void @llvm.hivm.{op}.FLAG.{mode}(i64 1, i64 4, i64 {i})\n' for i in ids)


def alternating(expr, first, *, restore='%id'):
    pair = (first, first+1)
    return (flags('SET', 'IMM', pair)
            + f'  %phase = and i64 %i, 1\n  %id = {expr}\n'
            + flags('WAIT', 'REG', ['%id']) + flags('SET', 'REG', [restore])
            + flags('WAIT', 'IMM', pair))


def code_for(body):
    image = compile_ir(body)
    sections, = struct.unpack_from('<Q', image, 40)
    start, size = struct.unpack_from('<QQ', image, sections + 88)
    return struct.unpack_from(f'<{size//4}I', image, start)


def check_select():
    # Immediate NE has its own condition code. Register NE instead uses
    # CMP.EQ and exchanges SEL arms. Check the actual physical registers.
    for ty, x in [('i32','%x'), ('i64','%i')]:
        for pred in ('eq','ne','slt','ugt','sle','uge'):
            for rhs in (5,8192):
                words = code_for(f"""  %test = icmp {pred} {ty} {x}, {rhs}
  %pick = select i1 %test, {ty} 111, {ty} 222
  store {ty} %pick, ptr addrspace(6) null, align 8""")
                assert not any(w >> 16 == 0x4020 for w in words)
                index, = [i for i,w in enumerate(words) if w & 0xffc0007f == 0x00c00009]
                known = {(w >> 17) & 31:w & 65535 for w in words[:index]
                         if w & 0xffc10000 == 0x07000000}
                arms = tuple(known[(words[index] >> shift) & 31] for shift in (12,7))
                swapped = pred == 'ne' and rhs == 8192
                assert arms == ((222,111) if swapped else (111,222)), (ty,pred,rhs,arms)
    # An unordered floating predicate may require more than one comparison.
    code = code_for("""  %f = bitcast i32 %x to float
  %test = fcmp une float %f, 0.0
  %pick = select i1 %test, i64 111, i64 222
  store i64 %pick, ptr addrspace(6) null, align 8""")
    assert not any(w & 0xffc0007f == 0x00c00009 for w in code)


def pressure(n):
    """Keep n independent values and both division inputs live across the gap."""
    body = ["  %y = or i32 %x, 1", "  %q = udiv i32 %x, %y"]
    body += [f"  %a{i} = add i32 %x, {i+1}" for i in range(n)]
    last = "%q"
    for i in range(n):
        body.append(f"  %s{i} = xor i32 {last}, %a{i}")
        last=f"%s{i}"
    body += ["  %r = urem i32 %x, %y", f"  %sum = sub i32 {last}, %r",
             "  %t = xor i32 %sum, %y", "  %z = xor i32 %t, %x", "  store i32 %z, ptr addrspace(6) null, align 4"]
    return "\n".join(body)


def check_integer_ops():
    # The extended pair fits below the register limit. At the limit,
    # preserve compilability by retaining REM at its original position.
    for n, rems in ((8,0),(23,0),(24,1)):
        assert sum(w & 0xff00007f == 6 for w in code_for(pressure(n))) == rems
    for ty, x, prefix in [('i32','%x','s'), ('i32','%x','u'), ('i64','%i','s')]:
        for order in ('div rem', 'rem div'):
            first, second = order.split()
            for other in (7, 11):
                code = code_for(f"""  %a = {prefix}{first} {ty} {x}, 7
  %b = {prefix}{second} {ty} {x}, {other}
  %c = sub {ty} %a, %b
  store {ty} %c, ptr addrspace(6) null, align 8""")
                assert sum(w & 0xff00007f == 5 for w in code) == 1
                assert sum(w & 0xff00007f == 6 for w in code) == int(other != 7)
                assert sum(w & 0xff00007f == 3 for w in code) == int(other == 7)
            for barrier in (False, True):
                effect = f'store {ty} %tmp, ptr addrspace(6) null, align 8' if barrier else ''
                code = code_for(f"""  %a = {prefix}{first} {ty} {x}, 13
  %tmp = xor {ty} %a, 9
  {effect}
  %b = {prefix}{second} {ty} {x}, 13
  %c = sub {ty} %tmp, %b
  store {ty} %c, ptr addrspace(6) null, align 8""")
                assert sum(w & 0xff00007f == 5 for w in code) == 1
                assert sum(w & 0xff00007f == 6 for w in code) == int(barrier)
                assert sum(w & 0xff00007f == 3 for w in code) == int(not barrier)
    mixed = code_for("""  %q = udiv i32 %x, 7
  %r = srem i32 %x, 7
  %diff = sub i32 %q, %r
  store i32 %diff, ptr addrspace(6) null, align 4""")
    assert any(w & 0xff00007f == 6 for w in mixed)
    for n in (32767, 32768, 65535, 65536, 98304):
        code = code_for(f"""  %result = add i64 %i, {n}
  store i64 %result, ptr addrspace(6) null, align 8""")
        assert any(w & 0xffc00fff == 0x02400a00 for w in code) == (32768 <= n <= 65535)


if __name__ == '__main__':
    check_select()
    check_integer_ops()
    elf = compile_ir("""  %y = sitofp i32 %x to float
  store float %y, ptr addrspace(6) null, align 4""")
    offset = struct.unpack_from('<Q', elf, 72)[0]
    size = struct.unpack_from('<Q', elf, 96)[0]
    assert any(w & 0xffc00fff == 0x02000585 for w, in struct.iter_unpack('<I', elf[offset:offset+size]))
    events = flags('SET','IMM',range(4)) + """  %bit = trunc i64 %i to i1
  %a = select i1 %bit, i64 0, i64 1
  %b = select i1 %bit, i64 2, i64 3
"""
    events += flags('WAIT','REG',['%a','%b']) + flags('SET','REG',['%b','%a'])
    events += flags('WAIT','IMM',range(4))
    compile_ir(events)
    compile_ir(events.replace('i64 2, i64 3','i64 2, i64 4'), b'unsupported low-bit predicate')
    for n in range(8):
        compile_ir(alternating(f'xor i64 %phase, {n}', n & ~1))
    for expr, first in [('xor i64 6, %phase', 6), ('add i64 %phase, 3', 3),
                        ('sub i64 7, %phase', 6), ('or i64 4, %phase', 4)]:
        compile_ir(alternating(expr, first))
    for expr in ('xor i64 %phase, 8', 'xor i64 %i, 1', 'or i64 %phase, 3',
                 'add i64 %phase, 7', 'sub i64 0, %phase', 'sub i64 %phase, 1'):
        compile_ir(alternating(expr, 0), b'expected an alternating event ID')
    compile_ir(alternating('xor i64 %phase, 5', 5), b'unmatched dynamic wait')
    compile_ir(alternating('xor i64 %phase, 1', 0, restore='%phase'),
               b'dynamic set must restore the same event')
    # A three-way dispatch must copy the selected edge's PHI value only
    # on a hit. A large case value also exercises the CMP fallback.
    dispatch = """entry:
  %r = urem i32 %x, 5000
  switch i32 %r, label %fallback [
    i32 2, label %hit
    i32 1, label %join
  ]
hit:
  br label %join
fallback:
  br label %join
join:
  %v = phi i32 [ 5, %hit ], [ 7, %entry ], [ 9, %fallback ]
  store i32 %v, ptr addrspace(6) null, align 4"""
    for case in (1, 4096):
        image = compile_ir(dispatch.replace('i32 1, label %join',f'i32 {case}, label %join'))
        sections, = struct.unpack_from('<Q',image,40)
        start, size = struct.unpack_from('<QQ',image,sections+64+24)
        code = struct.unpack_from(f'<{size//4}I',image,start)
        assert sum(w & 0xff00007f == 6 for w in code) == 1
        assert sum(w >> 16 == 0x4020 for w in code) == 2
    for dividend, divisor in (('%x', '7'), ('4294967295', '%x')):
        image = compile_ir(f"""  %q = udiv i32 {dividend}, {divisor}
  store i32 %q, ptr addrspace(6) null, align 4""")
        sections, = struct.unpack_from('<Q',image,40)
        start, size = struct.unpack_from('<QQ',image,sections+64+24)
        code = struct.unpack_from(f'<{size//4}I',image,start)
        assert sum(w & 0xff00007f == 5 for w in code) == 1
    compile_ir("""  %q = udiv i64 %i, 7
  store i64 %q, ptr addrspace(6) null, align 8""", b'unsupported integer operation')
    # The use appears earlier in the block list than its dominating def.
    compile_ir("""entry:
  br label %define
use:
  store i32 %v, ptr addrspace(6) null, align 4
  br label %exit
define:
  %v = add i32 %x, 1
  br label %use
exit:""")
