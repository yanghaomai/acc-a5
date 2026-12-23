"""Native Cube instruction selection, without SDK objects or target hardware."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

IR = """target triple = "hiipu64-hisilicon-cce"
define void @mm(ptr addrspace(1) %a, ptr addrspace(1) %b, ptr addrspace(1) %out) #0 {
  call void @llvm.hivm.SET.MTE2.NZ.PARA(i64 68719542273)
  call void @llvm.hivm.MOV.OUT.TO.L1.MULTI.ND2NZ.F16.V310(ptr addrspace(2) null, ptr addrspace(1) %a, i64 4503599627371008, i64 16)
  call void @llvm.hivm.MOV.OUT.TO.L1.MULTI.ND2NZ.F16.V310(ptr addrspace(2) inttoptr (i64 512 to ptr addrspace(2)), ptr addrspace(1) %b, i64 4503599627371008, i64 16)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 3, i64 0)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 4, i64 3, i64 0)
  call void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.f16(ptr addrspace(3) null, ptr addrspace(2) null, i64 1103806595072, i64 65537, i64 0)
  call void @llvm.hivm.LOAD.L1.TO.L0B.2Dv2.f16(ptr addrspace(4) null, ptr addrspace(2) inttoptr (i64 512 to ptr addrspace(2)), i64 1103806595072, i64 65537, i64 1)
  call void @llvm.hivm.SET.FLAG.REG(i64 3, i64 2, i64 0)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 3, i64 2, i64 0)
  call void @llvm.hivm.MAD.f162f32.c310(ptr addrspace(5) null, ptr addrspace(3) null, ptr addrspace(4) null, i64 -6809442636315688944)
  call void @llvm.hivm.BARRIER(i64 2)
  call void @llvm.hivm.SET.ND.PARA(i64 4295032833)
  call void @llvm.hivm.SET.QUANT.PRE.v300(i64 1065353216)
  call void @llvm.hivm.FIX.L0C.TO.OUT.f32.EXT(ptr addrspace(1) %out, ptr addrspace(5) null, i64 68720525568, i64 8808977924112)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}
declare void @llvm.hivm.SET.MTE2.NZ.PARA(i64)
declare void @llvm.hivm.MOV.OUT.TO.L1.MULTI.ND2NZ.F16.V310(ptr addrspace(2), ptr addrspace(1), i64, i64)
declare void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.f16(ptr addrspace(3), ptr addrspace(2), i64, i64, i64)
declare void @llvm.hivm.LOAD.L1.TO.L0B.2Dv2.f16(ptr addrspace(4), ptr addrspace(2), i64, i64, i64)
declare void @llvm.hivm.MAD.f162f32.c310(ptr addrspace(5), ptr addrspace(3), ptr addrspace(4), i64)
declare void @llvm.hivm.FIX.L0C.TO.OUT.f32.EXT(ptr addrspace(1), ptr addrspace(5), i64, i64)
declare void @llvm.hivm.SET.ND.PARA(i64)
declare void @llvm.hivm.SET.QUANT.PRE.v300(i64)
declare void @llvm.hivm.SET.FLAG.IMM(i64, i64, i64)
declare void @llvm.hivm.SET.FLAG.REG(i64, i64, i64)
declare void @llvm.hivm.WAIT.FLAG.REG(i64, i64, i64)
declare void @llvm.hivm.BARRIER(i64)
attributes #0 = { "cube-only-kernel" "target-cpu"="dav-c310" }
"""


def with_state(bank='@_ZZN7Catlass4Gemm19getL1MmadPingPongIdEvE10pingPongId',
               unit='@_ZZ24getUnitFlagDisableStatuslE24unit_flag_disable_status'):
    """Exercise the template protocol using a small synthetic caller."""
    globals_ir = f"""
{bank} = linkonce_odr dso_local global i32 1
{unit} = internal global [36 x [100 x i8]] zeroinitializer
"""
    state = f"""
  %slot = getelementptr [36 x [100 x i8]], ptr {unit}, i64 0, i64 0, i64 0
  %status = load i8, ptr %slot
  %enabled = icmp eq i8 %status, 0
  br i1 %enabled, label %work, label %extra
extra:
  call void @llvm.hivm.BARRIER(i64 6)
  br label %work
work:
  store i8 0, ptr %slot
  %old = load i32, ptr {bank}
  %next = sub i32 1, %old
  store i32 %next, ptr {bank}
  %index = icmp ne i32 %old, 1
  %id = zext i1 %index to i64
  %offset = shl i32 %next, 15
  %wide = zext i32 %offset to i64
  %lhs = inttoptr i64 %wide to ptr addrspace(3)
  %rhs = inttoptr i64 %wide to ptr addrspace(4)
  call void @llvm.hivm.SET.FLAG.IMM(i64 2, i64 3, i64 0)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 2, i64 3, i64 %id)
"""
    done = """  call void @llvm.hivm.SET.FLAG.REG(i64 2, i64 3, i64 %id)
  call void @llvm.hivm.WAIT.FLAG.REG(i64 2, i64 3, i64 0)
"""
    return (IR.replace('define void', globals_ir+'define void')
            .replace('#0 {', '#0 {'+state)
            .replace('addrspace(3) null', 'addrspace(3) %lhs')
            .replace('addrspace(4) null', 'addrspace(4) %rhs')
            .replace('  ret void', done+'  ret void'))


def check_structural_state(compiler, src, out):
    renamed = with_state('@phase.v2', '@flags')
    resized = renamed.replace('[36 x [100 x i8]]', '[3 x [7 x i8]]').replace(
        'internal global', 'private global')
    # Unused globals with the old spellings must not select the pass.
    unused = [line for line in with_state().splitlines() if line.startswith('@')]
    decoy = resized.replace('define void', '\n'.join(unused)+'\ndefine void')
    for level in ('-O0', '-O2'):
        def build(program):
            src.write_text(program)
            subprocess.run([compiler, level, src, '-o', out], check=True)
            return out.read_bytes()

        expected = build(with_state())
        assert build(renamed) == build(resized) == build(decoy) == expected

    for old, new in [
        ('load i8, ptr', 'load volatile i8, ptr'),
        ('store i8 0', 'store i8 7'),
        ('@flags = internal global', '@flags = internal externally_initialized global'),
        ('@phase.v2 = linkonce_odr dso_local global',
         '@phase.v2 = linkonce_odr dso_local externally_initialized global'),
        ('store i32 %next', 'store volatile i32 %next'),
        ('%index = icmp ne', '%index = icmp eq'),
        ('%old = load', '%escape = ptrtoint ptr @phase.v2 to i64\n  %old = load'),
        ('%status = load', '%escape = ptrtoint ptr %slot to i64\n  %status = load'),
        ('@phase.v2 =', '@alias = internal alias i32, ptr @phase.v2\n@phase.v2 ='),
        ('@phase.v2 =', '@other = linkonce_odr dso_local global i32 1\n@phase.v2 ='),
    ]:
        assert old in renamed
        bad = renamed.replace(old, new)
        if '@other' in bad:
            bad = bad.replace('%old = load', '%unused = load i32, ptr @other\n  %old = load')
        src.write_text(bad)
        result = subprocess.run([compiler, '-O2', src, '-o', out], capture_output=True)
        assert result.returncode == 1 and b'unsupported Cube template state' in result.stderr, (new, result.stderr)


def grid_ir(program):
    body = program.replace('%out) #0 {', '%out, i32 %x, i32 %y, i32 %z) #0 {')
    body = body.replace('#0 {', '''#0 {
entry:
  %xy = mul i32 %x, %y
  %count = mul i32 %xy, %z
  %bid = call i64 @llvm.hivm.GET.BLOCK.IDX()
  %blockid = trunc i64 %bid to i32
  br label %head
head:
  %i = phi i32 [ %blockid, %entry ], [ %nextid, %work ]
  %iter = phi i64 [ 0, %entry ], [ %nextiter, %work ]
  %active = icmp slt i32 %i, %count
  br i1 %active, label %tile, label %exit
tile:
  %pid = srem i32 %i, %x
  %row = sdiv i32 %pid, 4
  %col = srem i32 %pid, 4
  %rr = shl i32 %row, 10
  %offset2 = add i32 %rr, %col
  %dest = getelementptr float, ptr addrspace(1) %out, i32 %offset2
  %even = icmp eq i64 %iter, 0
  %bankptr = select i1 %even, ptr addrspace(2) null, ptr addrspace(2) inttoptr (i64 8192 to ptr addrspace(2))
''').replace('ptr addrspace(2) null, ptr addrspace(1) %a', 'ptr addrspace(2) %bankptr, ptr addrspace(1) %a')
    body = body.replace('ptr addrspace(1) %out, ptr addrspace(5)', 'ptr addrspace(1) %dest, ptr addrspace(5)')
    body = body.replace('  ret void', '''  %nextid = add i32 %i, 32
  %nextiter = add i64 %iter, 1
  br label %head
exit:
  ret void''') + '\ndeclare i64 @llvm.hivm.GET.BLOCK.IDX()\n'
    return body


def check_remainder_bounds(compiler, src, out):
    # A full tile is proved by the signed endpoints after scaling. Preserve
    # the dynamic min/max on wraparound or a different extension convention.
    def probe(op='srem', divisor='3', scale='shl i32 %r, 5', ext='sext',
              bound=64, clip='smin', swapped=False, level='-O2', guarded=False):
        args = f'i64 %offset, i64 {bound}'
        if swapped:
            args = f'i64 {bound}, i64 %offset'
        src.write_text(f'''target triple = "hiipu64-hisilicon-cce"
define void @probe(i32 %x, i32 %y) #0 {{
  %r = {op} i32 %x, {divisor}
  %scaled = {scale}
  %offset = {ext} i32 %scaled to i64
  %clip = call i64 @llvm.{clip}.i64({args})
  %end = add i64 %clip, 96
  %remaining = sub i64 %end, %offset
  %empty = icmp slt i64 %remaining, 1
  br i1 %empty, label %done, label %store
store:
  call void @llvm.hivm.SET.ND.PARA(i64 %remaining)
  br label %done
done:
  ret void
}}
declare i64 @llvm.{clip}.i64(i64, i64)
declare void @llvm.hivm.SET.ND.PARA(i64)
attributes #0 = {{ "cube-only-kernel" "target-cpu"="dav-c310" }}
''')
        if guarded:
            src.write_text(src.read_text().replace('  br i1 %empty,', """
  %other = icmp slt i32 %x, %y
  %skip = select i1 %other, i1 true, i1 %empty
  br i1 %skip,"""))
            subprocess.run([compiler,level,src,'-o',out],check=True)
        subprocess.run([compiler,level,'--emit-cube-ir',src,'-o',out],check=True)
        return out.read_text()

    guarded = probe(guarded=True)
    assert 'br i1 %other' in guarded and 'select i1' not in guarded, guarded
    for args in ({}, dict(swapped=True, divisor='-3'), dict(op='urem',ext='zext'),
                 dict(scale='mul i32 %r, -32'), dict(clip='smax',bound=-64,swapped=True)):
        text = probe(**args)
        assert 'br i1' not in text and 'call void @llvm.hivm.SET.ND.PARA(i64 96)' in text, text
    for args in (dict(bound=63),dict(clip='smax',bound=-63),dict(ext='zext'),
                 dict(scale='shl i32 %r, 30'),dict(divisor='%y'),dict(divisor='0'),
                 dict(scale='shl i32 %r, 32'),dict(level='-O0')):
        text = probe(**args)
        assert 'br i1' in text and '%clip = call i64' in text, (args,text)


def check_grid(compiler, src, out):
    body = grid_ir(with_state())
    src.write_text(body)
    for level in ('-O0','-O2'):
        subprocess.run([compiler, level, '--cube-grid-x', '16', src, '-o', out], check=True)
    specialized = src.with_name("specialized.ll")
    subprocess.run([compiler, '-O2', '--cube-grid-x', '16', '--emit-cube-ir', src, '-o', specialized],
                   check=True)
    text = specialized.read_text()
    assert 'sdiv ' not in text and 'srem ' not in text and 'phi ' not in text
    assert 'lshr i32' in text and 'and i32' in text and 'GET.BLOCK.IDX' in text
    first = out.read_bytes()
    subprocess.run([compiler, '-O2', specialized, '-o', out], check=True)
    assert first == out.read_bytes()
    for size, invalid in [('0',body), ('33',body), ('16',body.replace('%i, 32','%i, 8')),
                          ('16',body.replace('icmp slt','icmp sle')),
                          ('16',body.replace('%i, %count','%i, 17')),
                          ('16',body.replace('%blockid, %entry','0, %entry')),
                          ('16',body.replace('exit:\n', 'exit:\n  %last = add i32 %i, 1\n'))]:
        src.write_text(invalid)
        result = subprocess.run([compiler,'--cube-grid-x',size,src,'-o',out], capture_output=True)
        assert result.returncode == 1 and (b'unsupported Cube template state' in result.stderr
                                           or b'expected --cube-grid-x' in result.stderr), result.stderr


def check_rows(compiler, src, out):
    prefix = IR[:IR.index('  call void')].replace('%out) #0', '%out, i32 %k) #0')
    rows = prefix + """entry:
  %first = icmp eq i32 %k, 32
  %small = icmp slt i32 %k, 65535
  %direct = select i1 %first, i1 true, i1 %small
  br i1 %direct, label %done, label %rows
rows:
  %r = phi i64 [0, %entry], [%inc, %rows]
  %delta = shl i64 %r, 5
  %dst = getelementptr i8, ptr addrspace(2) inttoptr (i64 4096 to ptr addrspace(2)), i64 %delta
  call void @llvm.hivm.SET.MTE2.NZ.PARA(i64 137438953473)
  call void @llvm.hivm.MOV.OUT.TO.L1.MULTI.ND2NZ.F16.V310(ptr addrspace(2) %dst, ptr addrspace(1) %a, i64 281474976710656, i64 32)
  %inc = add i64 %r, 1
  %stop = icmp eq i64 %inc, 32
  br i1 %stop, label %done, label %rows
done:
  call void @llvm.hivm.BARRIER(i64 6)
""" + IR[IR.index('  ret void'):]
    # First-tile initialization and later accumulation differ in bit 63.
    select = IR.replace('%out) #0 {', '%out, i32 %k) #0 {').replace(
        '  call void @llvm.hivm.MAD.', '  %first = icmp eq i32 %k, 0\n'
        '  %desc = select i1 %first, i64 -6917529027104079840, i64 2305843009750695968\n'
        '  call void @llvm.hivm.MAD.').replace('i64 -6809442636315688944)', 'i64 %desc)')
    src.write_text(select)
    for level in ('-O0','-O2'):
        subprocess.run([compiler,level,src,'-o',out],check=True)
    for text in (rows, rows.replace('label %done, label %rows', 'label %rows, label %done', 1)):
        src.write_text(text)
        for level in ('-O0','-O2'):
            subprocess.run([compiler,level,src,'-o',out],check=True)
    # Four fragments per row, 32 rows. The second base ends exactly at L1 capacity.
    bounded = rows.replace('  %first =', """  %raw = call i32 @llvm.smax.i32(i32 %k, i32 0)
  %ext = zext i32 %raw to i64
  %limit = call i64 @llvm.smin.i64(i64 %ext, i64 32)
  %empty = icmp slt i32 %k, 1
  br i1 %empty, label %done, label %pre
pre:
  %phase = and i64 %ext, 1
  %even = icmp eq i64 %phase, 0
  %base = select i1 %even, ptr addrspace(2) null, ptr addrspace(2) inttoptr (i64 520192 to ptr addrspace(2))
  %first =""").replace('[0, %entry]', '[0, %pre]').replace(
        'inttoptr (i64 4096 to ptr addrspace(2))', '%base').replace(
        '%inc, 32', '%inc, %limit').replace('281474976710656, i64 32)', '281474976710656, i64 64)')
    bounded += '\ndeclare i32 @llvm.smax.i32(i32, i32)\ndeclare i64 @llvm.smin.i64(i64, i64)\n'
    for level in ('-O0', '-O2'):
        src.write_text(bounded)
        subprocess.run([compiler,level,src,'-o',out],check=True)
    for old, new in [('520192','520224'), ('i64 64)', 'i64 65)'), ('%k, 1\n','%k, 0\n'),
                     ('%ext, i64 32)', '%ext, i64 33)')]:
        src.write_text(bounded.replace(old,new))
        result = subprocess.run([compiler,src,'-o',out],capture_output=True)
        assert result.returncode==1 and b'L1' in result.stderr, (new,result.stderr)
    for old,new in [('4096','4097'), ('4096','523264'), ('%r, 5','%r, 6'),
                    ('%r, 1','%r, 2'), ('%inc, 32','%inc, 33'), ('[0, %entry]', '[1, %entry]'),
                    ('137438953473','137438953474'), ('281474976710656','281474976710657'),
                    ('i1 true','i1 false')]:
        src.write_text(rows.replace(old,new))
        result = subprocess.run([compiler,src,'-o',out],capture_output=True)
        assert result.returncode==1 and b'acc-a5-native:' in result.stderr, (new,result.stderr)


    # A clipped K remainder bounds each row by 32 elements. A malformed
    # expression must not pass by virtue of its final i16 mask alone.
    clipped = rows.replace('  %first =', '''  %x = zext i32 %k to i64
  %limit = add i64 %x, 32
  %lo = call i64 @llvm.smax.i64(i64 %x, i64 500)
  %hi = call i64 @llvm.smin.i64(i64 %limit, i64 %lo)
  %len = sub i64 %hi, %x
  %width = and i64 %len, 65535
  %first =''').replace('281474976710656, i64 32)', '281474976710656, i64 %width)')
    clipped += '\ndeclare i64 @llvm.smax.i64(i64, i64)\ndeclare i64 @llvm.smin.i64(i64, i64)\n'
    for level in ('-O0','-O2'):
        src.write_text(clipped)
        subprocess.run([compiler,level,src,'-o',out],check=True)
        for before, after in [('add i64 %x, 32','add i64 %x, 33'),
                              ('sub i64 %hi, %x','sub i64 %hi, 0'),
                              ('and i64 %len','and i64 %x')]:
            src.write_text(clipped.replace(before,after))
            bad = subprocess.run([compiler,level,src,'-o',out],capture_output=True)
            assert bad.returncode and b'bounded single-row' in bad.stderr, bad.stderr

    # Width is shared by the NZ descriptor choice and the DMA. For a
    # 32-byte row the final aligned start is 512 KiB - 32 * 32 bytes.
    byte = clipped.replace('ND2NZ.F16.', 'ND2NZ.S8.').replace('4096', '523264')
    byte = byte.replace('  %first =', '''  %partial = icmp slt i64 %len, 32
  %stride = select i1 %partial, i64 4294967296, i64 137438953472
  %nz = or i64 %stride, 1
  %first =''').replace('i64 137438953473)', 'i64 %nz)')
    for level in ('-O0','-O2'):
        src.write_text(byte)
        subprocess.run([compiler,level,src,'-o',out],check=True)
        for before, after in [('523264','523296'), ('%len, 32','%len, 31'),
                              ('%len, 32','%x, 32'), ('137438953472','137438953473'),
                              ('%stride, 1','%stride, 2')]:
            src.write_text(byte.replace(before,after))
            bad = subprocess.run([compiler,level,src,'-o',out],capture_output=True)
            assert bad.returncode and b'acc-a5-native:' in bad.stderr, (before,after,bad.stderr)


def check_l1_fill(compiler, src, out):
    for intrinsic, dtype, zero in [('f16.h','half','0xH0000'), ('bf16.ori','bfloat','0xR0000')]:
        fill = 'llvm.hivm.CREATE.CBUF.MATRIX.'+intrinsic
        text = IR[:IR.index('  call void')] + f'''  call void @{fill}(ptr addrspace(2) inttoptr (i64 4096 to ptr addrspace(2)), i64 4194305, {dtype} {zero})
  call void @llvm.hivm.BARRIER(i64 4)
''' + IR[IR.index('  ret void'):] + f'\ndeclare void @{fill}(ptr addrspace(2), i64, {dtype})\n'
        for level in ('-O0','-O2'):
            src.write_text(text)
            subprocess.run([compiler,level,src,'-o',out], check=True)
            elf = out.read_bytes()
            shoff, = struct.unpack_from('<Q',elf,40)
            base, size = struct.unpack_from('<QQ',elf,shoff+64+24)
            words = struct.unpack_from(f'<{size//4}I',elf,base)
            index, = [i for i,w in enumerate(words) if w & 0xffc1f07f == 0x60400002]
            assert words[index-1] & 0xfffe0fff == 0x021e0900
            assert words[index+1] == 0x40e01000
        for before, after in [('4096','4097'), ('4096','523264'), ('4194305','4194306'),
                              ('4194305','1'), (zero,zero[:3]+'8000'), (zero,zero[:3]+'0001')]:
            src.write_text(text.replace(before,after))
            bad = subprocess.run([compiler,src,'-o',out],capture_output=True)
            assert bad.returncode and b'acc-a5-native:' in bad.stderr, bad.stderr


def bf16_ir(text):
    return (text.replace('ND2NZ.F16.', 'ND2NZ.BF16.')
            .replace('2Dv2.f16', '2Dv2.bf16').replace('MAD.f162f32.', 'MAD.bf162f32.'))


def check_hoist(compiler, src, out):
    # Extra live arguments force partial hoisting and finally local materialization.
    for count in (0, 12, 16):
        args = ''.join(f', i64 %arg{i}' for i in range(count))
        after = ''.join(f'  call void @llvm.hivm.SET.ND.PARA(i64 %arg{i})\n'
                        for i in range(count))
        fields = ''.join(f'  call void @llvm.hivm.SET.ND.PARA(i64 {65536*(i+1)+700+i})\n'
                         for i in range(14))
        header = '''entry:
  br label %loop
loop:
  %r = phi i64 [0, %entry], [%inc, %loop]
'''
        latch = '''  %inc = add i64 %r, 1
  %stop = icmp eq i64 %inc, 32
  br i1 %stop, label %done, label %loop
done:
'''
        text = (IR.replace('%out) #0 {', '%out'+args+') #0 {\n'+header+fields)
                .replace('  ret void', latch+after+'  ret void')
                .replace('ND2NZ.F16.', 'ND2NZ.S8.').replace('2Dv2.f16', '2Dv2.s8')
                .replace('MAD.f162f32.', 'MAD.s8.').replace('OUT.f32.EXT', 'OUT.s32.EXT'))
        src.write_text(text)
        subprocess.run([compiler, '-O2', src, '-o', out], check=True)
        elf = out.read_bytes()
        shoff, = struct.unpack_from('<Q', elf, 40)
        base, size = struct.unpack_from('<QQ', elf, shoff+64+24)
        words = struct.unpack_from(f'<{size//4}I', elf, base)
        [head] = [i + (w & 65535) - 65536 for i, w in enumerate(words)
                  if w >> 16 == 0x4000 and w & 32768]
        moves = [i for i, w in enumerate(words)
                 if w & 0xffc10000 == 0x07000000 and 700 <= w & 65535 < 714]
        assert len(moves) == 14
        lifted = sum(i < head for i in moves)
        if count == 12:
            assert 7 <= lifted < 14, lifted
        else:
            assert lifted == (14 if count == 0 else 0), lifted


def check_int8(compiler, src, out):
    # The INT8 template recreates L0B's pointer from the same bank offset.
    text = (with_state().replace('ND2NZ.F16.', 'ND2NZ.S8.')
            .replace('2Dv2.f16', '2Dv2.s8').replace('MAD.f162f32.', 'MAD.s8.')
            .replace('OUT.f32.EXT', 'OUT.s32.EXT'))
    text = text.replace('  call void @llvm.hivm.MAD.s8.',
                        '  %again = inttoptr i64 %wide to ptr addrspace(4)\n'
                        '  call void @llvm.hivm.MAD.s8.').replace('addrspace(4) %rhs, i64 -',
                                                               'addrspace(4) %again, i64 -')
    assert '%again, i64 -' in text
    for level in ('-O0','-O2'):
        src.write_text(text)
        subprocess.run([compiler,level,src,'-o',out],check=True)
        elf = out.read_bytes()
        shoff, = struct.unpack_from('<Q',elf,40)
        base, size = struct.unpack_from('<QQ',elf,shoff+64+24)
        words = struct.unpack_from(f'<{size//4}I',elf,base)
        # Match B8 ND2NZ, B8 L0A/B, S8 MAD and S32 FIX independently of registers.
        assert [w & 3 for w in words if w>>24 == 0x6b] == [0,0]
        assert [w & 0xc00003 for w in words if w>>24 == 0x6c] == [0,3]
        assert [w & 0x1c00003 for w in words if w>>24 == 0xf0] == [0x400000]
        assert [w & 3 for w in words if w>>24 == 0xc2] == [1]
    for old, new in [('2Dv2.s8', '2Dv2.f16'), ('MAD.s8.', 'MAD.f162f32.'),
                     ('%again = inttoptr i64 %wide','%again = inttoptr i64 0')]:
        src.write_text(text.replace(old, new))
        bad = subprocess.run([compiler,src,'-o',out],capture_output=True)
        assert bad.returncode and b'unsupported Cube template state' in bad.stderr, bad.stderr


def check(compiler):
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp)/'mm.ll', Path(tmp)/'mm.elf'
        for level in ['-O0','-O2']:
            src.write_text(IR)
            subprocess.run([compiler,level,src,'-o',out], check=True)
            elf = out.read_bytes()
            assert struct.unpack_from('<I',elf,48)[0] == 0x9a0000
            shoff, = struct.unpack_from('<Q',elf,40)
            base, size = struct.unpack_from('<QQ',elf,shoff+64+24)
            words = struct.unpack_from(f'<{size//4}I',elf,base)
            assert [w>>24 for w in words if w>>24 in (0x6b,0x6c,0xf0,0xc2)] == [
                0x6b,0x6b,0x6c,0x6c,0xf0,0xc2]
            assert all(w in words for w in [0x40a01180,0x40c01180,0x40a00d00,0x40c00d00])
            # The paired 04 references differ at MMAD only, e.g.
            # f0cb290c (FP16) -> f04b290d (BF16) with the same registers.
            src.write_text(bf16_ir(IR))
            subprocess.run([compiler,level,src,'-o',out], check=True)
            expected = bytearray(elf)
            index, = [i for i, w in enumerate(words) if w>>24 == 0xf0]
            struct.pack_into('<I',expected,base+4*index,words[index] ^ 0x00800001)
            assert out.read_bytes() == expected
        src.write_text(bf16_ir(with_state()))
        subprocess.run([compiler,'-O2',src,'-o',out],check=True)
        src.write_text(bf16_ir(IR).replace('MAD.bf162f32.', 'MAD.bf162bf16.'))
        result = subprocess.run([compiler,src,'-o',out],capture_output=True)
        assert result.returncode==1 and b'acc-a5-native:' in result.stderr
        check_structural_state(compiler, src, out)
        check_remainder_bounds(compiler, src, out)
        check_grid(compiler, src, out)
        check_rows(compiler, src, out)
        check_l1_fill(compiler, src, out)
        check_int8(compiler, src, out)
        check_hoist(compiler, src, out)
        state = with_state()
        src.write_text(state)
        subprocess.run([compiler,'-O2',src,'-o',out],check=True)
        # Replay the validated phase transition four times. Compare against
        # an explicitly phased program, including both event IDs and addresses.
        start = state.index('  %old =')
        end = state.index('  ret void')
        body = state[start:end]
        phases, explicit = [], []
        for i in range(4):
            part = body.replace('%', f'%step{i}_').replace(f'%step{i}_a,', '%a,').replace(
                f'%step{i}_b,', '%b,').replace(f'%step{i}_out,', '%out,')
            for event in ('SET.FLAG.IMM', 'WAIT.FLAG.REG'):
                prefix = f'{event}(i64 2, i64 3, i64 '
                part = part.replace(prefix+'0)', prefix+str(i % 2)+')')
            phases.append(part)
            explicit.append(part[part.index('  call void'):].replace(
                f'%step{i}_id', str(i % 2)).replace(
                f'%step{i}_lhs', 'null' if i%2==0 else 'inttoptr (i64 32768 to ptr addrspace(3))').replace(
                f'%step{i}_rhs', 'null' if i%2==0 else 'inttoptr (i64 32768 to ptr addrspace(4))'))
        repeated = state[:start]+''.join(phases)+state[end:]
        dynamic = grid_ir(repeated).replace(
            '  %even = icmp eq i64 %iter, 0',
            '  %low = and i64 %iter, 1\n  %even = icmp eq i64 %low, 0')
        src.write_text(dynamic)
        normalized = src.with_name('dynamic.ll')
        subprocess.run([compiler, '--emit-cube-ir', src, '-o', normalized], check=True)
        text = normalized.read_text()
        assert text.count('call void @llvm.hivm.MAD.') == 8
        assert 'sdiv i32' in text and 'i64 8192 to ptr addrspace(2)' in text
        assert 'select i1' not in text and 'pingPongId' not in text
        for level in ('-O0','-O2'):
            subprocess.run([compiler,level,src,'-o',out],check=True)
            direct = out.read_bytes()
            subprocess.run([compiler,level,normalized,'-o',out],check=True)
            assert direct == out.read_bytes()
        # Odd switch counts depend on a proven zero-based step-one counter.
        src.write_text(grid_ir(state).replace('  %even = icmp eq i64 %iter, 0',
            '  %low = and i64 %iter, 1\n  %even = icmp eq i64 %low, 0'))
        subprocess.run([compiler,'--emit-cube-ir',src,'-o',normalized],check=True)
        dots = [line for line in normalized.read_text().splitlines() if 'call void @llvm.hivm.MAD.' in line]
        assert len(dots)==2 and 'addrspace(3) null' in dots[0] and 'i64 32768' in dots[1]
        src.write_text(src.read_text().replace('add i64 %iter, 1','add i64 %iter, 2'))
        result = subprocess.run([compiler,src,'-o',out], capture_output=True)
        assert result.returncode == 1 and b'unsupported Cube template state' in result.stderr
        expected = IR[:IR.index('  call void')]+''.join(explicit)+state[end:]
        for level in ('-O0', '-O2'):
            src.write_text(expected)
            subprocess.run([compiler,level,src,'-o',out],check=True)
            expected_elf = out.read_bytes()
            src.write_text(repeated)
            subprocess.run([compiler,level,src,'-o',out],check=True)
            assert out.read_bytes() == expected_elf
        src.write_text(repeated.replace('store i32 %step2_next', 'store i32 %step1_next'))
        result = subprocess.run([compiler,'-O2',src,'-o',out],capture_output=True)
        assert result.returncode == 1 and b'unsupported Cube template state' in result.stderr
        for old,new in [('store i8 0','store i8 1'), ('shl i32 %next, 15','shl i32 %next, 14'),
                        ('global i32 1','global i32 0'), ('load i32,','load volatile i32,'),
                        ('i64 68719542273','i64 %wide')]:
            src.write_text(state.replace(old,new))
            result = subprocess.run([compiler,'-O2',src,'-o',out],capture_output=True)
            assert result.returncode == 1 and b"unsupported Cube template state" in result.stderr, result.stderr
        for old,new in [('cube-only','vec-only'), ('i64 512 to','i64 513 to'),
                        ('i64 65537, i64 1','i64 65537, i64 2'),
                        ('WAIT.FLAG.REG(i64 4, i64 3, i64 0','WAIT.FLAG.REG(i64 4, i64 3, i64 1'),
                        ('addrspace(4)','addrspace(6)')]:
            src.write_text(IR.replace(old,new))
            result = subprocess.run([compiler,'-O2',src,'-o',out],capture_output=True)
            assert result.returncode == 1, (new,result.stderr)


if __name__ == '__main__':
    check(sys.argv[1])
