"""Validate internal CANN PHIs and banked AS11 counters independently of kernel ABI."""
from pathlib import Path
import subprocess
import sys
import tempfile


def entry(side, body, decls=''):
    return f'''target triple = "hiipu64-hisilicon-cce"
define void @tile_mix_{side}(i32 %k) "target-cpu"="dav-c310" {{
entry:
{body}
  ret void
}}
{decls}
'''


FORK = '''  %cond = icmp ult i32 %k, 4
  br i1 %cond, label %left, label %right
left:
  br label %join
right:
  br label %join
join:
'''
CUBE = entry('aic', FORK + '''  %src = phi ptr addrspace(2) [ null, %left ], [ inttoptr (i64 516096 to ptr addrspace(2)), %right ]
  call void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.bf16(ptr addrspace(3) null, ptr addrspace(2) %src, i64 4415226380288, i64 262148, i64 1)''',
             'declare void @llvm.hivm.LOAD.L1.TO.L0A.2Dv2.bf16(ptr addrspace(3), ptr addrspace(2), i64, i64, i64)')
COPY = entry('aiv', FORK + '''  %dst = phi ptr addrspace(6) [ inttoptr (i64 253824 to ptr addrspace(6)), %left ], [ inttoptr (i64 256 to ptr addrspace(6)), %right ]
  %flag = phi i1 [ true, %left ], [ false, %right ]
  br i1 %flag, label %copy, label %exit
copy:
  call void @llvm.hivm.MOV.UB.TO.UB.v310(ptr addrspace(6) %dst, ptr addrspace(6) null, i64 262145)
  br label %exit
exit:''', 'declare void @llvm.hivm.MOV.UB.TO.UB.v310(ptr addrspace(6), ptr addrspace(6), i64)')
COUNTER = entry('aiv', '''  %id = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %bank = shl i64 %id, 10
  %index = or disjoint i64 %bank, 8
  %p = inttoptr i64 %index to ptr addrspace(11)
  %x = load i32, ptr addrspace(11) %p, align 4
  %y = add i32 %x, 1
  store volatile i32 %y, ptr addrspace(11) %p, align 4''',
                'declare i64 @llvm.hivm.GET.SUBBLOCKID()')
VF = entry('aiv', FORK + '''  %x = phi ptr addrspace(6) [ null, %left ], [ inttoptr (i64 256 to ptr addrspace(6)), %right ]
  %y = phi ptr addrspace(6) [ inttoptr (i64 768 to ptr addrspace(6)), %right ], [ inttoptr (i64 512 to ptr addrspace(6)), %left ]
  call ptc_simdvf void @copy(ptr addrspace(6) %x, ptr addrspace(6) %y)''',
           '''define internal ptc_simdvf void @copy(ptr addrspace(6) %src, ptr addrspace(6) %dst) {
  %x = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %src, i32 0, i32 0, i32 0)
  %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %x, ptr addrspace(6) %dst, i32 0, i32 2, i32 0, <256 x i1> %p)
  ret void
}
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
''')


def scaled_l1(mask=7, stride=51200, start=155648, src=0, length=10240, rows=1, gap=0):
    desc = (rows<<4) | ((length//32)<<16) | (gap<<48)
    return entry('aiv', f'''  %id = zext i32 %k to i64
  %masked = and i64 %id, {mask}
  %offset = mul i64 %masked, {stride}
  %dst = getelementptr i8, ptr addrspace(2) inttoptr (i64 {start} to ptr addrspace(2)), i64 %offset
  call void @llvm.hivm.MOV.UB.TO.L1.v310(ptr addrspace(2) %dst, ptr addrspace(6) inttoptr (i64 {src} to ptr addrspace(6)), i64 {desc})''',
           'declare void @llvm.hivm.MOV.UB.TO.L1.v310(ptr addrspace(2), ptr addrspace(6), i64)')


def check_mixed_phis(compiler):
    with tempfile.TemporaryDirectory() as temp:
        a, b, out = [Path(temp)/p for p in ('cube.ll', 'vector.ll', 'tile.elf')]

        def check(vector, cube=CUBE, error=None):
            a.write_text(cube)
            b.write_text(vector)
            images = []
            for level in ('-O0', '-O2'):
                out.unlink(missing_ok=True)
                r = subprocess.run([compiler, level, '--mixed', a, b, '-o', out],
                                   text=True, capture_output=True)
                if error:
                    assert r.returncode == 1 and error in r.stderr and not out.exists(), r.stderr
                else:
                    assert r.returncode == 0 and out.is_file(), r.stderr
                    images.append(out.read_bytes())
            return images

        # Only a nonzero, block-aligned difference on the dominated
        # edge licenses the dynamic burst count. Check both destinations.
        guarded = entry("aiv", """  %floor = and i32 %k, -256
  %a = sext i32 %k to i64
  %b = sext i32 %floor to i64
  %n = sub i64 %a, %b
  %range = icmp ule i64 %n, 255
  br i1 %range, label %test, label %done
test:
  %zero = icmp eq i32 %k, %floor
  br i1 %zero, label %done, label %alignment
alignment:
  %low = and i32 %k, 7
  %ok = icmp eq i32 %low, 0
  br i1 %ok, label %transfer, label %done
transfer:
  %first = icmp eq i32 %k, 16
  %base = select i1 %first, ptr addrspace(6) inttoptr (i64 4096 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 252928 to ptr addrspace(6))
  %bits = shl i64 %n, 13
  %desc = or i64 %bits, 1
  call void @llvm.hivm.MOV.UB.TO.UB.v310(ptr addrspace(6) %base, ptr addrspace(6) null, i64 %desc)
  br label %done
done:""", 'declare void @llvm.hivm.MOV.UB.TO.UB.v310(ptr addrspace(6), ptr addrspace(6), i64)')
        check(guarded)
        swapped = (guarded.replace('ule i64 %n, 255', 'uge i64 255, %n')
                   .replace('eq i32 %k, %floor','eq i32 %floor, %k')
                   .replace('and i32 %k, 7','and i32 7, %k')
                   .replace('eq i32 %low, 0','eq i32 0, %low'))
        check(swapped)
        inverse = swapped.replace('uge i64', 'ult i64').replace(
            '%range, label %test, label %done', '%range, label %done, label %test')
        check(inverse)
        for bad in (swapped.replace('uge i64', 'ule i64'),
                    swapped.replace('7, %k', '3, %k'),
                    inverse.replace('eq i32 0, %low', 'ne i32 0, %low')):
            check(bad, error='invalid selected UB copy')
        for old,new in [('i64 252928','i64 253024'), ('and i32 %k, 7','and i32 %k, 3'),
                        ('-256','-4'), ('icmp eq i32 %k, %floor','icmp ne i32 %k, %floor'),
                        ('icmp ule i64','icmp uge i64')]:
            check(guarded.replace(old,new),error='invalid selected UB copy')
        check(COPY)
        selected = CUBE.replace(
            '%src = phi ptr addrspace(2) [ null, %left ], [ inttoptr (i64 516096 to ptr addrspace(2)), %right ]',
            '%offset = select i1 %cond, i64 32, i64 516096\n  %src = inttoptr i64 %offset to ptr addrspace(2)')
        assert selected != CUBE
        check(COPY, selected)
        for invalid in (516128, 516095):
            check(COPY, selected.replace('516096', str(invalid)), 'unproven Cube tile')
        check(COPY, selected.replace('262148, i64 1)', '262148, i64 2)'), 'unproven Cube tile')
        strided = entry('aiv', '''  %id = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %offset = shl i64 %id, 10
  %bit = and i64 %id, 1
  %even = icmp eq i64 %bit, 0
  %base = select i1 %even, ptr addrspace(2) null, ptr addrspace(2) inttoptr (i64 516096 to ptr addrspace(2))
  %dst = getelementptr i8, ptr addrspace(2) %base, i64 %offset
  call void @llvm.hivm.MOV.UB.TO.L1.v310(ptr addrspace(2) %dst, ptr addrspace(6) null, i64 9007203551805504)''',
                         '''declare i64 @llvm.hivm.GET.SUBBLOCKID()
declare void @llvm.hivm.MOV.UB.TO.L1.v310(ptr addrspace(2), ptr addrspace(6), i64)''')
        check(strided)
        # Eight shorter bursts at a different subblock stride have the
        # same final byte. The endpoint checks must include every row.
        smaller = (8 << 4) | (16 << 16) | (1 << 32) | (16 << 48)
        variant = strided.replace('9007203551805504', str(smaller)).replace('%id, 10','%id, 9')
        check(variant)
        check(variant.replace('516096','516128'),error='invalid UB to L1 transfer extent')
        check(strided.replace('516096', '516128'), error='invalid UB to L1 transfer extent')
        check(strided.replace('%id, 10', '%id, 11'), error='invalid L1 subblock stride')
        check(strided.replace('GET.SUBBLOCKID', 'GET.BLOCK.IDX'), error='expected checked L1 subblock index')
        check(strided.replace('9007203551805504', '9007203551805505'),
              error='invalid UB to L1 transfer descriptor')
        check(COPY, CUBE.replace('516096', '516128'), 'invalid L1 PHI tile range')
        check(COPY, CUBE.replace('262148', '262149'), 'unproven L1 PHI shape')
        check(COPY.replace('253824', '253856'), error='invalid UB PHI copy')
        check(COPY.replace('256 to', '257 to'), error='unaligned UB PHI')
        check(COPY.replace('true, %left', 'undef, %left'), error='unproven boolean PHI')
        check(COPY, CUBE.replace('(i32 %k)', '(i32 %k, ptr addrspace(6) %arg)'),
              'unsupported kernel parameter')
        right = '[ inttoptr (i64 768 to ptr addrspace(6)), %right ]'
        left = '[ inttoptr (i64 512 to ptr addrspace(6)), %left ]'
        assert check(VF) == check(VF.replace(right+', '+left, left+', '+right))
        check(VF.replace('768 to', '253824 to'), error='exceeds UB')
        # An independently selected destination must be valid for each
        # of the three input banks, including the fallback arm.
        ternary = VF.replace('  %x = phi ptr addrspace(6) [ null, %left ], [ inttoptr (i64 256 to ptr addrspace(6)), %right ]\n','')
        ternary = ternary.replace('  call ptc_simdvf void @copy', '''  %r = urem i32 %k, 3
  %first = icmp eq i32 %r, 0
  %second = icmp eq i32 %r, 1
  %other = select i1 %second, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 1024 to ptr addrspace(6))
  %x = select i1 %first, ptr addrspace(6) null, ptr addrspace(6) %other
  call ptc_simdvf void @copy''')
        check(ternary)
        # Four independent decisions including the outgoing PHI. Only the
        # reached arm of each nested select contributes to an address.
        nested = ternary.replace('  %other =', '  %third = icmp eq i32 %k, 17\n  %tail = select i1 %third, ptr addrspace(6) inttoptr (i64 1280 to ptr addrspace(6)), ptr addrspace(6) inttoptr (i64 1536 to ptr addrspace(6))\n  %other =')
        nested = nested.replace('inttoptr (i64 1024 to ptr addrspace(6))', '%tail')
        check(nested)
        check(nested.replace('1536 to', '253824 to'),error='exceeds UB')
        check(ternary.replace('urem i32','srem i32'))
        check(ternary.replace('%k, 3','%k, 17').replace('%r, 0','%r, 11').replace('%r, 1\n','%r, 7\n'))
        check(ternary.replace('eq i32 %r, 0','sgt i32 %r, 1').replace('eq i32 %r, 1','slt i32 %k, 9'))
        check(ternary.replace('ptr addrspace(6) null, ptr addrspace(6) %other',
                               'ptr addrspace(6) %other, ptr addrspace(6) null'))
        check(ternary.replace('1024 to','253824 to'),error='exceeds UB')
        # Bound the actual last byte of the transfer, including the base.
        check(scaled_l1())
        check(scaled_l1(3,992,1024,128,384))
        check(scaled_l1(15,96,4096,160,32))
        check(scaled_l1().replace('mul i64 %masked, 51200', 'mul i64 51200, %masked'))
        for kw in [dict(src=32*7800),dict(start=155680),dict(start=65),dict(src=33)]:
            check(scaled_l1(**kw),error='invalid UB to L1 transfer extent')
        for kw in [dict(mask=15),dict(stride=51199),dict(stride=1<<62)]:
            check(scaled_l1(**kw),error='expected checked L1')
        check(scaled_l1().replace('mul i64 %masked','mul i64 %id'),error='expected checked L1')
        for kw in [dict(rows=2),dict(gap=1)]:
            check(scaled_l1(**kw),error='invalid UB to L1 transfer descriptor')
        check(COUNTER)
        check(COUNTER.replace('%bank, 8', '%bank, 36'))
        check(COUNTER.replace('i64 %index to', 'i64 %bank to'))
        for vector in (COUNTER.replace('%bank, 8', '%bank, 40'),
                       COUNTER.replace('%bank, 8', '%bank, 6'),
                       COUNTER.replace('%id, 10', '%id, 11'),
                       COUNTER.replace('GET.SUBBLOCKID', 'GET.BLOCK.IDX')):
            check(vector, error='unproven mixed counter address')


if __name__ == '__main__':
    check_mixed_phis(sys.argv[1])
