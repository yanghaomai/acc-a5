"""V310 PNOT, masked word arithmetic and guarded interleaved wide conversion."""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

P = '<256 x i1>'
W = '<64 x i32>'
F = '<64 x float>'
D = '<32 x i64>'
UB = 'ptr addrspace(6)'
PP = '{'+P+','+P+'}'
WW = '{'+W+','+W+'}'


def kernel(wide, clamp=None):
    declarations, body = {}, []

    def call(out, ty, name, *args):
        name = '@llvm.hivm.'+name
        declarations[name] = f'declare {ty} {name}('+','.join(t for t,_ in args)+')'
        arguments = ','.join(f'{t} {x}' for t,x in args)
        prefix = f'%{out} = ' if out else ''
        body.append(f'  {prefix}call {ty} {name}({arguments})')

    call('p',P,'pge.b32',('i32',0),('i32',0))
    call('x',W,'vldsx1.v64i32',(UB,'%in'),('i32',0),('i32',0),('i32',0))
    if clamp is None:
        call('zero',P,'vcmps.eq.s.z.v64i32',(W,'%x'),('i32',0),(P,'%p'))
    else:
        mask, offset, upper, lower, target = clamp
        for name, n in [('mask',mask),('target',target)]:
            call(name,W,'vdups.z.v64i32',('i32',n),(P,'%p'),('i32',1))
        call('bits',W,'vand.x.v64i32',(W,'%x'),(W,'%mask'),(P,'%p'))
        for name, op, src, n in [('sum','vadds','bits',offset), ('hi','vmins','sum',upper),
                                 ('lo','vmaxs','hi',lower)]:
            call(name,W,op+'.s.x.v64i32',(W,'%'+src),('i32',n),(P,'%p'))
        call('zero',P,'vcmp.ne.s.z.v64i32',(W,'%lo'),(W,'%target'),(P,'%p'))
    call('nz',P,'pnot.z',(P,'%zero'),(P,'%p'))
    call('a',W,'vabs.x.v64i32',(W,'%x'),(P,'%nz'))
    data = '%a'
    if wide:
        call('ps',PP,'pintlv.b32',(P,'%nz'),(P,'undef'))
        call('xs',WW,'vintlv.v64i32',(W,'%a'),(W,'undef'))
        for i in range(2):
            body.extend([f'  %p{i} = extractvalue {PP} %ps, {i}',
                         f'  %x{i} = extractvalue {WW} %xs, {i}',
                         f'  %f{i} = bitcast {W} %x{i} to {F}'])
            call(f'y{i}',D,'vcvtfi.f322s64.x',(F,f'%f{i}'),(P,f'%p{i}'),('i32',2),('i32',0),('i32',0))
            body.append(f'  %w{i} = bitcast {D} %y{i} to {W}')
        call('ys',WW,'vdintlv.v64i32',(W,'%w0'),(W,'%w1'))
        call('pg',PP,'pdintlv.b32',(P,'%p0'),(P,'%p1'))
        body.extend([f'  %y = extractvalue {WW} %ys, 0',f'  %g = extractvalue {PP} %pg, 0'])
        call('prod',WW,'vmull.v64u32',(W,'%y'),(W,'%a'),(P,'%g'))
        body.append(f'  %hi = extractvalue {WW} %prod, 1')
        call('ge',P,'vcmp.ge.u.z.v64i32',(W,'%hi'),(W,'%a'),(P,'%g'))
        call('diff',W,'vsub.u.x.v64i32',(W,'%hi'),(W,'%a'),(P,'%ge'))
        call('merged',W,'vmov.m.v64i32',(W,'%hi'),(W,'%diff'),(P,'%ge'))
        data = '%merged'
    call('out',W,'vsel.v64i32',(W,'%x'),(W,data),(P,'%zero'))
    call(None,'void','vstsx1.v64i32',(W,'%out'),(UB,'%dst'),('i32',0),('i32',2),('i32',0),(P,'%p'))
    return '''target triple = "hiipu64-hisilicon-cce"
define void @guard() "target-cpu"="dav-c310" "vec-only-kernel" {
  call ptc_simdvf void @run(ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)))
  ret void
}
define internal ptc_simdvf void @run(ptr addrspace(6) %in,ptr addrspace(6) %dst) {
'''+'\n'.join(body+['  ret void','}',*declarations.values()])+'\n'


def carry_loop():
    """Add pairs of word vectors with an explicit carry across high words."""
    pair = '{'+W+','+P+'}'
    state = '<32 x i8>'
    stream = '{'+state+','+UB+'}'
    return f"""target triple = "hiipu64-hisilicon-cce"
%tmp = type {{ [2 x {W}] }}
define void @guard() "target-cpu"="dav-c310" "vec-only-kernel" {{
  call ptc_simdvf void @run({UB} null, {UB} inttoptr (i64 4096 to {UB}))
  ret void
}}
define internal ptc_simdvf void @run({UB} %in, {UB} %dst) {{
entry:
  %n = load i64, {UB} %dst, align 8
  %lo = trunc i64 %n to i32
  %high = lshr i64 %n, 32
  %hi = trunc i64 %high to i32
  %x = call {W} @llvm.hivm.vbr.signed.v64i32(i32 %lo)
  %y = call {W} @llvm.hivm.vbr.signed.v64i32(i32 %hi)
  %all = call {P} @llvm.hivm.pset.b32(i32 0)
  %prefix = call {P} @llvm.hivm.pset.b32(i32 7)
  %mask = call {P} @llvm.hivm.pnot.z({P} %prefix, {P} %all)
  br label %loop
loop:
  %idx = phi i64 [0, %entry], [%next, %loop]
  %a = phi {W} [%x, %entry], [%sum, %loop]
  %b = phi {W} [%y, %entry], [%sumhi, %loop]
  %scratch = alloca %tmp, align 256
  %h = getelementptr i8, ptr %scratch, i64 256
  store {W} %a, ptr %scratch, align 256
  store {W} %b, ptr %h, align 256
  %u = load {W}, ptr %scratch, align 256
  %v = load {W}, ptr %h, align 256
  %ptr = getelementptr i64, {UB} %in, i64 %idx
  %src = call {WW} @llvm.hivm.vldsx2.v64i32({UB} %ptr, i32 0, i32 19, i32 0)
  %s0 = extractvalue {WW} %src, 0
  %s1 = extractvalue {WW} %src, 1
  %t = call {W} @llvm.hivm.vsqz.x.v64i32({W} %s0, {P} %mask, i32 0)
  %low = call {pair} @llvm.hivm.vaddc.v64s32({W} %u, {W} %t, {P} %all)
  %sum = extractvalue {pair} %low, 0
  %carry = extractvalue {pair} %low, 1
  %upper = call {pair} @llvm.hivm.vaddcs.v64s32({W} %v, {W} %s1, {P} %carry, {P} %all)
  %sumhi = extractvalue {pair} %upper, 0
  %next = add i64 %idx, 64
  %more = icmp ult i64 %next, 128
  br i1 %more, label %loop, label %exit
exit:
  %words = call {WW} @llvm.hivm.vintlv.v64i32({W} %sum, {W} %sumhi)
  %lowpart = extractvalue {WW} %words, 0
  %hipart = extractvalue {WW} %words, 1
  %init = call {state} @llvm.hivm.init.vector.align.data()
  %st = call {stream} @llvm.hivm.vstus.post.v64i32({W} %lowpart, {UB} %dst, i32 8, {state} %init)
  %state = extractvalue {stream} %st, 0
  %end = extractvalue {stream} %st, 1
  %tail = call {stream} @llvm.hivm.vstus.post.v64i32({W} %hipart, {UB} %end, i32 0, {state} %state)
  %ts = extractvalue {stream} %tail, 0
  %te = extractvalue {stream} %tail, 1
  call void @llvm.hivm.vstas({state} %ts, {UB} %te, i32 0, i32 0)
  ret void
}}
declare {P} @llvm.hivm.pset.b32(i32)
declare {P} @llvm.hivm.pnot.z({P},{P})
declare {W} @llvm.hivm.vbr.signed.v64i32(i32)
declare {WW} @llvm.hivm.vldsx2.v64i32({UB},i32,i32,i32)
declare {W} @llvm.hivm.vsqz.x.v64i32({W},{P},i32)
declare {pair} @llvm.hivm.vaddc.v64s32({W},{W},{P})
declare {pair} @llvm.hivm.vaddcs.v64s32({W},{W},{P},{P})
declare {WW} @llvm.hivm.vintlv.v64i32({W},{W})
declare {state} @llvm.hivm.init.vector.align.data()
declare {stream} @llvm.hivm.vstus.post.v64i32({W},{UB},i32,{state})
declare void @llvm.hivm.vstas({state},{UB},i32,i32)
"""


def word_probe(mode):
    half, byte = '<128 x i16>', '<256 x i8>'
    decl, body = {}, []

    def call(result, ty, name, *args):
        sig = ','.join(t for t,v in args)
        operands = ','.join(f'{t} {v}' for t,v in args)
        decl[name] = f'declare {ty} @llvm.hivm.{name}({sig})'
        prefix = f'%{result} = ' if result else ''
        body.append(f'{prefix}call {ty} @llvm.hivm.{name}({operands})')

    def store(data, dist, mask, off=0):
        call(None,'void','vstsx1.v64i32',(W,data),(UB,'%dst'),('i32',off),('i32',dist),zero,(P,mask))

    zero = ('i32',0)
    one = ('i32',1)
    call('all',P,'pge.b32',zero,zero)
    call('p',P,'pge.b32',('i32',4),zero)
    call('x',W,'vldsx1.v64i32',(UB,'%src'),zero,zero,zero)
    if mode == 'reduce':
        call('min',W,'vcmin.s.x.v64i32',(W,'%x'),(P,'%all'))
        call('out',W,'vmin.s.x.v64i32',(W,'%x'),(W,'%min'),(P,'%all'))
        call('first',P,'pge.b32',one,zero)
        store('%out',5,'%first')
    elif mode in ('bytes','unpack'):
        if mode == 'unpack':
            call('flags',byte,'vldsx1.v256i8',(UB,'%src'),zero,('i32',20),zero)
        else:
            call('flags',byte,'vdups.z.v256i8',('i8',1),(P,'%all'),one)
        body.append(f'%cast = bitcast {byte} %flags to {W}')
        store('%cast',12,'%p')
    elif mode == 'short':
        call('mul',W,'vmuls.s.x.v64i32',(W,'%x'),('i32',4096),(P,'%p'))
        call('cmp',P,'vcmp.ne.s.z.v64i32',(W,'%mul'),(W,'%x'),(P,'%p'))
        call('v',W,'vsel.v64i32',(W,'%mul'),(W,'%x'),(P,'%cmp'))
        call('masks',PP,'pintlv.b32',(P,'%p'),(P,'%p'))
        call('vals',WW,'vintlv.v64i32',(W,'%v'),(W,'%x'))
        for i in range(2):
            body.extend([f'%p{i} = extractvalue {PP} %masks,{i}',f'%v{i} = extractvalue {WW} %vals,{i}'])
            store(f'%v{i}',2,f'%p{i}',256*i)
    else:
        call('cmp',P,'vcmp.ne.s.z.v64i32',(W,'%x'),(W,'%x'),(P,'%all'))
        for i in range(2):
            call(f'h{i}',half,'vdups.z.v128i16',('i16',i),(P,'%all'),one)
        call('pick',half,'vsel.v128i16',(half,'%h0'),(half,'%h1'),(P,'%cmp'))
        call('ne',P,'vcmp.ne.s.z.v128i16',(half,'%pick'),(half,'%h1'),(P,'%all'))
        call('out',W,'vsel.v64i32',(W,'%x'),(W,'%x'),(P,'%ne'))
        store('%out',2,'%all')
    return '\n'.join(['target triple = "hiipu64-hisilicon-cce"',
        'define void @probe() "target-cpu"="dav-c310" "vec-only-kernel" {',
        f'call ptc_simdvf void @run({UB} null,{UB} inttoptr (i64 256 to {UB}))', 'ret void', '}',
        f'define internal ptc_simdvf void @run({UB} %src,{UB} %dst) {{', *body, 'ret void', '}',
        *decl.values(),''])


def check_word_probes(run):
    # 04 disassembly for the signed reduction and the unpacked i16
    # mask sequence uses VCMIN.s32, VSEL.b16 and VCMP.NE.s16.
    reduce = word_probe('reduce')
    rw = run(reduce)
    assert any(w & 0xc00fe3ff == 0x800002f4 for w in rw)
    assert any(w & 0xc00c03ff == 0x80080283 for w in rw)  # signed word VMIN
    assert any(w & 0xc000007f == 0x40000016 for w in rw)  # scalar result
    run(reduce.replace(f'{P} %first)',f'{P} %p)'), b'wrong store predicate')
    run(reduce.replace('vmin.s.x.', 'vadd.s.x.'), b'inactive binary operand')
    run(reduce.replace(f'%x,{P} %all', f'%x,{P} %p', 1), b'reduction requires a full vector')
    run(reduce.replace(f'i32 5,i32 0,{P} %first',f'i32 2,i32 0,{P} %all'), b'inactive lanes')
    half = word_probe('half')
    hw = run(half)
    assert any(w & 0xc00c03ff == 0x800000d2 for w in hw)
    assert any(w & 0xf00c03ff == 0x80040181 for w in hw)
    run(half.replace(f'%h1,{P} %all',f'%h1,{P} %p'), b'invalid unpacked half comparison')
    # The cast is an alias of the low byte, never a fully defined i32.
    byte = word_probe('bytes')
    assert any(w & 0xc000007f == 0x40000032 for w in run(byte))
    run(byte.replace('i32 12','i32 2'), b'inactive conversion part')
    run(byte.replace(f'{W} %cast,', f'{W} %x,'), b'expected low-byte word store')
    run(byte.replace(f'i8 1,{P} %all', f'i8 1,{P} %p').replace(f'i32 12,i32 0,{P} %p',
                f'i32 12,i32 0,{P} %all'), b'store reads inactive lanes')
    unpack = word_probe('unpack')
    uw = run(unpack)
    assert any(w & 0xc00007df == 0x00000518 for w in uw)  # DIST_UNPACK4_B8
    assert any(w & 0xc000007f == 0x40000032 for w in uw)
    run(unpack.replace('i32 20,i32 0)', 'i32 0,i32 0)'), b'expected B32-predicated bytes')
    run(unpack.replace(f'i32 12,i32 0,{P}',f'i32 7,i32 0,{P}'), b'inactive conversion part')
    short = word_probe('short')
    sw = run(short)
    assert any(w & 0xc00003ff == 0x800002c8 for w in sw)
    # The high half of PINTLV(VL4, VL4) cannot store any words.
    assert sum(w & 0xc000007f == 0x4000000a for w in sw) == 1
    run(short.replace(f'%p,{P} %p)', f'%p,{P} %all)'), b'expected full interleave mask')
    run(short.replace(f'{P} %p0)',f'{P} %all)'), b'inactive lanes')
    # Low interleaved store consumes eight words, and its disabled
    # partner is still subject to static UB alignment and range checks.
    assert 0xc000110d in sw  # SMOVI S64, 8
    assert any(w & 0xc00fffff == 0x800c0150 for w in sw)  # PLT.b32
    run(short.replace('i64 256 to', 'i64 253696 to'), b'access exceeds UB')
    run(short.replace('i32 256,i32 2', 'i32 258,i32 2'), b'invalid UB displacement')


def check(compiler):
    with TemporaryDirectory() as folder:
        src, elf = Path(folder)/'k.ll',Path(folder)/'k.elf'
        def run(text, reject=False):
            src.write_text(text)
            r = subprocess.run([compiler,level,src,'-o',elf],capture_output=True)
            if reject:
                assert r.returncode==1 and (b'VF SSA:' if reject is True else reject) in r.stderr, r.stderr
                return
            assert r.returncode==0,r.stderr
            data = elf.read_bytes()
            table, = struct.unpack_from('<Q',data,40)
            base,length = struct.unpack_from('<QQ',data,table+88)
            return [w for w, in struct.iter_unpack('<I',data[base:base+length])]

        for level in ('-O0','-O2'):
            check_word_probes(run)
            for params, safe in [
                ((127,-19,3,0,0), True), ((32767,-25,1,0,0), True),
                ((2147483647,1,1,0,0), False), ((-1,-5,1,0,0), False),
                ((127,-2147483648,1,0,0), False), ((127,-1,0,0,0), False),
                ((127,-1,5,1,0), False), ((127,-1,1,0,1), False),
            ]:
                words = run(kernel(False, params))
                folded = safe and level == '-O2'
                assert any(w & 0xf00003ff == 0x800002a3 for w in words) == folded, params
                _, _, cap, lower, target = params
                positive = cap > 0 and lower == target == 0 and level == '-O2'
                assert any(w & 0xf00c03ff == 0x80040281 for w in words) != positive, params
                assert any(w & 0xf00c03ff == 0x80040283 for w in words) == (positive and not folded), params
                assert any(w & 0xc00003ff == 0x800002a8 for w in words) != folded, params
            # A prefix compare must retain its zeroing predicate. Use a VSEL
            # and a matching short store so no consumer requests inactive lanes.
            source = kernel(False, (127,-19,3,0,0))
            if level == '-O2':
                for cap, offset, expected in [(3,-19,True), (15,2,True), (0,1,False), (-5,4,False)]:
                    source_ir = kernel(False, (127,offset,cap,0,0))
                    swapped = source_ir.replace(f'{W} %lo,{W} %target', f'{W} %target,{W} %lo')
                    swapped = swapped.replace(f'{W} %x,{W} %mask', f'{W} %mask,{W} %x')
                    reverse = swapped.replace(f'vmins.s.x.v64i32({W} %sum,i32 {cap},',
                                              f'vmaxs.s.x.v64i32({W} %sum,i32 0,').replace(
                                              f'vmaxs.s.x.v64i32({W} %hi,i32 0,',
                                              f'vmins.s.x.v64i32({W} %hi,i32 {cap},')
                    assert reverse != swapped != source_ir
                    for variant in (swapped, reverse):
                        words = run(variant)
                        assert any(w & 0xf00003ff == 0x800002a3 for w in words) == expected
                        if expected:
                            # Reversing VAND exchanges only its vn/vm fields.
                            def exchange(w):
                                if w & 0xc00c03ff != 0x80000150:
                                    return w
                                change = ((w >> 20) ^ (w >> 13)) & 31
                                return w ^ (change << 20) ^ (change << 13)
                            assert [exchange(w) for w in words] == run(source_ir)
            prefix = source[:source.index('  %nz =')].replace('  %x =',
                '  %part = call <256 x i1> @llvm.hivm.pge.b32(i32 12,i32 0)\n  %x =')
            a, b = prefix.split('  %hi =')
            prefix = a+'  %hi ='+b.replace('%p)', '%part)')
            tail = source[source.index('  %out ='):].replace('%a,','%x,').replace('%p)', '%part)')
            short = run(prefix+tail)
            assert any(w & 0xf00c03ff == 0x80040283 for w in short) == (level == '-O2')
            assert any(w & 0xc00003ff == 0x800002a8 for w in short)
            loop = carry_loop()
            encoded = run(loop)
            for code, mask in ((0x80000179,0xc00fe3ff), (0x80000010,0xc00c007f), (0x80000012,0xc00c007f)):
                assert sum(w & mask == code for w in encoded)==2
            for j,w in enumerate(encoded):
                if w & 0xc00c007f == 0x80000010:
                    assert encoded[j+1] & 0xc00c007f == 0x80000012
                    assert w & 0x380 == encoded[j+1] & 0x380
            run(loop.replace('ptr %scratch, i64 256','ptr %scratch, i64 128'), b'invalid VF private offset')
            run(loop.replace('store '+W+' %b','store volatile '+W+' %b'), b'invalid VF private store')
            run(loop.replace(f'  store {W} %b, ptr %h, align 256\n',''), b'invalid VF private load')
            run(loop.replace('%high = lshr i64 %n, 32','%high = lshr i64 %n, 31'), True)
            run(loop.replace('%mask, i32 0','%mask, i32 1'), True)
            run(loop.replace('%carry, '+P+' %all','%all, '+P+' %all'), True)
            run(loop.replace('%lowpart, '+UB+' %dst','%hipart, '+UB+' %dst'), True)
            run(loop.replace('%end, i32 0','%end, i32 8'), True)
            simple, wide = kernel(False), kernel(True)
            # Two full masks remain full after interleaving. Reject short prefixes.
            interleave = simple.replace('  %x =', f"""  %both = call {PP} @llvm.hivm.pintlv.b32({P} %p,{P} %p)
  %left = extractvalue {PP} %both, 0
  %right = extractvalue {PP} %both, 1
  %x =""").replace(f'%x,i32 0,{P} %p', f'%x,i32 0,{P} %left').replace(
                f'i32 2,i32 0,{P} %p)', f'i32 2,i32 0,{P} %right)')
            interleave += f'declare {PP} @llvm.hivm.pintlv.b32({P},{P})\n'
            assert run(interleave)==run(simple)
            run(interleave.replace('pge.b32(i32 0,','pge.b32(i32 7,'), b'expected full interleave mask')
            # 04 mixed15.asm at 0x2c34 uses PNOT P3,P2,P1.
            assert 0x86200455 in run(simple)
            words = run(wide)
            assert sum(w & 0xc00be273 == 0x8008e010 for w in words)==2
            assert sum(w & 0xc00c03ff == 0x80000246 for w in words)==1
            run(simple.replace('pge.b32','pge.b16'),True)
            run(simple.replace('%out,ptr','%a,ptr'),True)
            run(simple.replace('%a,'+P+' %zero','%a,'+P+' %nz'),True)
            run(wide.replace('%f1,'+P+' %p1','%f1,'+P+' %p0'),True)
            run(wide.replace('%w0,'+W+' %w1','%w1,'+W+' %w0'),True)
            run(wide.replace('%diff,'+P+' %ge','%diff,'+P+' %g'),True)


if __name__ == '__main__':
    check(sys.argv[1])
