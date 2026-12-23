"""Signed word division by an exactly representable reciprocal power of two."""
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile


def probe(divisor=32, escape=False, mutation=None, schedule=None):
    word, real, wide = '<64 x i32>', '<64 x float>', '<32 x i64>'
    pred, ub = '<256 x i1>', 'ptr addrspace(6)'
    wp, pp = '{'+word+','+word+'}', '{'+pred+','+pred+'}'
    types = {'%src':ub, '%dst':ub}
    decls, body = {}, []

    def arg(x):
        if isinstance(x,int):
            return 'i32', str(x)
        if isinstance(x,str) and x.startswith('%'):
            return types[x], x
        return x

    def emit(t, expr):
        name = f'%op{len(body)}'
        types[name] = t
        body.append(('' if t=='void' else name+' = ')+expr)
        return name

    def call(op,t,*values):
        args = [arg(v) for v in values]
        name = '@llvm.hivm.'+op
        operands = ', '.join(f'{ty} {v}' for ty,v in args)
        sig = ', '.join(ty for ty,v in args)
        attr = '' if op.startswith(('vld','vst')) else ' nounwind readnone'
        decls[op] = f'declare {t} {name}({sig}){attr}'
        return emit(t,f'call {t} {name}({operands})')

    def extract(t,pair,idx):
        return emit(t,f'extractvalue {types[pair]} {pair}, {idx}')

    def bits(t,v):
        return emit(t,f'bitcast {types[v]} {v} to {t}')

    def dup(n,p):
        return call('vdups.z.v64i32',word,n,p,1)

    def mulhi(x,y,p):
        return extract(word,call('vmull.v64u32',wp,x,y,p),1)

    def inc(v,p):
        plus = call('vadds.u.x.v64i32',word,v,1,p)
        return call('vmov.m.v64i32',word,v,plus,p)

    p = call('pge.b32',pred,0,0)
    d = dup(divisor,p)
    x = call('vldsx1.v64i32',word,'%src',0,0,0)
    unit = call('vdups.z.v64f32',real,('float','1.0'),p,1)
    zero = call('vcmps.eq.s.z.v64i32',pred,d,0,p)
    high, low = dup(2147483647,p), dup(-2147483648,p)
    lt = call('vcmps.lt.s.z.v64i32',pred,x,0,zero)
    saturated = call('vsel.v64i32',word,low,high,lt)
    active = call('pnot.z',pred,zero,p)
    a = call('vabs.x.v64i32',word,x,active)
    b = call('vabs.x.v64i32',word,d,active)
    sign = call('vxor.x.v64i32',word,x,d,active)
    pos = call('vcmps.ge.s.z.v64i32',pred,sign,0,active)
    bf = call('vcvtif.s322f32.x',real,b,active,0)
    recip = call('vdiv.s.x.v64f32',real,unit,bf,active)
    adjusted = call('vadds.u.x.v64i32',word,bits(word,recip),268435454,active)
    pg = call('pintlv.b32',pp,active,(pred,'undef'))
    p0, p1 = (extract(pred,pg,i) for i in range(2))
    pair = call('vintlv.v64i32',wp,adjusted,(word,'undef'))
    left, right = (extract(word,pair,i) for i in range(2))
    if mutation == 'swap_lanes':
        left, right = right, left
    lo = call('vcvtfi.f322s64.x',wide,bits(real,left),p0,2,0,0)
    hi = call('vcvtfi.f322s64.x',wide,bits(real,right),p1,2,0,0)
    data = call('vdintlv.v64i32',wp,bits(word,lo),bits(word,hi))
    packed = extract(word,data,0)
    full = extract(pred,call('pdintlv.b32',pp,p0,p1),0)
    zeros = dup(0,full)
    bad = call('vcmps.lt.s.z.v64f32',pred,bits(real,adjusted),('float','0.0'),full)
    r = call('vsel.v64i32',word,zeros,packed,bad)
    product = call('vmul.u.x.v64i32',word,r,b,full)
    error = call('vneg.x.v64i32',word,product,full)
    improved = call('vadd.u.x.v64i32',word,r,mulhi(r,error,full),full)
    q = mulhi(a,improved,full)
    qd = call('vmul.u.x.v64i32',word,q,b,full)
    rem = call('vsub.u.x.v64i32',word,a,qd,full)
    ge = call('vcmp.ge.u.z.v64i32',pred,rem,b,full)
    sub = call('vsub.u.x.v64i32',word,rem,b,ge)
    corrected = call('vmov.m.v64i32',word,rem,sub,ge)
    q1 = inc(q,ge)
    ge2 = call('vcmp.ge.u.z.v64i32',pred,
               rem if mutation == 'old_remainder' else corrected,b,full)
    q2 = inc(q if mutation == 'old_quotient' else q1,
             ge if mutation == 'old_mask' else ge2)
    neg = call('vneg.x.v64i32',word,q2,full)
    signed = call('vsel.v64i32',word,q2,neg,
                  full if mutation == 'ignore_sign' else pos)
    result = call('vsel.v64i32',word,saturated,signed,zero)
    call('vstsx1.v64i32','void',result,'%dst',0,2,0,p)
    if escape:
        call('vstsx1.v64i32','void',high,'%dst',256,2,0,p)
    if schedule is not None:
        # Random topological orders of pure instructions, with the load
        # and store kept fixed. No original adjacency is guaranteed.
        rng = random.Random(schedule)
        pending = {line.split()[0]: line for line in body[3:-1]}
        ordered = []
        while pending:
            ready = [name for name, line in pending.items()
                     if not set(pending).intersection(re.findall(r'%op\d+', line.split('=', 1)[1]))]
            ordered.append(pending.pop(rng.choice(ready)))
        body[3:-1] = ordered
    return '\n'.join(['target triple = "hiipu64-hisilicon-cce"',
        'define void @probe() "target-cpu"="dav-c310" "vec-only-kernel" {',
        f'call ptc_simdvf void @vf({ub} null,{ub} inttoptr (i64 256 to {ub}))',
        'ret void', '}', f'define internal ptc_simdvf void @vf({ub} %src,{ub} %dst) {{',
        *body, 'ret void', '}', *decls.values(), ''])


def math_check():
    rng = random.Random(981)
    for k in range(1,10):
        d = 1 << k
        bits, = struct.unpack('<I',struct.pack('<f',1/d))
        r, = struct.unpack('<f',struct.pack('<I',bits+268435454))
        assert r == ((1<<32)-512)//d
        r = int(r)
        refined = r + ((r*((-r*d)&0xffffffff)) >> 32)
        assert refined == (1<<(32-k))-1
        inputs = [-2**31,-2**31+1,-d-1,-d,-d+1,-1,0,1,d-1,d,d+1,2**31-1]
        inputs.extend(rng.randrange(-2**31,2**31) for _ in range(1024))
        for x in inputs:
            a = abs(x)
            estimate = (a*refined)>>32
            remainder = a-estimate*d
            assert 0<=remainder<2*d
            corrected = estimate+(remainder>=d)
            assert corrected == a>>k
            assert (-corrected if x<0 else corrected) == int(x/d)


def run(compiler):
    math_check()
    with tempfile.TemporaryDirectory() as folder:
        src = Path(folder)/'test.ll'
        out = src.with_suffix('.elf')

        def compile_ir(text,level='-O2',reject=None):
            src.write_text(text)
            out.unlink(missing_ok=True)
            r = subprocess.run([compiler,level,src,'-o',out],capture_output=True)
            if reject:
                assert r.returncode and reject in r.stderr and not out.exists(),r
                return
            assert r.returncode==0,r.stderr
            data = out.read_bytes()
            table, = struct.unpack_from('<Q',data,40)
            base,size = struct.unpack_from('<QQ',data,table+88)
            return [w for w, in struct.iter_unpack('<I',data[base:base+size])]

        def original(text,level='-O2'):
            words = compile_ir(text,level)
            assert any(w & 0xc00c007f == 0x8004005b for w in words)
            assert sum(w & 0xc00c03ff == 0x80000246 for w in words)==2
            assert not any(w & 0xc00803ff == 0x80080240 for w in words)

        for k in range(1,10):
            words = compile_ir(probe(1<<k))
            shuffled = probe(1<<k, schedule=k).replace('%op', '%value').replace('@vf(', '@helper(')
            assert shuffled != probe(1<<k).replace('%op', '%value').replace('@vf(', '@helper(')
            assert compile_ir(shuffled) == words
            assert [(w>>13)&63 for w in words if w & 0xc00803ff == 0x80080240] == [k]
            assert any(w & 0xc00fe3ff == 0x80080289 for w in words)  # VABS.s32
            assert any(w & 0xf00003ff == 0x800002a4 for w in words)  # VCMPS.GE.s32
            assert any(w & 0xc00c03ff == 0x80080201 for w in words)  # VSUB.u32
            assert any(w & 0xc00c03ff == 0x80000152 for w in words)  # VSEL.b32
            assert not any(w & 0xc00c007f == 0x8004005b for w in words)

        ir = probe()
        original(ir,'-O0')
        for d in (0,1,-32,3,1024,2147483647,-2147483648):
            original(probe(d))
        original(probe(escape=True))
        compile_ir(probe(mutation='swap_lanes'),
                   reject=b'VF SSA: invalid widening conversion')
        for mutation in ('old_remainder','old_quotient','old_mask','ignore_sign'):
            original(probe(mutation=mutation))
        original(ir+'declare i32 @llvm.hivm.vshrs.u.x.v64i32(i32)\n')
        original(ir.replace('268435454','268435455'))
        original(ir.replace('float 1.0','float 2.0'))
        original(ir.replace('i32 2147483647','i32 0'))
        original(ir.replace(' nounwind readnone',''))
        original(ir.replace('i32 1, <256 x i1>', 'i32 2, <256 x i1>',1))
        compile_ir(ir.replace('i32 2, i32 0, i32 0)', 'i32 3, i32 0, i32 0)',1),reject=b'VF SSA:')
        compile_ir(ir.replace('pge.b32(i32 0,','pge.b32(i32 7,'),reject=b'VF SSA:')


if __name__ == '__main__':
    run(sys.argv[1])
