"""Exercise the packed halves and explicit UB dependency in activation VFs."""
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def module(body, declarations):
    return f"""target triple = "hiipu64-hisilicon-cce"
define void @probe() #0 {{
  call ptc_simdvf void @vf(ptr addrspace(6) null)
  ret void
}}
attributes #0 = {{ "target-cpu"="dav-c310" "vec-only-kernel" }}
define internal ptc_simdvf void @vf(ptr addrspace(6) %x) {{
  %p = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %h = call <256 x i1> @llvm.hivm.pge.b16(i32 0, i32 0)
{body}
  ret void
}}
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
declare <256 x i1> @llvm.hivm.pge.b16(i32, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
{declarations}
"""


def activation(ty, multiply=True):
    half = ty == "half"
    suffix = "f16" if half else "bf16"
    extra = """
  %prod = call <128 x half> @llvm.hivm.vmul.s.x.v128f16(<128 x half> %a, <128 x half> %b, <256 x i1> %p)""" if half and multiply else ""
    body = f"""
  %src = getelementptr {ty}, ptr addrspace(6) %x, i64 64
  %a = call <128 x {ty}> @llvm.hivm.vldsx1.v128{suffix}(ptr addrspace(6) %src, i32 0, i32 14, i32 0)
  %v = call <64 x float> @llvm.hivm.vcvtff.{suffix}2f32.x(<128 x {ty}> %a, <256 x i1> %p, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %v, ptr addrspace(6) %x, i32 256, i32 2, i32 0, <256 x i1> %p)
  %r = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 256, i32 0, i32 0)
  %b = call <128 x {ty}> @llvm.hivm.vcvtff.f322{suffix}.x(<64 x float> %r, <256 x i1> %p, i32 0, i32 0, i32 0){extra}
  %bits = bitcast <128 x {ty}> {"%prod" if extra else "%b"} to <64 x float>
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %bits, ptr addrspace(6) %x, i32 512, i32 7, i32 0, <256 x i1> %p)
"""
    return module(body, f"""
declare <128 x {ty}> @llvm.hivm.vldsx1.v128{suffix}(ptr addrspace(6), i32, i32, i32)
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare <64 x float> @llvm.hivm.vcvtff.{suffix}2f32.x(<128 x {ty}>, <256 x i1>, i32)
declare <128 x {ty}> @llvm.hivm.vcvtff.f322{suffix}.x(<64 x float>, <256 x i1>, i32, i32, i32)
declare <128 x half> @llvm.hivm.vmul.s.x.v128f16(<128 x half>, <128 x half>, <256 x i1>)
""")


def fill(ty):
    suffix, zero = ("f16", "0xH0000") if ty == "half" else ("bf16", "0xR0000")
    return module(f"""
  %dst = getelementptr {ty}, ptr addrspace(6) %x, i64 128
  %z = call <128 x {ty}> @llvm.hivm.vdups.z.v128{suffix}({ty} {zero}, <256 x i1> %h, i32 1)
  call void @llvm.hivm.vstsx1.v128{suffix}(<128 x {ty}> %z, ptr addrspace(6) %dst, i32 0, i32 1, i32 0, <256 x i1> %h)
""", f"""
declare <128 x {ty}> @llvm.hivm.vdups.z.v128{suffix}({ty}, <256 x i1>, i32)
declare void @llvm.hivm.vstsx1.v128{suffix}(<128 x {ty}>, ptr addrspace(6), i32, i32, i32, <256 x i1>)
""")


def phase_fill(ty):
    text = fill(ty).replace('@probe() #0 {', """@probe(i64 %phase) #0 {
  %stable = freeze i64 %phase
  %bit = and i64 %stable, 1
  %even = icmp eq i64 %bit, 0
  %base = select i1 %even, ptr addrspace(6) null, ptr addrspace(6) inttoptr (i64 1024 to ptr addrspace(6))""")
    text = text.replace('@vf(ptr addrspace(6) null)', '@vf(ptr addrspace(6) %base)')
    text = text.replace('%dst = getelementptr', """br label %loop
loop:
  %index = phi i64 [ 0, %0 ], [ %next, %loop ]
  %dst = getelementptr""").replace('%x, i64 128', '%x, i64 %index')
    return text.replace('  ret void\n}\ndeclare', """  %next = add i64 %index, 128
  %more = icmp ult i64 %next, 512
  br i1 %more, label %loop, label %end
end:
  ret void
}
declare""")


def indexed_rows(ir):
    """Two independent BF16 input cursors and a contiguous FP32 output."""
    return (ir.replace('ptr addrspace(6) null)', 'ptr addrspace(6) null, '
                       'ptr addrspace(6) inttoptr (i64 32768 to ptr addrspace(6)), '
                       'ptr addrspace(6) inttoptr (i64 65536 to ptr addrspace(6)))')
            .replace('ptr addrspace(6) %x) {', 'ptr addrspace(6) %x, ptr addrspace(6) %w, '
                     'ptr addrspace(6) %dst) {\nentry:')
            .replace('  %origin = getelementptr i8, ptr addrspace(6) %x, i64 544', """  br label %loop
loop:
  %i = phi i64 [0, %entry], [%next, %loop]
  %input = mul i64 %i, 160
  %weight = mul i64 %i, 8
  %output = mul i64 %i, 256
  %wb = getelementptr i8, ptr addrspace(6) %w, i64 %weight
  %wp = getelementptr bfloat, ptr addrspace(6) %wb, i64 %index
  %op = getelementptr i8, ptr addrspace(6) %dst, i64 %output
  %origin = getelementptr i8, ptr addrspace(6) %x, i64 %input""")
            .replace('v128bf16(ptr addrspace(6) %src, i32 0', 'v128bf16(ptr addrspace(6) %wp, i32 0')
            .replace('%prod, ptr addrspace(6) %x', '%prod, ptr addrspace(6) %op')
            .replace('  ret void\n}\ndeclare', """  %next = add i64 %i, 1
  %more = icmp ult i64 %next, 80
  br i1 %more, label %loop, label %exit
exit:
  ret void
}
declare"""))


def expanded_rows(image):
    # Expand the actual VLOOP stream. One setup for each cursor, with
    # S84 advanced by 128+32 bytes and S85 by 8 bytes between rows.
    offset = image.index(struct.pack('<I', 0x01a00019))
    end = image.index(struct.pack('<I', 0xc0000017), offset)
    assert end-offset < 256
    words = [w for w, in struct.iter_unpack('<I', image[offset:end])]
    output = []
    i = 0
    while i < len(words):
        if words[i] & 0xc000001f == 0xc000001e:
            assert words[i] >> 23 & 127 == 64
            span = (words[i] >> 10) & 8191
            count = (output.pop() >> 9) & 65535
            output += words[i+1:i+1+span] * count
            i += span+1
        else:
            output.append(words[i])
            i += 1
    return output


with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "act.ll"
    out = src.with_suffix(".elf")

    def compile_case(ir, error=None):
        src.write_text(ir)
        out.unlink(missing_ok=True)
        run = subprocess.run([sys.argv[1], level, src, "-o", out], capture_output=True)
        if error:
            assert run.returncode == 1 and error in run.stderr and not out.exists(), run
        else:
            assert run.returncode == 0, run.stderr
            return out.read_bytes()

    for level in ("-O0", "-O2"):
        for ty in ("half", "bfloat"):
            compile_case(fill(ty))
            loop = phase_fill(ty)
            compile_case(loop)
            compile_case(loop.replace("%index, 128", "%index, 0"), b"excessive VF loop")
            compile_case(loop.replace("1024 to ptr", "253696 to ptr"), b"exceeds UB")
            ir = activation(ty)
            assert compile_case(ir).count(bytes.fromhex("58 00 00 c0")) == 1
            unpack = activation(ty, multiply=False).replace("%x, i64 64", "%x, i64 1")
            broadcast = unpack.replace("i32 14, i32 0)", "i32 2, i32 0)")
            compile_case(broadcast)
            compile_case(unpack, b"invalid UB displacement")
            compile_case(ir.replace("512, i32 7", "512, i32 2"), b"inactive conversion part")
            compile_case(ir.replace("256, i32 0, i32 0)", "288, i32 0, i32 0)"),
                         b"unordered overlap after store")
            compile_case(ir.replace("%p, i32 0, i32 0, i32 0)", "%p, i32 0, i32 0, i32 1)"),
                         b"inactive conversion part")

        subblock = module("""
  %base = getelementptr i32, ptr addrspace(6) %x, i64 %first
  %lane = getelementptr i32, ptr addrspace(6) %base, i64 31
  %v = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %lane, i32 0, i32 3, i32 0)
  %q = call <256 x i1> @llvm.hivm.vcmps.eq.s.z.v64i32(<64 x i32> %v, i32 0, <256 x i1> %p)
  %r = call <256 x i1> @llvm.hivm.vcmps.lt.s.z.v64i32(<64 x i32> %v, i32 1, <256 x i1> %q)
  %y = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %v, <64 x i32> %v, <256 x i1> %r)
  %bits = bitcast <64 x i32> %y to <64 x float>
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %bits, ptr addrspace(6) %x, i32 0, i32 2, i32 0, <256 x i1> %p)
""", """
declare i64 @llvm.hivm.GET.SUBBLOCKID()
declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)
declare <256 x i1> @llvm.hivm.vcmps.eq.s.z.v64i32(<64 x i32>, i32, <256 x i1>)
declare <256 x i1> @llvm.hivm.vcmps.lt.s.z.v64i32(<64 x i32>, i32, <256 x i1>)
declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)
""").replace('  call ptc_simdvf void @vf(', '''  %id = call i64 @llvm.hivm.GET.SUBBLOCKID()
  %first = shl i64 %id, 5
  call ptc_simdvf void @vf(i64 %first, ''').replace('void @vf(ptr', 'void @vf(i64 %first, ptr')
        image = compile_case(subblock)
        words = [w for w, in struct.iter_unpack('<I', image)]
        pos, = (i for i,w in enumerate(words) if w & 0xc003ffff == 0xc000204b)
        scratch = (words[pos] >> 25) & 31
        assert words[pos+1] == 0xc0000040 | scratch << 25 | (64+2*scratch) << 18 | 124 << 10
        assert words[pos+2] & 0xc007ffff == 0x10 | (32+scratch) << 11 | 3 << 6
        compile_case(subblock.replace('%id, 5', '%id, 6'))
        compile_case(subblock.replace('%id, 5', '%id, 4').replace('%base, i64 31', '%base, i64 11'))
        compile_case(subblock.replace('GET.SUBBLOCKID','GET.BLOCK.IDX'), b'unbounded subblock index')
        compile_case(subblock.replace('%id, 5', '%id, 16'), b'unbounded subblock index')
        compile_case(subblock.replace('%base, i64 31', '%base, i64 32'), b'invalid subblock lane')
        compile_case(subblock.replace('ptr addrspace(6) null',
                                      'ptr addrspace(6) inttoptr (i64 253824 to ptr addrspace(6))'),
                     b'subblock broadcast exceeds UB')

        indexed = module("""
  %origin = getelementptr i8, ptr addrspace(6) %x, i64 544
  %src = getelementptr bfloat, ptr addrspace(6) %origin, i64 %index
  %init = call <32 x i8> @llvm.hivm.vldas(ptr addrspace(6) %src)
  %stream = call {<128 x bfloat>, <32 x i8>, ptr addrspace(6)} @llvm.hivm.vldus.post.v128bf16(ptr addrspace(6) %src, <32 x i8> %init, i32 0)
  %a = extractvalue {<128 x bfloat>, <32 x i8>, ptr addrspace(6)} %stream, 0
  %pair = call {<128 x bfloat>, <128 x bfloat>} @llvm.hivm.vintlv.v128bf16(<128 x bfloat> %a, <128 x bfloat> %a)
  %y = extractvalue {<128 x bfloat>, <128 x bfloat>} %pair, 0
  %b = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %src, i32 0, i32 2, i32 0)
  %yf = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %y, <256 x i1> %p, i32 0)
  %bf = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %b, <256 x i1> %p, i32 0)
  %prod = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %yf, <64 x float> %bf, <256 x i1> %p)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %prod, ptr addrspace(6) %x, i32 0, i32 2, i32 0, <256 x i1> %p)
""", """
declare <32 x i8> @llvm.hivm.vldas(ptr addrspace(6))
declare {<128 x bfloat>, <32 x i8>, ptr addrspace(6)} @llvm.hivm.vldus.post.v128bf16(ptr addrspace(6), <32 x i8>, i32)
declare {<128 x bfloat>, <128 x bfloat>} @llvm.hivm.vintlv.v128bf16(<128 x bfloat>, <128 x bfloat>)
declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)
declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)
declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
""").replace('@probe()', '@probe(i32 %n)').replace('  call ptc_simdvf void @vf(', """  %ok = icmp ult i32 %n, 4
  br i1 %ok, label %body, label %end
body:
  %index = zext i32 %n to i64
  call ptc_simdvf void @vf(i64 %index, """).replace('void @vf(ptr', 'void @vf(i64 %index, ptr').replace(
            '  ret void', '  br label %end\nend:\n  ret void', 1)
        image = compile_case(indexed)
        assert struct.pack('<I', 0x01a00019) in image  # VLDAS ULD0, [S84]
        compile_case(indexed.replace('icmp ult', 'icmp slt'), b'unbounded BF16 lane')
        compile_case(indexed.replace('label %body, label %end', 'label %end, label %body'), b'unbounded BF16 lane')
        compile_case(indexed.replace('i64 544', 'i64 253690'))
        compile_case(indexed.replace('i64 544', 'i64 253692'), b'indexed BF16 access exceeds UB')
        compile_case(indexed.replace('i32 2, i32 0)', 'i32 14, i32 0)'), b'invalid indexed BF16 broadcast')

        rows = indexed_rows(indexed)
        expanded = expanded_rows(compile_case(rows))
        # Check cursor updates in order, including the prefix and epilogue.
        events = [w for w in expanded if w in (0x01a00019, 0xe9a08040, 0xeba82040)
                  or w & 0xc1ffffff == 0x01a2003a]
        loads = [0x01a00019, events[1]]
        assert events[1] & 0xc1ffffff == 0x01a2003a
        assert events == loads + ([0xe9a08040] + loads + [0xeba82040])*79
        # The explicit form needs multi-PB mode.
        for step in ((64, 416) if level=="-O2" else ()):
            # A backwards cursor or gap >255 selects explicit addressing.
            fallback = compile_case(rows.replace('mul i64 %i, 160', f'mul i64 %i, {step}'))
            assert fallback.count(struct.pack('<I',0x01a00019)) == 80
        compile_case(rows.replace('ptr addrspace(6) null,', 'ptr addrspace(6) inttoptr (i64 241088 to ptr addrspace(6)),'),
                     b'indexed BF16 access exceeds UB')
        compile_case(rows.replace('i64 65536 to', 'i64 0 to'), b'unordered indexed BF16 access')

        # DIST_UNPACK4_B8 defines one signed byte per 32-bit lane.
        signed = module("""
  %a = call <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6) %x,i32 0,i32 20,i32 0)
  %b = call <128 x half> @llvm.hivm.vcvtif.s82f16.x(<256 x i8> %a,<256 x i1> %p,i32 0)
  %c = call <64 x float> @llvm.hivm.vcvtff.f162f32.x(<128 x half> %b,<256 x i1> %p,i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %c,ptr addrspace(6) %x,i32 256,i32 2,i32 0,<256 x i1> %p)
""", """
declare <256 x i8> @llvm.hivm.vldsx1.v256i8(ptr addrspace(6),i32,i32,i32)
declare <128 x half> @llvm.hivm.vcvtif.s82f16.x(<256 x i8>,<256 x i1>,i32)
declare <64 x float> @llvm.hivm.vcvtff.f162f32.x(<128 x half>,<256 x i1>,i32)
""")
        compile_case(signed)
        compile_case(signed.replace("i32 20", "i32 0"), b"invalid unpacked byte conversion")
        compile_case(signed.replace("%a,<256 x i1> %p", "%a,<256 x i1> %h"), b"incompatible mask")

        # Load 128 contiguous floats as two interleaved vectors. Both
        # halves of each output word must be defined before the bitwise OR.
        pair = module("""
  %ab = call {<64 x float>,<64 x float>} @llvm.hivm.vldsx2.v64f32(ptr addrspace(6) %x,i32 0,i32 19,i32 0)
  %a = extractvalue {<64 x float>,<64 x float>} %ab,0
  %b = extractvalue {<64 x float>,<64 x float>} %ab,1
  %u = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %a,<256 x i1> %p,i32 0,i32 0,i32 0)
  %v = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %b,<256 x i1> %p,i32 0,i32 0,i32 1)
  %z = call <128 x bfloat> @llvm.hivm.vor.x.v128bf16(<128 x bfloat> %u,<128 x bfloat> %v,<256 x i1> %h)
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %z,ptr addrspace(6) %x,i32 512,i32 1,i32 0,<256 x i1> %h)
""", """
declare {<64 x float>,<64 x float>} @llvm.hivm.vldsx2.v64f32(ptr addrspace(6),i32,i32,i32)
declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>,<256 x i1>,i32,i32,i32)
declare <128 x bfloat> @llvm.hivm.vor.x.v128bf16(<128 x bfloat>,<128 x bfloat>,<256 x i1>)
declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>,ptr addrspace(6),i32,i32,i32,<256 x i1>)
""")
        compile_case(pair)
        compile_case(pair.replace("i32 19", "i32 18"), b"expected deinterleaved FP32 pair")
        compile_case(pair.replace("%ab,1", "%ab,0"), b"expected both FP32 results")
        compile_case(pair.replace("i32 0,i32 0,i32 1)", "i32 0,i32 0,i32 0)"), b"inactive conversion part")
        compile_case(pair.replace("%x,i32 0,i32 19", "%x,i32 253696,i32 19"), b"access exceeds UB")

        predicate = module("""
  %x1 = getelementptr i32, ptr addrspace(6) %x, i64 1
  %v = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %x1,i32 0,i32 3,i32 0)
  %q = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %v,<64 x i32> %v,<256 x i1> %p)
  %dst = getelementptr i8, ptr addrspace(6) %x, i64 253944
  %init = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %out = call {<32 x i8>,ptr addrspace(6)} @llvm.hivm.pstu.b32(<256 x i1> %q,ptr addrspace(6) %dst,<32 x i8> %init)
  %state = extractvalue {<32 x i8>,ptr addrspace(6)} %out,0
  %end = extractvalue {<32 x i8>,ptr addrspace(6)} %out,1
  call void @llvm.hivm.vstas(<32 x i8> %state,ptr addrspace(6) %end,i32 0,i32 0)
""", """
declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6),i32,i32,i32)
declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>,<64 x i32>,<256 x i1>)
declare <32 x i8> @llvm.hivm.init.vector.align.data()
declare {<32 x i8>,ptr addrspace(6)} @llvm.hivm.pstu.b32(<256 x i1>,ptr addrspace(6),<32 x i8>)
declare void @llvm.hivm.vstas(<32 x i8>,ptr addrspace(6),i32,i32)
""")
        compile_case(predicate)
        compile_case(predicate.replace("253944", "253948"), b"invalid B32 predicate address")
        compile_case(predicate.replace("pge.b32(i32 0", "pge.b32(i32 12"), b"invalid B32 predicate stream")

        partial = predicate.replace("pge.b32(i32 0", "pge.b32(i32 12")
        compile_case(partial.replace("253944", "253920"))
        compile_case(partial.replace("253944", "253928"), b"invalid B32 predicate stream")
        compile_case(partial.replace("253944", "253920").replace("i32 12,", "i32 6,"),
                     b"invalid B32 predicate stream")

        tail = module("""
  %half = call <256 x i1> @llvm.hivm.pge.b32(i32 12, i32 0)
  %a = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 512, i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %a, ptr addrspace(6) %x, i32 128, i32 2, i32 0, <256 x i1> %half)
  %b = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %x, i32 0, i32 0, i32 0)
  %c = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %a, <64 x float> %b, <256 x i1> %p)
  %d = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %c, <64 x float> %a, <256 x i1> %half)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %d, ptr addrspace(6) %x, i32 768, i32 2, i32 0, <256 x i1> %p)
""", """
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)
declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)
declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)
""")
        compile_case(tail)
        compile_case(tail.replace("i32 128,", "i32 96,"), b"unordered overlap after store")
        compile_case(tail.replace("%c, <64 x float> %a", "%a, <64 x float> %c"),
                     b"unordered overlap after store")

        # A full select does not recover lanes that were never computed.
        selected = tail.replace("%x, i32 128,", "%x, i32 1024,").replace(
            "%b, <256 x i1> %p)", "%b, <256 x i1> %half)").replace(
            "%a, <256 x i1> %half)", "%a, <256 x i1> %p)")
        compile_case(selected, b"store reads inactive lanes")
        compile_case(selected.replace("i32 768, i32 2, i32 0, <256 x i1> %p)",
                                      "i32 768, i32 2, i32 0, <256 x i1> %half)"))
