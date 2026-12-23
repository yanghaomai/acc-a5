"""Prepare an LLVM input fixture. The compiler itself never imports llvmlite."""
import argparse
from pathlib import Path
import re
import llvmlite.binding as llvm


# Upstream LLVM does not know CANN's VF calling convention. Keep the
# call sites and definitions on the same temporary convention through all
# optimization and verification passes, restoring it only on serialization.
_VF = re.compile(r'(?<![\w@%.$])ptc_simdvf(?=\s)')
_CC = re.compile(r'(?<![\w@%.$])cc\s*999(?=\s)')


def _parse(src):
    if _CC.search(src):
        raise ValueError("calling convention 999 is reserved for ptc_simdvf")
    if re.search(r'\bcc\s*998\b',src):
        raise ValueError("calling convention 998 is reserved for simt_entry")
    src = re.sub(r'\bsimt_entry(?=\s+void)', 'cc 998', src)
    src = re.sub(r'(?<= )simd_vf_outlined(?= )', '"simd_vf_outlined"', src)
    return llvm.parse_assembly(_VF.sub("cc 999", src))


def inline(src):
    module = _parse(src)
    module.verify()
    for function in module.functions:
        if function.name.startswith('_mlir_ciface_') and not function.is_declaration:
            function.linkage = 'internal'
    pb = llvm.create_pass_builder(None, llvm.PipelineTuningOptions(speed_level=2))
    pm = llvm.create_new_module_pass_manager()
    pm.add_always_inliner_pass()
    pm.add_global_dead_code_eliminate_pass()
    for _ in range(3):
        pm.add_sroa_pass()
        pm.add_instruction_combine_pass()
        pm.add_sccp_pass()
        pm.add_simplify_cfg_pass()
        pm.add_aggressive_dce_pass()
    pm.add_strip_dead_prototype_pass()
    pm.run(module, pb)
    module.verify()
    text = _CC.sub("ptc_simdvf", str(module))
    text = re.sub(r'\bcc\s*998(?=\s+void)', 'simt_entry', text)
    return text.replace('"simd_vf_outlined"', 'simd_vf_outlined')


def compact(text):
    # Keep the single kernel annotation and discard debug and dead template metadata.
    annotations = re.findall(r'^!\d+ = !\{ptr @[^,]+, !"kernel", i32 1\}$', text, re.M)
    if len(annotations) != 1 or '!hivm.annotations =' not in text:
        raise ValueError("need one kernel annotation")
    body = text.split('!hivm.annotations =')[0]
    body = re.sub(r', !(?:dbg|tbaa|tbaa.struct|size\.align|loop.guard|llvm.loop|prof|alias.scope|noalias|range|nonnull|invariant.load|llvm.access.group) !\d+', '', body).replace('; Unknown intrinsic\n','')
    body = re.sub(r" !(?:dbg|annotation) ![0-9]+", "", body)
    # LLVM 19 in CANN cannot parse these newer optimization hints.
    body = body.replace("icmp samesign ", "icmp ").replace("zext nneg ", "zext ")
    body = body.replace("captures(none)", "nocapture").replace("memory(none)", "readnone")
    body = body.replace("memory(inaccessiblemem: readwrite)", "inaccessiblememonly")
    body = body.replace("memory(argmem: readwrite)", "argmemonly")
    body = body.replace("memory(argmem: read)", "argmemonly readonly")
    body = body.replace("memory(argmem: write)", "argmemonly writeonly")
    result = body + '!hivm.annotations = !{!0}\n!0 = ' + annotations[0].split(' = ',1)[1] + '\n'
    # LLVM keeps wrapper names in basic block labels after successful inlining.
    if re.search(r'@_mlir_ciface_', result):
        raise ValueError("unresolved template in the kernel")
    _parse(result).verify()
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--compact", action="store_true")
    args = p.parse_args()
    text = inline(args.source.read_text())
    args.output.write_text(compact(text) if args.compact else text)
