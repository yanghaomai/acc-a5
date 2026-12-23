#!/usr/bin/env bash
# Recreate the final LLVM fixtures in a CANN development environment.
# Requires bishengir-compile, llvm-link, and Python with llvmlite.
set -euo pipefail
case "${1:-}" in
    ""|--check) ;;
    *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then echo "usage: $0 [--check]" >&2; exit 2; fi

root=$(cd "$(dirname "$0")/.." && pwd)
examples="$root/examples"
output="$examples/inlined"
meta="${ASCEND_HOME_PATH:?source the CANN environment first}/tools/bishengir/lib/meta_op.aiv.c310.O2.bc"
python=${PYTHON:-python3}
[[ -r "$meta" ]] || { echo "cannot read $meta" >&2; exit 1; }
command -v bishengir-compile >/dev/null
command -v llvm-link >/dev/null
"$python" -c 'import llvmlite.binding'
work=$(mktemp -d "${TMPDIR:-/tmp}/acc-a5-fixtures.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT

prepare_kernel() {
    local name=$1 src=$2
    shift 2
    local dir="$work/$name"
    mkdir "$dir"
    bishengir-compile "$src" --enable-hivm-compile "$@" \
        --enable-lib-call-no-inline=false --target=Ascend950DT_9582 \
        --save-temps="$dir" -o "$dir/ref.o"
    llvm-link --only-needed -S "$dir/ref.ll" "$meta" -o "$dir/linked.ll"
    "$python" "$root/tools/inline.py" --compact "$dir/linked.ll" "$work/$name.ll"
}

prepare_kernel copy64 "$examples/ascendnpu/copy.mlir"
prepare_kernel addf "$output/fusion/add.mlir" --enable-hfusion-compile

for op in subf mulf; do
    sed "s/addf/$op/g" "$output/fusion/add.mlir" > "$work/$op.mlir"
    prepare_kernel "$op" "$work/$op.mlir" --enable-hfusion-compile
done

sed 's/addf(/add128(/;s/64xf32/128xf32/g' "$output/fusion/add.mlir" > "$work/add128.mlir"
prepare_kernel add128 "$work/add128.mlir" --enable-hfusion-compile

sed 's/addf(/add1024(/;s/64xf32/1024xf32/g' "$output/fusion/add.mlir" > "$work/add1024.mlir"
prepare_kernel add1024 "$work/add1024.mlir" --enable-hfusion-compile

for kernel in copy64 addf subf mulf add128 add1024; do
    if [[ ${1:-} == --check ]]; then
        diff -u "$output/$kernel.ll" "$work/$kernel.ll"
    else
        cp "$work/$kernel.ll" "$output/$kernel.ll"
    fi
done
