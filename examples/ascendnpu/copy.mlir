module {
  func.func @copy64(%a: memref<64xf32, #hivm.address_space<gm>>,
                   %c: memref<64xf32, #hivm.address_space<gm>>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %x = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%a : memref<64xf32, #hivm.address_space<gm>>) outs(%x : memref<64xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%x : memref<64xf32, #hivm.address_space<ub>>) outs(%c : memref<64xf32, #hivm.address_space<gm>>)
    return
  }
}
