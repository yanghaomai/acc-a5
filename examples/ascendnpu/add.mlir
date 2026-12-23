module {
  func.func @addf(%a: memref<64xf32, #hivm.address_space<gm>>,
                   %b: memref<64xf32, #hivm.address_space<gm>>,
                   %c: memref<64xf32, #hivm.address_space<gm>>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
    %x = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
    %y = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
    %z = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%a : memref<64xf32, #hivm.address_space<gm>>) outs(%x : memref<64xf32, #hivm.address_space<ub>>)
    hivm.hir.load ins(%b : memref<64xf32, #hivm.address_space<gm>>) outs(%y : memref<64xf32, #hivm.address_space<ub>>)
    hivm.hir.vadd ins(%x, %y : memref<64xf32, #hivm.address_space<ub>>, memref<64xf32, #hivm.address_space<ub>>) outs(%z : memref<64xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%z : memref<64xf32, #hivm.address_space<ub>>) outs(%c : memref<64xf32, #hivm.address_space<gm>>)
    return
  }
}
