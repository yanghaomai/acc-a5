module {
 func.func @addf(%a: tensor<64xf32>, %b: tensor<64xf32>) -> tensor<64xf32> attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %c = arith.addf %a, %b : tensor<64xf32>
  return %c : tensor<64xf32>
 }
}
