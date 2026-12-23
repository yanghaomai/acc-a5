#pragma once

namespace llvm {
class Function;
}

namespace a5 {
// Expand a statically decidable scalar UB path. Rejection leaves entry intact.
bool expandStaticPath(llvm::Function& entry);
} // namespace a5
