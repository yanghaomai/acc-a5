#pragma once

namespace llvm { class Module; }

namespace a5 {
// Legalize small, independent one-dimensional SIMT regions into scalar CFGs.
// Live helpers that cannot be proven safe must never be dropped.
void lowerIndependentSimt(llvm::Module& module, bool vSync = false);
}
