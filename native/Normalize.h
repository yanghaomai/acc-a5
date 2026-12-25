#pragma once

#include <string>

namespace llvm {
class Function;
}

namespace a5 {

// Translate the CCE spelling into upstream LLVM 20 assembly.
std::string normalizeIR(const std::string& text);

// Run on a verified entry. Unknown or escaping stack slots are left intact.
bool simplifyEmptyTripTest(llvm::Function& fn);
void simplifyFrame(llvm::Function& fn, bool unrollCubeLoops = true);
void mergeUbInitializers(llvm::Function& fn);
void reduceLoopStrength(llvm::Function& fn);

}  // namespace a5
