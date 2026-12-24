#pragma once

namespace llvm { class Function; class IntToPtrInst; class StringRef; }

namespace a5 {
enum class CubeOp { Other, ND2NZ16, LoadA16, LoadB16, MadFP16, MadBF16, ND2NZ8, LoadA8, LoadB8, LoadA4, LoadB4, MadS8, FixToUBFP32 };
CubeOp cubeOp(llvm::StringRef callee);
bool validCubeTileCast(const llvm::IntToPtrInst& addr);

// Resolve internal template bookkeeping for statically scheduled Cube kernels.
void simplifyCubeState(llvm::Function& entry, unsigned grid, bool optimize);
}
