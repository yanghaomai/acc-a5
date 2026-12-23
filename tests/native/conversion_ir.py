"""Minimal DMA-free vector conversion fixture."""
IR = """target triple = "hiipu64-hisilicon-cce"
define void @probe() #0 {
  call ptc_simdvf void @vf(ptr addrspace(6) null, ptr addrspace(6) null)
  ret void
}
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
define internal ptc_simdvf void @vf(ptr addrspace(6) %0, ptr addrspace(6) %1) {
  %3 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %4 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %5 = call <128 x half> @llvm.hivm.vcvtff.f322f16.x(<64 x float> %3, <256 x i1> %4, i32 0, i32 0, i32 0)
  %6 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %7 = call <64 x float> @llvm.hivm.vcvtff.f162f32.x(<128 x half> %5, <256 x i1> %6, i32 0)
  %8 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %7, ptr addrspace(6) %1, i32 0, i32 2, i32 0, <256 x i1> %8)
  ret void
}
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) readonly nocapture, i32, i32, i32)
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32)
declare <128 x half> @llvm.hivm.vcvtff.f322f16.x(<64 x float>, <256 x i1>, i32, i32, i32)
declare <64 x float> @llvm.hivm.vcvtff.f162f32.x(<128 x half>, <256 x i1>, i32)
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6) writeonly nocapture, i32, i32, i32, <256 x i1>)
"""
