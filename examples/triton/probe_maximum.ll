; ModuleID = '<string>'
source_filename = "llvm-link"
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local void @probe_maximum(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, i32 %5, i32 %6, i32 %7) #0 {
if.end.i.i4:
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET0(i64 %8, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.CTRL()
  %11 = call i64 @llvm.hivm.SBITSET1(i64 %10, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %11)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) null, ptr addrspace(1) %2, i64 288230384741646352, i64 281474976710912)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) nonnull inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(1) %3, i64 288230384741646352, i64 281474976710912)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call ptc_simdvf void @probe_maximum_fused_0_outlined_vf_0(ptr addrspace(6) null, ptr addrspace(6) nonnull inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) null)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %4, ptr addrspace(6) null, i64 8589934608, i64 281474976710912)
  %12 = call i64 @llvm.hivm.GET.CTRL()
  %13 = call i64 @llvm.hivm.SBITSET1(i64 %12, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %13)
  call void @llvm.hivm.BARRIER(i64 6)
  ret void
}

; Function Attrs: nounwind inaccessiblememonly
declare i64 @llvm.hivm.GET.CTRL() #1

; Function Attrs: nounwind readnone
declare i64 @llvm.hivm.SBITSET0(i64, i64) #2

; Function Attrs: nounwind inaccessiblememonly
declare void @llvm.hivm.SET.CTRL(i64) #1

; Function Attrs: nounwind readnone
declare i64 @llvm.hivm.SBITSET1(i64, i64) #2

; Function Attrs: nounwind
declare void @llvm.hivm.SET.FLAG.IMM(i64, i64, i64) #3

; Function Attrs: nounwind
declare void @llvm.hivm.WAIT.FLAG.IMM(i64, i64, i64) #3

; Function Attrs: noduplicate noinline willreturn
define internal ptc_simdvf void @probe_maximum_fused_0_outlined_vf_0(ptr addrspace(6) noalias %0, ptr addrspace(6) noalias %1, ptr addrspace(6) noalias %2) #4 {
  %4 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %5 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0xFFF0000000000000, <256 x i1> %4, i32 1)
  %6 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %7 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %6, i32 1)
  %8 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %9 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2147483647, <256 x i1> %8, i32 1)
  %10 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %11 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %1, i32 0, i32 0, i32 0)
  %12 = bitcast <64 x float> %11 to <64 x i32>
  %13 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %14 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %12, <64 x i32> %9, <256 x i1> %13)
  %15 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %16 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %14, i32 -2139095040, <256 x i1> %15)
  %17 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %18 = call <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32> %16, i32 1, <256 x i1> %17)
  %19 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %20 = call <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32> %18, i32 0, <256 x i1> %19)
  %21 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %22 = call <256 x i1> @llvm.hivm.vcmp.ne.s.z.v64i32(<64 x i32> %20, <64 x i32> %7, <256 x i1> %21)
  %23 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %5, <64 x float> %11, <256 x i1> %22)
  %24 = bitcast <64 x float> %10 to <64 x i32>
  %25 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %26 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %24, <64 x i32> %9, <256 x i1> %25)
  %27 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %28 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %26, i32 -2139095040, <256 x i1> %27)
  %29 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %30 = call <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32> %28, i32 1, <256 x i1> %29)
  %31 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %32 = call <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32> %30, i32 0, <256 x i1> %31)
  %33 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %34 = call <256 x i1> @llvm.hivm.vcmp.ne.s.z.v64i32(<64 x i32> %32, <64 x i32> %7, <256 x i1> %33)
  %35 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %5, <64 x float> %10, <256 x i1> %34)
  %36 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %37 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %35, <64 x float> %23, <256 x i1> %36)
  %38 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %37, ptr addrspace(6) %2, i32 0, i32 2, i32 0, <256 x i1> %38)
  ret void
}

; Function Attrs: nounwind inaccessiblememonly
declare void @llvm.hivm.BARRIER(i64) #1

; Function Attrs: nounwind readnone
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32) #2

; Function Attrs: nounwind readnone
declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32) #2

; Function Attrs: nounwind argmemonly readonly
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) readonly nocapture, i32, i32, i32) #5

; Function Attrs: nounwind readnone
declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32>, i32, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32>, i32, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <256 x i1> @llvm.hivm.vcmp.ne.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>) #2

; Function Attrs: nounwind argmemonly writeonly
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6) writeonly nocapture, i32, i32, i32, <256 x i1>) #6

; Function Attrs: nounwind inaccessiblememonly
declare void @llvm.hivm.SET.MOV.PAD.VAL(i64) #1

; Function Attrs: nounwind argmemonly
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) writeonly nocapture, ptr addrspace(1) readonly nocapture, i64, i64) #7

; Function Attrs: nounwind argmemonly
declare void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) writeonly nocapture, ptr addrspace(6) readonly nocapture, i64, i64) #7

attributes #0 = { "target-cpu"="dav-c310" "target-features"="+dav-c310" "vec-only-kernel" }
attributes #1 = { nounwind inaccessiblememonly }
attributes #2 = { nounwind readnone }
attributes #3 = { nounwind }
attributes #4 = { noduplicate noinline willreturn }
attributes #5 = { nounwind argmemonly readonly }
attributes #6 = { nounwind argmemonly writeonly }
attributes #7 = { nounwind argmemonly }

!hivm.annotations = !{!0}
!0 = !{ptr @probe_maximum, !"kernel", i32 1}
