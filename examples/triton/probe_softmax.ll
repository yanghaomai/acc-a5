; ModuleID = '<string>'
source_filename = "llvm-link"
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local void @probe_softmax(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2, ptr addrspace(1) %3, ptr addrspace(1) %4, i32 %5, i32 %6, i32 %7) #0 {
if.end.i.i:
  %8 = call i64 @llvm.hivm.GET.CTRL()
  %9 = call i64 @llvm.hivm.SBITSET0(i64 %8, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %9)
  %10 = call i64 @llvm.hivm.GET.CTRL()
  %11 = call i64 @llvm.hivm.SBITSET1(i64 %10, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %11)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) null, ptr addrspace(1) %2, i64 288230384741646352, i64 281474976710912)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  store float 0xFFF0000000000000, ptr addrspace(6) inttoptr (i64 256 to ptr addrspace(6)), align 4
  call void @llvm.hivm.SET.FLAG.IMM(i64 0, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 0, i64 1, i64 0)
  call ptc_simdvf void @probe_softmax_fused_0_outlined_vf_0(ptr addrspace(6) null, ptr addrspace(6) nonnull inttoptr (i64 256 to ptr addrspace(6)))
  call ptc_simdvf void @probe_softmax_fused_1_outlined_vf_0(ptr addrspace(6) null, ptr addrspace(6) nonnull inttoptr (i64 256 to ptr addrspace(6)), ptr addrspace(6) null)
  store float 0.000000e+00, ptr addrspace(6) inttoptr (i64 288 to ptr addrspace(6)), align 4
  call void @llvm.hivm.SET.FLAG.IMM(i64 0, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 0, i64 1, i64 0)
  call ptc_simdvf void @probe_softmax_fused_1_outlined_vf_1(ptr addrspace(6) null, ptr addrspace(6) nonnull inttoptr (i64 288 to ptr addrspace(6)))
  call ptc_simdvf void @probe_softmax_fused_2_outlined_vf_0(ptr addrspace(6) null, ptr addrspace(6) nonnull inttoptr (i64 288 to ptr addrspace(6)), ptr addrspace(6) null)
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
define internal ptc_simdvf void @probe_softmax_fused_0_outlined_vf_0(ptr addrspace(6) noalias %0, ptr addrspace(6) noalias %1) #4 {
  %3 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %4 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0xFFF0000000000000, <256 x i1> %3, i32 1)
  %5 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %6 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %5, i32 1)
  %7 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %8 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2147483647, <256 x i1> %7, i32 1)
  %9 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %10 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %1, i32 0, i32 3, i32 0)
  %11 = bitcast <64 x float> %9 to <64 x i32>
  %12 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %13 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %11, <64 x i32> %8, <256 x i1> %12)
  %14 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %15 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %13, i32 -2139095040, <256 x i1> %14)
  %16 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %17 = call <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32> %15, i32 1, <256 x i1> %16)
  %18 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %19 = call <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32> %17, i32 0, <256 x i1> %18)
  %20 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %21 = call <256 x i1> @llvm.hivm.vcmp.ne.s.z.v64i32(<64 x i32> %19, <64 x i32> %6, <256 x i1> %20)
  %22 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %4, <64 x float> %9, <256 x i1> %21)
  %23 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %24 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %22, <256 x i1> %23)
  %25 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %26 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %10, <64 x float> %24, <256 x i1> %25)
  %27 = call <256 x i1> @llvm.hivm.pge.b32(i32 1, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %26, ptr addrspace(6) %1, i32 0, i32 5, i32 0, <256 x i1> %27)
  ret void
}

; Function Attrs: noduplicate noinline willreturn
define internal ptc_simdvf void @probe_softmax_fused_1_outlined_vf_0(ptr addrspace(6) noalias %0, ptr addrspace(6) noalias %1, ptr addrspace(6) noalias %2) #4 {
  %4 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %5 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %1, i32 0, i32 3, i32 0)
  %6 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %7 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %4, <64 x float> %5, <256 x i1> %6, i32 0)
  %8 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %7, ptr addrspace(6) %2, i32 0, i32 2, i32 0, <256 x i1> %8)
  ret void
}

; Function Attrs: noduplicate noinline willreturn
define internal ptc_simdvf void @probe_softmax_fused_1_outlined_vf_1(ptr addrspace(6) noalias %0, ptr addrspace(6) noalias %1) #4 {
  %3 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %4 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %1, i32 0, i32 3, i32 0)
  %5 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %6 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %3, <256 x i1> %5)
  %7 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %8 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %4, <64 x float> %6, <256 x i1> %7)
  %9 = call <256 x i1> @llvm.hivm.pge.b32(i32 1, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %8, ptr addrspace(6) %1, i32 0, i32 5, i32 0, <256 x i1> %9)
  ret void
}

; Function Attrs: noduplicate noinline willreturn
define internal ptc_simdvf void @probe_softmax_fused_2_outlined_vf_0(ptr addrspace(6) noalias %0, ptr addrspace(6) noalias %1, ptr addrspace(6) noalias %2) #4 {
  %4 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %5 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %1, i32 0, i32 3, i32 0)
  %6 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %7 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %4, <64 x float> %5, <256 x i1> %6)
  %8 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %7, ptr addrspace(6) %2, i32 0, i32 2, i32 0, <256 x i1> %8)
  ret void
}

; Function Attrs: nounwind inaccessiblememonly
declare void @llvm.hivm.BARRIER(i64) #1

; Function Attrs: nounwind argmemonly readonly
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) readonly nocapture, i32, i32, i32) #5

; Function Attrs: nounwind readnone
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>) #2

; Function Attrs: nounwind argmemonly writeonly
declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6) writeonly nocapture, i32, i32, i32, <256 x i1>) #6

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float>, <64 x float>, <256 x i1>, i32) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32) #2

; Function Attrs: nounwind readnone
declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32) #2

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
declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>) #2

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
!0 = !{ptr @probe_softmax, !"kernel", i32 1}
