; ModuleID = '<string>'
source_filename = "llvm-link"
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local void @add1024(ptr addrspace(1) %0, ptr addrspace(1) %1, ptr addrspace(1) %2) #0 {
if.end.i.i4:
  %3 = call i64 @llvm.hivm.GET.CTRL()
  %4 = call i64 @llvm.hivm.SBITSET0(i64 %3, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %4)
  %5 = call i64 @llvm.hivm.GET.CTRL()
  %6 = call i64 @llvm.hivm.SBITSET1(i64 %5, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %6)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) null, ptr addrspace(1) %0, i64 288230513590665232, i64 4503599627374592)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) nonnull inttoptr (i64 4096 to ptr addrspace(6)), ptr addrspace(1) %1, i64 288230513590665232, i64 4503599627374592)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 1, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 1, i64 0)
  call ptc_simdvf void @add1024_outlined_vf_0(ptr addrspace(6) null, ptr addrspace(6) nonnull inttoptr (i64 4096 to ptr addrspace(6)), ptr addrspace(6) null)
  call void @llvm.hivm.SET.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 1, i64 5, i64 0)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %2, ptr addrspace(6) null, i64 137438953488, i64 4503599627374592)
  %7 = call i64 @llvm.hivm.GET.CTRL()
  %8 = call i64 @llvm.hivm.SBITSET1(i64 %7, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %8)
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
define internal ptc_simdvf void @add1024_outlined_vf_0(ptr addrspace(6) noalias %0, ptr addrspace(6) noalias %1, ptr addrspace(6) noalias %2) #4 {
  br label %4

4:                                                ; preds = %7, %3
  %5 = phi i32 [ %17, %7 ], [ 0, %3 ]
  %6 = icmp ult i32 %5, 1024
  br i1 %6, label %7, label %18

7:                                                ; preds = %4
  %8 = zext i32 %5 to i64
  %9 = getelementptr float, ptr addrspace(6) %0, i64 %8
  %10 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %9, i32 0, i32 0, i32 0)
  %11 = getelementptr float, ptr addrspace(6) %1, i64 %8
  %12 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %11, i32 0, i32 0, i32 0)
  %13 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %14 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %10, <64 x float> %12, <256 x i1> %13)
  %15 = call <256 x i1> @llvm.hivm.pge.b32(i32 0, i32 0)
  %16 = getelementptr float, ptr addrspace(6) %2, i64 %8
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %14, ptr addrspace(6) %16, i32 0, i32 2, i32 0, <256 x i1> %15)
  %17 = add nuw nsw i32 %5, 64
  br label %4

18:                                               ; preds = %4
  ret void
}

; Function Attrs: nounwind inaccessiblememonly
declare void @llvm.hivm.BARRIER(i64) #1

; Function Attrs: nounwind argmemonly readonly
declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) readonly nocapture, i32, i32, i32) #5

; Function Attrs: nounwind readnone
declare <256 x i1> @llvm.hivm.pge.b32(i32, i32) #2

; Function Attrs: nounwind readnone
declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>) #2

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
!0 = !{ptr @add1024, !"kernel", i32 1}
