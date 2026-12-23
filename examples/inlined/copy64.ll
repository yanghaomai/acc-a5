; ModuleID = '<string>'
source_filename = "llvm-link"
target datalayout = "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n8:16:32:64-S64"
target triple = "hiipu64-hisilicon-cce"

define dso_local void @copy64(ptr addrspace(1) %0, ptr addrspace(1) %1) #0 {
if.end.i.i:
  %2 = call i64 @llvm.hivm.GET.CTRL()
  %3 = call i64 @llvm.hivm.SBITSET0(i64 %2, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %3)
  %4 = call i64 @llvm.hivm.GET.CTRL()
  %5 = call i64 @llvm.hivm.SBITSET1(i64 %4, i64 48)
  call void @llvm.hivm.SET.CTRL(i64 %5)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) null, ptr addrspace(1) %0, i64 288230384741646352, i64 281474976710912)
  call void @llvm.hivm.SET.FLAG.IMM(i64 4, i64 5, i64 0)
  call void @llvm.hivm.WAIT.FLAG.IMM(i64 4, i64 5, i64 0)
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 0)
  call void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) %1, ptr addrspace(6) null, i64 8589934608, i64 281474976710912)
  %6 = call i64 @llvm.hivm.GET.CTRL()
  %7 = call i64 @llvm.hivm.SBITSET1(i64 %6, i64 60)
  call void @llvm.hivm.SET.CTRL(i64 %7)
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

; Function Attrs: nounwind inaccessiblememonly
declare void @llvm.hivm.BARRIER(i64) #1

; Function Attrs: nounwind inaccessiblememonly
declare void @llvm.hivm.SET.MOV.PAD.VAL(i64) #1

; Function Attrs: nounwind argmemonly
declare void @llvm.hivm.MOV.OUT.TO.UB.ALIGN.V2.f32.DV(ptr addrspace(6) writeonly nocapture, ptr addrspace(1) readonly nocapture, i64, i64) #4

; Function Attrs: nounwind argmemonly
declare void @llvm.hivm.MOV.UB.TO.OUT.ALIGN.V2.DV(ptr addrspace(1) writeonly nocapture, ptr addrspace(6) readonly nocapture, i64, i64) #4

attributes #0 = { "target-cpu"="dav-c310" "target-features"="+dav-c310" "vec-only-kernel" }
attributes #1 = { nounwind inaccessiblememonly }
attributes #2 = { nounwind readnone }
attributes #3 = { nounwind }
attributes #4 = { nounwind argmemonly }

!hivm.annotations = !{!0}
!0 = !{ptr @copy64, !"kernel", i32 1}
