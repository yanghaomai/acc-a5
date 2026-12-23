; Swap a pair of arguments on each iteration, including the zero-trip path.
target triple = "hiipu64-hisilicon-cce"

define void @swap_loop(i32 %a, i32 %b, i32 %count) #0 {
entry:
  br label %header
header:
  %left = phi i32 [ %a, %entry ], [ %right, %body ]
  %right = phi i32 [ %b, %entry ], [ %left, %body ]
  %i = phi i32 [ 0, %entry ], [ %inc, %body ]
  %more = icmp slt i32 %i, %count
  br i1 %more, label %body, label %exit
body:
  %inc = add i32 %i, 1
  br label %header
exit:
  %result = zext i32 %left to i64
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 %result)
  ret void
}
declare void @llvm.hivm.SET.MOV.PAD.VAL(i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
