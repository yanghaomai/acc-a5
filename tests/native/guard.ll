; Execute the swap loop through a duplicate true test and a duplicate false test.
; The join in front of "again" has a bypass, so that test cannot be folded.
target triple = "hiipu64-hisilicon-cce"
define void @guard_loop(i32 %a, i32 %b, i32 %count) #0 {
entry:
  br label %header
header:
  %left = phi i32 [ %a, %entry ], [ %right, %step ]
  %right = phi i32 [ %b, %entry ], [ %left, %step ]
  %i = phi i32 [ 0, %entry ], [ %inc, %step ]
  %more = icmp slt i32 %i, %count
  br i1 %more, label %inside, label %outside
inside:
  %repeat = icmp slt i32 %i, %count
  br i1 %repeat, label %again, label %wrong
outside:
  %stop = icmp slt i32 %i, %count
  br i1 %stop, label %wrong, label %again
again:
  %test = icmp slt i32 %i, %count
  br i1 %test, label %step, label %exit
step:
  %inc = add i32 %i, 1
  br label %header
wrong:
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 42)
  ret void
exit:
  %result = zext i32 %left to i64
  call void @llvm.hivm.SET.MOV.PAD.VAL(i64 %result)
  ret void
}
declare void @llvm.hivm.SET.MOV.PAD.VAL(i64)
attributes #0 = { "target-cpu"="dav-c310" "vec-only-kernel" }
