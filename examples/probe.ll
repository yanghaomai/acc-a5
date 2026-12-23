target triple = "hiipu64-hisilicon-cce"
declare i32 @llvm.cce.get.block.idx()
define void @probe(ptr addrspace(1) %x, ptr addrspace(1) %y, i32 %k) {
entry:
  %id = call i32 @llvm.cce.get.block.idx()
  %a = getelementptr i32, ptr addrspace(1) %x, i32 %id
  %b = getelementptr i32, ptr addrspace(1) %y, i32 %id
  %v = load i32, ptr addrspace(1) %a, align 4
  %r = add i32 %v, %k
  store i32 %r, ptr addrspace(1) %b, align 4
  ret void
}
