; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 --scalar-block-layout %}

; A load from a constant offset of null, on a path never taken, is an address.

; CHECK-NOT: OpUnreachable

define spir_kernel void @k(ptr addrspace(1) %pp, ptr addrspace(1) %out, i1 %c) {
  %p = load ptr addrspace(4), ptr addrspace(1) %pp, align 8
  br i1 %c, label %a, label %b
a:
  %v = load i32, ptr addrspace(4) %p, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
b:
  %w = load i32, ptr addrspace(4) getelementptr inbounds nuw (i8, ptr addrspace(4) null, i64 4), align 4
  %x = load i32, ptr addrspace(4) inttoptr (i64 8 to ptr addrspace(4)), align 4
  %s = add i32 %w, %x
  store i32 %s, ptr addrspace(1) %out, align 4
  ret void
}
