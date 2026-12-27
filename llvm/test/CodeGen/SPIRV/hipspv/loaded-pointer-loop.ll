; A pointer loaded from memory and advanced in a loop whose step comes before
; its phi in block order.

; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-NOT: __hipspv_error
; CHECK: OpTypePointer PhysicalStorageBuffer

define spir_kernel void @k(ptr addrspace(1) %table, i64 %n) {
entry:
  %base = load ptr addrspace(4), ptr addrspace(1) %table, align 8
  br label %header

body:
  %next = getelementptr inbounds i8, ptr addrspace(4) %p, i64 8
  br label %header

header:
  %p = phi ptr addrspace(4) [ %base, %entry ], [ %next, %body ]
  %i = phi i64 [ 0, %entry ], [ %inc, %body ]
  store i32 1, ptr addrspace(4) %p, align 4
  %inc = add i64 %i, 1
  %more = icmp ult i64 %i, %n
  br i1 %more, label %body, label %exit

exit:
  ret void
}
