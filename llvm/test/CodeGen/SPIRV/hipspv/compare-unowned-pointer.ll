; A compare of a value that no pointer argument owns once took time factorial in
; the number of pointer arguments.
; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -hipspv-defer-unsupported -disable-output %s 2>&1 | FileCheck %s

; CHECK: unsupported use of pointer argument 0 by icmp

define spir_kernel void @k(ptr addrspace(1) %a0, ptr addrspace(1) %a1, ptr addrspace(1) %a2, ptr addrspace(1) %a3, ptr addrspace(1) %a4, ptr addrspace(1) %a5, ptr addrspace(1) %a6, ptr addrspace(1) %a7, ptr addrspace(1) %a8, ptr addrspace(1) %a9, ptr addrspace(1) %a10, ptr addrspace(1) %a11, ptr addrspace(1) %a12, ptr addrspace(1) %a13, ptr addrspace(1) %a14, ptr addrspace(1) %a15, i1 %c) {
entry:
  br i1 %c, label %t, label %j
t:
  br label %j
j:
  %p = phi ptr addrspace(4) [ null, %t ], [ null, %entry ]
  %g = addrspacecast ptr addrspace(1) %a0 to ptr addrspace(4)
  %x = icmp ne ptr addrspace(4) %p, %g
  ret void
}
