; Byte steps chained off a shared byte array become one index into it.

; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-NOT: OpPtrAccessChain
; CHECK: OpAccessChain

@s = internal addrspace(3) global [256 x i8] poison, align 8

define spir_kernel void @k(ptr addrspace(1) %out, i64 %i, i64 %j) {
  %p = getelementptr inbounds i8, ptr addrspace(3) @s, i64 %i
  %q = getelementptr inbounds i8, ptr addrspace(3) %p, i64 %j
  %r = getelementptr inbounds i8, ptr addrspace(3) %q, i64 4
  store float 1.0, ptr addrspace(3) %q, align 4
  %v = load float, ptr addrspace(3) %r, align 4
  store float %v, ptr addrspace(1) %out, align 4
  ret void
}
