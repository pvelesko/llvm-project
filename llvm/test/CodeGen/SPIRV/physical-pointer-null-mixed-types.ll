; Loads of two types through one null pointer used to assert, and the null was
; an OpConstantNull, which Vulkan rejects for physical pointers.
; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-val %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK: OpConvertUToPtr

define spir_kernel void @k() {
  %i = load i32, ptr addrspace(1) null, align 8
  %p = load ptr addrspace(4), ptr addrspace(1) null, align 8
  %z = zext i32 %i to i64
  %q = getelementptr i32, ptr addrspace(4) %p, i64 %z
  %r = cmpxchg ptr addrspace(4) %q, i32 0, i32 0 monotonic monotonic, align 4
  ret void
}
