; A sqrtf libm call left in a kernel (no device library) becomes OpExtInst Sqrt.

; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK: OpExtInst %[[#]] %[[#]] Sqrt

define spir_kernel void @k(ptr addrspace(1) %p) {
  %x = load float, ptr addrspace(1) %p, align 4
  %r = tail call contract float @sqrtf(float %x)
  store float %r, ptr addrspace(1) %p, align 4
  ret void
}

declare float @sqrtf(float)
