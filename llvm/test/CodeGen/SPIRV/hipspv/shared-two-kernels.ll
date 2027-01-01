; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj -o %t.spv
; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ spirv-val --target-env vulkan1.3 %t.spv %}

; A constant address of the shared array in another kernel does not stop one
; kernel's byte steps from being rewritten.

; CHECK: OpInBoundsAccessChain

@__chip_dyn_shared = internal addrspace(3) global [65536 x i8] poison

define spir_kernel void @first() {
  %g = getelementptr [4 x i8], ptr addrspace(3) @__chip_dyn_shared, i64 0
  %p = getelementptr i8, ptr addrspace(3) %g, i64 60
  store float 0.000000e+00, ptr addrspace(3) %p, align 4
  ret void
}

define spir_kernel void @second() {
  %q = getelementptr [4 x i8], ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @__chip_dyn_shared, i64 192), i64 0
  ret void
}
