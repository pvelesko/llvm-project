; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A wider load or store at a constant offset into a shared byte array, whose
; address is a constant expression, is split into bytes of the array.

; CHECK: OpLoad
; CHECK: OpStore

@__chip_dyn_shared = internal addrspace(3) global [65536 x i8] poison

define spir_kernel void @k() {
  %v = load float, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @__chip_dyn_shared, i64 76), align 4
  store float %v, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @__chip_dyn_shared, i64 128), align 4
  ret void
}

; A byte step from a constant address indexes the array by bytes too.
define spir_kernel void @step() {
  %g = getelementptr [4 x i8], ptr addrspace(3) @__chip_dyn_shared, i64 0
  %p = getelementptr i8, ptr addrspace(3) %g, i64 4
  store float 0.000000e+00, ptr addrspace(3) %p, align 4
  %q = getelementptr i8, ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @__chip_dyn_shared, i64 72), i64 4
  store float 0.000000e+00, ptr addrspace(3) %q, align 4
  ret void
}

; Steps that chain from one another index the array by bytes.
define spir_kernel void @chain(i64 %i, i64 %j) {
  %g = getelementptr [4 x i8], ptr addrspace(3) @__chip_dyn_shared, i64 %i
  %p = getelementptr [4 x i8], ptr addrspace(3) %g, i64 %j
  store float 0.000000e+00, ptr addrspace(3) %p, align 4
  ret void
}
