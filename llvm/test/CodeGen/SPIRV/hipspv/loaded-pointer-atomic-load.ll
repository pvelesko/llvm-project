; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -S %s | FileCheck %s
; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape %s -o %t.bc
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; An atomic access through a loaded pointer stays non-volatile: Volatile memory
; semantics need the Vulkan memory model.

; CHECK: load atomic i32, ptr addrspace(14)
; CHECK: store atomic i32 %{{.*}}, ptr addrspace(14)
define spir_kernel void @k(ptr addrspace(1) %pp) {
  %p = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  %v = load atomic i32, ptr addrspace(1) %p syncscope("device") monotonic, align 4
  store atomic i32 %v, ptr addrspace(1) %p syncscope("device") monotonic, align 4
  ret void
}
