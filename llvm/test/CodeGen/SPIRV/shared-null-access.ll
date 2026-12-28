; An access through a null shared pointer used to reach llvm_unreachable.
; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-val %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-NOT: OpStore

define spir_kernel void @k(i32 %v) {
  store i32 %v, ptr addrspace(3) null, align 4
  ret void
}
