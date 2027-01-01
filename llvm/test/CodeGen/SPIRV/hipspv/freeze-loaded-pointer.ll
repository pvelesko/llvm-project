; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj -o %t.spv
; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ spirv-val --target-env vulkan1.3 %t.spv %}

; A frozen pointer loaded from memory is a frozen address.

; CHECK: OpConvertUToPtr
; CHECK: OpStore

define spir_kernel void @k(ptr addrspace(1) %p) {
  %q = load ptr addrspace(4), ptr addrspace(1) %p, align 8
  %f = freeze ptr addrspace(4) %q
  store i32 1, ptr addrspace(4) %f, align 4
  ret void
}
