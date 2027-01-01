; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj -o %t.spv
; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ spirv-val --target-env vulkan1.3 %t.spv %}

; A scalar local indexed at run time, by bytes or by array elements, is
; addressed as a byte array.

; CHECK: OpTypeArray
; CHECK: OpInBoundsAccessChain

define spir_kernel void @bytes(ptr addrspace(1) %o, i64 %i) {
  %a = alloca i32, align 8
  store i32 1, ptr %a, align 8
  %g = getelementptr inbounds i8, ptr %a, i64 %i
  %v = load i8, ptr %g, align 1
  store i8 %v, ptr addrspace(1) %o, align 1
  ret void
}

define spir_kernel void @elements(ptr addrspace(1) %o, i64 %i) {
  %x = alloca double, align 8
  %g = getelementptr [3 x double], ptr %x, i64 %i
  store double 0.000000e+00, ptr %g, align 8
  %v = load double, ptr %x, align 8
  store double %v, ptr addrspace(1) %o, align 8
  ret void
}
