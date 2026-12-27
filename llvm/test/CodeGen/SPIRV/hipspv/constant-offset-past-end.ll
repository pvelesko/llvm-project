; A constant offset past the end of an array, on a path never taken, compiles.

; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj -o %t.spv
; RUN: %if spirv-tools %{ spirv-val --target-env vulkan1.3 %t.spv %}

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"

@s = internal addrspace(3) global [8 x i64] poison, align 8

define spir_kernel void @k(i1 %c) {
entry:
  br i1 %c, label %t, label %e
t:
  %p = getelementptr inbounds i8, ptr addrspace(3) @s, i64 34359738360
  store i64 0, ptr addrspace(3) %p, align 8
  br label %e
e:
  ret void
}
