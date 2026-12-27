; A load through a phi of a local and null addresses the local itself.

; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj -o %t.spv
; RUN: %if spirv-tools %{ spirv-val --target-env vulkan1.3 %t.spv %}

target datalayout = "e-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-n8:16:32:64-G1"
target triple = "spirv64-unknown-chipstar-shadervulkan"
define spir_kernel void @k(i1 %c) {
entry:
  %a = alloca i64, align 8
  br i1 %c, label %t, label %m
t:
  br label %m
m:
  %p = phi ptr [ %a, %t ], [ null, %entry ]
  %v = load ptr addrspace(4), ptr %p, align 8
  ret void
}
