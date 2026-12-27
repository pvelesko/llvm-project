; A struct local indexed by a variable byte stride has no typed access chain:
; it is declared as bytes, and word accesses are split, also at offset 0.
; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; CHECK-DAG: %[[#UCHAR:]] = OpTypeInt 8 0
; CHECK-DAG: %[[#ARR:]] = OpTypeArray %[[#UCHAR]] %[[#]]
; CHECK-DAG: %[[#PTR:]] = OpTypePointer Function %[[#ARR]]
; CHECK: OpVariable %[[#PTR]] Function
; CHECK: OpStore %[[#]] %[[#]]

target triple = "spirv64-unknown-chipstar-shadervulkan"
define spir_kernel void @k(ptr addrspace(1) %out, i64 %i) {
  %s = alloca { i32, i32, [24 x i8] }, align 8
  store i32 7, ptr %s, align 4
  %b = getelementptr i8, ptr %s, i64 8
  %e = getelementptr [8 x i8], ptr %b, i64 %i
  store i64 5, ptr %e, align 8
  %v = load i32, ptr %s, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

; The same with a plain byte stride.
define spir_kernel void @k2(ptr addrspace(1) %out, i64 %i) {
  %s = alloca { i32, i32, [24 x i8] }, align 8
  store i32 7, ptr %s, align 4
  %e = getelementptr inbounds i8, ptr %s, i64 %i
  %v = load i32, ptr %e, align 4
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
