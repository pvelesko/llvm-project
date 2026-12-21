; RUN: llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv1.6-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A GEP with a single zero index is its pointer operand, not an access chain
; without indices that changes the pointee type.

@arr = internal addrspace(10) global [10 x [10 x float]] zeroinitializer
@in_idx = internal addrspace(10) global i32 zeroinitializer
@out = internal addrspace(10) global float zeroinitializer

; CHECK-DAG: %[[#float:]] = OpTypeFloat 32
; CHECK-DAG: %[[#row:]] = OpTypeArray %[[#float]] %[[#]]
; CHECK-DAG: %[[#ptr_row:]] = OpTypePointer Private %[[#row]]
; CHECK-DAG: %[[#ptr_float:]] = OpTypePointer Private %[[#float]]

define void @main() #0 {
entry:
  %idx = load i32, ptr addrspace(10) @in_idx
; CHECK: %[[#r:]] = OpInBoundsAccessChain %[[#ptr_row]] %[[#]] %[[#]]
; CHECK: %[[#e:]] = OpAccessChain %[[#ptr_float]] %[[#r]] %[[#]]{{$}}
; CHECK: OpLoad %[[#float]] %[[#e]]
  %r = getelementptr inbounds [40 x i8], ptr addrspace(10) @arr, i32 %idx
  %e = getelementptr inbounds [4 x i8], ptr addrspace(10) %r, i64 0
  %v = load float, ptr addrspace(10) %e
  store float %v, ptr addrspace(10) @out
  ret void
}

attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
