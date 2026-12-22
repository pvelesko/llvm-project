; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -S %s | FileCheck %s
; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape %s -o %t.bc
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A pointer chosen between two arguments and compared with null is null when
; the chosen argument's address is.

; CHECK-LABEL: define spir_func void @select_null(
; CHECK-NOT: icmp {{.*}}ptr
; CHECK: [[A:%[0-9]+]] = select i1 %c, i64 %{{.*}}, i64 %{{.*}}
; CHECK: icmp ne i64 [[A]], 0
define spir_kernel void @select_null(ptr addrspace(1) %a, ptr addrspace(1) %b, i32 %j) {
  %c = icmp slt i32 %j, 3
  %p = select i1 %c, ptr addrspace(1) %a, ptr addrspace(1) %b
  %n = icmp ne ptr addrspace(1) %p, null
  br i1 %n, label %body, label %exit
body:
  store float 1.0, ptr addrspace(1) %a, align 4
  store float 2.0, ptr addrspace(1) %b, align 4
  br label %exit
exit:
  ret void
}
