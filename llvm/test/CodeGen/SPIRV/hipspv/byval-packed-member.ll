; RUN: llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A packed member that needs tail padding takes the padding after it, so that
; a by-value argument holding it is aligned in the argument block.

; CHECK: OpMemberDecorate %[[#Args:]] 3 Offset 16

%A = type <{ i64, i32 }>
%B = type { %A, [4 x i8] }
%F = type { %B, %B }

define spir_kernel void @k(i32 %a, i32 %b, i32 %c, ptr byval(%F) align 8 %f, ptr addrspace(1) %o) {
  %p = getelementptr inbounds i8, ptr %f, i64 16
  %x = load i64, ptr %p, align 8
  %y = getelementptr inbounds i8, ptr %f, i64 24
  %z = load i32, ptr %y, align 8
  %e = zext i32 %z to i64
  %s = add i64 %x, %e
  store i64 %s, ptr addrspace(1) %o, align 8
  ret void
}
