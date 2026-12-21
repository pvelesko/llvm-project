; RUN: llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A packed by-value argument whose members sit at their natural offsets is
; placed in the argument block at its members' alignment.

; CHECK: OpMemberDecorate %[[#Args:]] 3 Offset 1208
; CHECK: OpMemberDecorate %[[#Args]] 4 Offset 1216
; CHECK: OpMemberDecorate %[[#Args]] 5 Offset 1232

%struct.P = type { [300 x float] }
%class.Box = type <{ i32, [4 x i8], double }>

define spir_kernel void @k(ptr byval(%struct.P) align 4 %p, i32 %n, i32 %n2, i32 %n3, ptr byval(%class.Box) align 8 %b, ptr addrspace(1) %o) {
  %x = load float, ptr %p, align 4
  %y = load double, ptr %b, align 8
  %z = fptrunc double %y to float
  %s = fadd float %x, %z
  store float %s, ptr addrspace(1) %o, align 4
  ret void
}
