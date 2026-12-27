; RUN: %if spirv-tools %{ llc -O2 %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 --scalar-block-layout %}
; RUN: llc -O2 %s -o /dev/null

; The argument block is { %struct.S, i64 } and LLVM drops the all-zero step to
; the byval struct at its start; the access chains must still name that step.

target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(ptr byval(<{ i32, [4 x i8], i64, [16 x i64] }>) align 8 %s, ptr addrspace(1) %out, i64 %n) {
entry:
  %v = load <{ i32, [4 x i8], i64, [16 x i64] }>, ptr %s, align 8
  %f = extractvalue <{ i32, [4 x i8], i64, [16 x i64] }> %v, 2
  %r = add i64 %f, %n
  store i64 %r, ptr addrspace(1) %out, align 8
  ret void
}
