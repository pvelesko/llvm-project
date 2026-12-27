; RUN: llc -O2 %s -o - -stop-after=codegenprepare | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 --scalar-block-layout %}

; CodeGenPrepare must not rebuild a GEP next to the store: logical SPIR-V has no
; pointer arithmetic, so the emitter dropped the offset.

target triple = "spirv64-unknown-chipstar-shadervulkan"

define spir_kernel void @k(i64 %base, i64 %off, i1 %c) {
; CHECK-NOT: getelementptr i8, ptr addrspace
entry:
  %addr = add i64 %base, %off
  %p = inttoptr i64 %addr to ptr addrspace(14)
  br i1 %c, label %then, label %exit

then:
  store volatile i8 7, ptr addrspace(14) %p, align 1
  br label %exit

exit:
  ret void
}
