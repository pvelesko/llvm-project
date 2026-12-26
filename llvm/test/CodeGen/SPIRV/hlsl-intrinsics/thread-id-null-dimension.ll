; RUN: llc -O2 -verify-machineinstrs -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s

; The atomic's zero semantics become OpConstantNull before the builtin's
; dimension operand, which shares that constant, is selected.

; CHECK: OpCompositeExtract %{{.*}} %{{.*}} 0

declare spir_func i64 @_Z12get_local_idj(i32)

define spir_kernel void @k(ptr addrspace(1) %p) {
  %i = call spir_func i64 @_Z12get_local_idj(i32 0)
  %g = getelementptr i32, ptr addrspace(1) %p, i64 %i
  %s = shl i32 0, 0
  %old = atomicrmw add ptr addrspace(1) %g, i32 1 syncscope("device") monotonic
  ret void
}
