; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -S %s | FileCheck %s
; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s --check-prefix=SPV
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A select between offsets of one shared variable selects the offset: OpSelect
; of a Workgroup pointer needs VariablePointers.

; SPV-NOT: OpSelect %_ptr_Workgroup

@dyn = internal addrspace(3) global [65536 x i8] poison, align 8

; CHECK-LABEL: define spir_func void @two_offsets()
; CHECK-NOT: select {{.*}}ptr addrspace(3)
; CHECK: ret void
define spir_kernel void @two_offsets(ptr addrspace(1) %o, i64 %a, i64 %b, i1 %c) {
  %x = getelementptr i8, ptr addrspace(3) @dyn, i64 %a
  %y = getelementptr i8, ptr addrspace(3) @dyn, i64 %b
  %p = select i1 %c, ptr addrspace(3) %x, ptr addrspace(3) %y
  %v = load i8, ptr addrspace(3) %p
  store i8 %v, ptr addrspace(1) %o
  ret void
}

; Null stays distinct from offset zero.
; CHECK-LABEL: define spir_func void @or_null()
; CHECK-NOT: select {{.*}}ptr addrspace(3)
; CHECK: icmp eq i64 {{.*}}, 0
; CHECK: ret void
define spir_kernel void @or_null(ptr addrspace(1) %o, i64 %a, i1 %c, i1 %d) {
  %x = getelementptr i8, ptr addrspace(3) @dyn, i64 %a
  %p = select i1 %c, ptr addrspace(3) %x, ptr addrspace(3) null
  %q = select i1 %d, ptr addrspace(3) %p, ptr addrspace(3) @dyn
  %g = getelementptr i8, ptr addrspace(3) %q, i64 4
  %n = icmp eq ptr addrspace(3) %q, null
  br i1 %n, label %e, label %l
l:
  %v = load i8, ptr addrspace(3) %g
  store i8 %v, ptr addrspace(1) %o
  br label %e
e:
  ret void
}
