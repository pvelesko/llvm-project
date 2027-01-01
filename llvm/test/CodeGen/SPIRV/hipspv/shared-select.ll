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

; Two offsets are compared as integers too, as a vectorizer's alias check does.
; CHECK-LABEL: define spir_func void @compare()
; CHECK: icmp ult i64
; CHECK: ret void
define spir_kernel void @compare(ptr addrspace(1) %o, i64 %a, i64 %b) {
  %x = getelementptr [4 x i8], ptr addrspace(3) getelementptr inbounds nuw (i8, ptr addrspace(3) @dyn, i64 72), i64 %a
  %y = getelementptr [4 x i8], ptr addrspace(3) @dyn, i64 %b
  %c = icmp ult ptr addrspace(3) %x, %y
  %r = select i1 %c, float 1.0, float 2.0
  store float %r, ptr addrspace(1) %o
  ret void
}

; Two pointers based on null need no variable to be compared as offsets.
; CHECK-LABEL: define spir_func void @compare_null()
; CHECK: ret void
define spir_kernel void @compare_null(ptr addrspace(1) %o, i64 %a) {
  %x = getelementptr [4 x i8], ptr addrspace(3) null, i64 %a
  %c = icmp ult ptr addrspace(3) %x, null
  %r = select i1 %c, float 1.0, float 2.0
  store float %r, ptr addrspace(1) %o
  ret void
}

; Offsets are followed through a loop's phi.
; CHECK-LABEL: define spir_func void @compare_phi()
; CHECK: icmp ult i64
; CHECK: ret void
define spir_kernel void @compare_phi(ptr addrspace(1) %o, i64 %n) {
entry:
  br label %loop
loop:
  %p = phi ptr addrspace(3) [ @dyn, %entry ], [ %next, %loop ]
  %next = getelementptr [4 x i8], ptr addrspace(3) %p, i64 1
  %c = icmp ult ptr addrspace(3) %next, getelementptr (i8, ptr addrspace(3) @dyn, i64 64)
  br i1 %c, label %loop, label %done
done:
  %r = select i1 %c, float 1.0, float 2.0
  store float %r, ptr addrspace(1) %o
  ret void
}

; A walking pointer of the byte array becomes a walking offset.
; CHECK-LABEL: define spir_func void @walk_phi()
; CHECK: phi i64
; CHECK-NOT: phi ptr addrspace(3)
; CHECK: ret void
define spir_kernel void @walk_phi(ptr addrspace(1) %o, i64 %n) {
entry:
  br label %loop
loop:
  %p = phi ptr addrspace(3) [ @dyn, %entry ], [ %next, %loop ]
  %v = load float, ptr addrspace(3) %p
  store float %v, ptr addrspace(1) %o
  %next = getelementptr [4 x i8], ptr addrspace(3) %p, i64 1
  %c = icmp ult ptr addrspace(3) %next, getelementptr (i8, ptr addrspace(3) @dyn, i64 64)
  br i1 %c, label %loop, label %done
done:
  ret void
}
