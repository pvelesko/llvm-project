; An aggregate poison PHI operand must be defined in its incoming block.

; RUN: llc -O0 -mtriple=spirv64-unknown-unknown %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-unknown %s -o - -filetype=obj | spirv-val %}

; CHECK: OpPhi

define spir_kernel void @k(ptr addrspace(1) %p, i1 %c) {
entry:
  br i1 %c, label %then, label %join

then:
  %x = cmpxchg ptr addrspace(1) %p, i32 0, i32 1 monotonic monotonic, align 4
  br label %join

join:
  %phi = phi { i32, i1 } [ %x, %then ], [ poison, %entry ]
  %ok = extractvalue { i32, i1 } %phi, 1
  %z = zext i1 %ok to i32
  store i32 %z, ptr addrspace(1) %p, align 4
  ret void
}
