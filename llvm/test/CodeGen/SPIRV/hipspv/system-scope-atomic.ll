; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; Vulkan has no CrossDevice scope: the system scope is the device's.

; CHECK-DAG: %[[#Int:]] = OpTypeInt 32 0
; CHECK-DAG: %[[#Device:]] = OpConstant{{(Null)?}} %[[#Int]]{{( 1)?}}
; CHECK: OpAtomicIAdd %[[#Int]] %[[#]] %[[#Device]]

@g = internal addrspace(3) global i32 poison, align 4

define spir_kernel void @k() {
  %r = atomicrmw add ptr addrspace(3) @g, i32 1 monotonic, align 4
  ret void
}
