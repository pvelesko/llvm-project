; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -S %s | FileCheck %s
; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape %s -o %t.bc
; RUN: llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - | FileCheck %s --check-prefix=SPV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; The buffer of large private arrays (the __chip_localmem argument) passes its
; address like any other pointer argument, so a kernel that also loads a
; pointer from memory lowers.

; SPV-DAG: OpCapability PhysicalStorageBufferAddressesEXT

; CHECK: %load_ptr_localmem.pc = type { { i64, i64 }, { i64, i64 } }
; CHECK-LABEL: define spir_func void @load_ptr_localmem()
; CHECK-NOT: addrspace(1)
define spir_kernel void @load_ptr_localmem(ptr addrspace(1) %pp, ptr addrspace(1) %__chip_localmem_4096) {
  %p = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  store i32 1, ptr addrspace(1) %p, align 4
  store i32 2, ptr addrspace(1) %__chip_localmem_4096, align 4
  ret void
}
