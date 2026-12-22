; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -S %s | FileCheck %s
; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape %s -o %t.bc
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A pointer argument only compared with null still binds a buffer, kept alive
; by a volatile load, so the runtime does not take it for a plain value.

; CHECK-LABEL: define spir_func void @cmp_only()
; CHECK: [[H:%[0-9]+]] = call {{.*}}@llvm.spv.resource.handlefrombinding{{.*}}ptr @.str.cmp_only.0.nul)
; CHECK: [[P:%[0-9]+]] = call ptr addrspace(11) @llvm.spv.resource.getpointer{{.*}} [[H]],
; CHECK: load volatile i32, ptr addrspace(11) [[P]]
define spir_kernel void @cmp_only(ptr addrspace(1) %nul, ptr addrspace(1) %out) {
  %c = icmp ne ptr addrspace(1) %nul, null
  %v = select i1 %c, i32 7, i32 3
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}
