; RUN: opt -S -mtriple=spirv-unknown-vulkan1.3-compute -passes=hipspv-lower-to-hlsl-shape %s | FileCheck %s
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A pointer to global memory kept in shared memory is kept as its address.

; CHECK: @wf = internal addrspace(3) global [4 x { i64 }] poison

%struct.wf = type { ptr addrspace(4) }

@wf = internal addrspace(3) global [4 x %struct.wf] undef, align 8

; CHECK-LABEL: define {{.*}} @k()
; CHECK: store i64 %{{.*}}, ptr addrspace(3) %{{.*}}
; CHECK: load i64, ptr addrspace(3)
; CHECK: inttoptr i64 %{{.*}} to ptr addrspace(14)
; CHECK-NOT: __hipspv_error
define spir_kernel void @k(ptr addrspace(1) %out, ptr addrspace(1) %glob, i64 %i) {
  %g = addrspacecast ptr addrspace(1) %glob to ptr addrspace(4)
  %slot = getelementptr inbounds [4 x %struct.wf], ptr addrspace(3) @wf, i64 0, i64 %i
  store ptr addrspace(4) %g, ptr addrspace(3) %slot, align 8
  %p = load ptr addrspace(4), ptr addrspace(3) getelementptr inbounds ([4 x %struct.wf], ptr addrspace(3) @wf, i64 0, i64 1), align 8
  %v = load i16, ptr addrspace(4) %p, align 2
  store i16 %v, ptr addrspace(1) %out, align 2
  ret void
}
