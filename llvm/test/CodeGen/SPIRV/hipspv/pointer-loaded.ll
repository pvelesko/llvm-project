; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -S %s | FileCheck %s
; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape %s -o %t.bc
; RUN: llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan --spirv-ext=+SPV_EXT_shader_atomic_float_add %t.bc -o - | FileCheck %s --check-prefix=SPV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A kernel that loads a pointer to buffer memory from memory works on 64-bit
; addresses: each pointer argument passes its address after its offset, and
; every access goes through a physical storage buffer pointer. The accesses
; are volatile: other invocations write the memory between barriers.

; SPV-DAG: OpCapability PhysicalStorageBufferAddressesEXT
; SPV-DAG: OpMemoryModel PhysicalStorageBuffer64EXT GLSL450
; SPV-DAG: OpTypePointer PhysicalStorageBufferEXT
; SPV-DAG: OpConvertUToPtr
; SPV-DAG: OpLoad %[[#]] %[[#]] Volatile|Aligned 8
; SPV-DAG: OpStore %[[#]] %[[#]] Volatile|Aligned 4
; SPV-DAG: OpStore %[[#]] %[[#]] Volatile|Aligned 16
; SPV-NOT: OpAtomicFAddEXT

; CHECK: %load_ptr.pc = type { { i64, i64 } }
; CHECK: %plain.pc = type { i64 }

; CHECK-LABEL: define spir_func void @load_ptr()
; CHECK: load volatile i32, ptr addrspace(11)
; CHECK: %[[#A:]] = load i64, ptr addrspace(13) getelementptr inbounds nuw (i8, ptr addrspace(13) @load_ptr.pc, i64 8)
; CHECK: %[[#PP:]] = inttoptr i64 %[[#A]] to ptr addrspace(14)
; CHECK: %[[#P:]] = load volatile i64, ptr addrspace(14) %[[#PP]], align 8
; CHECK: %[[#Q:]] = inttoptr i64 %[[#P]] to ptr addrspace(14)
; CHECK: store volatile i32 1, ptr addrspace(14) %[[#Q]], align 4
; CHECK-NOT: addrspace(1)
define spir_kernel void @load_ptr(ptr addrspace(1) %pp) {
  %p = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  store i32 1, ptr addrspace(1) %p, align 4
  ret void
}

; A loaded pointer is stored as the address it is.
; CHECK-LABEL: define spir_func void @store_loaded()
; CHECK: %[[#V:]] = load volatile i64, ptr addrspace(14) %[[#]], align 8
; CHECK: store volatile i64 %[[#V]], ptr addrspace(14) %[[#]], align 8
; CHECK-NOT: addrspace(1)
define spir_kernel void @store_loaded(ptr addrspace(1) %pp, ptr addrspace(1) %out) {
  %v = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  store ptr addrspace(1) %v, ptr addrspace(1) %out, align 8
  ret void
}

; A list walk: the argument and the loaded generic pointer meet in a phi, and
; a field offset is added to the address.
; CHECK-LABEL: define spir_func void @walk()
; CHECK: %[[#N:]] = phi i64 [ %[[#]], %entry ], [ %[[#NEXT:]], %body ]
; CHECK: icmp ne i64 %[[#N]], 0
; CHECK: %[[#F:]] = add i64 %[[#N]], 8
; CHECK: inttoptr i64 %[[#F]] to ptr addrspace(14)
; CHECK: %[[#NEXT]] = load volatile i64, ptr addrspace(14)
; CHECK-NOT: addrspace(4)
define spir_kernel void @walk(ptr addrspace(1) %head, ptr addrspace(1) %out) {
entry:
  %h = addrspacecast ptr addrspace(1) %head to ptr addrspace(4)
  br label %cond

cond:
  %n = phi ptr addrspace(4) [ %h, %entry ], [ %next, %body ]
  %s = phi i32 [ 0, %entry ], [ %add, %body ]
  %c = icmp ne ptr addrspace(4) %n, null
  br i1 %c, label %body, label %end

body:
  %vp = getelementptr inbounds { ptr addrspace(4), i32 }, ptr addrspace(4) %n, i32 0, i32 1
  %v = load i32, ptr addrspace(4) %vp, align 8
  %add = add i32 %s, %v
  %next = load ptr addrspace(4), ptr addrspace(4) %n, align 8
  br label %cond

end:
  store i32 %s, ptr addrspace(1) %out, align 4
  ret void
}

; A vector store is aligned too, and a floating-point atomic becomes a
; compare-exchange loop on its bits: not every device has the float atomics.
; CHECK-LABEL: define spir_func void @vec_and_fadd()
; CHECK: store volatile <4 x float> zeroinitializer, ptr addrspace(14) %[[#]], align 16
; CHECK: cmpxchg ptr addrspace(14) %[[#]], i32
; CHECK-NOT: atomicrmw
define spir_kernel void @vec_and_fadd(ptr addrspace(1) %pp) {
  %p = load ptr addrspace(1), ptr addrspace(1) %pp, align 8
  store <4 x float> zeroinitializer, ptr addrspace(1) %p, align 16
  %old = atomicrmw fadd ptr addrspace(1) %p, float 1.0 syncscope("device") monotonic, align 4
  ret void
}

; A kernel without such a load keeps logical addressing.
; CHECK-LABEL: define spir_func void @plain()
; CHECK: llvm.spv.resource.getpointer
; CHECK-NOT: addrspace(14)
define spir_kernel void @plain(ptr addrspace(1) %p) {
  store i32 1, ptr addrspace(1) %p, align 4
  ret void
}
