; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape -S %s | FileCheck %s
; RUN: opt -mtriple=spirv64-unknown-chipstar-shadervulkan -passes=hipspv-lower-to-hlsl-shape %s -o %t.bc
; RUN: llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - | FileCheck %s --check-prefix=SPV
; RUN: %if spirv-tools %{ llc -O0 -mtriple=spirv64-unknown-chipstar-shadervulkan %t.bc -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A scalar access aligned below its size, as an i32 read at a byte offset of an
; int8_t buffer, is one access per byte: a buffer view is indexed in units of
; its element type.

; SPV-NOT: OpUnreachable

; CHECK-LABEL: define spir_func void @load_i32()
; CHECK-COUNT-4: load i8, ptr addrspace(11)
; CHECK-NOT: load i32, ptr addrspace(11)
; CHECK-LABEL: define spir_func void @store_i16()
; CHECK-COUNT-2: store i8 {{.*}}, ptr addrspace(11)
define spir_kernel void @load_i32(ptr addrspace(1) %p, ptr addrspace(1) %out, i64 %i) {
  %a = getelementptr i8, ptr addrspace(1) %p, i64 %i
  %v = load i32, ptr addrspace(1) %a, align 1
  store i32 %v, ptr addrspace(1) %out, align 4
  ret void
}

define spir_kernel void @store_i16(ptr addrspace(1) %p, i16 %v, i64 %i) {
  %a = getelementptr i8, ptr addrspace(1) %p, i64 %i
  store i16 %v, ptr addrspace(1) %a, align 1
  ret void
}

; Floating point is split as the integer of the same width.
; CHECK-LABEL: define spir_func void @copy_f64()
; CHECK-COUNT-8: load i8, ptr addrspace(11)
; CHECK: bitcast i64 {{.*}} to double
; CHECK-LABEL: define spir_func void @store_f32()
; CHECK: bitcast float {{.*}} to i32
; CHECK-COUNT-4: store i8 {{.*}}, ptr addrspace(11)
define spir_kernel void @copy_f64(ptr addrspace(1) %p, ptr addrspace(1) %out, i64 %i) {
  %a = getelementptr i8, ptr addrspace(1) %p, i64 %i
  %v = load double, ptr addrspace(1) %a, align 1
  store double %v, ptr addrspace(1) %out, align 8
  ret void
}

define spir_kernel void @store_f32(ptr addrspace(1) %p, float %v, i64 %i) {
  %a = getelementptr i8, ptr addrspace(1) %p, i64 %i
  store float %v, ptr addrspace(1) %a, align 1
  ret void
}

; A pointer read from memory is generic: an i64 aligned to 4 is two i32.
; CHECK-LABEL: define spir_func void @loaded_ptr_i64()
; CHECK-COUNT-2: load volatile i32, ptr addrspace({{[0-9]+}}) {{.*}}, align 4
; CHECK-COUNT-2: store volatile i32 {{.*}}, align 4
; CHECK: ret void
define spir_kernel void @loaded_ptr_i64(ptr addrspace(1) %s) {
  %p = load ptr addrspace(4), ptr addrspace(1) %s, align 8
  %v = load i64, ptr addrspace(4) %p, align 4
  %q = getelementptr i8, ptr addrspace(4) %p, i64 12
  store i64 %v, ptr addrspace(4) %q, align 4
  ret void
}
