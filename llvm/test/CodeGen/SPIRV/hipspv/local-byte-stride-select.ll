; A struct local stepped through byte by byte, with lifetime markers and a load
; through a select of two such locals.

; RUN: llc -O2 -mtriple=spirv64-unknown-chipstar-shadervulkan %s -o - -filetype=obj -o %t.spv
; RUN: %if spirv-tools %{ spirv-val --target-env vulkan1.3 %t.spv %}

%struct.s = type { double, [3 x double] }

define spir_kernel void @k(ptr addrspace(1) %out, i64 %i, i1 %c) {
  %a = alloca %struct.s, align 8
  %b = alloca %struct.s, align 8
  call void @llvm.lifetime.start.p0(ptr %a)
  %pa = getelementptr inbounds i8, ptr %a, i64 %i
  store double 1.0, ptr %pa, align 8
  %pb = getelementptr inbounds i8, ptr %b, i64 %i
  store double 2.0, ptr %pb, align 8
  %a8 = getelementptr inbounds i8, ptr %a, i64 8
  %b8 = getelementptr inbounds i8, ptr %b, i64 8
  %s = select i1 %c, ptr %a8, ptr %b8
  %v = load i64, ptr %s, align 8
  call void @llvm.lifetime.end.p0(ptr %a)
  store i64 %v, ptr addrspace(1) %out, align 8
  ret void
}
