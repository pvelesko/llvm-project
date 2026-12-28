; RUN: llc -O0 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: llc -O2 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - | FileCheck %s
; RUN: %if spirv-tools %{ llc -O2 -mtriple=spirv-unknown-vulkan1.3-compute %s -o - -filetype=obj | spirv-val --target-env vulkan1.3 %}

; A conditional branch and a switch share a successor: the switch needs a merge
; block that the branch does not enter.
; CHECK: OpSwitch

target triple = "spirv-unknown-vulkan1.3-compute"
define internal i32 @f(i1 %c, i32 %x) {
entry:
  br i1 %c, label %sw, label %other
other:
  br label %exit
sw:
  switch i32 %x, label %exit [
    i32 1, label %other
    i32 2, label %a
  ]
a:
  br label %exit
exit:
  %r = phi i32 [ 1, %other ], [ 2, %sw ], [ 3, %a ]
  ret i32 %r
}
define void @main() #0 {
entry:
  %r = call i32 @f(i1 true, i32 1)
  ret void
}
attributes #0 = { "hlsl.numthreads"="1,1,1" "hlsl.shader"="compute" }
