// RUN: %tla_compile %s -o %t --mlir-print-ir-after=tla-lower-profiling 2>&1 | %filecheck %s --implicit-check-not=warning:

// MTE2 surrounds both regions. The same ID is available independently
// for MTE1 in the cube region and MTE3 in the vector region.
module {
  tla.func @trace_outer() {
    tla.prof_start
    tla.trace_start[<mte2>] 10
    "tla.cube"() ({
      tla.trace_start[<mte1>] 11
      tla.pipe_barrier[<cube>]
      tla.trace_end[<mte1>] 11
    }) : () -> ()
    "tla.vector"() ({
      tla.trace_start[<mte3>] 11
      tla.pipe_barrier[<mte3>]
      tla.trace_end[<mte3>] 11
    }) : () -> ()
    tla.trace_end[<mte2>] 10
    tla.prof_end
    tla.return
  }
}

// CHECK-LABEL: func.func @trace_outer_mix_aic
// CHECK: hivm.hir.set_ctrl true at ctrl[0]
// CHECK-NOT: PIPE_MTE3
// CHECK: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE2>{{.*}}symbol = "tla_trace_mte2"
// CHECK: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE1>{{.*}}symbol = "tla_trace_mte1"
// CHECK: hivm.hir.pipe_barrier[<PIPE_M>]
// CHECK: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE1>
// CHECK: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE2>
// CHECK-NOT: PIPE_MTE3
// CHECK: hivm.hir.set_ctrl false at ctrl[0]
// CHECK-LABEL: func.func @trace_outer_mix_aiv
// CHECK: hivm.hir.set_ctrl true at ctrl[0]
// CHECK: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE2>
// CHECK: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE3>{{.*}}symbol = "tla_trace_mte3"
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_MTE3>]
// CHECK: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE3>
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: %[[END:.*]] = arith.constant 3082 : i32
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK-NEXT: hivm.hir.custom {{.*}}#hivm.pipe<PIPE_MTE2>{{.*}}ins(%[[END]] : i32)
// CHECK-NEXT: hivm.hir.pipe_barrier[<PIPE_ALL>]
// CHECK: hivm.hir.set_ctrl false at ctrl[0]
