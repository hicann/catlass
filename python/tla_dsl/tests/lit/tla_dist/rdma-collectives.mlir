// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.

// RUN: %tla_compile --rdma-backend=XSCALE %s -o - | %filecheck %s
// RUN: %tla_compile --rdma-backend=XSCALE %s --mlir-print-ir-before=tla-lower-flag-barrier-to-hivm -o /dev/null 2>&1 | %filecheck %s --check-prefix=XSCALE
// RUN: %tla_compile --rdma-backend=HNS_1825 %s --mlir-print-ir-before=tla-lower-flag-barrier-to-hivm -o /dev/null 2>&1 | %filecheck %s --check-prefix=HNS
// RUN: sed 's/^module {/module attributes {tla_dist.rdma_backend = "XSCALE"} {/' %s | %tla_compile --rdma-backend=NONE - -o - | %filecheck %s
// RUN: not %tla_compile %s -o - 2>&1 | %filecheck %s --check-prefix=DISABLED
// RUN: not %tla_compile --rdma-backend=INVALID %s -o - 2>&1 | %filecheck %s --check-prefix=INVALID

!tile0 = !tla.tensor<!tla.layout<!tla.shape<8,16>, !tla.stride<16,1>, !tla.shape<8,16>, RowMajor>, !tla.coord<0,0>, !tla.ptr<f32, gm, 4>>
!tile1 = !tla.tensor<!tla.layout<!tla.shape<8,16>, !tla.stride<16,1>, !tla.shape<8,16>, RowMajor>, !tla.coord<0,0>, !tla.ptr<f32, ub, 256>>

module {
  tla.func @rdma_collectives(%team: i32, %src: !tile0) {
    %ub_ptr = tla.alloc_ptr{size_bytes = 512} -> !tla.ptr<f32, ub, 256>
    %scratch = tla.make_tensor_like %ub_ptr like %src layoutTag(<RowMajor>) : !tla.ptr<f32, ub, 256>, !tile0 -> !tile1
    "tla.vector"() ({
      tla_dist.sync %team, %scratch : !tile1 {transport = "rdma", event_id = 3 : i32}
      tla_dist.sync_all %scratch : !tile1 {transport = "rdma", event_id = 3 : i32}
      tla_dist.barrier %team, %scratch : !tile1 {transport = "rdma", event_id = 3 : i32}
      tla_dist.barrier_all %scratch : !tile1 {transport = "rdma", event_id = 3 : i32}
    }) : () -> ()
    tla.return
  }
}

// The four calls share one reservation per pipe pair. Only HNS_1825 polls CQEs with MTE2.
// XSCALE: tla.reserved_pipe_events = {{\[}}[#tla.pipe<scalar>, #tla.pipe<mte3>, 3 : i32], [#tla.pipe<mte3>, #tla.pipe<scalar>, 3 : i32]]
// HNS: tla.reserved_pipe_events = {{\[}}[#tla.pipe<scalar>, #tla.pipe<mte3>, 3 : i32], [#tla.pipe<mte3>, #tla.pipe<scalar>, 3 : i32], [#tla.pipe<mte2>, #tla.pipe<scalar>, 3 : i32]]
// CHECK-LABEL: func.func @rdma_collectives(
// CHECK-SAME: %[[TEAM:[a-zA-Z0-9_]+]]: i32,
// CHECK: call @tla_dist_rdma_sync(%[[TEAM]], {{.*}}) : (i32, i64, i32)
// CHECK: call @tla_dist_rdma_sync_all({{.*}}) : (i64, i32)
// CHECK: call @tla_dist_rdma_barrier(%[[TEAM]], {{.*}}) : (i32, i64, i32)
// CHECK: call @tla_dist_rdma_barrier_all({{.*}}) : (i64, i32)
// DISABLED: RDMA is not enabled for this module
// INVALID: expected tla_dist.rdma_backend to be NONE, XSCALE or HNS_1825
