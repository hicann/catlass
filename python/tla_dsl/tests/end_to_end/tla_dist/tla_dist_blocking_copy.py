# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check blocking transfers with explicit parameters on Ascend 950.

torchrun --standalone --nproc-per-node=2 tla_dist_blocking_copy.py --transport mte
Use --transport udma or rdma to also exercise explicit QP 1.
"""

from dataclasses import dataclass

from catlass import tla, tla_dist


@dataclass(frozen=True)
class CopyCase:
    mode: str
    transport: str

    @property
    def name(self):
        return f"{self.transport}/{self.mode}"


@tla.kernel
def blocking_copy(dst: tla.Tensor, src: tla.Tensor, peer: tla.Int32, case: tla.Constexpr[CopyCase]):
    buf = tla.allocate(5 * 16, tla.Float32, tla.AddressSpace.ub, 32)
    ub = tla.make_tensor(
        buf, tla.make_layout(tla.make_shape(5, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor)
    )
    # Keep the first UB row live. The 128-byte MTE tile forces two chunks per 192-byte copy.
    row = tla.make_shape(1, 16)
    guard = tla.tile_view(ub, row, tla.make_coord(0, 0))
    tile = tla.get_tile(ub, tla.make_coord(1, 0), tla.make_shape(4 if case.transport == "udma" else 2, 16))
    if tla.const_expr(case.transport == "mte"):
        params = tla_dist.params.MTERemoteCopyParams(ub_workspace=tile, event_id=1)
    elif tla.const_expr(case.transport == "udma"):
        params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=tile, event_id=1, qp_idx=1)
    else:
        params = tla_dist.params.RDMARemoteCopyParams(ub_workspace=tile, event_id=1, qp_idx=1)
    with tla.vector():
        # Leave the last rank idle so two ranks distinguish PUT from GET.
        if tla.arch.sub_block_idx() == 0 and peer != 0:
            tla.copy(guard, tla.tile_view(src, row, tla.make_coord(6, 0)))
            tla.pipe_barrier(tla.pipes.ALL)
            for i in tla.range_constexpr(2):
                shape = tla.make_shape(3, 16)
                source = tla.tile_view(src, shape, tla.make_coord(i, 0))
                target = tla.tile_view(dst, shape, tla.make_coord(i, 0))
                if tla.const_expr(case.mode == "get"):
                    tla_dist.get(target, source, peer, params)
                else:
                    tla_dist.put(target, source, peer, params)
            tla.copy(tla.tile_view(dst, row, tla.make_coord(6, 0)), guard)


def iter_cases(transport):
    for mode in ("get", "put"):
        yield CopyCase(mode, transport)


def _run(runtime, allocate, case):
    torch = runtime.torch
    rank = runtime.rank
    peer = (rank + 1) % runtime.world_size
    error = None
    try:
        # Two contiguous 3x16 transfers and a local guard row.
        src = allocate((7, 16))
        dst = allocate((7, 16))
        values = torch.arange(7 * 16, dtype=torch.float32).reshape(7, 16)
        src.copy_(values + rank * 1000)
        dst.fill_(-7.0)
        args = (
            tla.from_dlpack(dst, layout_tag=tla.arch.RowMajor),
            tla.from_dlpack(src, layout_tag=tla.arch.RowMajor),
            tla.Int32(peer),
        )
    except Exception as exc:
        error = f"input preparation failed: {type(exc).__name__}: {exc}"
    runtime.check_errors(error)
    artifact = runtime.compile(blocking_copy, *args, case)
    runtime.launch(artifact, *args)

    expected = torch.full((7, 16), -7.0)
    if peer != 0:
        expected[6] = values[6] + rank * 1000
    if case.mode == "get" and peer != 0:
        expected[:6] = values[:6] + peer * 1000
    if case.mode == "put" and rank != 0:
        expected[:6] = values[:6] + (rank - 1) * 1000
    runtime.assert_equal(dst, expected)
    runtime.assert_equal(src, values + rank * 1000)


if __name__ == "__main__":
    from tla_dist_runtime import run_cases

    run_cases(__doc__, iter_cases, _run, transports=("mte", "udma", "rdma"))
