# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the L0 bytes, padding and guard fractals after a SmallC0 copy on Ascend 950."""

import argparse

import torch
import torch_npu  # noqa: F401

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel
def small_c0_copy(
    data: tla.Tensor,
    initial: tla.Tensor,
    identity: tla.Tensor,
    output: tla.Tensor,
    dtype: tla.Constexpr,
    width: tla.Constexpr,
    pack: tla.Constexpr,
    tag: tla.Constexpr,
    to_b: tla.Constexpr,
    valid: tla.Constexpr,
    pitch: tla.Constexpr,
) -> None:
    # Keep the pitch larger than the valid width to check the GM stride.
    if tla.const_expr(tag == tla.arch.nZSmallC0):
        layout = tla.make_layout(
            tla.make_shape(valid * pack, 17), tla.make_stride(1, pitch * pack), layoutTag=tla.arch.ColumnMajor
        )
    else:
        layout = tla.make_layout(
            tla.make_shape(17, valid * pack), tla.make_stride(pitch * pack, 1), layoutTag=tla.arch.RowMajor
        )
    src = tla.make_tensor(tla.recast_ptr(data.ptr, dtype=dtype), layout)
    l1_bytes = (17 * 4 * width + 31) // 32 * 32
    l1_ptr = tla.allocate(l1_bytes * pack // width, dtype, tla.AddressSpace.l1, 32)
    compact = tla.make_tensor_like(l1_ptr, src, layoutTag=tag)
    if tla.const_expr(pack == 2 and tag == tla.arch.nZSmallC0):
        # Read packed columns back as rows. FP4 has no transposed L0 route.
        rows = tla.make_layout(
            tla.make_shape(17, valid * pack), tla.make_stride(pitch * pack, 1), layoutTag=tla.arch.RowMajor
        )
        row_src = tla.make_tensor(tla.recast_ptr(data.ptr, dtype=dtype), rows)
        read_view = tla.make_tensor_like(l1_ptr, row_src, tla.arch.zNSmallC0)
    else:
        read_view = compact
    seed = tla.make_tensor_like(tla.allocate(2048, tla.Int8, tla.AddressSpace.l1, 512), initial, tla.arch.zN)
    eye = tla.make_tensor_like(tla.allocate(1024, tla.Int8, tla.AddressSpace.l1, 512), identity, tla.arch.zN)
    # Reserve four fractals. The copy writes at most three, including padding.
    if tla.const_expr(to_b):
        ptr = tla.allocate(2048, tla.Int8, tla.AddressSpace.l0b, 512)
        target = tla.make_tensor_like(tla.recast_ptr(ptr, dtype=dtype), read_view, tla.arch.nZ)
        a = tla.make_tensor_like(tla.allocate(1024, tla.Int8, tla.AddressSpace.l0a, 512), eye, tla.arch.zN)
        b = tla.make_tensor_like(ptr, initial, tla.arch.nZ)
    else:
        ptr = tla.allocate(2048, tla.Int8, tla.AddressSpace.l0a, 512)
        target = tla.make_tensor_like(tla.recast_ptr(ptr, dtype=dtype), read_view, tla.arch.zN)
        a = tla.make_tensor_like(ptr, initial, tla.arch.zN)
        b = tla.make_tensor_like(tla.allocate(1024, tla.Int8, tla.AddressSpace.l0b, 512), eye, tla.arch.nZ)
    acc = tla.make_tensor_like(tla.allocate(2048, tla.Int32, tla.AddressSpace.l0c, 1024), output, tla.arch.L0Clayout)
    staged = tla.flag("staged", tla.pipes.MTE2, tla.pipes.MTE1)
    loaded = tla.flag("loaded", tla.pipes.MTE1, tla.pipes.CUBE)
    produced = tla.flag("produced", tla.pipes.CUBE, tla.pipes.FIX)
    with tla.cube():
        tla.copy(compact, src)
        tla.copy(seed, initial)
        tla.copy(eye, identity)
        tla.set_flag(staged)
        tla.wait_flag(staged)
        if tla.const_expr(to_b):
            tla.copy(a, eye)
            tla.copy(b, seed)
        else:
            tla.copy(a, seed)
            tla.copy(b, eye)
        tla.pipe_barrier(tla.pipes.MTE1)
        tla.copy(target, read_view)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        # Multiplying the INT8 view by identity exposes all four fractals byte for byte.
        tla.mmad(acc, a, b, init_c=True)
        tla.set_flag(produced)
        tla.wait_flag(produced)
        tla.copy(output, acc)


def _expected(data, transpose, valid):
    groups, _, width = data.shape
    result = torch.full((64, 32), -91, dtype=torch.int32)
    per_block = 32 // width if transpose else 16
    blocks = (groups + per_block - 1) // per_block
    result[: blocks * 16] = 0
    if transpose:
        for group in range(groups):
            block, col = divmod(group, per_block)
            result[16 * block : 16 * block + valid, col * width : (col + 1) * width] = data[group, :valid]
    else:
        result[:groups, : valid * width] = data[:, :valid].reshape(groups, -1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--full", action="store_true", help="Check all supported dtype and destination combinations")
    args = parser.parse_args()
    device = f"npu:{args.device}"
    torch.npu.set_device(device)
    identity = torch.eye(32, dtype=torch.int8).to(device)
    generator = torch.Generator().manual_seed(71)
    row, col = tla.arch.zNSmallC0, tla.arch.nZSmallC0
    types = [
        (1, (tla.Bool, tla.Int8, tla.UInt8, tla.Float8E4M3FN, tla.Float8E5M2, tla.HiFloat8)),
        (2, (tla.Float16, tla.BFloat16, tla.Int16, tla.UInt16)),
        (4, (tla.Float32, tla.Int32, tla.UInt32)),
        (1, (tla.Float4E2M1, tla.Float4E1M2)),
    ]
    for width, dtypes in types:
        for dtype in dtypes if args.full else dtypes[:1]:
            pack = 2 if dtype in (tla.Float4E2M1, tla.Float4E1M2) else 1
            high = 2 if dtype == tla.Bool else 256
            base = torch.randint(high, (17, 6, width), generator=generator).to(torch.int8)
            routes = [(row, False, 3, base), (col, False, 4, base)]
            if pack == 1:
                routes.append((row, True, 2, base))
            if args.full and dtype == tla.Float32:
                for pitch in (65536, 65537):
                    wide = torch.zeros((17, pitch), dtype=torch.float32)
                    wide[:, :3] = torch.arange(1, 18)[:, None]
                    routes.append((row, False, 3, wide.view(torch.int8).reshape(17, pitch, width)))
            for tag, to_b, valid, data in routes:
                pitch = data.shape[1]
                expected = _expected(data, to_b or (tag == col and pack == 1), valid)
                if to_b:
                    expected = expected.T
                src = data.reshape(17, -1).to(device)
                initial = torch.full(expected.shape, -91, dtype=torch.int8, device=device)
                output = torch.empty(expected.shape, dtype=torch.int32, device=device)
                tensors = tuple(
                    from_dlpack(t, layout_tag=tla.arch.RowMajor, assumed_align=32)
                    for t in (src, initial, identity, output)
                )
                kernel = tla.compile(
                    small_c0_copy, *tensors, dtype, width, pack, tag, to_b, valid, pitch, options="--npu-arch 3510"
                )
                kernel(*tensors, block_num=1)
                target = "L0B" if to_b else "L0A"
                if pack == 2 and tag == col:
                    target = "L1 (raw readback)"
                label = f"{dtype.__name__} {tag} -> {target} pitch={pitch}"
                torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0, msg=lambda msg: f"{label}: {msg}")
                print(f"{label} PASS")


if __name__ == "__main__":
    main()
