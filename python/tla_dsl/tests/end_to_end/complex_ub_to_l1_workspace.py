# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check a caller-supplied workspace for nonaligned complex UB-to-L1 ND2NZ."""

import argparse

import torch

from catlass import tla
from catlass.tla.runtime import from_dlpack


@tla.kernel(core_ratio=tla.arch.C1V2)
def transfer(
    source: tla.Tensor,
    workspace: tla.Tensor,
    initial: tla.Tensor,
    output: tla.Tensor,
    rows: tla.Constexpr,
    columns: tla.Constexpr,
    source_pitch: tla.Constexpr,
    gm_pitch: tla.Constexpr,
    element_bytes: tla.Constexpr,
) -> None:
    c0 = 32 // element_bytes
    padded_columns = (columns + c0 - 1) // c0 * c0
    padded_rows = (rows + 15) // 16 * 16
    output_bytes = padded_rows * padded_columns * element_bytes
    input_bytes = rows * source_pitch * element_bytes
    ub_source = tla.allocate(input_bytes, tla.UInt8, tla.AddressSpace.ub, 32)
    ub_output = tla.allocate(output_bytes, tla.UInt8, tla.AddressSpace.ub, 32)
    l1_ptr = tla.allocate(output_bytes, tla.UInt8, tla.AddressSpace.l1, 512)
    source_flat = tla.make_tensor_like(ub_source, source, tla.arch.VectorLayout)
    ub_readback = tla.make_tensor_like(ub_output, output, tla.arch.VectorLayout)
    l1_readback = tla.make_tensor_like(l1_ptr, output, tla.arch.VectorLayout)
    staged = tla.cross_flag("staged", mode=4)
    readback = tla.cross_flag("readback", mode=4)
    l1_loaded = tla.flag("l1_loaded", tla.pipes.MTE2, tla.pipes.MTE1)
    cache = tla.params.CachePolicy.DISABLE

    if tla.const_expr(element_bytes == 4):
        dtype = tla.ComplexFloat16
        ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.MTE3)
    else:
        dtype = tla.ComplexFloat32
        ub_loaded = tla.flag("ub_loaded", tla.pipes.MTE2, tla.pipes.SCALAR)
        packed = tla.flag("packed", tla.pipes.SCALAR, tla.pipes.MTE3)

    logical_shape = tla.make_shape(rows, columns)
    src_layout = tla.make_layout(
        tla.make_shape(rows, source_pitch),
        tla.make_stride(source_pitch, 1),
        origin_shape=logical_shape,
    )
    l1_layout = tla.make_layout_with_tag((rows, columns), dtype, tla.arch.zN)
    ub_complex = tla.make_tensor(tla.recast_ptr(ub_source, dtype=dtype), src_layout)
    l1_complex = tla.make_tensor(tla.recast_ptr(l1_ptr, dtype=dtype), l1_layout)

    if tla.const_expr(element_bytes == 4):
        gm_layout = tla.make_layout(
            tla.make_shape(rows, gm_pitch),
            tla.make_stride(gm_pitch, 1),
            origin_shape=logical_shape,
        )
        ub_tile = tla.make_tensor(tla.recast_ptr(ub_complex.ptr, dtype=tla.Float32), src_layout)
        gm_tile = tla.make_tensor(tla.recast_ptr(workspace.ptr, dtype=tla.Float32), gm_layout)
        l1_tile = tla.make_tensor(tla.recast_ptr(l1_complex.ptr, dtype=tla.Float32), l1_layout)
    else:
        ub_packed = tla.allocate(output_bytes, tla.UInt8, tla.AddressSpace.ub, 32)
        src_words = tla.make_tensor(
            tla.recast_ptr(ub_complex.ptr, dtype=tla.UInt32),
            tla.make_layout(tla.make_shape(input_bytes // 4), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
        )
        nz_words = tla.make_tensor(
            tla.recast_ptr(ub_packed, dtype=tla.UInt32),
            tla.make_layout(tla.make_shape(output_bytes // 4), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
        )
        ub_tile = tla.make_tensor_like(ub_packed, workspace, tla.arch.VectorLayout)
        gm_tile = workspace
        l1_tile = tla.make_tensor_like(
            tla.recast_ptr(l1_complex.ptr, dtype=tla.UInt8), workspace, tla.arch.VectorLayout
        )

    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.copy(source_flat, source)
            tla.set_flag(ub_loaded)
            tla.wait_flag(ub_loaded)
            if tla.const_expr(element_bytes == 8):
                # A complex64 occupies two consecutive B32 words in each four-element C0 block.
                for row in range(padded_rows):
                    for col in range(padded_columns):
                        nz_index = col // c0 * padded_rows * c0 + row * c0 + col % c0
                        if row < rows and col < columns:
                            nd_index = row * source_pitch + col
                            nz_words[2 * nz_index] = src_words[2 * nd_index]
                            nz_words[2 * nz_index + 1] = src_words[2 * nd_index + 1]
                        else:
                            nz_words[2 * nz_index] = tla.UInt32(0)
                            nz_words[2 * nz_index + 1] = tla.UInt32(0)
                tla.set_flag(packed)
                tla.wait_flag(packed)
            tla.copy(gm_tile, ub_tile, cache_policy=cache)
            tla.cross_core_set_flag(staged, tla.pipes.MTE3, aiv_id=0)
            tla.cross_core_wait_flag(readback, tla.pipes.MTE3, aiv_id=0)
            tla.copy(output, ub_readback)
    with tla.cube():
        tla.copy(l1_readback, initial)
        tla.cross_core_wait_flag(staged, tla.pipes.MTE2, aiv_id=0)
        tla.copy(l1_tile, gm_tile, cache_policy=cache)
        tla.set_flag(l1_loaded)
        tla.wait_flag(l1_loaded)
        tla.copy(ub_readback, l1_readback)
        tla.cross_core_set_flag(readback, tla.pipes.MTE1, aiv_id=0)


def bind(tensor):
    return from_dlpack(tensor, layout_tag=tla.arch.VectorLayout, assumed_align=32)


def main():
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    device = f"npu:{args.device}"
    torch.npu.set_device(device)
    generator = torch.Generator().manual_seed(27)
    for elem, rows, cols, src_pitch, gm_pitch in ((4, 13, 13, 24, 21), (8, 13, 7, 12, 0)):
        c0 = 32 // elem
        padded_cols = (cols + c0 - 1) // c0 * c0
        padded_rows = (rows + 15) // 16 * 16
        source = torch.randint(1, 256, (rows, src_pitch, elem), dtype=torch.uint8, generator=generator)
        workspace_elems = rows * gm_pitch if elem == 4 else padded_rows * padded_cols
        workspace = torch.full((workspace_elems * elem,), 0xA5, dtype=torch.uint8)
        physical = (padded_rows, padded_cols, elem)
        expected_nd = torch.zeros(physical, dtype=torch.uint8)
        expected_nd[:rows, :cols] = source[:, :cols]
        expected_nz = expected_nd.reshape(padded_rows, -1, c0, elem).permute(1, 0, 2, 3).contiguous()
        workspace_npu = workspace.to(device)
        output = torch.empty(expected_nz.numel(), dtype=torch.uint8, device=device)
        initial = torch.full_like(output, 0xB6)
        tensors = (bind(source.flatten().to(device)), bind(workspace_npu), bind(initial), bind(output))
        compiled = tla.compile(transfer, *tensors, rows, cols, src_pitch, gm_pitch, elem, options="--npu-arch 3510")
        compiled(*tensors, block_num=1)
        actual = output.cpu().reshape_as(expected_nz)
        expected_workspace = workspace.clone()
        if elem == 4:
            expected_workspace.reshape(rows, gm_pitch, elem)[:, :cols] = source[:, :cols]
            # ND2NZ transfers the logical rows and fills their column tails.
            torch.testing.assert_close(actual[:, :rows], expected_nz[:, :rows], atol=0, rtol=0)
            torch.testing.assert_close(actual[:, rows:], torch.full_like(actual[:, rows:], 0xB6), atol=0, rtol=0)
        else:
            expected_workspace = expected_nz.flatten()
            torch.testing.assert_close(actual, expected_nz, atol=0, rtol=0)
        torch.testing.assert_close(workspace_npu.cpu(), expected_workspace, atol=0, rtol=0)
        print(
            f"Complex{elem * 8} {rows}x{cols}, {cols * elem} valid row bytes: workspace and NZ output match bitwise, zero tail PASS",
            flush=True,
        )


if __name__ == "__main__":
    main()
