# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Validate complex RowMajor DMA transfers and slice-based layout conversions."""

from __future__ import annotations

import argparse

import catlass.tla as tla


@tla.kernel(auto_sync="v0")
def copy_rows(src: tla.Tensor, dst: tla.Tensor, width: tla.Constexpr, pad: tla.Constexpr, bits: tla.Constexpr):
    dtype = src.element_type
    c0 = 256 // dtype.width
    src_pitch = 2 * c0 + 3
    dst_pitch = 2 * c0 + 5
    out_width = width + pad
    src_layout = tla.make_layout(tla.make_shape(3, width), tla.make_stride(src_pitch, 1), layoutTag=tla.arch.RowMajor)
    dst_layout = tla.make_layout(
        tla.make_shape(3, out_width), tla.make_stride(dst_pitch, 1), layoutTag=tla.arch.RowMajor
    )
    ub = tla.make_tensor(
        tla.allocate(4 * 2 * c0, dtype, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(3, out_width), tla.make_stride(2 * c0, 1), layoutTag=tla.arch.RowMajor),
        tla.make_coord(1, c0),
    )
    with tla.vector():
        for batch in tla.range(2):
            gm_src = tla.make_tensor(src.ptr + batch * 3 * src_pitch + 1, src_layout)
            gm_dst = tla.make_tensor(dst.ptr + batch * 3 * dst_pitch + 2, dst_layout)
            if tla.const_expr(pad == 0):
                tla.copy(ub, gm_src)
            else:
                tla.copy(ub, gm_src, tla.params.CopyPadParams(right_padding=pad, padding_value=bits))
            tla.copy(gm_dst, ub)


@tla.kernel(auto_sync="v0")
def copy_fractals(
    nd_src: tla.Tensor, nz_result: tla.Tensor, nz_src: tla.Tensor, nd_result: tla.Tensor, chunk: tla.Constexpr
):
    dtype = nd_src.element_type
    rows = 3
    width = 2 * chunk - 1
    flat = tla.make_layout(tla.make_shape(2 * rows * chunk), tla.make_stride(1))
    out = tla.make_tensor(tla.allocate(2 * rows * chunk, dtype, tla.AddressSpace.ub, 32), flat)
    packed = tla.make_tensor(tla.allocate(2 * rows * chunk, dtype, tla.AddressSpace.ub, 32), flat)
    with tla.vector():
        for block in tla.range_constexpr(2):
            valid = chunk - block
            dense = tla.make_layout(tla.make_shape(rows, valid), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor)
            fractal = tla.make_layout(
                tla.make_shape(rows, chunk), tla.make_stride(chunk, 1), layoutTag=tla.arch.RowMajor
            )
            gm_view = tla.make_tensor(nd_src.ptr + block * chunk, dense)
            ub_view = tla.make_tensor(out.ptr + block * rows * chunk, fractal)
            if tla.const_expr(block == 0):
                tla.copy(ub_view, gm_view)
            else:
                tla.copy(ub_view, gm_view, tla.params.CopyPadParams(right_padding=1))
        tla.copy(nz_result, out)
        tla.copy(packed, nz_src)
        for block in tla.range_constexpr(2):
            valid = chunk - block
            dense = tla.make_layout(tla.make_shape(rows, valid), tla.make_stride(width, 1), layoutTag=tla.arch.RowMajor)
            fractal = tla.make_layout(
                tla.make_shape(rows, valid), tla.make_stride(chunk, 1), layoutTag=tla.arch.RowMajor
            )
            ub_view = tla.make_tensor(packed.ptr + block * rows * chunk, fractal)
            gm_view = tla.make_tensor(nd_result.ptr + block * chunk, dense)
            tla.copy(gm_view, ub_view)


@tla.kernel(auto_sync="v0")
def copy_independent_axes(src: tla.Tensor, dst: tla.Tensor, constant_border: tla.Constexpr):
    dtype = src.element_type
    c0 = 256 // dtype.width
    lanes = 2048 // dtype.width
    # Layout is [2 groups, 2 tiles, 2 batches, 3 sampled columns, 5 slots].
    # Only slots [1, 4) are written in each row.
    output_size = 120
    flat = tla.make_layout(tla.make_shape(output_size), tla.make_stride(1))
    item = tla.make_layout(tla.make_shape(1), tla.make_stride(1))
    full = tla.make_layout(tla.make_shape(lanes), tla.make_stride(1))
    ub = tla.make_tensor(tla.allocate(output_size, dtype, tla.AddressSpace.ub, 32), flat)
    scratch = tla.make_tensor(tla.allocate(c0, dtype, tla.AddressSpace.ub, 32), item)
    constant = tla.make_tensor(tla.allocate(lanes, dtype, tla.AddressSpace.ub, 32), full)
    constant_item = tla.make_tensor(constant.ptr, item)
    with tla.vector():
        tla.copy(ub, dst)
        if tla.const_expr(constant_border):
            with tla.vec.func(mode="simd"):
                constant.store(tla.full(dtype(3.0, -2.0), dtype=dtype))
        for group in tla.range(2):
            for tile in tla.range(2):
                for batch in tla.range(2):
                    for col in tla.range(3):
                        for row in tla.range(3):
                            sampled_row = row - 1
                            if row == 0:
                                sampled_row = 0
                            # Broadcast across batches, transpose the last
                            # two axes, and sample every second source column.
                            src_offset = group * 32 + tile * 16 + sampled_row * 8 + col * 2
                            dst_offset = group * 60 + tile * 30 + batch * 15 + col * 5 + row + 1
                            dst_item = tla.make_tensor(ub.ptr + dst_offset, item)
                            gm_item = tla.make_tensor(src.ptr + src_offset, item)
                            item_src = scratch
                            if tla.const_expr(constant_border):
                                if row == 0:
                                    item_src = constant_item
                                else:
                                    tla.copy(scratch, gm_item)
                            else:
                                tla.copy(scratch, gm_item)
                            with tla.vec.func(mode="simd"):
                                dst_item.store(item_src.load(), tla.params.UnalignStoreParams())
        tla.copy(dst, ub)


def main() -> None:
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"

    def run(kernel, tensors, dtype, *options):
        buffers = tuple(tensor.to(device) for tensor in tensors)
        operands = tuple(tla.from_dlpack(t, layout_tag=tla.arch.RowMajor, element_type=dtype) for t in buffers)
        tla.compile(kernel, *operands, *options, options="--npu-arch 3510")(*operands, block_num=1)
        torch.npu.synchronize()
        return tuple(buffer.cpu() for buffer in buffers)

    for dtype, component, carrier, pad_bits in (
        (tla.ComplexFloat16, torch.float16, torch.int32, 0x7E038001),
        (tla.ComplexFloat32, torch.float32, torch.int64, 0),
    ):
        const_bits = torch.tensor([3.0, -2.0], dtype=component).view(carrier).item()
        c0 = 256 // dtype.width
        src_pitch = 2 * c0 + 3
        dst_pitch = 2 * c0 + 5
        for pad in (0, 1):
            width = c0 - 1
            source = (torch.arange(6 * src_pitch, dtype=carrier) * 0x31203).view(6, src_pitch)
            output = torch.full((6, dst_pitch), -121, dtype=carrier)
            expected = output.clone()
            expected[:, 2 : 2 + width] = source[:, 1 : 1 + width]
            if pad:
                expected[:, 2 + width] = pad_bits
            *_, got = run(copy_rows, (source.flatten(), output.flatten()), dtype, width, pad, pad_bits)
            torch.testing.assert_close(got.reshape_as(expected), expected, atol=0, rtol=0)
            print(dtype.__name__, "three-dimensional slices", f"pad={pad}", "passed")

        for chunk in dict.fromkeys((c0, 16)):
            width = 2 * chunk - 1
            nd = (torch.arange(3 * width, dtype=carrier) * 0x63103).view(3, width)
            nz = (torch.arange(6 * chunk, dtype=carrier) * 0x94203).view(2, 3, chunk)
            expected_nz = torch.zeros_like(nz)
            expected_nz[0] = nd[:, :chunk]
            expected_nz[1, :, :-1] = nd[:, chunk:]
            expected_nd = torch.cat((nz[0], nz[1, :, :-1]), dim=1)
            _, got_nz, _, got_nd = run(
                copy_fractals,
                (nd.flatten(), torch.empty_like(nz).flatten(), nz.flatten(), torch.empty_like(nd).flatten()),
                dtype,
                chunk,
            )
            torch.testing.assert_close(got_nz.reshape_as(expected_nz), expected_nz, atol=0, rtol=0)
            torch.testing.assert_close(got_nd.reshape_as(expected_nd), expected_nd, atol=0, rtol=0)
            print(dtype.__name__, "fractal views", f"chunk={chunk}", "passed")

        for constant_border in (False, True):
            source = (torch.arange(64, dtype=carrier) * 0x53107).view(2, 2, 2, 8)
            output = torch.full((2, 2, 2, 3, 5), -121, dtype=carrier)
            expected = output.clone()
            first_row = source[:, :, None, 0, :6:2]
            expected[..., 1] = const_bits if constant_border else first_row
            expected[..., 2] = first_row
            expected[..., 3] = source[:, :, None, 1, :6:2]
            _, got = run(copy_independent_axes, (source.flatten(), output.flatten()), dtype, constant_border)
            torch.testing.assert_close(got.reshape_as(expected), expected, atol=0, rtol=0)
            print(dtype.__name__, "5D broadcast + transpose + sampling", f"constant_border={constant_border}", "passed")


if __name__ == "__main__":
    main()
