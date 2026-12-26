# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Verify complex SIMD register transfers on Ascend 950."""

import argparse

import catlass.tla as tla


@tla.kernel(auto_sync="v0")
def complex_transfer_kernel(
    src: tla.Tensor,
    dst: tla.Tensor,
    length: tla.Constexpr,
    dist: tla.Constexpr,
    mode: tla.Constexpr,
) -> None:
    dtype = src.element_type
    size = (512 if length is tla.arch.VLx2 else 256) * 8 // dtype.width
    span = (3 if mode == "unaligned_update" else 2) * size
    parent_layout = tla.make_layout(tla.make_shape(span), tla.make_stride(1))
    layout = tla.make_layout(tla.make_shape(size), tla.make_stride(1))
    left = tla.make_tensor(tla.allocate(span, dtype, tla.AddressSpace.ub, 32), parent_layout)
    right = tla.make_tensor(tla.allocate(span, dtype, tla.AddressSpace.ub, 32), parent_layout)
    if tla.const_expr(mode == "unaligned" or mode == "unaligned_update"):
        source = tla.make_tensor(left.ptr + 1, layout)
        result = tla.make_tensor(right.ptr + 1, layout)
    else:
        source = tla.make_tensor(left.ptr, layout)
        result = tla.make_tensor(right.ptr, layout)
    result_base = result
    with tla.vector():
        tla.copy(left, src)
        if tla.const_expr(mode == "unaligned" or mode == "unaligned_update"):
            tla.copy(right, dst)
        with tla.vec.func(mode="simd"):
            if tla.const_expr(mode == "unaligned"):
                value = source.load(tla.params.UnalignLoadParams(length=length))
                result.store(value, tla.params.UnalignStoreParams())
            elif tla.const_expr(mode == "update" or mode == "unaligned_update"):
                if tla.const_expr(mode == "update"):
                    load = tla.params.NormalLoadParams(load_dist=dist, post_mode="update", length=length)
                    store = tla.params.NormalStoreParams(post_mode="update")
                else:
                    load = tla.params.UnalignLoadParams(post_mode="update", length=length)
                    store = tla.params.UnalignStoreParams(post_mode="update")
                for _ in tla.range(2):
                    value, source = source.load(load)
                    result = result.store(value, store)
            else:
                value = source.load(tla.params.NormalLoadParams(load_dist=dist, length=length))
                result.store(value)
        if tla.const_expr(mode == "update" or mode == "unaligned_update" or mode == "unaligned"):
            tla.copy(dst, right)
        else:
            tla.copy(dst, result_base)


def main() -> None:
    import torch
    import torch_npu

    del torch_npu
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)

    for dtype, carrier, step in (
        (tla.ComplexFloat16, torch.int32, 0x10203),
        (tla.ComplexFloat32, torch.int64, 0x100000103),
    ):
        for length in (None, tla.arch.VLx2):
            size = (512 if length is tla.arch.VLx2 else 256) * 8 // dtype.width
            modes = [
                ("norm", "aligned"),
                ("norm", "update"),
                ("norm", "unaligned"),
                ("norm", "unaligned_update"),
            ]
            if length is None:
                modes.append(("blk", "aligned"))
                if dtype is tla.ComplexFloat16:
                    modes.extend((dist, "aligned") for dist in ("brc_b32", "e2b_b32", "unpack_b32"))

            for dist, mode in modes:
                span = (3 if mode == "unaligned_update" else 2) * size
                out_size = size if mode == "aligned" else span
                source = torch.arange(span, dtype=carrier) * step
                output = torch.full((out_size,), -123, dtype=carrier)
                expected = source[:out_size].clone()
                block = 256 // dtype.width
                if mode in {"unaligned", "unaligned_update"}:
                    moved = 2 * size if mode == "unaligned_update" else size
                    expected = output.clone()
                    expected[1 : 1 + moved] = source[1 : 1 + moved]
                elif dist == "blk":
                    expected = source[:block].repeat(size // block)
                elif dist == "brc_b32":
                    expected = source[:1].repeat(size)
                elif dist == "e2b_b32":
                    expected = source[: size // block].repeat_interleave(block)
                elif dist == "unpack_b32":
                    expected.zero_()
                    expected[::2] = source[: size // 2]

                buffers = [tensor.to(f"npu:{args.device}") for tensor in (source, output)]
                tensors = [
                    tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor, element_type=dtype) for tensor in buffers
                ]
                compiled = tla.compile(complex_transfer_kernel, *tensors, length, dist, mode, options="--npu-arch 3510")
                compiled(*tensors, block_num=1)
                torch.npu.synchronize()
                case = f"{dtype.__name__}, {size} lanes, {dist}, {mode}"
                torch.testing.assert_close(
                    buffers[-1].cpu(), expected, rtol=0, atol=0, msg=lambda detail: f"{case}: {detail}"
                )
                print(f"{case} passed")


if __name__ == "__main__":
    main()
