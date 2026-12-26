# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Verify complex UB copies preserve bits, pitch gaps, and guard elements."""

import argparse

import catlass.tla as tla


@tla.kernel(auto_sync="v0")
def complex_copy_kernel(src: tla.Tensor, dst: tla.Tensor, rows: tla.Constexpr) -> None:
    dtype = src.element_type
    block = 256 // dtype.width
    source_pitch = 2 * block
    dest_pitch = 3 * block
    source_size = (2 * rows + 1) * block
    dest_size = (3 * rows + 1) * block
    left = tla.make_tensor(
        tla.allocate(source_size, dtype, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(source_size), tla.make_stride(1)),
    )
    right = tla.make_tensor(
        tla.allocate(dest_size, dtype, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(dest_size), tla.make_stride(1)),
    )
    with tla.vector():
        tla.copy(left, src)
        tla.copy(right, dst)
        if tla.const_expr(rows == 1):
            layout = tla.make_layout(tla.make_shape(block), tla.make_stride(1))
            source = tla.make_tensor(left.ptr + block, layout)
            dest = tla.make_tensor(right.ptr + block, layout)
        else:
            shape = tla.make_shape(rows, block)
            source = tla.make_tensor(left.ptr + block, tla.make_layout(shape, tla.make_stride(source_pitch, 1)))
            dest = tla.make_tensor(right.ptr + block, tla.make_layout(shape, tla.make_stride(dest_pitch, 1)))
        tla.copy(dest, source)
        tla.copy(dst, right)


def main() -> None:
    import torch
    import torch_npu

    del torch_npu
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    device = f"npu:{args.device}"
    for dtype, carrier, multiplier in (
        (tla.ComplexFloat16, torch.int32, 0x1020301),
        (tla.ComplexFloat32, torch.int64, 0x10020304050607),
    ):
        block = 256 // dtype.width
        for rows in (1, 3):
            source = torch.arange((2 * rows + 1) * block, dtype=carrier) * multiplier
            result = torch.full(((3 * rows + 1) * block,), -123, dtype=carrier)
            buffers = [value.to(device) for value in (source, result)]
            tensors = [tla.from_dlpack(value, element_type=dtype, layout_tag=tla.arch.RowMajor) for value in buffers]
            compiled = tla.compile(complex_copy_kernel, *tensors, rows, options="--npu-arch 3510")
            compiled(*tensors, block_num=1)
            torch.npu.synchronize()
            for row in range(rows):
                left = (2 * row + 1) * block
                right = (3 * row + 1) * block
                result[right : right + block] = source[left : left + block]
            torch.testing.assert_close(buffers[-1].cpu(), result, rtol=0, atol=0)
            print(f"{dtype.__name__} UB copy passed for {rows} row(s)")


if __name__ == "__main__":
    main()
