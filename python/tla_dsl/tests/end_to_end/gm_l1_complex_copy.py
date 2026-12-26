# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the L1 storage bits after complex tla.copy operations."""

import argparse
import re
import struct
from contextlib import redirect_stdout
from io import StringIO

from catlass import tla

PAD_BITS = 0x8201FF03
SENTINEL = 0x76540123


@tla.kernel
def gm_l1_complex_copy(
    gm_src: tla.Tensor,
    gm_seed: tla.Tensor,
    mode: tla.Constexpr,
    padding_bits: tla.Constexpr,
) -> None:
    dtype = gm_src.element_type
    block_elements = 256 // dtype.width
    blocks = 9 if mode == "strided" else 32 if mode in ("nd2nz", "dn2nz") else 1
    raw_l1 = tla.allocate(blocks * 8, tla.UInt32, tla.AddressSpace.l1, 512)
    l1_ptr = tla.recast_ptr(raw_l1, dtype=dtype)
    copied = tla.flag("complex_copy_done", tla.pipes.MTE2, tla.pipes.MTE1)
    with tla.cube():
        if tla.const_expr(mode == "strided"):
            seed = tla.make_tensor(
                raw_l1,
                tla.make_layout(
                    tla.make_shape(blocks * 8),
                    tla.make_stride(1),
                    layoutTag=tla.arch.VectorLayout,
                ),
            )
            tla.copy(seed, gm_seed)
            tla.pipe_barrier(tla.pipes.MTE2)
            layout = tla.make_layout(
                tla.make_shape(3, 3 * block_elements),
                tla.make_stride(3 * block_elements, 1),
                origin_shape=tla.make_shape(3, block_elements),
                layoutTag=tla.arch.RowMajor,
            )
            result = tla.make_tensor(l1_ptr, layout, tla.make_coord(0, block_elements))
            src_layout = tla.make_layout(
                tla.make_shape(3, 2 * block_elements),
                tla.make_stride(2 * block_elements, 1),
                origin_shape=tla.make_shape(3, block_elements),
                layoutTag=tla.arch.RowMajor,
            )
        elif tla.const_expr(mode in ("nd2nz", "dn2nz")):
            tag = tla.arch.zN if mode == "nd2nz" else tla.arch.nZ
            result = tla.make_tensor(l1_ptr, tla.make_layout_with_tag((16, 16), dtype, tag))
            src_tag = tla.arch.RowMajor if mode == "nd2nz" else tla.arch.ColumnMajor
            src_layout = tla.make_layout_with_tag((16, 16), dtype, src_tag)
        else:
            result = tla.make_tensor(
                l1_ptr,
                tla.make_layout(
                    tla.make_shape(block_elements),
                    tla.make_stride(1),
                    layoutTag=tla.arch.VectorLayout,
                ),
            )
            source_extent = block_elements - 2 if mode == "padded" else block_elements
            src_layout = tla.make_layout(
                tla.make_shape(source_extent), tla.make_stride(1), layoutTag=tla.arch.VectorLayout
            )
        src = tla.make_tensor(gm_src.ptr, src_layout)
        if tla.const_expr(mode == "padded"):
            tla.copy(
                result,
                src,
                tla.params.CopyPadParams(padding_bits, left_padding=1, right_padding=1),
            )
        else:
            tla.copy(result, src)
        tla.set_flag(copied)
        tla.wait_flag(copied)
        for block in tla.range_constexpr(blocks):
            printed = tla.make_tensor(
                raw_l1 + block * 8,
                tla.make_layout_with_tag((1, 8), tla.UInt32, tla.arch.zN),
            )
            tla.print(printed, 8)


def _words(elements, wide):
    payload = b"".join(struct.pack("<Q" if wide else "<I", val) for val in elements)
    return list(struct.unpack(f"<{len(payload) // 4}I", payload))


def _run_case(device, mode, wide):
    import torch

    dtype = tla.ComplexFloat32 if wide else tla.ComplexFloat16
    torch_dtype = torch.int64 if wide else torch.int32
    block = 4 if wide else 8
    padding_bits = 0 if wide else PAD_BITS
    # Both components carry independent, nonzero byte patterns.
    step = 0x101230081 if wide else 0x130081
    if mode in ("nd2nz", "dn2nz"):
        values = [i * step for i in range(16 * 16)]
        physical = torch.tensor(values, dtype=torch_dtype).reshape(16, 16)
        if mode == "nd2nz":
            expected = [values[r * 16 + n + c] for n in (0, 8) for r in range(16) for c in range(8)]
        else:
            physical = physical.transpose(0, 1).contiguous()
            expected = [values[(m + r) * 16 + c] for m in (0, 8) for c in range(16) for r in range(8)]
        expected_words = _words(expected, wide)
    elif mode == "strided":
        values = [i * step for i in range(6 * block)]
        physical = torch.tensor(values, dtype=torch_dtype).reshape(3, 2 * block)
        expected_words = [SENTINEL] * 72
        for row in range(3):
            start = (3 * row + 1) * 8
            expected_words[start : start + 8] = _words(values[2 * row * block : (2 * row + 1) * block], wide)
    else:
        extent = block - 2 if mode == "padded" else block
        values = [i * step for i in range(extent)]
        physical = torch.tensor(values, dtype=torch_dtype)
        expected = [padding_bits, *values, padding_bits] if mode == "padded" else values
        expected_words = _words(expected, wide)

    tensor = physical.reshape(-1).to(f"npu:{device}")
    seed = torch.full((72,), SENTINEL, dtype=torch.int32, device=f"npu:{device}")
    gm_src = tla.from_dlpack(tensor, layout_tag=tla.arch.RowMajor, element_type=dtype)
    gm_seed = tla.from_dlpack(seed, layout_tag=tla.arch.VectorLayout, element_type=tla.UInt32)
    compiled = tla.compile(
        gm_l1_complex_copy,
        gm_src,
        gm_seed,
        mode,
        padding_bits,
        options="--npu-arch 3510",
    )
    buf = StringIO()
    with redirect_stdout(buf):
        compiled(gm_src, gm_seed, block_num=1)
        torch.npu.synchronize()
    records = re.findall(r"(?m)^tla\.print [^\n]*values=\[([0-9, ]+)\]", buf.getvalue())
    actual = [int(word) for record in records for word in record.split(",")]
    assert actual == expected_words, (mode, dtype, actual, expected_words)
    print(f"{mode} {dtype.__name__} passed")


def main():
    import torch
    import torch_npu  # noqa: F401

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=0, type=int)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    for mode in ("flat", "padded", "strided"):
        for wide in (False, True):
            _run_case(args.device, mode, wide)
    for mode in ("nd2nz", "dn2nz"):
        _run_case(args.device, mode, False)


if __name__ == "__main__":
    main()
