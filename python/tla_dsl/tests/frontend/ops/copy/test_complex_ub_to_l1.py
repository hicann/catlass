# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Frontend coverage for ComplexFloat16 UB-to-L1 block copies."""

import pytest

from catlass import tla


@tla.kernel
def complex_ub_to_l1(
    prepacked: tla.Constexpr,
    pitch: tla.Constexpr,
    columns: tla.Constexpr,
    destination_columns: tla.Constexpr,
    pad: tla.Constexpr,
) -> None:
    dtype = tla.ComplexFloat16
    ub_ptr = tla.allocate(16 * pitch, dtype, tla.AddressSpace.ub, 32)
    l1_ptr = tla.allocate(16 * 32, dtype, tla.AddressSpace.l1, 512)
    if tla.const_expr(prepacked):
        ub_layout = tla.make_layout_with_tag((16, columns), dtype, tla.arch.zN)
    else:
        ub_layout = tla.make_layout(
            tla.make_shape(16, pitch),
            tla.make_stride(pitch, 1),
            origin_shape=tla.make_shape(16, columns),
        )
    ub = tla.make_tensor(ub_ptr, ub_layout)
    l1 = tla.make_tensor(l1_ptr, tla.make_layout_with_tag((16, destination_columns), dtype, tla.arch.zN))
    with tla.vector():
        if tla.const_expr(pad):
            tla.copy(l1, ub, tla.params.CopyPadParams())
        else:
            tla.copy(l1, ub)


@pytest.mark.parametrize("prepacked,columns", [(False, 13), (True, 16)])
def test_complex_ub_to_l1_uses_same_width_views(prepacked, columns):
    ir = complex_ub_to_l1.dump_mlir(type_args=(prepacked, 24, columns, columns, False))
    assert ir.count("tla.complex_component_view") == 2
    copy = next(line for line in ir.splitlines() if "tla.copy" in line)
    assert "ui32, ub" in copy
    assert "ui32, l1" in copy


@pytest.mark.parametrize(
    "args,diagnostic",
    [
        ((False, 14, 13, 13, False), "rows starting on 32-byte boundaries"),
        ((False, 16, 13, 12, False), "matching rank-2 logical extents"),
        ((False, 16, 13, 13, True), "requires default copy parameters"),
    ],
)
def test_complex_ub_to_l1_rejects_unsupported_geometry(args, diagnostic):
    with pytest.raises(tla.TlaCoreAPIError, match=diagnostic):
        complex_ub_to_l1.dump_mlir(type_args=args)


@tla.kernel
def complex_ub_to_l1_row_limit(rows: tla.Constexpr) -> None:
    dtype = tla.ComplexFloat16
    ub_ptr = tla.allocate(4096 * 8, dtype, tla.AddressSpace.ub, 32)
    l1_ptr = tla.allocate(4096 * 8, dtype, tla.AddressSpace.l1, 512)
    ub = tla.make_tensor(
        ub_ptr,
        tla.make_layout(
            tla.make_shape(rows, 8),
            tla.make_stride(8, 1),
            origin_shape=tla.make_shape(rows, 8),
        ),
    )
    l1 = tla.make_tensor(l1_ptr, tla.make_layout_with_tag((rows, 8), dtype, tla.arch.zN))
    with tla.vector():
        tla.copy(l1, ub)


def test_complex_ub_to_l1_rejects_block_count_above_hardware_limit():
    with pytest.raises(tla.TlaCoreAPIError, match="row count must be at most 4095"):
        complex_ub_to_l1_row_limit.dump_mlir(type_args=(4096,))


@tla.kernel
def complex_ub_to_l1_block_count_limit(prepacked: tla.Constexpr) -> None:
    dtype = tla.ComplexFloat16
    columns = 32768
    ub_ptr = tla.allocate(columns, dtype, tla.AddressSpace.ub, 32)
    l1_ptr = tla.allocate(columns, dtype, tla.AddressSpace.l1, 512)
    if tla.const_expr(prepacked):
        src_layout = tla.make_layout_with_tag((1, columns), dtype, tla.arch.zN)
    else:
        src_layout = tla.make_layout(
            tla.make_shape(1, columns),
            tla.make_stride(columns, 1),
            layoutTag=tla.arch.RowMajor,
        )
    src = tla.make_tensor(ub_ptr, src_layout)
    dst = tla.make_tensor(l1_ptr, tla.make_layout_with_tag((1, columns), dtype, tla.arch.zN))
    with tla.vector():
        tla.copy(dst, src)


@pytest.mark.parametrize("prepacked", [False, True])
def test_complex_ub_to_l1_rejects_block_count_above_hardware_limit(prepacked):
    with pytest.raises(tla.TlaCoreAPIError, match="block count must be at most 4095"):
        complex_ub_to_l1_block_count_limit.dump_mlir(type_args=(prepacked,))


@tla.kernel
def complex_ub_to_l1_get_tile_tail() -> None:
    dtype = tla.ComplexFloat16
    ub_ptr = tla.allocate(3 * 32, dtype, tla.AddressSpace.ub, 32)
    l1_ptr = tla.allocate(16, dtype, tla.AddressSpace.l1, 512)
    parent = tla.make_tensor(
        ub_ptr,
        tla.make_layout(
            tla.make_shape(3, 32),
            tla.make_stride(32, 1),
            origin_shape=tla.make_shape(3, 29),
        ),
    )
    tail = tla.get_tile(parent, tla.make_coord(0, 16), tla.make_shape(1, 16))
    l1 = tla.make_tensor(l1_ptr, tla.make_layout_with_tag((1, 13), dtype, tla.arch.zN))
    with tla.vector():
        tla.copy(l1, tail)


def test_complex_ub_to_l1_accepts_get_tile_tail_with_parent_pitch():
    ir = complex_ub_to_l1_get_tile_tail.dump_mlir(type_args=())
    assert ir.count("tla.complex_component_view") == 2
    assert "ui32, ub" in ir
    assert "ui32, l1" in ir


@tla.kernel
def complex_zn_copy(source: tla.Constexpr, destination: tla.Constexpr) -> None:
    dtype = tla.ComplexFloat16
    ub_ptr = tla.allocate(1024, dtype, tla.AddressSpace.ub, 32)
    l1_ptr = tla.allocate(1024, dtype, tla.AddressSpace.l1, 512)
    physical = tla.make_shape((16, 1), (8, 2))
    logical = tla.make_shape(16, 16)
    source_row_step, source_pitch, source_row = source
    destination_row_step, destination_pitch, destination_row = destination
    ub_layout = tla.make_layout(
        physical,
        tla.make_stride((source_row_step, 128), (1, source_pitch)),
        origin_shape=logical,
        layoutTag=tla.arch.zN,
    )
    l1_layout = tla.make_layout(
        physical,
        tla.make_stride((destination_row_step, 128), (1, destination_pitch)),
        origin_shape=logical,
        layoutTag=tla.arch.zN,
    )
    ub = tla.make_tensor(ub_ptr, ub_layout, coord=tla.make_coord(source_row, 0))
    l1 = tla.make_tensor(l1_ptr, l1_layout, coord=tla.make_coord(destination_row, 0))
    with tla.vector():
        tla.copy(l1, ub)


@pytest.mark.parametrize("operand", ["source", "destination"])
@pytest.mark.parametrize(
    "invalid,diagnostic",
    [
        ((8, 129, 0), "block-aligned zN {operand} column pitch"),
        ((16, 256, 0), "zN {operand} row stride to be one C0 block"),
        ((8, 128, 1), "zN {operand} column pitch to cover its rows"),
    ],
)
def test_complex_ub_to_l1_rejects_invalid_zn_stride(operand, invalid, diagnostic):
    regular = (8, 128, 0)
    args = (invalid, regular) if operand == "source" else (regular, invalid)
    with pytest.raises(tla.TlaCoreAPIError, match=diagnostic.format(operand=operand)):
        complex_zn_copy.dump_mlir(type_args=args)


def test_complex_ub_to_l1_accepts_padded_zn_pitch():
    ir = complex_zn_copy.dump_mlir(type_args=((8, 192, 8), (8, 256, 16)))
    copy = next(line for line in ir.splitlines() if "tla.copy" in line)
    assert "ui32, ub" in copy
    assert "ui32, l1" in copy


@tla.kernel
def complex_ub_to_l1_misaligned_base(
    prepacked: tla.Constexpr, source_offset: tla.Constexpr, destination_offset: tla.Constexpr
):
    dtype = tla.ComplexFloat16
    ub_ptr = tla.allocate(512, dtype, tla.AddressSpace.ub, 32) + source_offset
    l1_ptr = tla.allocate(512, dtype, tla.AddressSpace.l1, 512) + destination_offset
    if tla.const_expr(prepacked):
        src_layout = tla.make_layout_with_tag((16, 16), dtype, tla.arch.zN)
    else:
        src_layout = tla.make_layout(tla.make_shape(16, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor)
    src = tla.make_tensor(ub_ptr, src_layout)
    dst = tla.make_tensor(l1_ptr, tla.make_layout_with_tag((16, 16), dtype, tla.arch.zN))
    with tla.vector():
        tla.copy(dst, src)


@pytest.mark.parametrize("prepacked", [False, True])
@pytest.mark.parametrize("source_offset,destination_offset", [(1, 0), (0, 1)])
def test_complex_ub_to_l1_rejects_misaligned_base(prepacked, source_offset, destination_offset):
    with pytest.raises(tla.TlaCoreAPIError, match="effective tensor address"):
        complex_ub_to_l1_misaligned_base.dump_mlir(type_args=(prepacked, source_offset, destination_offset))
