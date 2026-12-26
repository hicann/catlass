# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest

from catlass import tla

from end_to_end.gm_l1_complex_copy import gm_l1_complex_copy


@tla.kernel
def _copy(dst: tla.Tensor, src: tla.Tensor) -> None:
    with tla.cube():
        tla.copy(dst, src)


@pytest.mark.parametrize("dtype", [tla.ComplexFloat16, tla.ComplexFloat32])
def test_complex_gm_l1_padded_uses_unsigned_carrier(dtype):
    block = 256 // dtype.width
    bits = 0 if dtype is tla.ComplexFloat32 else 0x8201FF03
    src = tla.make_fake_tensor(dtype, (block - 2,), (1,), layout_tag=tla.arch.RowMajor)
    seed = tla.make_fake_tensor(tla.UInt32, (72,), (1,), layout_tag=tla.arch.VectorLayout)
    ir = gm_l1_complex_copy.dump_mlir(type_args=(src, seed, "padded", bits))
    assert ir.count("tla.complex_component_view") == 2
    assert f"!tla.ptr<ui{dtype.width}, gm" in ir
    assert f"!tla.ptr<ui{dtype.width}, l1" in ir
    assert "tla.CopyPadParams" in ir
    assert f"{bits} : i64" in ir


def test_complex_gm_l1_rejects_mixed_types():
    src = tla.make_fake_tensor(tla.ComplexFloat16, (8,), (1,), layout_tag=tla.arch.VectorLayout)
    dst = tla.make_fake_tensor(tla.UInt32, (8,), (1,), addrspace=tla.AddressSpace.l1, layout_tag=tla.arch.VectorLayout)
    with pytest.raises(tla.TlaCoreAPIError, match="requires matching complex dtypes"):
        _copy.dump_mlir(type_args=(dst, src))


def test_complex_gm_l1_b64_rejects_nonzero_padding():
    src = tla.make_fake_tensor(tla.ComplexFloat32, (2,), (1,), layout_tag=tla.arch.RowMajor)
    seed = tla.make_fake_tensor(tla.UInt32, (72,), (1,), layout_tag=tla.arch.VectorLayout)
    with pytest.raises(tla.TlaCoreAPIError, match="padding_value must be 0 when element width is 8B"):
        gm_l1_complex_copy.dump_mlir(type_args=(src, seed, "padded", 1))


@pytest.mark.parametrize("dtype,block", [(tla.ComplexFloat16, 8), (tla.ComplexFloat32, 4)])
def test_complex_gm_l1_rejects_short_flat_destination(dtype, block):
    src = tla.make_fake_tensor(dtype, (2 * block,), (1,), layout_tag=tla.arch.VectorLayout)
    dst = tla.make_fake_tensor(dtype, (block,), (1,), addrspace=tla.AddressSpace.l1, layout_tag=tla.arch.VectorLayout)
    with pytest.raises(tla.TlaCoreAPIError, match="destination logical extents must cover the source"):
        _copy.dump_mlir(type_args=(dst, src))


@pytest.mark.parametrize(
    "src_layout,src_stride,dst_layout,dst_shape",
    [
        (tla.arch.RowMajor, (16, 1), tla.arch.zN, ((16, 1), (8, 1))),
        (tla.arch.ColumnMajor, (1, 16), tla.arch.nZ, ((8, 1), (16, 1))),
    ],
)
def test_complex_gm_l1_rejects_short_nz_destination(src_layout, src_stride, dst_layout, dst_shape):
    dtype = tla.ComplexFloat16
    src = tla.make_fake_tensor(dtype, (16, 16), src_stride, layout_tag=src_layout)
    dst = tla.make_fake_tensor(dtype, dst_shape, None, addrspace=tla.AddressSpace.l1, layout_tag=dst_layout)
    with pytest.raises(tla.TlaCoreAPIError, match="destination logical extents must cover the source"):
        _copy.dump_mlir(type_args=(dst, src))


@pytest.mark.parametrize("pitch", [64, 129])
def test_complex_gm_l1_rejects_overlapping_or_non_c0_nz_pitch(pitch):
    dtype = tla.ComplexFloat16
    src = tla.make_fake_tensor(dtype, (16, 16), (16, 1), layout_tag=tla.arch.RowMajor)
    dst = tla.make_fake_tensor(
        dtype, ((16, 1), (8, 2)), ((8, 128), (1, pitch)), addrspace=tla.AddressSpace.l1, layout_tag=tla.arch.zN
    )
    with pytest.raises(tla.TlaCoreAPIError, match="destination pitch must cover the source in C0 blocks"):
        _copy.dump_mlir(type_args=(dst, src))
