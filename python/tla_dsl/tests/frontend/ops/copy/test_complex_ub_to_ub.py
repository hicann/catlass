# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


from pathlib import Path
import subprocess

import pytest

import catlass.tla as tla
from catlass.runtime import TlaCoreAPIError


@tla.kernel
def _copy(src: tla.Tensor, dst: tla.Tensor):
    with tla.vector():
        tla.copy(dst, src)


@pytest.mark.parametrize("dtype", [tla.ComplexFloat16, tla.ComplexFloat32])
@pytest.mark.parametrize("src_shape,dst_shape", [((16,), (8,)), ((2, 8), (1, 8)), ((2, 8), (2, 4))])
def test_complex_ub_copy_rejects_mismatched_extent(dtype, src_shape, dst_shape):
    def tile(shape):
        return tla.make_fake_tensor(
            dtype,
            shape,
            (8, 1) if len(shape) == 2 else (1,),
            addrspace=tla.AddressSpace.ub,
            layout_tag=tla.arch.RowMajor,
        )

    with pytest.raises(TlaCoreAPIError, match="matching rank-1 or rank-2 logical extents"):
        _copy.dump_mlir(type_args=(tile(src_shape), tile(dst_shape)))


@tla.kernel
def _copy_with_offset(offset: tla.Constexpr, dtype: tla.Constexpr):
    block = 256 // dtype.width
    src = tla.make_tensor(
        tla.allocate(2 * block, dtype, tla.AddressSpace.ub, 32) + offset,
        tla.make_layout(tla.make_shape(block), tla.make_stride(1)),
    )
    dst = tla.make_tensor(
        tla.allocate(block, dtype, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(1, block), tla.make_stride(block, 1)),
    )
    with tla.vector():
        tla.copy(dst, src)


@pytest.mark.parametrize("dtype", [tla.ComplexFloat16, tla.ComplexFloat32])
@pytest.mark.parametrize("aligned", [False, True])
def test_complex_ub_copy_checks_effective_address(dtype, aligned):
    offset = 256 // dtype.width if aligned else 1
    ir = _copy_with_offset.dump_mlir(type_args=(offset, dtype))
    tla_compile = Path(__file__).resolve().parents[4] / "csrc/mlir/build/tools/tla-compile/TlaCompile"
    result = subprocess.run([str(tla_compile), "-", "-o", "-"], input=ir, capture_output=True, text=True, check=False)
    if aligned:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0
        assert "complex UB to UB copy requires 32-byte aligned starting addresses" in result.stderr


@tla.kernel
def _copy_with_pointer_and_coord_offset(offset: tla.Constexpr, coord: tla.Constexpr, dtype: tla.Constexpr):
    block = 256 // dtype.width
    src = tla.make_tensor(
        tla.allocate(2 * block, dtype, tla.AddressSpace.ub, 32) + offset,
        tla.make_layout(
            tla.make_shape(1, block),
            tla.make_stride(block, 1),
        ),
        coord=tla.make_coord(0, coord),
    )
    dst = tla.make_tensor(
        tla.allocate(2 * block, dtype, tla.AddressSpace.ub, 32),
        tla.make_layout(tla.make_shape(1, block), tla.make_stride(block, 1)),
    )
    with tla.vector():
        tla.copy(dst, src)


@pytest.mark.parametrize("dtype", [tla.ComplexFloat16, tla.ComplexFloat32])
def test_complex_ub_copy_combines_pointer_and_coord_offsets(dtype):
    ir = _copy_with_pointer_and_coord_offset.dump_mlir(type_args=(1, 256 // dtype.width - 1, dtype))
    assert "tla.complex_component_view" in ir
