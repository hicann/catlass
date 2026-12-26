# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Frontend layout and copy contracts for SmallC0 matrices."""

from __future__ import annotations

import pytest

from catlass import tla
from catlass.tla.runtime import make_fake_tensor


@tla.kernel
def _transfer(
    gm: tla.Tensor,
    dtype: tla.Constexpr,
    tag: tla.Constexpr,
    side: tla.Constexpr,
    l1_size: tla.Constexpr,
    l0_size: tla.Constexpr,
) -> None:
    l1_ptr = tla.allocate(l1_size, dtype, tla.AddressSpace.l1, 32)
    l0_ptr = tla.allocate(l0_size, dtype, side, 512)
    with tla.cube():
        l1 = tla.make_tensor_like(l1_ptr, gm, layoutTag=tag)
        tla.copy(l1, gm)
        l0 = tla.make_tensor_like(l0_ptr, l1)
        tla.copy(l0, l1)


def _gm(dtype, tag, extent=3, pitch=None, groups=17):
    # A ColumnMajor kernel argument must have a compact column pitch.
    # Pitched columns are exercised with a kernel-local view in the device test.
    if pitch is None:
        pitch = extent if tag is tla.arch.nZSmallC0 else 6
    if tag is tla.arch.nZSmallC0:
        return make_fake_tensor(dtype, (extent, groups), (1, pitch), layout_tag=tla.arch.ColumnMajor)
    return make_fake_tensor(dtype, (groups, extent), (pitch, 1))


@pytest.mark.parametrize(
    "dtype",
    [
        tla.Float16,
        tla.BFloat16,
        tla.Float32,
        tla.Int8,
        tla.UInt8,
        tla.Int16,
        tla.UInt16,
        tla.Int32,
        tla.UInt32,
        tla.HiFloat8,
        tla.Float8E4M3FN,
        tla.Float8E5M2,
        tla.Bool,
    ],
)
@pytest.mark.parametrize(
    "tag,side",
    [
        (tla.arch.zNSmallC0, tla.AddressSpace.l0a),
        (tla.arch.nZSmallC0, tla.AddressSpace.l0a),
        (tla.arch.zNSmallC0, tla.AddressSpace.l0b),
    ],
)
def test_small_c0_routes(compiler_tlair, dtype, tag, side):
    ir = compiler_tlair(_transfer, type_args=(_gm(dtype, tag), dtype, tag, side, 68, 1024))
    assert ir.count('"tla.copy"') == 2
    if tag is tla.arch.zNSmallC0:
        assert "!tla.shape<17,4>, !tla.stride<4,1>, !tla.shape<17,3>, zNSmallC0>" in ir
    else:
        assert "!tla.shape<4,17>, !tla.stride<1,4>, !tla.shape<3,17>, nZSmallC0>" in ir
    origin = "17,3" if tag is tla.arch.zNSmallC0 else "3,17"
    layout = "zN" if side == tla.AddressSpace.l0a else "nZ"
    assert f"!tla.shape<{origin}>, {layout}>" in ir


@pytest.mark.parametrize("dtype", [tla.Float4E2M1, tla.Float4E1M2])
@pytest.mark.parametrize("extent", [2, 4, 6, 8])
def test_small_c0_fp4_preserves_logical_extent(compiler_tlair, dtype, extent):
    tag = tla.arch.zNSmallC0
    src = _gm(dtype, tag, extent, pitch=10)
    ir = compiler_tlair(_transfer, type_args=(src, dtype, tag, tla.AddressSpace.l0a, 136, 2048))
    assert f"!tla.shape<17,8>, !tla.stride<8,1>, !tla.shape<17,{extent}>, zNSmallC0>" in ir
    assert "!tla.shape<(16,2),(64,1)>" in ir


@pytest.mark.parametrize("dtype", [tla.Float4E2M1, tla.Float4E1M2])
def test_small_c0_fp4_column_staging(compiler_tlair, dtype):
    @tla.kernel
    def kernel(gm: tla.Tensor) -> None:
        ptr = tla.allocate(136, dtype, tla.AddressSpace.l1, 32)
        with tla.cube():
            l1 = tla.make_tensor_like(ptr, gm, tla.arch.nZSmallC0)
            tla.copy(l1, gm, cache_policy=tla.params.CachePolicy.DISABLE)

    src = _gm(dtype, tla.arch.nZSmallC0, extent=6)
    ir = compiler_tlair(kernel, type_args=(src,))
    assert "!tla.shape<8,17>, !tla.stride<1,8>, !tla.shape<6,17>, nZSmallC0>" in ir
    assert "src_cache_policy = #tla.cache_policy<disable>" in ir


@pytest.mark.parametrize("dtype", [tla.Float4E2M1, tla.Float4E1M2])
@pytest.mark.parametrize(
    "tag,side", [(tla.arch.nZSmallC0, tla.AddressSpace.l0a), (tla.arch.zNSmallC0, tla.AddressSpace.l0b)]
)
def test_small_c0_fp4_rejects_transpose(dtype, tag, side):
    src = _gm(dtype, tag, extent=6)
    with pytest.raises(tla.TlaCoreAPIError, match="unsupported SmallC0 route l1"):
        _transfer.dump_mlir(type_args=(src, dtype, tag, side, 136, 2048))


def test_small_c0_accepts_wide_gm_pitch(compiler_tlair):
    tag = tla.arch.zNSmallC0
    # The limit is in bytes. This is the largest valid pitch in Float16 elements.
    pitch = (1 << 39) - 1
    src = _gm(tla.Float16, tag, pitch=pitch)
    ir = compiler_tlair(_transfer, type_args=(src, tla.Float16, tag, tla.AddressSpace.l0a, 68, 512))
    assert f"!tla.stride<{pitch},1>" in ir


@pytest.mark.parametrize(
    "dtype,groups,extent,pitch,error",
    [
        (tla.Float16, 17, 5, 6, "1 to 4 elements"),
        (tla.Float16, 17, 3, 2, "GM pitch"),
        (tla.Float16, 17, 3, 1 << 39, "GM pitch"),
        (tla.Float16, 16385, 3, 3, "1 to 16384 groups"),
        (tla.Float4E2M1, 17, 3, 6, "logical FP4 elements"),
        (tla.Float4E1M2, 17, 6, 7, "GM pitch"),
        (tla.Float8E8M0, 17, 3, 3, "unsupported SmallC0 route"),
    ],
)
def test_small_c0_rejects_invalid_gm(dtype, groups, extent, pitch, error):
    tag = tla.arch.zNSmallC0
    src = _gm(dtype, tag, extent, pitch, groups)
    with pytest.raises(tla.TlaCoreAPIError, match=error):
        _transfer.dump_mlir(type_args=(src, dtype, tag, tla.AddressSpace.l0a, 136, 2048))


@pytest.mark.parametrize(
    "src_tag,dst_tag,side,error",
    [
        (tla.arch.zNSmallC0, tla.arch.nZSmallC0, tla.AddressSpace.l0a, "unsupported SmallC0 route"),
        (tla.arch.nZSmallC0, tla.arch.zNSmallC0, tla.AddressSpace.l0a, "unsupported SmallC0 route"),
        (tla.arch.nZSmallC0, tla.arch.nZSmallC0, tla.AddressSpace.l0b, "nZSmallC0 cannot be loaded into L0B"),
    ],
)
def test_small_c0_rejects_invalid_direction(src_tag, dst_tag, side, error):
    src = _gm(tla.Float16, src_tag)
    with pytest.raises(tla.TlaCoreAPIError, match=error):
        _transfer.dump_mlir(type_args=(src, tla.Float16, dst_tag, side, 68, 512))


@pytest.mark.parametrize("l1,l0,error", [(64, 512, "160 bytes in L1"), (68, 256, "1024 bytes in L0A")])
def test_small_c0_rejects_short_allocations(l1, l0, error):
    tag = tla.arch.zNSmallC0
    src = _gm(tla.Float16, tag)
    with pytest.raises(tla.TlaCoreAPIError, match=error):
        _transfer.dump_mlir(type_args=(src, tla.Float16, tag, tla.AddressSpace.l0a, l1, l0))


@pytest.mark.parametrize(
    "dtype,extent,error",
    [(tla.Float16, 2, "matching static 2D logical shapes"), (tla.Int16, 3, "unsupported SmallC0 route")],
)
def test_small_c0_checks_actual_copy_source(dtype, extent, error):
    @tla.kernel
    def kernel(ref: tla.Tensor, gm: tla.Tensor) -> None:
        ptr = tla.allocate(68, tla.Float16, tla.AddressSpace.l1, 32)
        with tla.cube():
            l1 = tla.make_tensor_like(ptr, ref, tla.arch.zNSmallC0)
            tla.copy(l1, gm)

    tag = tla.arch.zNSmallC0
    with pytest.raises(tla.TlaCoreAPIError, match=error):
        kernel.dump_mlir(type_args=(_gm(tla.Float16, tag), _gm(dtype, tag, extent)))


@pytest.mark.parametrize(
    "dtype,tag,side,limit,capacity",
    [
        (tla.Float32, tla.arch.zNSmallC0, tla.AddressSpace.l0a, 2048, 16384),
        (tla.UInt8, tla.arch.nZSmallC0, tla.AddressSpace.l0a, 4096, 65536),
        (tla.Float16, tla.arch.zNSmallC0, tla.AddressSpace.l0b, 2048, 32768),
        (tla.Float32, tla.arch.nZSmallC0, tla.AddressSpace.l0a, 1024, 16384),
    ],
)
def test_small_c0_l0_capacity(compiler_tlair, dtype, tag, side, limit, capacity):
    args = (dtype, tag, side, 4 * (limit + 1), capacity)
    src = _gm(dtype, tag, extent=4, groups=limit)
    assert "tla.copy" in compiler_tlair(_transfer, type_args=(src, *args))
    too_large = _gm(dtype, tag, extent=4, groups=limit + 1)
    with pytest.raises(tla.TlaCoreAPIError, match="exceeds L0[AB] capacity"):
        _transfer.dump_mlir(type_args=(too_large, *args))


def test_small_c0_is_opt_in(compiler_tlair):
    @tla.kernel
    def kernel(gm: tla.Tensor) -> None:
        ptr = tla.allocate(512, tla.Float16, tla.AddressSpace.l1, 32)
        with tla.cube():
            l1 = tla.make_tensor_like(ptr, gm)
            tla.copy(l1, gm)

    src = _gm(tla.Float16, tla.arch.zNSmallC0)
    ir = compiler_tlair(kernel, type_args=(src,))
    assert "!tla.shape<(16,2),(16,1)>" in ir
    assert "SmallC0" not in ir
