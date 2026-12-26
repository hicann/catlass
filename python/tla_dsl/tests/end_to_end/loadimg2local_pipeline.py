# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0.
# Please refer to the License for details. You may not use this file except in compliance with
# the License. THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS
# OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FIT FOR A PARTICULAR
# PURPOSE. See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""tla.experimental.loadimg2local as one complete scenario, on Ascend 950.

Each case of this script runs one load inside a pipeline, and each is one entry
of the battery. A single-image case loads one image into L1, copies it back to
GM for an exact comparison with the golden model of ``loadimg2local.py``, and,
for an ``i8`` or ``f16`` image with 32-byte channel padding, also expands it
into L0A with the img2col unit and multiplies it with a weight matrix. Every
kernel runs with explicit flags and under auto-sync; the last case runs four
loads through one L1 buffer in one block.

    python tests/end_to_end/loadimg2local_pipeline.py --device 0
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import catlass.tla as tla
import numpy as np
import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401
from catlass.tla.experimental import (
    AippChannelPaddingMode,
    AippColorSpaceConvParams,
    AippInputFormat,
    AippPaddingMode,
    AippParams,
    LoadImageToLocalParams,
)
from catlass.tla.runtime import from_dlpack

aipp_path = Path(__file__).resolve().with_name("loadimg2local.py")
spec = importlib.util.spec_from_file_location("_catlass_loadimg2local", aipp_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load the AIPP end-to-end test from {aipp_path}")
aipp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aipp)

OPTIONS = "--npu-arch 3510"
GUARD = aipp.GUARD
GUARD_BYTES = 64
KH = KW = 3
COUT = 32
TORCH_DTYPES = {tla.UInt8: torch.uint8, tla.Int8: torch.int8, tla.Float16: torch.float16}
NP_DTYPES = {tla.UInt8: np.dtype(np.uint8), tla.Int8: np.dtype(np.int8), tla.Float16: np.dtype(np.float16)}
ACCUMULATORS = {tla.Float16: torch.float32, tla.Int8: torch.int32}
# Color space conversions of Q8 integers: BT.601 with the video-range biases.
YUV_TO_RGB = AippColorSpaceConvParams(
    matrix=(298, 0, 409, -298, -100, -208, 298, 516, 0), input_bias=(16, 128, 128), enable=True
)
RGB_TO_YUV = AippColorSpaceConvParams(
    matrix=(66, 129, 25, -38, -75, 112, 112, -94, -18), output_bias=(16, 128, 128), enable=True
)
# Both image planes as flat runs.
FLAT = ("flat", "flat")
FLOAT32_HALF_ULP = 2.0**-24


@tla.jit
def _load_image(
    src,
    uv,
    l1,
    ub,
    fill,
    filt,
    out,
    params,
    dtype,
    c0,
    rows,
    columns,
    two_planes,
    pad,
    loaded,
    filter_loaded,
    l0_loaded,
    l0c_ready,
    done,
    sync,
):
    """The cube side of a single-image case: fill L1, load the image, copy it out to UB."""
    tla.copy(l1, fill)
    if two_planes:
        tla.experimental.loadimg2local(l1, src, params, src1=uv)
    else:
        tla.experimental.loadimg2local(l1, src, params)
    if sync:
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
    tla.copy(ub, l1)
    tla.cross_core_set_flag(done, tla.pipes.MTE1, aiv_id=0)
    if pad is not None:
        # The same L1 buffer, viewed as the feature map the expansion reads. The filter
        # covers the padded channels too, whatever the golden image holds in them.
        m = (rows + pad[2] + pad[3] - KH + 1) * (columns + pad[0] + pad[1] - KW + 1)
        k = KH * KW * c0
        acc = {tla.Float16: tla.Float32, tla.Int8: tla.Int32}[dtype]
        l1_a = tla.make_tensor(
            l1.ptr,
            tla.make_layout(
                tla.make_shape((rows * columns, 1), (c0, 1)),
                tla.make_stride((c0, rows * columns * c0), (1, rows * columns * c0)),
                origin_shape=tla.make_shape(rows * columns, c0),
                layoutTag=tla.arch.zNUnAlign,
            ),
        )
        l0a_ptr = tla.allocate(m * k, dtype, tla.AddressSpace.l0a, 512)
        # A reference tile with the logical extent of the expansion.
        reference = tla.make_tensor(
            l0a_ptr, tla.make_layout(tla.make_shape(m, k), tla.make_stride(k, 1), layoutTag=tla.arch.RowMajor)
        )
        l0_a = tla.make_tensor_like(l0a_ptr, reference, tla.arch.zN)
        tla.experimental.img2col(
            l0_a,
            l1_a,
            tla.experimental.Img2colParams(
                fmap_hw=(rows, columns),
                filter_hw=(KH, KW),
                pad=pad,
                repeat_load_stride=0,
                repeat_load_time=1,
                repeat_load_axis=tla.experimental.height,
            ),
        )
        gm_b = tla.tile_view(filt, tla.make_shape(k, COUT), tla.make_coord(0, 0))
        l1_b = tla.make_tensor_like(tla.allocate(k * COUT, dtype, tla.AddressSpace.l1, 512), gm_b, tla.arch.zN)
        tla.copy(l1_b, gm_b)
        if sync:
            tla.set_flag(filter_loaded)
            tla.wait_flag(filter_loaded)
        l0_b = tla.make_tensor_like(tla.allocate(k * COUT, dtype, tla.AddressSpace.l0b, 512), gm_b, tla.arch.nZ)
        tla.copy(l0_b, l1_b)
        if sync:
            tla.set_flag(l0_loaded)
            tla.wait_flag(l0_loaded)
        gm_c = tla.tile_view(out, tla.make_shape(m, COUT), tla.make_coord(0, 0))
        l0_c = tla.make_tensor_like(tla.allocate(m * COUT, acc, tla.AddressSpace.l0c, 1024), gm_c, tla.arch.L0Clayout)
        tla.mmad(l0_c, l0_a, l0_b, init_c=True)
        if sync:
            tla.set_flag(l0c_ready)
            tla.wait_flag(l0c_ready)
        tla.copy(gm_c, l0_c)


@tla.kernel
def aipp_scenario(
    src: tla.Tensor,
    uv: tla.Tensor,
    image: tla.Tensor,
    fill: tla.Tensor,
    filt: tla.Tensor,
    out: tla.Tensor,
    params: tla.Constexpr,
    dtype: tla.Constexpr,
    readback: tla.Constexpr,
    c0: tla.Constexpr,
    rows: tla.Constexpr,
    columns: tla.Constexpr,
    two_planes: tla.Constexpr,
    pad: tla.Constexpr,
) -> None:
    # One buffer in L1 and one in UB hold the image. The vector core stores the UB copy.
    layout = tla.make_layout(tla.make_shape(readback), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    l1_ptr = tla.allocate(readback, dtype, tla.AddressSpace.l1, 32)
    l1 = tla.make_tensor(l1_ptr, layout)
    ub = tla.make_tensor(tla.allocate(readback, dtype, tla.AddressSpace.ub, 32), layout)
    loaded = tla.flag("aipp_loaded", tla.pipes.MTE2, tla.pipes.MTE1)
    filter_loaded = tla.flag("filter_loaded", tla.pipes.MTE2, tla.pipes.MTE1)
    l0_loaded = tla.flag("l0_loaded", tla.pipes.MTE1, tla.pipes.CUBE)
    l0c_ready = tla.flag("l0c_ready", tla.pipes.CUBE, tla.pipes.FIX)
    done = tla.cross_flag("aipp_done", mode=4)

    with tla.cube():
        _load_image(
            src,
            uv,
            l1,
            ub,
            fill,
            filt,
            out,
            params,
            dtype,
            c0,
            rows,
            columns,
            two_planes,
            pad,
            loaded,
            filter_loaded,
            l0_loaded,
            l0c_ready,
            done,
            True,
        )
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(done, tla.pipes.MTE3, aiv_id=0)
            tla.copy(image, ub)


@tla.kernel(auto_sync="v0")
def aipp_scenario_auto(
    src: tla.Tensor,
    uv: tla.Tensor,
    image: tla.Tensor,
    fill: tla.Tensor,
    filt: tla.Tensor,
    out: tla.Tensor,
    params: tla.Constexpr,
    dtype: tla.Constexpr,
    readback: tla.Constexpr,
    c0: tla.Constexpr,
    rows: tla.Constexpr,
    columns: tla.Constexpr,
    two_planes: tla.Constexpr,
    pad: tla.Constexpr,
) -> None:
    layout = tla.make_layout(tla.make_shape(readback), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    l1_ptr = tla.allocate(readback, dtype, tla.AddressSpace.l1, 32)
    l1 = tla.make_tensor(l1_ptr, layout)
    ub = tla.make_tensor(tla.allocate(readback, dtype, tla.AddressSpace.ub, 32), layout)
    done = tla.cross_flag("aipp_done", mode=4)

    with tla.cube():
        _load_image(
            src,
            uv,
            l1,
            ub,
            fill,
            filt,
            out,
            params,
            dtype,
            c0,
            rows,
            columns,
            two_planes,
            pad,
            None,
            None,
            None,
            None,
            done,
            False,
        )
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(done, tla.pipes.MTE3, aiv_id=0)
            tla.copy(image, ub)


@tla.jit
def _load_tile(src, uv, l1, ub, window, two, done, loaded, released, first, sync):
    """One load into a view of the shared L1 buffer, then its copy to the tile's UB buffer."""
    if sync and not first:
        tla.wait_flag(released)
    if two:
        tla.experimental.loadimg2local(l1, src, window, src1=uv)
    else:
        tla.experimental.loadimg2local(l1, src, window)
    if sync:
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
    tla.copy(ub, l1)
    if sync:
        tla.set_flag(released)
    tla.cross_core_set_flag(done, tla.pipes.MTE1, aiv_id=0)


@tla.kernel
def aipp_multi_load(
    src: tla.Tensor,
    uv: tla.Tensor,
    out0: tla.Tensor,
    out1: tla.Tensor,
    out2: tla.Tensor,
    out3: tla.Tensor,
    windows: tla.Constexpr,
    sizes: tla.Constexpr,
    dtype: tla.Constexpr,
    two_planes: tla.Constexpr,
) -> None:
    # One L1 buffer for every load, a view of it and a UB buffer per tile. The UB buffers
    # are distinct, so the vector core may lag behind the loads.
    l1_ptr = tla.allocate(max(sizes), dtype, tla.AddressSpace.l1, 32)
    layout0 = tla.make_layout(tla.make_shape(sizes[0]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    layout1 = tla.make_layout(tla.make_shape(sizes[1]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    layout2 = tla.make_layout(tla.make_shape(sizes[2]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    layout3 = tla.make_layout(tla.make_shape(sizes[3]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    l1_0 = tla.make_tensor(l1_ptr, layout0)
    l1_1 = tla.make_tensor(l1_ptr, layout1)
    l1_2 = tla.make_tensor(l1_ptr, layout2)
    l1_3 = tla.make_tensor(l1_ptr, layout3)
    ub0 = tla.make_tensor(tla.allocate(sizes[0], dtype, tla.AddressSpace.ub, 32), layout0)
    ub1 = tla.make_tensor(tla.allocate(sizes[1], dtype, tla.AddressSpace.ub, 32), layout1)
    ub2 = tla.make_tensor(tla.allocate(sizes[2], dtype, tla.AddressSpace.ub, 32), layout2)
    ub3 = tla.make_tensor(tla.allocate(sizes[3], dtype, tla.AddressSpace.ub, 32), layout3)
    loaded = tla.flag("aipp_loaded", tla.pipes.MTE2, tla.pipes.MTE1)
    released = tla.flag("aipp_released", tla.pipes.MTE1, tla.pipes.MTE2)
    done0 = tla.cross_flag("aipp_done_0", mode=4)
    done1 = tla.cross_flag("aipp_done_1", mode=4)
    done2 = tla.cross_flag("aipp_done_2", mode=4)
    done3 = tla.cross_flag("aipp_done_3", mode=4)

    with tla.cube():
        _load_tile(src, uv, l1_0, ub0, windows[0], two_planes[0], done0, loaded, released, True, True)
        _load_tile(src, uv, l1_1, ub1, windows[1], two_planes[1], done1, loaded, released, False, True)
        _load_tile(src, uv, l1_2, ub2, windows[2], two_planes[2], done2, loaded, released, False, True)
        _load_tile(src, uv, l1_3, ub3, windows[3], two_planes[3], done3, loaded, released, False, True)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(done0, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out0, ub0)
            tla.cross_core_wait_flag(done1, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out1, ub1)
            tla.cross_core_wait_flag(done2, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out2, ub2)
            tla.cross_core_wait_flag(done3, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out3, ub3)


@tla.kernel(auto_sync="v0")
def aipp_multi_load_auto(
    src: tla.Tensor,
    uv: tla.Tensor,
    out0: tla.Tensor,
    out1: tla.Tensor,
    out2: tla.Tensor,
    out3: tla.Tensor,
    windows: tla.Constexpr,
    sizes: tla.Constexpr,
    dtype: tla.Constexpr,
    two_planes: tla.Constexpr,
) -> None:
    l1_ptr = tla.allocate(max(sizes), dtype, tla.AddressSpace.l1, 32)
    layout0 = tla.make_layout(tla.make_shape(sizes[0]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    layout1 = tla.make_layout(tla.make_shape(sizes[1]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    layout2 = tla.make_layout(tla.make_shape(sizes[2]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    layout3 = tla.make_layout(tla.make_shape(sizes[3]), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    l1_0 = tla.make_tensor(l1_ptr, layout0)
    l1_1 = tla.make_tensor(l1_ptr, layout1)
    l1_2 = tla.make_tensor(l1_ptr, layout2)
    l1_3 = tla.make_tensor(l1_ptr, layout3)
    ub0 = tla.make_tensor(tla.allocate(sizes[0], dtype, tla.AddressSpace.ub, 32), layout0)
    ub1 = tla.make_tensor(tla.allocate(sizes[1], dtype, tla.AddressSpace.ub, 32), layout1)
    ub2 = tla.make_tensor(tla.allocate(sizes[2], dtype, tla.AddressSpace.ub, 32), layout2)
    ub3 = tla.make_tensor(tla.allocate(sizes[3], dtype, tla.AddressSpace.ub, 32), layout3)
    done0 = tla.cross_flag("aipp_done_0", mode=4)
    done1 = tla.cross_flag("aipp_done_1", mode=4)
    done2 = tla.cross_flag("aipp_done_2", mode=4)
    done3 = tla.cross_flag("aipp_done_3", mode=4)

    with tla.cube():
        _load_tile(src, uv, l1_0, ub0, windows[0], two_planes[0], done0, None, None, True, False)
        _load_tile(src, uv, l1_1, ub1, windows[1], two_planes[1], done1, None, None, False, False)
        _load_tile(src, uv, l1_2, ub2, windows[2], two_planes[2], done2, None, None, False, False)
        _load_tile(src, uv, l1_3, ub3, windows[3], two_planes[3], done3, None, None, False, False)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(done0, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out0, ub0)
            tla.cross_core_wait_flag(done1, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out1, ub1)
            tla.cross_core_wait_flag(done2, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out2, ub2)
            tla.cross_core_wait_flag(done3, tla.pipes.MTE3, aiv_id=0)
            tla.copy(out3, ub3)


def output_hw(window: LoadImageToLocalParams) -> tuple[int, int]:
    """Rows and columns of the output image of one AIPP window, as the frontend derives them."""
    rows = (1 if window.config.single_line else window.vert_size) + window.top_pad_size + window.bot_pad_size
    return rows, window.horiz_size + window.left_pad_size + window.right_pad_size


def cases() -> dict[str, tuple[LoadImageToLocalParams, type[tla.Numeric], tuple[str, str], tuple[int, ...] | None]]:
    """The single-image cases: window, destination type, plane views, and the padding of the expansion."""
    return {
        "yuv400-i8": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV400_U8),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=8,
            ),
            tla.Int8,
            FLAT,
            (1, 0, 1, 0),
        ),
        "yuv400-u8": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV400_U8),
                horiz_size=32,
                vert_size=32,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=32,
                src_vert_size=32,
            ),
            tla.UInt8,
            FLAT,
            None,
        ),
        "yuv400-f16-convert": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV400_U8, mean=(3, 0, 0), min_value=(0.5, 0.0, 0.0), var=(0.5, 1.0, 1.0)
                ),
                horiz_size=12,
                vert_size=12,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=12,
                src_vert_size=12,
            ),
            tla.Float16,
            FLAT,
            (1, 1, 1, 1),
        ),
        "yuv400-i8-single-line": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV400_U8, single_line=True),
                horiz_size=8,
                vert_size=4,
                horiz_start_pos=2,
                vert_start_pos=0,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Int8,
            FLAT,
            (1, 1, 1, 1),
        ),
        "yuv400-u8-color-conversion": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV400_U8,
                    csc=AippColorSpaceConvParams(
                        matrix=(298, 0, 409, -298, -100, -208, 298, 516, 0), output_bias=(7, 0, 0), enable=True
                    ),
                ),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.UInt8,
            FLAT,
            None,
        ),
        "rgb888-i8-crop-constant-pad": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.RGB888_U8,
                    padding_value=(11, 22, 33, 44),
                    channel_padding_value=-7,
                    mean=(1, 2, 3),
                ),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=1,
                src_horiz_size=20,
                src_vert_size=16,
                top_pad_size=0,
                bot_pad_size=0,
                left_pad_size=2,
                right_pad_size=1,
            ),
            tla.Int8,
            FLAT,
            (1, 1, 1, 1),
        ),
        "rgb888-u8-swap-rb-color-conversion": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.RGB888_U8,
                    swap_rb=True,
                    csc=AippColorSpaceConvParams(
                        matrix=(66, 129, 25, -38, -75, 112, 112, -94, -18), output_bias=(1, 2, 3), enable=True
                    ),
                ),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.UInt8,
            FLAT,
            None,
        ),
        "rgb888-f16-swap-rb": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.RGB888_U8,
                    swap_rb=True,
                    mean=(1, 2, 3),
                    min_value=(0.25, 0.0, 0.0),
                    var=(1.5, 1.0, 0.5),
                ),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=8,
            ),
            tla.Float16,
            FLAT,
            (1, 1, 1, 1),
        ),
        "xrgb8888-i8-swap-rb": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.XRGB8888_U8, swap_rb=True, mean=(3, 2, 1)),
                horiz_size=6,
                vert_size=4,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=8,
            ),
            tla.Int8,
            FLAT,
            (1, 1, 1, 1),
        ),
        "xrgb8888-u8-swap-ax-edge-pad": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.XRGB8888_U8,
                    padding_mode=AippPaddingMode.ROW_COLUMN_COPY,
                    swap_ax=True,
                ),
                horiz_size=6,
                vert_size=4,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=8,
                top_pad_size=1,
                bot_pad_size=2,
                left_pad_size=1,
                right_pad_size=1,
            ),
            tla.UInt8,
            FLAT,
            None,
        ),
        # XRGB8888_U8 with swap_ax leaves a channel undefined unless the color space
        # conversion is on, as documented for the op; here it is on.
        "xrgb8888-f16-swap-csc-mirror-pad": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.XRGB8888_U8,
                    swap_ax=True,
                    swap_rb=True,
                    padding_mode=AippPaddingMode.MIRROR_BLOCK_COPY,
                    csc=RGB_TO_YUV,
                    mean=(128, 128, 128),
                    var=(0.0078125, 0.0078125, 0.0078125),
                ),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=8,
                top_pad_size=1,
                bot_pad_size=1,
                left_pad_size=1,
                right_pad_size=1,
            ),
            tla.Float16,
            FLAT,
            (0, 0, 0, 0),
        ),
        "yuv420sp-i8-swap-uv-block-pad": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8,
                    padding_mode=AippPaddingMode.BLOCK_COPY,
                    swap_uv=True,
                ),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
                top_pad_size=1,
                bot_pad_size=1,
                left_pad_size=2,
                right_pad_size=2,
            ),
            tla.Int8,
            FLAT,
            (1, 1, 1, 1),
        ),
        "yuv420sp-f16-csc": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV420SP_U8, swap_uv=True, csc=YUV_TO_RGB, var=(0.00390625,) * 3),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=8,
            ),
            tla.Float16,
            FLAT,
            (1, 1, 1, 1),
        ),
        "yuv420sp-u8-color-conversion": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8,
                    csc=AippColorSpaceConvParams(
                        matrix=(298, 0, 409, -298, -100, -208, 298, 516, 0),
                        input_bias=(16, 128, 128),
                        output_bias=(7, 0, 0),
                        enable=True,
                    ),
                ),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.UInt8,
            FLAT,
            None,
        ),
        "yuv420sp-u8-mirror-pad-4-channels": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8,
                    padding_mode=AippPaddingMode.MIRROR_BLOCK_COPY,
                    channel_padding_mode=AippChannelPaddingMode.CHANNELS_4,
                ),
                horiz_size=6,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
                top_pad_size=1,
                bot_pad_size=2,
                left_pad_size=1,
                right_pad_size=2,
            ),
            tla.UInt8,
            FLAT,
            None,
        ),
        # An odd width: the 8-byte pixels end in a partial 32-byte block.
        "yuv420sp-f16-4-channels": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8,
                    channel_padding_mode=AippChannelPaddingMode.CHANNELS_4,
                    mean=(1, 0, 0),
                    min_value=(0.5, 0.0, 0.0),
                    var=(0.5, 1.0, 1.0),
                ),
                horiz_size=5,
                vert_size=3,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Float16,
            FLAT,
            None,
        ),
        # The same load with the planes as rank-2 views, one per rank pair of the two.
        "yuv420sp-i8-planes-2d": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV420SP_U8),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Int8,
            ("rows", "rows"),
            (1, 1, 1, 1),
        ),
        "yuv420sp-f16-y-2d-uv-flat": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV420SP_U8),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Float16,
            ("rows", "flat"),
            (1, 1, 1, 1),
        ),
        "yuv420sp-i8-y-flat-uv-2d": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV420SP_U8),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Int8,
            ("flat", "rows"),
            (1, 1, 1, 1),
        ),
    }


def conv_golden(image: np.ndarray, shape: tuple[int, int], weight: torch.Tensor, pad) -> np.ndarray:
    """Convolve the preprocessed image; ``image`` is (rows * columns, c0), ``weight`` (COUT, c0, KH, KW)."""
    rows, columns = shape
    fmap = torch.from_numpy(image.astype(np.float64)).reshape(rows, columns, -1).permute(2, 0, 1)[None]
    ref = F.conv2d(F.pad(fmap, (pad[0], pad[1], pad[2], pad[3])), weight.to(torch.float64))
    return ref[0].permute(1, 2, 0).reshape(-1, COUT).numpy()


def run_case(
    name: str, window: LoadImageToLocalParams, dtype, views: tuple[str, str], pad, args: argparse.Namespace
) -> None:
    src, uv = aipp._source(window.config.format, (window.src_vert_size, window.src_horiz_size))
    torch_dtype, np_dtype = TORCH_DTYPES[dtype], NP_DTYPES[dtype]
    want = aipp.golden(src, uv, window, np_dtype)
    # The scratch-to-L1 copy moves whole 32-byte blocks.
    block = 32 // np_dtype.itemsize
    readback = (want.size + block - 1) // block * block
    rows, columns = output_hw(window)
    c0 = 32 // np_dtype.itemsize

    src_npu = torch.from_numpy(src).npu()
    uv_npu = torch.from_numpy(uv).npu() if uv is not None else src_npu
    fill_npu = torch.full((readback,), aipp.L1_FILL, dtype=torch_dtype).npu()
    backing = torch.full((readback + 2 * block,), GUARD, dtype=torch_dtype).npu()
    # A guard-sized offset also exercises a non-zero destination view offset.
    image = backing[block : block + readback]
    tensors = [
        aipp._plane(src_npu, window.src_vert_size, views[0]),
        aipp._plane(uv_npu, window.src_vert_size // 2, views[1]),
        from_dlpack(image, layout_tag=tla.arch.VectorLayout, origin_shape=(readback,)),
        from_dlpack(fill_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(readback,)),
    ]
    m = k = 1
    if pad is None:
        # Nothing reads these two.
        filt_npu = torch.zeros((1, 1), dtype=torch_dtype).npu()
        out = torch.zeros((1, 1), dtype=torch.int32).npu()
    else:
        m = (rows + pad[2] + pad[3] - KH + 1) * (columns + pad[0] + pad[1] - KW + 1)
        k = KH * KW * c0
        weight = torch.randn(COUT, c0, KH, KW, generator=torch.Generator().manual_seed(7))
        if dtype is tla.Int8:
            weight = (weight * 2).round().clamp(-3, 3)
        weight = weight.to(torch_dtype)
        filt = weight.view(COUT, 1, c0, KH, KW).permute(1, 3, 4, 2, 0).reshape(k, COUT).contiguous()
        filt_npu = filt.npu()
        out = torch.zeros((m, COUT), dtype=ACCUMULATORS[dtype]).npu()
        want_conv = conv_golden(want, (rows, columns), weight, pad)
        # The matmul adds the k products in float32. Take every running sum as large as
        # the largest product times its position, and allow half an ulp of each.
        product = float(np.abs(want.astype(np.float64)).max()) * float(weight.abs().max())
        tolerance = product * (np.arange(1, k + 1) * FLOAT32_HALF_ULP).sum()
    tensors += [
        from_dlpack(filt_npu, layout_tag=tla.arch.RowMajor, origin_shape=(k, COUT)),
        from_dlpack(out, layout_tag=tla.arch.RowMajor, origin_shape=(m, COUT)),
    ]

    for label, kernel in (("sync", aipp_scenario), ("auto-sync", aipp_scenario_auto)):
        artifact = tla.compile(
            kernel,
            *tensors,
            window,
            dtype,
            readback,
            c0,
            rows,
            columns,
            uv is not None,
            pad,
            options=OPTIONS,
        )
        backing.fill_(GUARD)
        out.zero_()
        artifact(*tensors, block_num=1)
        torch.npu.synchronize()
        where = f"{name} ({label})"
        # The load moves whole 32-byte blocks; the rest of a partial last block keeps the L1 content.
        copied = want.size // block * block
        got = image.cpu().numpy()
        if not np.array_equal(got[:copied], want[:copied]):
            raise AssertionError(f"{where}: the loaded image disagrees with the golden model")
        if not (got[copied:] == aipp.L1_FILL).all():
            raise AssertionError(f"{where}: the end of a partial block did not keep the L1 content")
        guards = backing.cpu().numpy()
        if not (guards[:block] == GUARD).all() or not (guards[block + readback :] == GUARD).all():
            raise AssertionError(f"{where}: the load wrote outside its output")
        if pad is not None:
            result = out.cpu().numpy()
            # The int8 matmul is exact.
            same = (
                np.array_equal(result, want_conv)
                if dtype is tla.Int8
                else np.allclose(result, want_conv, rtol=0.0, atol=tolerance)
            )
            if not same:
                error = np.abs(result.astype(np.float64) - want_conv).max()
                raise AssertionError(
                    f"{where}: the matmul result disagrees with the host convolution, max abs error {error}"
                )
    consumed = f" and a {m}x{COUT} matmul" if pad is not None else ""
    print(f"PASS: {name}, {want.size} elements {np_dtype}{consumed}, with and without auto-sync", flush=True)


def multi_loads() -> list[tuple[str, LoadImageToLocalParams, bool]]:
    """The loads of the multi-load case: name, window, and whether the load takes the UV plane."""
    return [
        (
            "yuv420sp-swap-uv-csc",
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV420SP_U8, swap_uv=True, csc=YUV_TO_RGB),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            True,
        ),
        (
            "rgb888-swap-rb-mean",
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.RGB888_U8, swap_rb=True, mean=(1, 2, 3)),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=4,
                vert_start_pos=4,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            False,
        ),
        (
            "yuv400-crop",
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV400_U8, mean=(3, 0, 0)),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            False,
        ),
        (
            "xrgb8888-swap-ax-rb-csc-pad",
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.XRGB8888_U8, swap_ax=True, swap_rb=True, csc=RGB_TO_YUV),
                horiz_size=8,
                vert_size=4,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=16,
                src_vert_size=8,
                top_pad_size=0,
                bot_pad_size=0,
                left_pad_size=2,
                right_pad_size=2,
            ),
            False,
        ),
    ]


def run_multi_load(label: str, kernel, args: argparse.Namespace) -> None:
    loads = multi_loads()
    # One byte array serves every load: the first 256 bytes are the Y plane, all 768 the RGB888 image.
    src, _ = aipp._source(AippInputFormat.RGB888_U8, (16, 16))
    _, uv = aipp._source(AippInputFormat.YUV420SP_U8, (16, 16))
    sizes = []
    checks = []
    for _, window, _ in loads:
        rows, columns = output_hw(window)
        size = rows * columns * 32
        want = aipp.golden(src, uv, window, np.dtype(np.int8))
        backing = torch.full((GUARD_BYTES + size + GUARD_BYTES,), GUARD, dtype=torch.int8).npu()
        # The output starts behind a guard, so its view offset is not zero.
        output = backing[GUARD_BYTES : GUARD_BYTES + size]
        sizes.append(size)
        checks.append((backing, output, want))
    tensors = [
        from_dlpack(torch.from_numpy(src.copy()).npu(), layout_tag=tla.arch.VectorLayout, origin_shape=(src.size,)),
        from_dlpack(torch.from_numpy(uv.copy()).npu(), layout_tag=tla.arch.VectorLayout, origin_shape=(uv.size,)),
        *(
            from_dlpack(output, layout_tag=tla.arch.VectorLayout, origin_shape=(output.numel(),))
            for _, output, _ in checks
        ),
    ]
    artifact = tla.compile(
        kernel,
        *tensors,
        tuple(window for _, window, _ in loads),
        tuple(sizes),
        tla.Int8,
        tuple(two for _, _, two in loads),
        options=OPTIONS,
    )
    artifact(*tensors, block_num=1)
    torch.npu.synchronize()
    for (name, _, _), (backing, _, want) in zip(loads, checks, strict=True):
        got = backing.cpu().numpy()
        if not (got[:GUARD_BYTES] == GUARD).all() or not (got[GUARD_BYTES + want.size :] == GUARD).all():
            raise AssertionError(f"multi-load-{label}: the load {name} wrote outside its output")
        if not np.array_equal(got[GUARD_BYTES : GUARD_BYTES + want.size], want):
            raise AssertionError(f"multi-load-{label}: the load {name} disagrees with the golden model")
    print(f"PASS: multi-load-{label}, {len(loads)} loads into one L1 buffer", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", choices=("all", *cases(), "multi-load"), default="all")
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    for name, case in cases().items():
        if args.case in ("all", name):
            run_case(name, *case, args)
    if args.case in ("all", "multi-load"):
        for label, kernel in (("sync", aipp_multi_load), ("auto-sync", aipp_multi_load_auto)):
            run_multi_load(label, kernel, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
