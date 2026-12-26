# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with
# the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Numerical end-to-end coverage for tla.experimental.loadimg2local on Ascend 950.

Each case loads a crop of a GM image into L1 with AIPP preprocessing, copies the
L1 result back to GM through a mixed kernel, and compares it with a NumPy model
of the 3510 emulation loops. The load moves whole 32-byte blocks only, so L1 is
brought to a known content first and an output ending in a partial block must
leave the rest of that block unchanged.
"""

from __future__ import annotations

import argparse
import dataclasses
from typing import Any

import numpy as np

import catlass.tla as tla
from catlass.tla.experimental import (
    AippChannelPaddingMode,
    AippColorSpaceConvParams,
    AippInputFormat,
    AippPaddingMode,
    AippParams,
    LoadImageToLocalParams,
)
from catlass.tla.runtime import from_dlpack


OPTIONS = "--npu-arch 3510"
# The element that fills the GM guards around the read-back window.
GUARD = 93
# The element L1 is brought to before the load.
L1_FILL = 58


@tla.kernel
def aipp_load(
    src: tla.Tensor,
    src_uv: tla.Tensor,
    output: tla.Tensor,
    fill: tla.Tensor,
    dtype: tla.Constexpr,
    params: tla.Constexpr,
    output_size: tla.Constexpr,
    two_planes: tla.Constexpr,
) -> None:
    l1 = tla.make_tensor_like(
        tla.allocate(output_size, dtype, tla.AddressSpace.l1, 32),
        output,
        tla.arch.VectorLayout,
    )
    ub = tla.make_tensor_like(
        tla.allocate(output_size, dtype, tla.AddressSpace.ub, 32),
        output,
        tla.arch.VectorLayout,
    )
    loaded = tla.flag("aipp_loaded", tla.pipes.MTE2, tla.pipes.MTE1)
    done = tla.cross_flag("aipp_done", mode=4)
    with tla.cube():
        tla.copy(l1, fill)
        if two_planes:
            tla.experimental.loadimg2local(l1, src, params, src1=src_uv)
        else:
            tla.experimental.loadimg2local(l1, src, params)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        tla.copy(ub, l1)
        tla.cross_core_set_flag(done, tla.pipes.MTE1, aiv_id=0)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(done, tla.pipes.MTE3, aiv_id=0)
            tla.copy(output, ub)


SLICE_HEIGHT = SLICE_WIDTH = 32
SLICE_ROWS = (16, 8)
SLICE_ELEMENTS = max(SLICE_ROWS) * SLICE_WIDTH * 32


@tla.kernel
def aipp_load_slice(
    src: tla.Tensor,
    src_uv: tla.Tensor,
    output: tla.Tensor,
    fill: tla.Tensor,
    rows: int,
    dtype: tla.Constexpr,
    src_h: tla.Constexpr,
    src_w: tla.Constexpr,
    aipp: tla.Constexpr,
    two_planes: tla.Constexpr,
) -> None:
    """Every block loads its own `rows` rows of the image, a runtime window."""
    layout = tla.make_layout(tla.make_shape(SLICE_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
    l1 = tla.make_tensor(tla.allocate(SLICE_ELEMENTS, dtype, tla.AddressSpace.l1, 32), layout)
    ub = tla.make_tensor(tla.allocate(SLICE_ELEMENTS, dtype, tla.AddressSpace.ub, 32), layout)
    block = tla.arch.block_idx()
    params = tla.experimental.LoadImageToLocalParams(
        config=aipp,
        horiz_size=src_w,
        vert_size=rows,
        horiz_start_pos=0,
        vert_start_pos=block * rows,
        src_horiz_size=src_w,
        src_vert_size=src_h,
    )
    loaded = tla.flag("aipp_loaded", tla.pipes.MTE2, tla.pipes.MTE1)
    done = tla.cross_flag("aipp_done", mode=4)
    with tla.cube():
        tla.copy(l1, fill)
        if two_planes:
            tla.experimental.loadimg2local(l1, src, params, src1=src_uv)
        else:
            tla.experimental.loadimg2local(l1, src, params)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        tla.copy(ub, l1)
        tla.cross_core_set_flag(done, tla.pipes.MTE1, aiv_id=0)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(done, tla.pipes.MTE3, aiv_id=0)
            tla.copy(tla.tile_view(output, tla.make_shape(SLICE_ELEMENTS), tla.make_coord(block)), ub)


# The window of the runtime-configuration cases: one 256-byte source buffer
# then holds an 8x8 image of every format, valid for every padding mode.
CONFIG_WINDOW = dict(
    horiz_size=4,
    vert_size=4,
    horiz_start_pos=2,
    vert_start_pos=0,
    src_horiz_size=8,
    src_vert_size=8,
    left_pad_size=1,
    right_pad_size=1,
)
CONFIG_MATRIX = (66, 129, 25, -38, -75, 112, 112, -94, -18)


@tla.kernel
def aipp_load_config(
    src: tla.Tensor,
    src_uv: tla.Tensor,
    output: tla.Tensor,
    fill: tla.Tensor,
    fmt: int,
    mode: int,
    swap_rb: int,
    swap_uv: int,
    fill_value: int,
    mean0: int,
    min0: tla.Float32,
    var0: tla.Float16,
    enable: int,
    single: int,
    dtype: tla.Constexpr,
    output_size: tla.Constexpr,
) -> None:
    """The configuration arrives as kernel arguments, the way SetAippFunctions takes it; the switches as Bool."""
    l1 = tla.make_tensor_like(
        tla.allocate(output_size, dtype, tla.AddressSpace.l1, 32),
        output,
        tla.arch.VectorLayout,
    )
    ub = tla.make_tensor_like(
        tla.allocate(output_size, dtype, tla.AddressSpace.ub, 32),
        output,
        tla.arch.VectorLayout,
    )
    aipp = tla.experimental.AippParams(
        format=fmt,
        padding_mode=mode,
        padding_value=(fill_value, 22, 33, 44),
        swap_rb=swap_rb > 0,
        swap_uv=swap_uv > 0,
        single_line=single > 0,
        mean=(mean0, 2, 3),
        min_value=(min0, 0.25, 0.0),
        var=(var0, 0.5, 1.0),
        csc=tla.experimental.AippColorSpaceConvParams(
            matrix=CONFIG_MATRIX, input_bias=(16, 128, 128), output_bias=(1, 2, 3), enable=enable > 0
        ),
    )
    params = tla.experimental.LoadImageToLocalParams(config=aipp, **CONFIG_WINDOW)
    loaded = tla.flag("aipp_loaded", tla.pipes.MTE2, tla.pipes.MTE1)
    done = tla.cross_flag("aipp_done", mode=4)
    with tla.cube():
        tla.copy(l1, fill)
        # The format is runtime, so the UV plane is always passed; the other formats ignore it.
        tla.experimental.loadimg2local(l1, src, params, src1=src_uv)
        tla.set_flag(loaded)
        tla.wait_flag(loaded)
        tla.copy(ub, l1)
        tla.cross_core_set_flag(done, tla.pipes.MTE1, aiv_id=0)
    with tla.vector():
        if tla.arch.sub_block_idx() == 0:
            tla.cross_core_wait_flag(done, tla.pipes.MTE3, aiv_id=0)
            tla.copy(output, ub)


def _div256(value: int) -> int:
    """C integer division by 256, which truncates toward zero."""
    return int(value / 256)


def _fill(dst: np.dtype, value: int | float) -> Any:
    if dst == np.dtype(np.float16):
        return np.float16(value)
    if dst == np.dtype(np.int8):
        return np.int8(value)
    return np.uint8(value)


def _convert(dst: np.dtype, value: int, aipp: AippParams, channel: int) -> Any:
    """The type conversion at the end of the first emulation loop."""
    if dst == np.dtype(np.int8):
        return np.array((value - aipp.mean[channel]) & 0xFF, dtype=np.uint8).view(np.int8)
    if dst == np.dtype(np.float16):
        return (np.float16(value - aipp.mean[channel]) - np.float16(aipp.min_value[channel])) * np.float16(
            aipp.var[channel]
        )
    return np.uint8(value)


def golden(src: np.ndarray, src_uv: np.ndarray | None, params: LoadImageToLocalParams, dst: np.dtype) -> np.ndarray:
    """Model of LoadImageToLocalCalLoop0 and LoadImageToLocalCalLoop1 on 3510."""
    aipp = params.config
    fmt = aipp.format
    src_w = params.src_horiz_size
    crop_x, crop_y, crop_w, crop_h = (
        params.horiz_start_pos,
        params.vert_start_pos,
        params.horiz_size,
        params.vert_size,
    )
    pad_left, pad_right = params.left_pad_size, params.right_pad_size
    pad_top, pad_bottom = params.top_pad_size, params.bot_pad_size
    csc = aipp.csc
    # A conversion that is present but off keeps its values and runs like no conversion.
    if csc is not None and csc.enable is False:
        csc = None
    is_yuv420sp = fmt is AippInputFormat.YUV420SP_U8
    is_xrgb = fmt is AippInputFormat.XRGB8888_U8
    is_rgb = fmt is AippInputFormat.RGB888_U8
    mode = aipp.padding_mode
    rows = 1 if aipp.single_line else crop_h
    if mode is AippPaddingMode.CONSTANT:
        pad_top = pad_bottom = 0
    width = crop_w + pad_left + pad_right
    height = rows + pad_top + pad_bottom
    channels = 4 if aipp.channel_padding_mode is AippChannelPaddingMode.CHANNELS_4 else 32 // dst.itemsize
    data_channels = 1 if csc is None and fmt is AippInputFormat.YUV400_U8 else 3
    src_channels = 4 if is_xrgb else 3 if is_rgb else 1

    out = np.zeros((height, width, channels), dtype=dst)
    out[..., data_channels:] = _fill(dst, aipp.channel_padding_value)

    def uv_index(i: int, j: int) -> int:
        return (crop_y // 2 + i // 2) * src_w + crop_x + (j // 2) * 2

    # The crop itself. The first loop writes the u8 value, then converts with
    # the coefficients of the channel the value came from.
    channels = list(range(data_channels))
    for i in range(rows):
        for j in range(crop_w):
            base = (crop_y + i) * src_w * src_channels + (crop_x + j) * src_channels
            if csc is not None:
                if is_rgb or is_xrgb:
                    if is_xrgb and aipp.swap_ax and aipp.swap_rb:
                        rgb = (src[base + 3], src[base + 2], src[base + 1])
                    elif is_xrgb and aipp.swap_ax:
                        rgb = (src[base + 1], src[base + 2], src[base + 3])
                    elif aipp.swap_rb:
                        rgb = (src[base + 2], src[base + 1], src[base])
                    else:
                        rgb = (src[base], src[base + 1], src[base + 2])
                    values = [
                        (
                            _div256(
                                int(rgb[0]) * csc.matrix[3 * k]
                                + int(rgb[1]) * csc.matrix[3 * k + 1]
                                + int(rgb[2]) * csc.matrix[3 * k + 2]
                                + 128
                            )
                            + csc.output_bias[k]
                        )
                        & 0xFF
                        for k in range(3)
                    ]
                else:
                    y = int(src[base]) - csc.input_bias[0]
                    u = -csc.input_bias[1]
                    v = -csc.input_bias[2]
                    if is_yuv420sp:
                        first, second = int(src_uv[uv_index(i, j)]), int(src_uv[uv_index(i, j) + 1])
                        if aipp.swap_uv:
                            first, second = second, first
                        u, v = first - csc.input_bias[1], second - csc.input_bias[2]
                    values = [
                        _div256(y * csc.matrix[3 * k] + u * csc.matrix[3 * k + 1] + v * csc.matrix[3 * k + 2] + 128)
                        & 0xFF
                        for k in range(3)
                    ]
            else:
                values = []
                for k in range(data_channels):
                    # The swaps rename the source channel.
                    channel = k
                    if aipp.swap_ax and aipp.swap_rb and is_xrgb:
                        channel = data_channels - k
                    elif aipp.swap_uv and is_yuv420sp:
                        channel = data_channels - k if k > 0 else k
                    elif aipp.swap_ax and is_xrgb:
                        channel = k + 1
                    elif aipp.swap_rb and (is_rgb or is_xrgb):
                        channel = data_channels - 1 - k
                    channels[k] = channel
                    if is_yuv420sp and channel != 0:
                        values.append(int(src_uv[uv_index(i, j) + channel - 1]))
                    else:
                        values.append(int(src[base + channel]))
            for k, value in enumerate(values):
                out[i + pad_top, j + pad_left, k] = _convert(dst, value, aipp, channels[k])

    # Spatial padding. The second loop only fills the data channels; the rest
    # keep their channel-padding value, or the constant in constant mode.
    pad_channels = 4 if mode is AippPaddingMode.CONSTANT else data_channels
    for i in range(height):
        for j in range(width):
            if pad_top <= i < pad_top + rows and pad_left <= j < pad_left + crop_w:
                continue
            if mode is AippPaddingMode.CONSTANT:
                for k in range(pad_channels):
                    out[i, j, k] = _fill(dst, aipp.padding_value[k])
                continue
            if mode is AippPaddingMode.ROW_COLUMN_COPY:
                row = min(max(i, pad_top), pad_top + rows - 1)
                column = min(max(j, pad_left), pad_left + crop_w - 1)
            elif mode is AippPaddingMode.BLOCK_COPY:
                row = pad_top + i if i < pad_top else i if i < pad_top + rows else i - pad_bottom
                column = pad_left + j if j < pad_left else j if j < pad_left + crop_w else j - pad_right
            else:
                mirror_row = i - (i - pad_top - rows) * 2 - 1
                row = 2 * pad_top - i - 1 if i < pad_top else i if i < pad_top + rows else mirror_row
                mirror_column = j - (j - pad_left - crop_w) * 2 - 1
                column = 2 * pad_left - j - 1 if j < pad_left else j if j < pad_left + crop_w else mirror_column
            out[i, j, :pad_channels] = out[row, column, :pad_channels]
    return out.reshape(-1)


# The cases whose image and UV planes are rank-2 (rows, bytes) views of the
# bytes a flat run holds; the helper is instantiated per plane rank.
PLANE_VIEWS = {
    "yuv420sp-u8-planes-2d": ("rows", "rows"),
    "yuv420sp-u8-y-2d-uv-flat": ("rows", "flat"),
    "yuv420sp-u8-y-flat-uv-2d": ("flat", "rows"),
}


def _yuv420sp() -> AippParams:
    return AippParams(AippInputFormat.YUV420SP_U8)


def cases() -> dict[str, tuple[LoadImageToLocalParams, type[tla.Numeric]]]:
    return {
        "yuv400-i8": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV400_U8),
                horiz_size=32,
                vert_size=32,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=32,
                src_vert_size=32,
            ),
            tla.Int8,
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
        ),
        "yuv400-f16-convert": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV400_U8, mean=(3, 0, 0), min_value=(0.5, 0.0, 0.0), var=(0.5, 1.0, 1.0)
                ),
                horiz_size=16,
                vert_size=16,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Float16,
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
        ),
        # Single-line mode reads the vert_start_pos row only, whatever vert_size is.
        "yuv400-i8-single-line-last-row": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV400_U8, single_line=True),
                horiz_size=8,
                vert_size=4,
                horiz_start_pos=2,
                vert_start_pos=15,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Int8,
        ),
        # The one row of a single-line crop is all the vertical padding copies from.
        "yuv420sp-u8-single-line-block-pad": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8, padding_mode=AippPaddingMode.BLOCK_COPY, single_line=True
                ),
                horiz_size=8,
                vert_size=4,
                horiz_start_pos=2,
                vert_start_pos=6,
                src_horiz_size=16,
                src_vert_size=16,
                top_pad_size=1,
                bot_pad_size=1,
            ),
            tla.UInt8,
        ),
        # The last Y row of a 5-row image reads a third UV row.
        "yuv420sp-u8-odd-height": (
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV420SP_U8),
                horiz_size=8,
                vert_size=5,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=5,
            ),
            tla.UInt8,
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
        ),
        # The two CSC cases also pin which bias each input format reads.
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
        ),
        # The same conversion switched off: the values stay and nothing runs.
        "yuv420sp-u8-color-conversion-off": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8,
                    csc=AippColorSpaceConvParams(
                        matrix=(298, 0, 409, -298, -100, -208, 298, 516, 0),
                        input_bias=(16, 128, 128),
                        output_bias=(7, 0, 0),
                        enable=False,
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
        ),
        # The format and destination type pairs left out above, each with a
        # switch or a conversion no other case reads.
        "yuv420sp-f16-4-channels": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8,
                    channel_padding_mode=AippChannelPaddingMode.CHANNELS_4,
                    mean=(1, 0, 0),
                    min_value=(0.5, 0.0, 0.0),
                    var=(0.5, 1.0, 1.0),
                ),
                # An odd width: the 8-byte pixels end in a partial 32-byte block.
                horiz_size=5,
                vert_size=3,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Float16,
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
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.Float16,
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
        ),
        "xrgb8888-f16-color-conversion": (
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.XRGB8888_U8,
                    swap_ax=True,
                    swap_rb=True,
                    csc=AippColorSpaceConvParams(
                        matrix=(66, 129, 25, -38, -75, 112, 112, -94, -18), output_bias=(1, 2, 3), enable=True
                    ),
                ),
                horiz_size=8,
                vert_size=8,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=8,
                src_vert_size=8,
            ),
            tla.Float16,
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
        ),
        # The same load with the planes as rank-2 views.
        "yuv420sp-u8-planes-2d": (
            LoadImageToLocalParams(
                config=_yuv420sp(),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.UInt8,
        ),
        "yuv420sp-u8-y-2d-uv-flat": (
            LoadImageToLocalParams(
                config=_yuv420sp(),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.UInt8,
        ),
        "yuv420sp-u8-y-flat-uv-2d": (
            LoadImageToLocalParams(
                config=_yuv420sp(),
                horiz_size=8,
                vert_size=6,
                horiz_start_pos=2,
                vert_start_pos=2,
                src_horiz_size=16,
                src_vert_size=16,
            ),
            tla.UInt8,
        ),
    }


def _source(format: AippInputFormat, src_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray | None]:
    height, width = src_hw
    channels = {AippInputFormat.XRGB8888_U8: 4, AippInputFormat.RGB888_U8: 3}.get(format, 1)
    count = height * width * channels
    src = ((np.arange(count) * 37 + 80) % 181 + 40).astype(np.uint8)
    if format is not AippInputFormat.YUV420SP_U8:
        return src, None
    uv = ((np.arange((height + 1) // 2 * width) * 29 + 17) % 181 + 40).astype(np.uint8)
    return src, uv


def _plane(buffer: Any, rows: int, view: str) -> tla.Tensor:
    """A GM u8 image plane: a flat run, or a rank-2 (rows, bytes) view of the same bytes."""
    if view == "rows":
        columns = buffer.numel() // rows
        return from_dlpack(buffer.view(rows, columns), layout_tag=tla.arch.RowMajor, origin_shape=(rows, columns))
    return from_dlpack(buffer, layout_tag=tla.arch.VectorLayout, origin_shape=(buffer.numel(),))


def run_case(name: str, params: LoadImageToLocalParams, dtype: type[tla.Numeric], args: argparse.Namespace) -> None:
    import torch
    import torch_npu  # noqa: F401

    src, uv = _source(params.config.format, (params.src_vert_size, params.src_horiz_size))
    torch_dtype, np_dtype = {
        tla.UInt8: (torch.uint8, np.dtype(np.uint8)),
        tla.Int8: (torch.int8, np.dtype(np.int8)),
        tla.Float16: (torch.float16, np.dtype(np.float16)),
    }[dtype]
    want = golden(src, uv, params, np_dtype)
    # The scratch-to-L1 copy moves whole 32-byte blocks.
    block = 32 // np_dtype.itemsize
    readback = (want.size + block - 1) // block * block

    src_npu = torch.from_numpy(src).npu()
    uv_npu = torch.from_numpy(uv).npu() if uv is not None else src_npu
    fill_npu = torch.full((readback,), L1_FILL, dtype=torch_dtype).npu()
    backing = torch.full((readback + 2 * block,), GUARD, dtype=torch_dtype).npu()
    # A guard-sized offset also exercises a non-zero destination view offset.
    output = backing[block : block + readback]
    tensors = (
        _plane(src_npu, params.src_vert_size, PLANE_VIEWS.get(name, ("flat", "flat"))[0]),
        _plane(uv_npu, (params.src_vert_size + 1) // 2, PLANE_VIEWS.get(name, ("flat", "flat"))[1]),
        from_dlpack(output, layout_tag=tla.arch.VectorLayout, origin_shape=(readback,)),
        from_dlpack(fill_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(readback,)),
    )
    artifact = tla.compile(aipp_load, *tensors, dtype, params, readback, uv is not None, options=OPTIONS)
    if args.compile_only:
        print(f"PASS (compile only): {name}", flush=True)
        return
    artifact(*tensors, block_num=1)
    torch.npu.synchronize()
    # The load moves whole 32-byte blocks; the rest of a partial last block keeps the L1 content.
    copied = want.size // block * block
    got = output.cpu().numpy()
    np.testing.assert_array_equal(got[:copied], want[:copied])
    np.testing.assert_array_equal(got[copied:], np.full(readback - copied, L1_FILL, dtype=np_dtype))
    guards = backing.cpu().numpy()
    np.testing.assert_array_equal(guards[:block], np.full(block, GUARD, dtype=np_dtype))
    np.testing.assert_array_equal(guards[block + readback :], np.full(block, GUARD, dtype=np_dtype))
    print(f"PASS: {name}, {want.size} elements {np_dtype}", flush=True)


def slice_cases() -> dict[str, tuple[AippParams, type[tla.Numeric]]]:
    """Every block loads its own rows of a 32x32 image, 32 bytes per pixel."""
    return {
        "yuv400-i8-row-slices": (AippParams(AippInputFormat.YUV400_U8, mean=(3, 0, 0)), tla.Int8),
        "yuv420sp-u8-row-slices": (AippParams(AippInputFormat.YUV420SP_U8, swap_uv=True), tla.UInt8),
    }


def run_slice_case(name: str, aipp: AippParams, dtype: type[tla.Numeric], args: argparse.Namespace) -> None:
    import torch
    import torch_npu  # noqa: F401

    torch_dtype, np_dtype = {
        tla.UInt8: (torch.uint8, np.dtype(np.uint8)),
        tla.Int8: (torch.int8, np.dtype(np.int8)),
    }[dtype]
    src, uv = _source(aipp.format, (SLICE_HEIGHT, SLICE_WIDTH))
    max_blocks = SLICE_HEIGHT // min(SLICE_ROWS)
    src_npu = torch.from_numpy(src).npu()
    uv_npu = torch.from_numpy(uv).npu() if uv is not None else src_npu
    fill_npu = torch.full((SLICE_ELEMENTS,), L1_FILL, dtype=torch_dtype).npu()
    output = torch.zeros((max_blocks * SLICE_ELEMENTS,), dtype=torch_dtype).npu()
    tensors = (
        from_dlpack(src_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(src.size,)),
        from_dlpack(uv_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(uv_npu.numel(),)),
        from_dlpack(output, layout_tag=tla.arch.VectorLayout, origin_shape=(output.numel(),)),
        from_dlpack(fill_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(fill_npu.numel(),)),
    )
    if args.compile_only:
        tla.compile(
            aipp_load_slice,
            *tensors,
            max(SLICE_ROWS),
            dtype,
            SLICE_HEIGHT,
            SLICE_WIDTH,
            aipp,
            uv is not None,
            options=OPTIONS,
        )
        print(f"PASS (compile only): {name}", flush=True)
        return
    artifact = None
    for rows in SLICE_ROWS:
        if artifact is None:
            artifact = tla.compile(
                aipp_load_slice, *tensors, rows, dtype, SLICE_HEIGHT, SLICE_WIDTH, aipp, uv is not None, options=OPTIONS
            )
        artifact(*tensors, rows, block_num=SLICE_HEIGHT // rows)
        torch.npu.synchronize()
        loaded = rows * SLICE_WIDTH * 32 // np_dtype.itemsize
        got = output.cpu().numpy()
        for index in range(SLICE_HEIGHT // rows):
            params = dataclasses.replace(
                LoadImageToLocalParams(
                    config=aipp,
                    horiz_size=SLICE_WIDTH,
                    vert_size=rows,
                    horiz_start_pos=0,
                    vert_start_pos=0,
                    src_horiz_size=SLICE_WIDTH,
                    src_vert_size=SLICE_HEIGHT,
                ),
                vert_start_pos=index * rows,
            )
            want = golden(src, uv, params, np_dtype)
            start = index * SLICE_ELEMENTS
            np.testing.assert_array_equal(got[start : start + loaded], want)
            # The slice buffer holds the largest row count; the rest keeps the L1 content.
            rest = np.full(SLICE_ELEMENTS - loaded, L1_FILL, dtype=np_dtype)
            np.testing.assert_array_equal(got[start + loaded : start + SLICE_ELEMENTS], rest)
    blocks = [SLICE_HEIGHT // rows for rows in SLICE_ROWS]
    print(f"PASS: {name}, {SLICE_HEIGHT} rows over {blocks[0]} and {blocks[1]} blocks", flush=True)


def config_cases() -> dict[str, type[tla.Numeric]]:
    """The whole configuration is runtime: one artifact per destination type, one launch per format."""
    return {"runtime-config-i8": tla.Int8, "runtime-config-f16": tla.Float16}


def config_launches() -> list[dict[str, Any]]:
    """A configuration per format, as the kernel arguments and as the values the golden model takes."""
    return [
        {
            "name": "yuv420sp-mirror-swap-uv-convert",
            "format": AippInputFormat.YUV420SP_U8,
            "mode": AippPaddingMode.MIRROR_BLOCK_COPY,
            "swap_rb": 0,
            "swap_uv": 1,
            "fill": 0,
            "mean0": 1,
            "min0": 0.5,
            "var0": 0.5,
            "enable": 1,
            "single": 0,
        },
        {
            "name": "rgb888-constant-swap-rb-convert",
            "format": AippInputFormat.RGB888_U8,
            "mode": AippPaddingMode.CONSTANT,
            "swap_rb": 1,
            "swap_uv": 0,
            "fill": 11,
            "mean0": 2,
            "min0": -0.25,
            "var0": 1.5,
            "enable": 1,
            "single": 0,
        },
        {
            "name": "xrgb8888-row-column-copy",
            "format": AippInputFormat.XRGB8888_U8,
            "mode": AippPaddingMode.ROW_COLUMN_COPY,
            "swap_rb": 0,
            "swap_uv": 0,
            "fill": 0,
            "mean0": 3,
            "min0": 0.0,
            "var0": 1.0,
            "enable": 0,
            "single": 0,
        },
        {
            "name": "yuv400-block-copy",
            "format": AippInputFormat.YUV400_U8,
            "mode": AippPaddingMode.BLOCK_COPY,
            "swap_rb": 0,
            "swap_uv": 0,
            "fill": 0,
            "mean0": 0,
            "min0": 1.0,
            "var0": 0.25,
            "enable": 0,
            "single": 1,
        },
    ]


def run_config_case(name: str, dtype: type[tla.Numeric], args: argparse.Namespace) -> None:
    import torch
    import torch_npu  # noqa: F401

    torch_dtype, np_dtype = {
        tla.Int8: (torch.int8, np.dtype(np.int8)),
        tla.Float16: (torch.float16, np.dtype(np.float16)),
    }[dtype]
    src = ((np.arange(256) * 37 + 80) % 181 + 40).astype(np.uint8)
    uv = ((np.arange(128) * 29 + 17) % 181 + 40).astype(np.uint8)
    output_size = CONFIG_WINDOW["vert_size"] * (CONFIG_WINDOW["horiz_size"] + 2) * 32 // np_dtype.itemsize
    src_npu = torch.from_numpy(src).npu()
    uv_npu = torch.from_numpy(uv).npu()
    output = torch.zeros((output_size,), dtype=torch_dtype).npu()
    fill_npu = torch.full((output_size,), L1_FILL, dtype=torch_dtype).npu()
    tensors = (
        from_dlpack(src_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(src.size,)),
        from_dlpack(uv_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(uv.size,)),
        from_dlpack(output, layout_tag=tla.arch.VectorLayout, origin_shape=(output_size,)),
        from_dlpack(fill_npu, layout_tag=tla.arch.VectorLayout, origin_shape=(output_size,)),
    )
    launches = config_launches()
    first = launches[0]
    artifact = tla.compile(
        aipp_load_config,
        *tensors,
        int(first["format"]),
        int(first["mode"]),
        first["swap_rb"],
        first["swap_uv"],
        first["fill"],
        first["mean0"],
        tla.Float32(first["min0"]),
        tla.Float16(first["var0"]),
        first["enable"],
        first["single"],
        dtype,
        output_size,
        options=OPTIONS,
    )
    if args.compile_only:
        print(f"PASS (compile only): {name}", flush=True)
        return
    for launch in launches:
        artifact(
            *tensors,
            int(launch["format"]),
            int(launch["mode"]),
            launch["swap_rb"],
            launch["swap_uv"],
            launch["fill"],
            launch["mean0"],
            tla.Float32(launch["min0"]),
            tla.Float16(launch["var0"]),
            launch["enable"],
            launch["single"],
            block_num=1,
        )
        torch.npu.synchronize()
        csc = AippColorSpaceConvParams(
            matrix=CONFIG_MATRIX, input_bias=(16, 128, 128), output_bias=(1, 2, 3), enable=True
        )
        aipp = AippParams(
            launch["format"],
            padding_mode=launch["mode"],
            padding_value=(launch["fill"], 22, 33, 44),
            swap_rb=bool(launch["swap_rb"]),
            swap_uv=bool(launch["swap_uv"]),
            single_line=bool(launch["single"]),
            mean=(launch["mean0"], 2, 3),
            min_value=(launch["min0"], 0.25, 0.0),
            var=(launch["var0"], 0.5, 1.0),
            csc=csc if launch["enable"] else None,
        )
        params = LoadImageToLocalParams(config=aipp, **CONFIG_WINDOW)
        # Single-line mode writes one row; the rest of the buffer keeps the L1 content.
        want = golden(src, uv, params, np_dtype)
        got = output.cpu().numpy()
        np.testing.assert_array_equal(got[: want.size], want)
        np.testing.assert_array_equal(got[want.size :], np.full(output_size - want.size, L1_FILL, dtype=np_dtype))
    names = ", ".join(launch["name"] for launch in launches)
    print(f"PASS: {name}, {len(launches)} launches of one artifact {np_dtype}: {names}", flush=True)


def _selected(cases: dict[str, Any], name: str) -> dict[str, Any]:
    """The cases to run: all of them, or the one named on the command line."""
    return cases if name == "all" else {name: cases[name]} if name in cases else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", choices=("all", *cases(), *slice_cases(), *config_cases()), default="all")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()
    if not args.compile_only:
        import torch
        import torch_npu  # noqa: F401

        torch.npu.set_device(args.device)
    for name, (params, dtype) in _selected(cases(), args.case).items():
        run_case(name, params, dtype, args)
    for name, (aipp, dtype) in _selected(slice_cases(), args.case).items():
        run_slice_case(name, aipp, dtype, args)
    for name, dtype in _selected(config_cases(), args.case).items():
        run_config_case(name, dtype, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
