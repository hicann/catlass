# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Experimental kernel APIs; signatures and behavior may change without compatibility guarantees."""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Any

from catlass._mlir import ir as mlir_ir

from ... import runtime as _runtime
from ...base_dsl.op import dsl_user_op
from ...base_dsl.typing import Bool, Float16, Float32, Int16, Int32, Numeric
from ...core_api import (
    _IMG2COL_DTYPES,
    IndexLike,
    _as_index_value,
    _as_value,
    _flatten_tla_tuple,
    _MaskPattern,
    _op_error,
    _require_category,
    _resolve_bound_value,
    _tla_ops_gen,
    _tla_tensor_type_for_mlir_value,
)
from ...params import CastParams, RoundMode
from ...types import dtype_size_bytes
from ..typing import Tensor

__all__ = [
    "AippChannelPaddingMode",
    "AippColorSpaceConvParams",
    "AippInputFormat",
    "AippPaddingMode",
    "AippParams",
    "LoadImageToLocalParams",
    "Img2colParams",
    "height",
    "img2col",
    "loadimg2local",
    "mx_to",
    "width",
]


@dsl_user_op
def mx_to(
    src: Tensor | tuple[Tensor, Tensor],
    dst: Tensor | tuple[Tensor, Tensor],
    *,
    round_mode: RoundMode = RoundMode.CAST_ROUND,
    mask: Any | None = None,
    loc: mlir_ir.Location | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Directory: Experimental APIs
    Description:
        Convert tensor tiles to, from, or between microscaling formats.

        The source and destination are UB tensor tiles. Use an ordinary `Tensor`
        for dense `f16`, `bf16` or `f32` values and a `(payload, scale)` tuple
        for MX values. The operation writes the conversion into the destination
        and returns that same destination object.

        Call this in `tla.vector()`. The bitcode path loops over the complete tile.
        One- and two-dimensional tensors support strided rows or columns. Standard
        two-dimensional blocked layouts, including `zN`, `nZ`, `zZMxScale`, and
        `nNMxScale`, are supported by a general bitcode path. MX-to-MX conversion
        can change the scale grouping axis. MX tile coordinates
        must start on a 32-element group boundary. Contiguous packed FP4 tiles
        must start on a byte boundary.
        In conversions between dense and MX tensors, the dense tensor may have
        different strides, including a different contiguous axis. Scale tensors
        can use different strides from the payload tensors.
        The general layout path stages individual groups and can be slower than
        the contiguous and supported strided fast paths.
        For runtime shapes, strides, or coordinates, the caller must ensure the
        alignment requirements, matching payload shapes, sufficient scale extents,
        and an even row stride for two-dimensional packed FP4 tiles. When a
        blocked layout's grouping axis is inferred from runtime extents, that
        axis must contain at least 32 elements.
        For two-dimensional layouts the scale grouping axis must be identifiable
        unambiguously from compile-time payload and scale extents. Source and
        destination payload storage must not overlap each other or any scale
        storage. Input and output scales may share storage if their views begin
        at the same address. Destination layouts must map distinct logical
        elements or scale groups to distinct storage locations. `VLn` masks select the first
        n values in grouping order (destination groups for MX outputs, otherwise
        source groups),
        and `ALLF` selects none. Inactive payload elements are written as zero;
        output scales are still written, and widening copies the input scales.
        Other masks and
        unsupported layouts raise an error. GM↔UB copies remain explicit.

        Parameters:
        - `src` (`Tensor | tuple[Tensor, Tensor]`): dense UB tile or MX
          `(payload, scale)` pair. Required.
        - `dst` (`Tensor | tuple[Tensor, Tensor]`): destination tile or MX
          `(payload, scale)` pair. Required and returned unchanged.
        - `round_mode` (`RoundMode`): payload rounding mode. Optional;
          defaults to `RoundMode.CAST_ROUND`.
        - `mask` (`pattern | None`): `ALL`, `ALLF`, or a `VLn` prefix pattern.

        Constraints:
        - Must be called inside a `@tla.kernel` decorated function and directly
          inside `tla.vector()`, outside `tla.vec.func()`.
        - At least one operand must be a `(payload, scale)` pair; dense-to-dense conversion is
          not an MX conversion.
        - A dense source must target a `(payload, scale)` pair; an MX source may target a dense
          tensor or another `(payload, scale)` pair.
        - MXFP4 destinations support `RoundMode.CAST_ROUND` only.

        Example:
        ```python
        with tla.vector():
            tla.experimental.mx_to(dense_ub, mx_fp8_ub)
            tla.experimental.mx_to(mx_fp8_ub, dense_out_ub)
            tla.experimental.mx_to(mx_fp8_ub, mx_fp4_ub)
        ```
    """
    from .._mx_bitcode import (
        _is_mx_tensor_pair,
        try_mx_tensor_bitcode,
        validate_mx_tensor_arguments,
    )

    src_is_mx = _is_mx_tensor_pair(src)
    dst_is_mx = _is_mx_tensor_pair(dst)
    if not isinstance(src, Tensor) and not src_is_mx:
        _op_error(
            "mx_to",
            f"src must be a Tensor or (payload, scale) tuple, got {type(src).__name__}",
        )
    if not isinstance(dst, Tensor) and not dst_is_mx:
        _op_error(
            "mx_to",
            f"dst must be a Tensor or (payload, scale) tuple, got {type(dst).__name__}",
        )
    if not src_is_mx and not dst_is_mx:
        _op_error("mx_to", "at least one of src or dst must be a `(payload, scale)` pair")
    if not isinstance(round_mode, RoundMode):
        _op_error("mx_to", f"round_mode must be RoundMode, got {type(round_mode).__name__}")
    if dst_is_mx and dst[0].dtype in {"f4e2m1", "f4e1m2"} and round_mode != RoundMode.CAST_ROUND:
        _op_error("mx_to", "MXFP4 destinations support only RoundMode.CAST_ROUND")
    params = CastParams(round_mode=round_mode)
    if mask is not None and not isinstance(mask, (Tensor, _MaskPattern, str)):
        _op_error(
            "mx_to",
            f"mask must be a Tensor or fixed tla.mask pattern, got {type(mask).__name__}",
        )
    _runtime._require_enclosing_region("mx_to", "vector")
    if _runtime._has_enclosing_region("vec.func"):
        _op_error(
            "mx_to",
            "must be called directly inside tla.vector(), outside tla.vec.func()",
        )
    token = mask._token if isinstance(mask, _MaskPattern) else mask
    if mask is not None and (
        not isinstance(token, str)
        or token
        not in {
            "ALL",
            "ALLF",
            "VL1",
            "VL2",
            "VL3",
            "VL4",
            "VL8",
            "VL16",
            "VL32",
            "VL64",
            "VL128",
        }
    ):
        _op_error("mx_to", "unsupported mask; use ALL, ALLF, or a VLn prefix pattern")
    validate_mx_tensor_arguments(src, dst)
    if try_mx_tensor_bitcode(src, dst, params, mask, loc=loc):
        return dst
    _op_error("mx_to", "unsupported tensor layout for whole-tile bitcode conversion")


class _RepeatLoadAxis(Enum):
    HEIGHT = 0
    WIDTH = 1


height = _RepeatLoadAxis.HEIGHT
width = _RepeatLoadAxis.WIDTH


@dataclass(frozen=True)
class Img2colParams:
    """Convolution geometry for `tla.experimental.img2col`.

    `fmap_hw` and `filter_hw` are required.
    Convolution stride and dilation default to one, and padding defaults to zero.

    Feature-map extent, stride, dilation and padding accept runtime values.
    Compile-time values are checked against the documented ranges. For
    runtime values, callers must satisfy those ranges; violating them is
    undefined behavior. The filter shape is static so the K axis extent can be
    validated before the load.

    All three repeat-load fields are optional. The defaults are
    `repeat_load_stride=0`, `repeat_load_time=1` and
    `repeat_load_axis=tla.experimental.height`, which perform a single load.
    """

    fmap_hw: tuple[IndexLike, IndexLike]
    filter_hw: tuple[int, int]
    stride_hw: tuple[IndexLike, IndexLike] = (1, 1)
    dilation_hw: tuple[IndexLike, IndexLike] = (1, 1)
    # left, right, top, bottom
    pad: tuple[IndexLike, IndexLike, IndexLike, IndexLike] = (0, 0, 0, 0)
    pad_value: int = 0
    repeat_load_stride: int = 0
    repeat_load_time: int = 1
    repeat_load_axis: _RepeatLoadAxis = height


class AippInputFormat(IntEnum):
    """Source image format of `tla.experimental.loadimg2local`.

    The integer values are the Ascend C `AippInputFormat` enumerators.

    - `YUV420SP_U8` (0): semi-planar YUV 4:2:0. `src0` is the Y plane and
      `src1` the interleaved UV plane.
    - `XRGB8888_U8` (1): four bytes per pixel, X first. The first three bytes
      are loaded; `swap_ax` loads R, G, B behind the X instead.
    - `RGB888_U8` (4): three bytes per pixel.
    - `YUV400_U8` (9): one byte per pixel, one output channel.
    """

    YUV420SP_U8 = 0
    XRGB8888_U8 = 1
    RGB888_U8 = 4
    YUV400_U8 = 9


class AippPaddingMode(IntEnum):
    """Spatial padding of `AippParams`.

    - `CONSTANT` (0): fill with `AippParams.padding_value`. Left and right
      padding only.
    - `ROW_COLUMN_COPY` (1): repeat the nearest crop row or column.
    - `BLOCK_COPY` (2): repeat the crop cyclically.
    - `MIRROR_BLOCK_COPY` (3): mirror the crop.

    `BLOCK_COPY` and `MIRROR_BLOCK_COPY` read their padding from the crop, so
    each padding size is at most the matching crop size, one row with
    `single_line`.
    """

    CONSTANT = 0
    ROW_COLUMN_COPY = 1
    BLOCK_COPY = 2
    MIRROR_BLOCK_COPY = 3


class AippChannelPaddingMode(IntEnum):
    """Channel padding of `AippParams`.

    - `BYTES_32` (0): pad every pixel to 32 bytes, which is 32 channels for
      `u8`/`i8` and 16 for `f16`.
    - `CHANNELS_4` (1): pad to 4 channels.
    """

    BYTES_32 = 0
    CHANNELS_4 = 1


@dataclass(frozen=True)
class AippColorSpaceConvParams:
    """Color space conversion, Ascend C's `AippColorSpaceConvParams`.

    `matrix` is the row-major 3x3 matrix. The input channels are multiplied by
    the matrix and the sum is divided by 256, so the entries are Q8 integers.
    For YUV input, `input_bias` is subtracted from the channels before the
    multiplication; for RGB input, `output_bias` is added to the result. The
    other bias is ignored. `enable` turns the conversion off while keeping its
    values.
    """

    enable: bool | IndexLike = False
    matrix: tuple[IndexLike, IndexLike, IndexLike, IndexLike, IndexLike, IndexLike, IndexLike, IndexLike, IndexLike] = (
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
    )
    input_bias: tuple[IndexLike, IndexLike, IndexLike] = (0, 0, 0)
    output_bias: tuple[IndexLike, IndexLike, IndexLike] = (0, 0, 0)


@dataclass(frozen=True)
class AippParams:
    """The `AippParams<U>` that Ascend C's `SetAippFunctions` takes, with its `format`.

    `format` is required. Every other field keeps the Ascend C default: no
    padding, no channel swap, every source row, an identity type conversion
    and 32-byte channel padding. Every field is a compile-time value or a
    runtime scalar; the rules of the runtime scalars are in `loadimg2local`.
    """

    format: AippInputFormat | IndexLike
    padding_mode: AippPaddingMode | IndexLike = AippPaddingMode.CONSTANT
    padding_value: tuple[int | float | IndexLike, ...] = (0, 0, 0, 0)
    swap_rb: bool | IndexLike = False
    swap_uv: bool | IndexLike = False
    swap_ax: bool | IndexLike = False
    single_line: bool | IndexLike = False
    mean: tuple[IndexLike, IndexLike, IndexLike] = (0, 0, 0)
    min_value: tuple[float | IndexLike, float | IndexLike, float | IndexLike] = (0.0, 0.0, 0.0)
    var: tuple[float | IndexLike, float | IndexLike, float | IndexLike] = (1.0, 1.0, 1.0)
    channel_padding_mode: AippChannelPaddingMode | IndexLike = AippChannelPaddingMode.BYTES_32
    channel_padding_value: int | float | IndexLike = 0
    csc: AippColorSpaceConvParams | None = None


@dataclass(frozen=True)
class LoadImageToLocalParams:
    """The window of Ascend C's `LoadImageToLocalParams`, and the configuration.

    The nine window fields carry the Ascend C names and order, in pixels; each
    is a compile-time integer or a runtime scalar. `src_vert_size`, the height
    of the source image, has no Ascend C counterpart: the frontend takes it
    only to check the window and the plane sizes at compile time, and it does
    not reach the op. `config` is the `AippParams` that Ascend C passes to
    `SetAippFunctions`.
    """

    config: AippParams
    horiz_size: IndexLike
    vert_size: IndexLike
    horiz_start_pos: IndexLike
    vert_start_pos: IndexLike
    src_horiz_size: IndexLike
    src_vert_size: IndexLike
    top_pad_size: IndexLike = 0
    bot_pad_size: IndexLike = 0
    left_pad_size: IndexLike = 0
    right_pad_size: IndexLike = 0


# Bytes one source pixel of each format occupies in `src0`.
_AIPP_SOURCE_CHANNELS = {
    AippInputFormat.XRGB8888_U8: 4,
    AippInputFormat.RGB888_U8: 3,
    AippInputFormat.YUV420SP_U8: 1,
    AippInputFormat.YUV400_U8: 1,
}

# The 3510 emulation preprocesses into one GM scratch of this size per block
# before the copy into L1.
_AIPP_SCRATCH_BYTES = 256 * 1024

# The op operands of the color space conversion, in the order of the values.
_AIPP_CSC_OPERANDS = (
    "csc_enable",
    "csc_r0c0",
    "csc_r0c1",
    "csc_r0c2",
    "csc_r1c0",
    "csc_r1c1",
    "csc_r1c2",
    "csc_r2c0",
    "csc_r2c1",
    "csc_r2c2",
    "csc_bias_in_0",
    "csc_bias_in_1",
    "csc_bias_in_2",
    "csc_bias_out_0",
    "csc_bias_out_1",
    "csc_bias_out_2",
)


def _aipp_const(value: Any) -> int | None:
    """The integer of a typed constant such as `tla.Int32(9)`; None for anything else."""
    resolved = _resolve_bound_value(value)
    number = resolved.value if isinstance(resolved, Numeric) else None
    return int(number) if isinstance(number, (bool, int)) else None


def _aipp_int(name: str, value: Any, low: int, high: int, kind: str = "") -> int | None:
    # A Python number or a typed constant is a compile-time value, so it has to be an integer in range.
    constant = _aipp_const(value)
    if constant is None and not isinstance(value, bool) and isinstance(value, int):
        constant = value
    if constant is not None and low <= constant <= high:
        return constant
    if constant is not None or isinstance(value, (bool, int, float)):
        kind = kind or f"a compile-time integer in {low}..{high}"
        _op_error("loadimg2local", f"AIPP {name} must be {kind} or a runtime scalar, got {value!r}")
    return None


def _aipp_int_tuple(name: str, value: Any, count: int, low: int, high: int) -> tuple[Any, ...]:
    if not isinstance(value, tuple) or len(value) != count:
        _op_error("loadimg2local", f"AIPP {name} must be a {count}-tuple, got {value!r}")
    kind = f"a {count}-tuple of compile-time integers in {low}..{high}"
    return tuple(_aipp_int(name, item, low, high, kind) for item in value)


def _aipp_static(*values: Any) -> bool:
    """Whether these window or configuration entries are all compile-time integers."""
    return all(value is not None for value in values)


def _aipp_choice(name: str, value: Any, kind: type, what: str) -> int | None:
    if isinstance(value, kind):
        return int(value)
    # A typed constant reaches the op as a constant, so it is held to the same choice.
    constant = _aipp_const(value)
    choices = (0, 1) if kind is bool else tuple(item.value for item in kind)
    if constant is None:
        if isinstance(value, (bool, int, float)):
            _op_error("loadimg2local", f"AIPP {name} must be {what} or a runtime scalar, got {value!r}")
        return None
    if constant not in choices:
        _op_error("loadimg2local", f"AIPP {name} must be {what} or a runtime scalar, got {value!r}")
    return constant


def _aipp_switch(value: Any) -> Any:
    """A switch as an index operand: a `tla.Bool` arrives as its 0 or 1."""
    resolved = _resolve_bound_value(value)
    return resolved.to(Int32) if type(resolved) is Bool else value


def _aipp_f16_bits(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _op_error("loadimg2local", f"AIPP {name} must be a finite number, got {value!r}")
    try:
        number = float(value)
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        _op_error("loadimg2local", f"AIPP {name} must be a finite number, got {value!r}")
    try:
        return int.from_bytes(struct.pack("<e", number), "little")
    except OverflowError:
        _op_error("loadimg2local", f"AIPP {name} must be representable in f16, got {value!r}")


def _aipp_f16_pattern(name: str, value: Any) -> Any:
    if isinstance(value, (bool, int, float)):
        return _aipp_f16_bits(name, value)
    resolved = _resolve_bound_value(value)
    scalar = resolved.ir_value() if isinstance(resolved, Numeric) else resolved
    if isinstance(scalar, mlir_ir.Value):
        number = resolved if isinstance(resolved, Numeric) else Numeric.from_mlir_type(scalar.type)(scalar)
        if type(number).is_float and not (
            mlir_ir.F16Type.isinstance(scalar.type) or mlir_ir.F32Type.isinstance(scalar.type)
        ):
            _op_error("loadimg2local", f"AIPP {name} runtime float scalars must be f16 or f32, got {scalar.type}")
        if not type(number).is_float:
            number = number.to(Float32)
        return _as_index_value(number.to(Float16).bitcast(Int16))
    return _as_index_value(value)


def _aipp_f16_triple(name: str, value: Any) -> tuple[Any, ...]:
    """The `f16` bit pattern operands of a per-channel float triple."""
    if not isinstance(value, tuple) or len(value) != 3:
        _op_error("loadimg2local", f"AIPP {name} must be a 3-tuple of numbers, got {value!r}")
    return tuple(_aipp_f16_pattern(name, v) for v in value)


def _aipp_fill_pattern(name: str, value: Any, dtype: str) -> Any:
    if dtype == "f16":
        return _aipp_f16_pattern(name, value)
    if not isinstance(value, (bool, int, float)):
        return _as_index_value(value)
    low, high = (0, 255) if dtype == "u8" else (-128, 127)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        _op_error(
            "loadimg2local", f"AIPP {name} must be an int in {low}..{high} for an {dtype} destination, got {value!r}"
        )
    return value & 0xFF


def _aipp_plane(desc: Any, what: str, needed: int | None) -> None:
    """Check a GM u8 image plane and, for a static window, that the tensor covers the image."""
    if desc.addrspace != "gm" or desc.element_type != "u8":
        _op_error("loadimg2local", f"AIPP {what} must be a GM u8 image plane, got {desc.addrspace}/{desc.element_type}")
    if desc.layout_tag not in ("RowMajor", "VectorLayout"):
        _op_error("loadimg2local", f"AIPP {what} must be a flat RowMajor or VectorLayout tensor, got {desc.layout_tag}")
    # A rank-3 view is a batch here, and its leading coordinate does not reach the load.
    if len(desc.origin_shape) > 2:
        _op_error(
            "loadimg2local", f"AIPP {what} must be a rank-1 or rank-2 image plane, got rank {len(desc.origin_shape)}"
        )
    # The load reads one flat run from the base pointer: a static layout has to be tightly packed.
    extents, strides = _flatten_tla_tuple(desc.shape), _flatten_tla_tuple(desc.stride)
    if all(isinstance(entry, int) for entry in (*extents, *strides)):
        run, packed = 1, []
        for extent in reversed(extents):
            packed.append(run)
            run *= extent
        if tuple(reversed(packed)) != strides:
            _op_error(
                "loadimg2local",
                f"AIPP {what} must be one contiguous run of bytes, got shape {desc.shape} with strides {desc.stride}",
            )
    if needed is None:
        return  # A runtime window or format: the caller owns the capacity.
    size = 1
    for extent in _flatten_tla_tuple(desc.shape):
        if not isinstance(extent, int) or extent < 1:
            return  # A dynamic extent: the caller owns the capacity.
        size *= extent
    if size < needed:
        _op_error("loadimg2local", f"AIPP {what} holds {size} bytes, fewer than the {needed} bytes of the source image")


def _loadimg2local(
    dst: Tensor, src0: Tensor, params: LoadImageToLocalParams, src1: Tensor | None, loc: mlir_ir.Location | None
) -> None:
    _require_category("loadimg2local", "dst", dst, "tensor", 0)
    _require_category("loadimg2local", "src0", src0, "tensor", 1)
    if src1 is not None:
        _require_category("loadimg2local", "src1", src1, "tensor", 3)

    config = params.config
    if not isinstance(config, AippParams):
        _op_error("loadimg2local", f"AIPP config must be an AippParams, got {type(config).__name__}")
    # A runtime format, mode or switch takes no part in the checks below; the
    # rules it decides are then the caller's.
    fmt = _aipp_choice("format", config.format, AippInputFormat, "an AippInputFormat")
    is_yuv420sp = fmt == AippInputFormat.YUV420SP_U8
    is_xrgb = fmt == AippInputFormat.XRGB8888_U8
    if src1 is not None and fmt is not None and not is_yuv420sp:
        _op_error("loadimg2local", f"AIPP src1 is only read by YUV420SP_U8 input, not {AippInputFormat(fmt).name}")
    if src1 is None:
        if is_yuv420sp:
            _op_error("loadimg2local", "AIPP YUV420SP_U8 input needs the interleaved UV plane as src1")
        if fmt is None:
            _op_error(
                "loadimg2local",
                "AIPP a runtime format needs src1: the UV plane, or src0 for a format that does not read it",
            )

    src_h = _aipp_int("src_vert_size", params.src_vert_size, 1, 65535)
    src_w = _aipp_int("src_horiz_size", params.src_horiz_size, 2, 4095)
    crop_x = _aipp_int("horiz_start_pos", params.horiz_start_pos, 0, 4095)
    crop_y = _aipp_int("vert_start_pos", params.vert_start_pos, 0, 4095)
    crop_w = _aipp_int("horiz_size", params.horiz_size, 2, 4095)
    crop_h = _aipp_int("vert_size", params.vert_size, 2, 4095)
    pad_top = _aipp_int("top_pad_size", params.top_pad_size, 0, 32)
    pad_bottom = _aipp_int("bot_pad_size", params.bot_pad_size, 0, 32)
    pad_left = _aipp_int("left_pad_size", params.left_pad_size, 0, 32)
    pad_right = _aipp_int("right_pad_size", params.right_pad_size, 0, 32)
    single_line = _aipp_choice("single_line", config.single_line, bool, "a bool")
    # Single-line mode reads the crop's first row only, so the crop is one row high.
    crop_rows = 1 if single_line else crop_h
    # Every check below needs the values, so it only covers a static window.
    if (crop_x is not None and crop_x % 2) or (
        is_yuv420sp and ((crop_y is not None and crop_y % 2) or (src_w is not None and src_w % 2))
    ):
        _op_error(
            "loadimg2local",
            "AIPP horiz_start_pos must be even; YUV420SP_U8 also needs an even vert_start_pos and src_horiz_size",
        )
    if (_aipp_static(crop_x, crop_w, src_w) and crop_x + crop_w > src_w) or (
        _aipp_static(crop_y, crop_rows, src_h) and crop_y + crop_rows > src_h
    ):
        _op_error(
            "loadimg2local",
            f"AIPP crop ({crop_x}, {crop_y}, {crop_w}, {crop_h}) leaves the {src_h}x{src_w} source image",
        )

    mode = _aipp_choice("padding_mode", config.padding_mode, AippPaddingMode, "an AippPaddingMode")
    if mode == AippPaddingMode.CONSTANT and any(pad is not None and pad for pad in (pad_top, pad_bottom)):
        _op_error("loadimg2local", "AIPP constant padding supports left and right padding only")
    if mode in (AippPaddingMode.BLOCK_COPY, AippPaddingMode.MIRROR_BLOCK_COPY) and (
        (_aipp_static(pad_top, crop_rows) and pad_top > crop_rows)
        or (_aipp_static(pad_bottom, crop_rows) and pad_bottom > crop_rows)
        or (_aipp_static(pad_left, crop_w) and pad_left > crop_w)
        or (_aipp_static(pad_right, crop_w) and pad_right > crop_w)
    ):
        _op_error("loadimg2local", "AIPP block and mirrored-block padding cannot exceed the crop size")

    swap_rb = _aipp_choice("swap_rb", config.swap_rb, bool, "a bool")
    swap_uv = _aipp_choice("swap_uv", config.swap_uv, bool, "a bool")
    swap_ax = _aipp_choice("swap_ax", config.swap_ax, bool, "a bool")
    if fmt is not None:
        if swap_rb and fmt not in (AippInputFormat.RGB888_U8, AippInputFormat.XRGB8888_U8):
            _op_error(
                "loadimg2local", f"AIPP swap_rb needs RGB888_U8 or XRGB8888_U8 input, not {AippInputFormat(fmt).name}"
            )
        if swap_uv and not is_yuv420sp:
            _op_error("loadimg2local", f"AIPP swap_uv needs YUV420SP_U8 input, not {AippInputFormat(fmt).name}")
        if swap_ax and not is_xrgb:
            _op_error("loadimg2local", f"AIPP swap_ax needs XRGB8888_U8 input, not {AippInputFormat(fmt).name}")

    channel_mode = _aipp_choice(
        "channel_padding_mode", config.channel_padding_mode, AippChannelPaddingMode, "an AippChannelPaddingMode"
    )
    _aipp_int_tuple("mean", config.mean, 3, 0, 255)
    min_bits = _aipp_f16_triple("min_value", config.min_value)
    var_bits = _aipp_f16_triple("var", config.var)
    if config.csc is None:
        csc_values: list[Any] = [0] * 16
    else:
        if not isinstance(config.csc, AippColorSpaceConvParams):
            _op_error("loadimg2local", f"AIPP csc must be an AippColorSpaceConvParams, got {type(config.csc).__name__}")
        _aipp_choice("csc.enable", config.csc.enable, bool, "a bool")
        _aipp_int_tuple("csc.matrix", config.csc.matrix, 9, -32768, 32767)
        _aipp_int_tuple("csc.input_bias", config.csc.input_bias, 3, 0, 255)
        _aipp_int_tuple("csc.output_bias", config.csc.output_bias, 3, 0, 255)
        csc_values = [config.csc.enable, *config.csc.matrix, *config.csc.input_bias, *config.csc.output_bias]
    if not isinstance(config.padding_value, tuple) or len(config.padding_value) != 4:
        _op_error("loadimg2local", f"AIPP padding_value must be a 4-tuple of fill values, got {config.padding_value!r}")

    dst_value = _as_value(dst)
    src_value = _as_value(src0)
    uv_value = _as_value(src1) if src1 is not None else None
    dst_desc = _tla_tensor_type_for_mlir_value(dst_value)
    if dst_desc.addrspace != "l1" or dst_desc.layout_tag != "VectorLayout":
        _op_error(
            "loadimg2local",
            f"AIPP dst must be a contiguous L1 tensor tagged VectorLayout, got "
            f"{dst_desc.addrspace}/{dst_desc.layout_tag}",
        )
    dst_type = dst_desc.element_type
    if dst_type not in ("u8", "i8", "f16"):
        _op_error("loadimg2local", f"AIPP dst element type must be u8, i8, or f16, got {dst_type}")
    element_bytes = dtype_size_bytes(dst_type)
    # The sizes below follow from the window and the modes, so they are checked
    # where those are static; a runtime entry is the caller's contract.
    if _aipp_static(crop_h, crop_w, pad_top, pad_bottom, pad_left, pad_right, mode, channel_mode, single_line):
        rows = crop_rows + (0 if mode == AippPaddingMode.CONSTANT else pad_top + pad_bottom)
        channels = 4 if channel_mode == AippChannelPaddingMode.CHANNELS_4 else 32 // element_bytes
        # The scratch-to-L1 copy moves whole 32-byte blocks.
        output_bytes = (rows * (crop_w + pad_left + pad_right) * channels * element_bytes + 31) // 32 * 32
        if output_bytes > _AIPP_SCRATCH_BYTES:
            _op_error(
                "loadimg2local",
                f"AIPP output is {output_bytes} bytes, more than the {_AIPP_SCRATCH_BYTES} byte scratch",
            )
        dst_size = 1
        for extent in _flatten_tla_tuple(dst_desc.shape):
            if not isinstance(extent, int) or extent < 1:
                break  # A dynamic extent: the caller owns the capacity.
            dst_size *= extent
        else:
            if dst_size * element_bytes < output_bytes:
                _op_error(
                    "loadimg2local",
                    f"AIPP dst holds {dst_size * element_bytes} bytes, fewer than the {output_bytes} bytes of the "
                    "output image",
                )
    plane_bytes = src_h * src_w if _aipp_static(src_h, src_w) else None
    src_bytes = (
        None if plane_bytes is None or fmt is None else plane_bytes * _AIPP_SOURCE_CHANNELS[AippInputFormat(fmt)]
    )
    _aipp_plane(_tla_tensor_type_for_mlir_value(src_value), "src0", src_bytes)
    if uv_value is not None:
        uv_bytes = None if plane_bytes is None else (src_h + 1) // 2 * src_w
        _aipp_plane(_tla_tensor_type_for_mlir_value(uv_value), "src1", uv_bytes)

    # The op takes the configuration as index operands: the integers as they
    # are, the fill values and the f16 coefficients as bit patterns.
    entries = {
        "format": config.format,
        "padding_mode": config.padding_mode,
        "swap_rb": config.swap_rb,
        "swap_uv": config.swap_uv,
        "swap_ax": config.swap_ax,
        "channel_padding_mode": config.channel_padding_mode,
        "single_line": config.single_line,
        **dict(zip(("mean_0", "mean_1", "mean_2"), config.mean)),
        **dict(zip(_AIPP_CSC_OPERANDS, csc_values)),
        "channel_padding_value": _aipp_fill_pattern("channel_padding_value", config.channel_padding_value, dst_type),
        **dict(
            zip(
                ("padding_value_0", "padding_value_1", "padding_value_2", "padding_value_3"),
                (_aipp_fill_pattern("padding_value", v, dst_type) for v in config.padding_value),
            )
        ),
        **dict(zip(("min_0", "min_1", "min_2", "var_0", "var_1", "var_2"), (*min_bits, *var_bits))),
    }
    # A runtime `tla.Bool` switch reaches the op as its 0 or 1.
    for name in ("swap_rb", "swap_uv", "swap_ax", "single_line", "csc_enable"):
        entries[name] = _aipp_switch(entries[name])
    with dst_value.type.context:
        # Every operand after src is a keyword of the generated builder, in the
        # order of LoadImageToLocalParams.
        return _tla_ops_gen.loadimg2local(
            dst_value,
            src_value,
            src_uv=uv_value,
            src_w=_as_index_value(params.src_horiz_size),
            crop_x=_as_index_value(params.horiz_start_pos),
            crop_y=_as_index_value(params.vert_start_pos),
            crop_w=_as_index_value(params.horiz_size),
            crop_h=_as_index_value(params.vert_size),
            pad_top=_as_index_value(params.top_pad_size),
            pad_bottom=_as_index_value(params.bot_pad_size),
            pad_left=_as_index_value(params.left_pad_size),
            pad_right=_as_index_value(params.right_pad_size),
            **{name: _as_index_value(value) for name, value in entries.items()},
            loc=loc,
        )


@dsl_user_op
def img2col(
    dst: Tensor,
    src: Tensor,
    params: Img2colParams,
    *,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Directory: Experimental APIs
    Description:
        Load an L1 feature-map tile into L0A or L0B with img2col expansion.

        Parameters:
        - `dst` (`Tensor`): L0A `zN` or L0B `nZ` tile shaped `(M, K)`,
          where `(M, K)` is the expanded matrix window. The L0B path
          automatically arranges the data in `nZ`. The destination layout
          and coordinate specify the storage and window start. Required.
        - `src` (`Tensor`): L1 feature-map tile, tagged `zNUnAlign`, which is the
          NC1HWC0 nesting `((h*w, 1), (C0, c1))`. Required.
        - `params` (`Img2colParams`): Convolution geometry. Required.
            - `fmap_hw` (`tuple`): Feature-map `(H, W)` extents. Required.
            - `filter_hw` (`tuple[int, int]`): Filter `(kH, kW)`; compile-time
              integers. Required.
            - `stride_hw` (`tuple`): Stride `(sH, sW)`. Default `(1, 1)`.
            - `dilation_hw` (`tuple`): Dilation `(dH, dW)`. Default `(1, 1)`.
            - `pad` (`tuple`): Padding `(left, right, top, bottom)`. Default
              `(0, 0, 0, 0)`.
            - `pad_value` (`int`): Bit pattern of the padding fill value. Default `0`.
            - `repeat_load_stride` (`int`): Distance between successive source
              starts, in units of 16 elements along M or one source C0 along K.
              Default `0`.
            - `repeat_load_time` (`int`): Number of loads. Default `1`.
              `0` performs no load.
            - `repeat_load_axis`: `tla.experimental.height` along M or
              `tla.experimental.width` along K of the expanded matrix.
              Default `tla.experimental.height`.

        Constraints:
        - Must be called inside a `@tla.kernel`-decorated kernel function.
        - Must be called inside `tla.cube()`.
        - L0A and L0B support `f16`, `bf16`, `f32`, `i32`, `u32`,
          `i8`, `u8`, `hif8`, `f8e4m3fn`, and `f8e5m2`.
        - `src` and `dst` must share an element type.
        - Source channels come from the NC1HWC0 source shape, independently of
          the destination K window. Source C0/C1 and destination K extent and
          K coordinate must be static. `filter_hw` must be compile-time integers.
        - The source view must contain at least `H * W` spatial positions.
          If the source view contains multiple C1 slices, its C1 stride must
          equal `H * W * C0` elements regardless of the destination K window.
          A spatial crop of one C1 can use a source view containing just that slice.
        - The K transfer length is the destination logical K extent rounded up
          to a source C0. The storage must fit that length. For example,
          8 FP32 channels can be loaded into L0B storage padded to 16 columns.
          The K start must align to C0 for L0A and to the larger of C0
          and 16 elements for L0B.
          Every K window, including the last load in a width repeat, must fit
          within the full K axis of the source channel/filter combination.
          Source channels and the K transfer length must fit in 1..65535.
          The destination K coordinate must fit in 0..65535.
        - The destination M extent and coordinate must be in 0..65535
          and 0..32767, respectively.
        - `fmap_hw` entries must be in 1..32767, stride entries in 1..63,
          dilation entries in 1..255, and padding entries in 0..255. The
          compiler checks static values. Runtime values must satisfy the same
          constraints.
        - Filter extents are compile-time integers in 1..511.
        - `repeat_load_stride` and `repeat_load_time` must be compile-time
          integers in 0..65535 and 0..255, respectively. Omitting all three
          repeat-load fields performs a single load.
        - The destination layout supplies the outer fractal stride (along K for
          L0A or M for L0B), including for a view into a parent matrix. Its byte
          stride must be a positive multiple of 512 and fit in an unsigned
          16-bit field in fractal units.
        - Effective addresses, including any tensor coordinates and pointer
          offsets, must align to 32 bytes for L1 and 512 bytes for L0A or L0B.
          The caller must ensure this alignment for runtime addresses.

        Example:
        ```python
        with tla.cube():
            # l1_fmap holds NC1HWC0; l1_filter holds the (K, N) weight matrix.
            tla.experimental.img2col(l0_a, l1_fmap, tla.experimental.Img2colParams(
                fmap_hw=(hi, wi), filter_hw=(3, 3), pad=(1, 1, 1, 1)))
            tla.copy(l0_b, l1_filter)
            tla.mmad(l0_c, l0_a, l0_b, init_c=True)
        ```
    """
    if not isinstance(params, Img2colParams):
        _op_error("img2col", f"params must be an Img2colParams, got {type(params).__name__}")
    _require_category("img2col", "dst", dst, "tensor", 0)
    _require_category("img2col", "src", src, "tensor", 1)
    dst_value = _as_value(dst)
    src_value = _as_value(src)
    dst_desc = _tla_tensor_type_for_mlir_value(dst_value)
    src_desc = _tla_tensor_type_for_mlir_value(src_value)

    if (src_desc.addrspace, src_desc.layout_tag) != ("l1", "zNUnAlign"):
        _op_error(
            "img2col",
            "src must be an l1 feature-map tile tagged zNUnAlign (the NC1HWC0 nesting), "
            f"got {src_desc.addrspace}/{src_desc.layout_tag}",
        )
    dst_is_l0b = dst_desc.addrspace == "l0b"
    if (dst_desc.addrspace, dst_desc.layout_tag) not in (("l0a", "zN"), ("l0b", "nZ")):
        _op_error(
            "img2col",
            "dst must be an l0a tile tagged zN or an l0b tile tagged nZ, "
            f"got {dst_desc.addrspace}/{dst_desc.layout_tag}",
        )
    if src_desc.element_type != dst_desc.element_type:
        _op_error(
            "img2col",
            f"src and dst element types must match, got {src_desc.element_type} and {dst_desc.element_type}",
        )
    if src_desc.element_type not in _IMG2COL_DTYPES:
        _op_error(
            "img2col",
            f"{dst_desc.addrspace} element type must be one of "
            f"{'/'.join(_IMG2COL_DTYPES)}, got {src_desc.element_type}",
        )

    filter_hw = params.filter_hw
    if (
        not isinstance(filter_hw, tuple)
        or len(filter_hw) != 2
        or any(type(v) is not int or not 1 <= v <= 511 for v in filter_hw)
    ):
        _op_error("img2col", "filter_hw must contain two compile-time integers in 1..511")
    src_shape = list(_flatten_tla_tuple(src_desc.shape))
    dst_shape = list(_flatten_tla_tuple(dst_desc.shape))
    dst_origin = list(_flatten_tla_tuple(dst_desc.origin_shape))
    dst_coord = list(_flatten_tla_tuple(dst_desc.coord))
    c0 = 32 // dtype_size_bytes(src_desc.element_type)
    if len(src_shape) != 4 or len(dst_shape) != 4 or len(dst_origin) != 2 or len(dst_coord) != 2:
        _op_error(
            "img2col",
            "requires four-leaf tensor shapes and two-axis destination origin shape and coordinate",
        )
    if src_shape[2] != c0 or not isinstance(src_shape[3], int) or not 1 <= src_shape[3] <= 65535 // c0:
        _op_error(
            "img2col",
            "source channels must be static whole C1 slices within 1..65535 channels",
        )
    dst_k_block = 16 if dst_is_l0b else c0
    k_blocks = dst_shape[3]
    if dst_shape[2] != dst_k_block or not isinstance(k_blocks, int) or k_blocks < 1:
        _op_error(
            "img2col",
            f"destination storage must have static {dst_k_block}-element K blocks",
        )
    logical_k = dst_origin[1]
    if not isinstance(logical_k, int) or not 1 <= logical_k <= (65535 // c0) * c0:
        _op_error(
            "img2col",
            "destination logical K extent must be static and fit a C0-rounded length in 1..65535",
        )
    k_extent = ((logical_k + c0 - 1) // c0) * c0
    if k_extent > dst_k_block * k_blocks:
        _op_error("img2col", "destination K storage is smaller than the K transfer length")
    k_start = dst_coord[1]
    k_alignment = max(c0, dst_k_block)
    if not isinstance(k_start, int) or not 0 <= k_start <= 65535 or k_start % k_alignment:
        _op_error(
            "img2col",
            f"destination K coordinate must be static, within 0..65535 and aligned to {k_alignment} elements",
        )

    def _pair(name: str, value: Any, count: int) -> tuple[mlir_ir.Value, ...]:
        if not isinstance(value, tuple) or len(value) != count:
            _op_error("img2col", f"{name} must be a {count}-tuple, got {value!r}")
        return tuple(_as_index_value(v) for v in value)

    fmap_h, fmap_w = _pair("fmap_hw", params.fmap_hw, 2)
    filter_h, filter_w = _pair("filter_hw", params.filter_hw, 2)
    stride_h, stride_w = _pair("stride_hw", params.stride_hw, 2)
    dilation_h, dilation_w = _pair("dilation_hw", params.dilation_hw, 2)
    pad_left, pad_right, pad_top, pad_bottom = _pair("pad", params.pad, 4)

    if isinstance(params.pad_value, bool) or not isinstance(params.pad_value, int):
        _op_error(
            "img2col",
            f"pad_value must be a trace-time int holding the fill value's bit pattern, got {params.pad_value!r}",
        )

    def _require_int_range(name: str, value: Any, lo: int, hi: int) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or not lo <= value <= hi:
            _op_error("img2col", f"{name} must be an int in {lo}..{hi}, got {value!r}")
        return value

    repeat_stride = _require_int_range("repeat_load_stride", params.repeat_load_stride, 0, 65535)
    repeat_time = _require_int_range("repeat_load_time", params.repeat_load_time, 0, 255)
    repeat_axis = params.repeat_load_axis
    if not isinstance(repeat_axis, _RepeatLoadAxis):
        _op_error(
            "img2col",
            f"repeat_load_axis must be tla.experimental.height or tla.experimental.width, got {repeat_axis!r}",
        )

    if repeat_time > 0:
        k_end = k_start + k_extent
        if repeat_axis is width:
            k_end += (repeat_time - 1) * repeat_stride * c0
        if k_end > c0 * src_shape[3] * filter_hw[0] * filter_hw[1]:
            _op_error(
                "img2col",
                "destination K window exceeds the source channel/filter extent",
            )

    return _tla_ops_gen.img2col(
        dst_value,
        src_value,
        fmap_h,
        fmap_w,
        filter_h,
        filter_w,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_left,
        pad_right,
        pad_top,
        pad_bottom,
        pad_value=params.pad_value,
        repeat_stride=repeat_stride,
        repeat_time=repeat_time,
        repeat_mode=repeat_axis.value,
        loc=loc,
    )


@dsl_user_op
def loadimg2local(
    dst: Tensor,
    src0: Tensor,
    load_data_params: LoadImageToLocalParams,
    *,
    src1: Tensor | None = None,
    loc: mlir_ir.Location | None = None,
) -> None:
    """Directory: Experimental APIs
    Description:
        Load one crop of a GM image into L1 with AIPP preprocessing: crop,
        padding, channel swap, type conversion, channel padding, and color
        space conversion. One call does the work of Ascend C's
        `SetAippFunctions` followed by `LoadImageToLocal`; the parameters
        carry the names and the order of the Ascend C structs.

    Parameters:
        - `dst` (`Tensor`): A contiguous L1 tensor of `u8`, `i8` or `f16`
          that holds the padded output image. Required.
        - `src0` (`Tensor`): A GM `u8` image as one contiguous run of bytes:
          the Y plane of `YUV420SP_U8` or the packed pixels of any other
          format, a flat `RowMajor` or `VectorLayout` tensor. Required.
        - `load_data_params` (`LoadImageToLocalParams`): The load window and
          the preprocessing configuration; every size is in pixels and takes
          a compile-time integer or a runtime scalar. Required.
            - `horiz_size`, `vert_size` (`int`): Width and height of the
              crop. Required.
            - `horiz_start_pos`, `vert_start_pos` (`int`): Crop start x and y
              in the source image. Required.
            - `src_horiz_size` (`int`): Source width. Required.
            - `src_vert_size` (`int`): Source height. It has no Ascend C
              counterpart: the compiler checks the crop and the plane sizes
              with it, and it does not reach the op. Required.
            - `top_pad_size`, `bot_pad_size`, `left_pad_size`,
              `right_pad_size` (`int`): Padding around the crop. Default `0`.
            - `config` (`AippParams`): Preprocessing configuration, the
              `config` argument of Ascend C's `SetAippFunctions`. Required.
                - `format` (`AippInputFormat`): Source image format; a runtime
                  scalar holds its enumerator. Required.
                - `padding_mode` (`AippPaddingMode`): Spatial padding; a
                  runtime scalar holds its enumerator. Default
                  `AippPaddingMode.CONSTANT`.
                - `padding_value` (`tuple`): Constant fill value of channels
                  0..3, in the destination type. Default `(0, 0, 0, 0)`.
                - `swap_rb`, `swap_uv`, `swap_ax` (`bool`): Channel swaps, valid
                  for `RGB888_U8` or `XRGB8888_U8`, for `YUV420SP_U8`, and for
                  `XRGB8888_U8` input respectively; a runtime scalar holds 0 or
                  1. With the color space conversion off, the type conversion
                  of a swapped channel takes the coefficients of the source
                  channel, as in Ascend C. Default `False`.
                - `single_line` (`bool`): Read the `vert_start_pos` row only,
                  whatever `vert_size` is; a runtime scalar holds 0 or 1.
                  Default `False`.
                - `mean` (`tuple[int, int, int]`): Per-channel `u8` mean
                  subtracted before the type conversion. It has no effect on a
                  `u8` destination, which keeps the source value. Default
                  `(0, 0, 0)`.
                - `min_value`, `var` (`tuple`): Per-channel minimum and scale of
                  the `f16` conversion, `(input - mean - min_value) * var`.
                  Default `(0.0, 0.0, 0.0)` and `(1.0, 1.0, 1.0)`.
                - `channel_padding_mode` (`AippChannelPaddingMode`): Pad every
                  pixel to 32 bytes or to 4 channels; a runtime scalar holds
                  its enumerator. Default `AippChannelPaddingMode.BYTES_32`.
                - `channel_padding_value` (`int | float`): Fill value of the
                  padded channels, in the destination type. Default `0`.
                - `csc` (`AippColorSpaceConvParams | None`): Color space
                  conversion. Default `None`.
                    - `enable` (`bool`): Apply the conversion; a runtime scalar
                      holds 0 or 1. Default `False`.
                    - `matrix` (`tuple`): Nine `int16` entries, row-major.
                      Default nine zeros.
                    - `input_bias` (`tuple`): Per-channel `u8` bias subtracted
                      from YUV input before the matrix. Default `(0, 0, 0)`.
                    - `output_bias` (`tuple`): Per-channel `u8` bias added to
                      the result for RGB input. Default `(0, 0, 0)`.
        - `src1` (`Tensor | None`): The second plane: the interleaved UV
          plane of `YUV420SP_U8`, `(src_vert_size + 1) // 2` rows of
          `src_horiz_size` bytes in a GM `u8` tensor like `src0`. Give it
          for `YUV420SP_U8` and for a runtime `format`, where a format that
          does not read it ignores the plane; omit it for every other format. Optional.

    Constraints:
        - Must be called inside a `@tla.kernel`-decorated kernel function.
        - Must be called inside `tla.cube()`.
        - `src0` and `src1` must be rank-1 or rank-2 GM `u8` tensors
          tagged `RowMajor` or `VectorLayout`, each one contiguous run of
          bytes: the compiler rejects a static layout that is not tightly
          packed, and runtime strides must be tight at run time. `dst` must
          be a contiguous L1 tensor of `u8`, `i8` or `f16` tagged
          `VectorLayout`. Give `src1` exactly for `YUV420SP_U8`, and always
          with a runtime `format`.
        - The window fields and every `AippParams` field take a
          compile-time value or a runtime scalar, as in Ascend C. A typed
          constant such as `tla.Int32(9)` is a compile-time value. A runtime
          mode holds its enumerator and a runtime switch 0 or 1, a `tla.Bool`
          included. A runtime `min_value` or `var` entry, and a runtime fill
          value of an `f16` destination, is a scalar of the value it holds:
          a float scalar is narrowed to `f16` and an integer scalar is
          converted.
        - The compiler checks static entries: source height in 1..65535,
          source width, `horiz_size` and `vert_size` in 2..4095, the start
          positions in 0..4095, the crop inside the source image (one row
          high when `single_line` is set), `horiz_start_pos` even
          (`YUV420SP_U8` also `vert_start_pos` and `src_horiz_size`), each
          padding size in 0..32, constant padding left and right only, block
          and mirrored-block padding within the crop size (one row when
          `single_line` is set), `mean` entries and `csc` biases in 0..255,
          `csc.matrix` entries in -32768..32767, and each switch valid for
          the `format`. Runtime values must satisfy the same rules.
        - With the color space conversion off, `XRGB8888_U8` with `swap_ax`
          and an `i8` or `f16` destination reads the coefficients of one
          channel past their arrays, as Ascend C does; that channel is
          undefined (on 3510: a zero mean for `i8`, NaN for `f16`).
        - `src0` must hold the whole source image, `src_vert_size *
          src_horiz_size` pixels of 4 bytes for `XRGB8888_U8`, 3 for
          `RGB888_U8` and 1 otherwise, and `src1` the UV plane,
          `(src_vert_size + 1) // 2` rows of `src_horiz_size` bytes. The
          compiler checks this for a static window and format.
        - `dst` must hold the output image: (`vert_size` + `top_pad_size` +
          `bot_pad_size`) * (`horiz_size` + `left_pad_size` + `right_pad_size`)
          pixels, with one row when `single_line` is set. Every pixel is 32
          bytes, or 4 elements with `AippChannelPaddingMode.CHANNELS_4`, and
          the total is rounded up to 32 bytes. As in Ascend C, the load moves
          whole 32-byte blocks only: when the output ends in a partial block,
          its remainder keeps the previous content of `dst`. The compiler
          checks these sizes and the scratch below where the window and the
          padding modes are static.
        - On 3510 the preprocessing runs through a 256 KiB scratch per
          block, so the output must fit in 256 KiB and the kernel must
          launch fewer than 36 blocks.
        - `dst` must start at a 32-byte aligned address. `YUV420SP_U8` needs
          `src0` and `src1` 2-byte aligned, and `XRGB8888_U8` needs `src0`
          4-byte aligned. Include tensor offsets when checking.

    Example:
        ```python
        # Load a 32x32 YUV420SP image into L1 as int8, 32 bytes per pixel.
        layout = tla.make_layout(tla.make_shape(32 * 32 * 32), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        out_l1 = tla.make_tensor(tla.allocate(32 * 32 * 32, tla.Int8, tla.AddressSpace.l1, 32), layout)
        with tla.cube():
            tla.experimental.loadimg2local(
                out_l1, y_gm,
                tla.experimental.LoadImageToLocalParams(
                    config=tla.experimental.AippParams(tla.experimental.AippInputFormat.YUV420SP_U8),
                    horiz_size=32, vert_size=32, horiz_start_pos=0, vert_start_pos=0,
                    src_horiz_size=32, src_vert_size=32),
                src1=uv_gm)

        # Or one 16-row crop of a YUV400 image per block: the crop start is a runtime value.
        slice_layout = tla.make_layout(tla.make_shape(16 * 32 * 32), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        slice_l1 = tla.make_tensor(tla.allocate(16 * 32 * 32, tla.Int8, tla.AddressSpace.l1, 32), slice_layout)
        block = tla.arch.block_idx()
        with tla.cube():
            tla.experimental.loadimg2local(
                slice_l1, y_gm,
                tla.experimental.LoadImageToLocalParams(
                    config=tla.experimental.AippParams(tla.experimental.AippInputFormat.YUV400_U8),
                    horiz_size=32, vert_size=16, horiz_start_pos=0, vert_start_pos=block * 16,
                    src_horiz_size=32, src_vert_size=32))

        # The configuration is runtime too, like the arguments of SetAippFunctions:
        # mean_y (Int32) and scale_y (Float32) are kernel arguments here.
        f16_layout = tla.make_layout(tla.make_shape(32 * 32 * 16), tla.make_stride(1), layoutTag=tla.arch.VectorLayout)
        f16_l1 = tla.make_tensor(tla.allocate(32 * 32 * 16, tla.Float16, tla.AddressSpace.l1, 32), f16_layout)
        with tla.cube():
            tla.experimental.loadimg2local(
                f16_l1, y_gm,
                tla.experimental.LoadImageToLocalParams(
                    config=tla.experimental.AippParams(tla.experimental.AippInputFormat.YUV400_U8, mean=(mean_y, 0, 0),
                                                       var=(scale_y, 1.0, 1.0)),
                    horiz_size=32, vert_size=32, horiz_start_pos=0, vert_start_pos=0,
                    src_horiz_size=32, src_vert_size=32))
        ```
    """
    if not isinstance(load_data_params, LoadImageToLocalParams):
        _op_error(
            "loadimg2local",
            f"load_data_params must be a LoadImageToLocalParams, got {type(load_data_params).__name__}",
        )
    _loadimg2local(dst, src0, load_data_params, src1, loc)
