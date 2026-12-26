"""Tests for tla.experimental.loadimg2local, the GM image -> L1 load with AIPP.

These cover the frontend: that the call reaches TLA IR as tla.loadimg2local with
its window and configuration as operands, that img2col is left alone, and that
the operands and parameters the op refuses are refused with a diagnostic rather
than passed down to the compiler. The lit tests under tests/lit/copy/ cover the
lowering and the op verifier, and tests/end_to_end/loadimg2local.py covers the
pixels on a board. One test also compiles its kernel, to see the runtime Bool
switches through to the device call.
"""

from __future__ import annotations

import re
from typing import Any

import pytest

import catlass.tla as tla
from catlass.tla.experimental import (
    AippChannelPaddingMode,
    AippColorSpaceConvParams,
    AippInputFormat,
    AippPaddingMode,
    AippParams,
    Img2colParams,
    LoadImageToLocalParams,
    img2col,
    loadimg2local,
)
from catlass.tla.runtime import make_fake_tensor

SRC_H = SRC_W = 16
CROP_X, CROP_Y, CROP_W, CROP_H = 2, 0, 8, 4
PAD_TOP, PAD_BOTTOM, PAD_LEFT, PAD_RIGHT = 0, 0, 1, 2

# 8 columns + 1 left + 2 right padding, 4 rows, one i8 pixel per 32 bytes.
DST_ELEMENTS = CROP_H * (CROP_W + PAD_LEFT + PAD_RIGHT) * 32

_L1_INT8 = (tla.Int8, tla.AddressSpace.l1, DST_ELEMENTS, tla.arch.VectorLayout, 32)
_L1_F16 = (tla.Float16, tla.AddressSpace.l1, DST_ELEMENTS // 2, tla.arch.VectorLayout, 32)


@tla.kernel
def aipp_load(image: tla.Tensor, params: tla.Constexpr) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        loadimg2local(out_l1, image, params)


@tla.kernel
def aipp_load_with_uv(image: tla.Tensor, uv: tla.Tensor, params: tla.Constexpr) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        loadimg2local(out_l1, image, params, src1=uv)


@tla.kernel
def aipp_load_typed(
    image: tla.Tensor,
    params: tla.Constexpr,
    dtype: tla.Constexpr,
    space: tla.Constexpr,
    count: tla.Constexpr,
    tag: tla.Constexpr,
    alignment: tla.Constexpr,
) -> None:
    ptr = tla.allocate(count, dtype, space, alignment)
    out = tla.make_tensor(ptr, tla.make_layout(tla.make_shape(count), tla.make_stride(1), layoutTag=tag))
    with tla.cube():
        loadimg2local(out, image, params)


@tla.kernel
def aipp_load_zn_dst(image: tla.Tensor, params: tla.Constexpr) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    ref = tla.make_tensor(
        image.ptr,
        tla.make_layout(tla.make_shape(44, 32), tla.make_stride(32, 1), layoutTag=tla.arch.RowMajor),
    )
    out = tla.make_tensor_like(ptr, ref, tla.arch.zN)
    with tla.cube():
        loadimg2local(out, image, params)


@tla.kernel
def aipp_load_rank3(image: tla.Tensor, params: tla.Constexpr) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    # The framework builds rank-3 tensors only over a pointer with an explicit layout.
    plane = tla.make_tensor(
        image.ptr,
        tla.make_layout(tla.make_shape(SRC_H, SRC_W, 1), tla.make_stride(SRC_W, 1, 1), layoutTag=tla.arch.RowMajor),
    )
    with tla.cube():
        loadimg2local(out_l1, plane, params)


@tla.kernel
def aipp_load_runtime_window(image: tla.Tensor, y: int, x: tla.Constexpr, aipp: tla.Constexpr) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        loadimg2local(
            out_l1,
            image,
            LoadImageToLocalParams(
                config=aipp,
                horiz_size=CROP_W,
                vert_size=CROP_H,
                horiz_start_pos=x,
                vert_start_pos=y,
                src_horiz_size=SRC_W,
                src_vert_size=SRC_H,
            ),
        )


@tla.kernel
def aipp_load_runtime_config(
    image: tla.Tensor,
    fmt: int,
    mode: int,
    swap: int,
    single: int,
    fill: int,
    mean0: int,
    min0: tla.Float32,
    var0: tla.Float16,
    var1: int,
    enable: int,
) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        loadimg2local(
            out_l1,
            image,
            LoadImageToLocalParams(
                config=AippParams(
                    format=fmt,
                    padding_mode=mode,
                    padding_value=(fill, 0, 0, 0),
                    swap_uv=swap,
                    single_line=single,
                    mean=(mean0, 0, 0),
                    min_value=(min0, 0.0, 0.0),
                    var=(var0, var1, 1.0),
                    csc=AippColorSpaceConvParams(matrix=(77, 0, 97, -43, -85, 128, 128, -107, -21), enable=enable),
                ),
                horiz_size=CROP_W,
                vert_size=CROP_H,
                horiz_start_pos=CROP_X,
                vert_start_pos=CROP_Y,
                src_horiz_size=SRC_W,
                src_vert_size=SRC_H,
            ),
            src1=image,
        )


@tla.kernel
def aipp_load_runtime_format(image: tla.Tensor, fmt: int, uv: tla.Constexpr, mean0: tla.Constexpr) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        loadimg2local(
            out_l1,
            image,
            LoadImageToLocalParams(
                config=AippParams(fmt, mean=(mean0, 0, 0)),
                horiz_size=CROP_W,
                vert_size=CROP_H,
                horiz_start_pos=CROP_X,
                vert_start_pos=CROP_Y,
                src_horiz_size=SRC_W,
                src_vert_size=SRC_H,
            ),
            src1=image if uv else None,
        )


@tla.kernel
def aipp_load_runtime_modes(image: tla.Tensor, mode: int, single: int, count: tla.Constexpr) -> None:
    ptr = tla.allocate(count, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(count), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        loadimg2local(
            out_l1,
            image,
            LoadImageToLocalParams(
                config=AippParams(AippInputFormat.YUV400_U8, padding_mode=mode, single_line=single),
                horiz_size=CROP_W,
                vert_size=CROP_H,
                horiz_start_pos=CROP_X,
                vert_start_pos=CROP_Y,
                src_horiz_size=SRC_W,
                src_vert_size=SRC_H,
                top_pad_size=1,
                bot_pad_size=PAD_BOTTOM,
                left_pad_size=PAD_LEFT,
                right_pad_size=PAD_RIGHT,
            ),
        )


@tla.kernel
def aipp_load_bool_switches(image: tla.Tensor, uv: tla.Tensor, flag: tla.Bool, count: int) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        loadimg2local(
            out_l1,
            image,
            LoadImageToLocalParams(
                config=AippParams(
                    AippInputFormat.YUV420SP_U8,
                    swap_uv=flag,
                    single_line=count > 0,
                    csc=AippColorSpaceConvParams(enable=flag),
                ),
                horiz_size=CROP_W,
                vert_size=CROP_H,
                horiz_start_pos=CROP_X,
                vert_start_pos=CROP_Y,
                src_horiz_size=SRC_W,
                src_vert_size=SRC_H,
            ),
            src1=uv,
        )


def _image(
    dtype: type[tla.Numeric] = tla.UInt8,
    shape: tuple[int, int] = (SRC_H, SRC_W),
    *,
    addrspace: tla.AddressSpace = tla.AddressSpace.gm,
    strides: tuple[int, int] | None = None,
) -> tla.Tensor:
    """A kernel argument holding a row-major image plane."""
    rows, cols = shape
    return make_fake_tensor(
        dtype,
        shape,
        strides or (cols, 1),
        addrspace=addrspace,
        origin_shape=shape,
        layout_tag=tla.arch.RowMajor,
    )


def _aipp_params(
    config: AippParams | None = None,
    *,
    horiz_size: int = CROP_W,
    vert_size: int = CROP_H,
    horiz_start_pos: int = CROP_X,
    vert_start_pos: int = CROP_Y,
    src_horiz_size: int = SRC_W,
    src_vert_size: int = SRC_H,
    top_pad_size: int = PAD_TOP,
    bot_pad_size: int = PAD_BOTTOM,
    left_pad_size: int = PAD_LEFT,
    right_pad_size: int = PAD_RIGHT,
) -> LoadImageToLocalParams:
    return LoadImageToLocalParams(
        config=config if config is not None else AippParams(AippInputFormat.YUV400_U8),
        horiz_size=horiz_size,
        vert_size=vert_size,
        horiz_start_pos=horiz_start_pos,
        vert_start_pos=vert_start_pos,
        src_horiz_size=src_horiz_size,
        src_vert_size=src_vert_size,
        top_pad_size=top_pad_size,
        bot_pad_size=bot_pad_size,
        left_pad_size=left_pad_size,
        right_pad_size=right_pad_size,
    )


def _aipp_op_line(mlir: str) -> str:
    return next(line for line in mlir.splitlines() if "tla.loadimg2local" in line)


def _index_constants(mlir: str) -> dict[str, int]:
    """The index constants of the kernel by SSA name, a typed constant through its index cast."""
    pattern = r"(%\S+) = arith.constant (-?\d+) : (?:index|i\d+)"
    literals = {name: int(value) for name, value in re.findall(pattern, mlir)}
    casts = dict(re.findall(r"(%\S+) = arith.index_cast (%\S+) : i\d+ to index", mlir))
    return {name: literals[source] for name, source in casts.items() if source in literals} | literals


def _operands(mlir: str, group: str) -> list[Any]:
    """One operand group of the op as printed: the value of a constant, "runtime" for a runtime operand."""
    constants = _index_constants(mlir)
    names = re.search(rf"(?<![a-z_]){group}\(([^)]*)\)", _aipp_op_line(mlir)).group(1).split(", ")
    return [constants.get(name, "runtime") for name in names]


def test_loadimg2local_emits_its_own_op_with_window_and_defaults() -> None:
    mlir = aipp_load.dump_mlir(type_args=(_image(), _aipp_params()))

    assert "tla.loadimg2local" in mlir
    # The img2col expansion must not appear.
    assert "tla.img2col " not in mlir
    line = _aipp_op_line(mlir)
    # Y plane only: one source operand, so two !tla.tensor types on the line.
    assert line.count("!tla.tensor<") == 2
    # The window operands in the op's order: source width, crop x, y, width,
    # height, then top, bottom, left, right padding.
    assert _operands(mlir, "window") == [16, 2, 0, 8, 4, 0, 0, 1, 2]
    # The format is an AippInputFormat enumerator, and the configuration
    # follows as index operands in the op's order.
    assert _operands(mlir, "format") == [9]
    assert _operands(mlir, "padding") == [0, 0, 0, 0, 0]
    assert _operands(mlir, "swap") == [0, 0, 0]
    assert _operands(mlir, "channel_padding") == [0, 0]
    # An identity type conversion: zero mean and minimum, a scale of 1.0 (0x3c00).
    assert _operands(mlir, "dtc") == [0, 0, 0, 0, 0, 0, 15360, 15360, 15360]
    assert _operands(mlir, "csc") == [0] * 16
    assert _operands(mlir, "single_line") == [0]


def test_loadimg2local_yuv420sp_takes_the_uv_plane() -> None:
    uv = _image(shape=(SRC_H // 2, SRC_W))
    params = _aipp_params(AippParams(AippInputFormat.YUV420SP_U8))

    mlir = aipp_load_with_uv.dump_mlir(type_args=(_image(), uv, params))

    assert _aipp_op_line(mlir).count("!tla.tensor<") == 3
    assert _operands(mlir, "format") == [0]


def test_loadimg2local_encodes_f16_fill_values_as_bit_patterns() -> None:
    params = _aipp_params(
        AippParams(
            AippInputFormat.YUV400_U8,
            padding_value=(1.5, -2.0, 0, 65504.0),
            channel_padding_value=-1.0,
            min_value=(0.25, 0.25, 0.25),
            var=(0.5, 0.5, 0.5),
        )
    )

    mlir = aipp_load_typed.dump_mlir(type_args=(_image(), params, *_L1_F16))

    assert _operands(mlir, "padding") == [0, 15872, 49152, 0, 31743]
    assert _operands(mlir, "channel_padding") == [0, 48128]
    assert _operands(mlir, "dtc") == [0, 0, 0, 13312, 13312, 13312, 14336, 14336, 14336]


def test_loadimg2local_color_conversion_is_off_by_default() -> None:
    # Like isEnableCsc: the values travel and the switch is 0, so nothing runs.
    params = _aipp_params(AippParams(AippInputFormat.YUV420SP_U8, csc=AippColorSpaceConvParams(matrix=(77, 0, 97) * 3)))

    mlir = aipp_load_with_uv.dump_mlir(type_args=(_image(), _image(shape=(SRC_H // 2, SRC_W)), params))

    assert _operands(mlir, "csc") == [0, 77, 0, 97, 77, 0, 97, 77, 0, 97, 0, 0, 0, 0, 0, 0]


def test_loadimg2local_carries_swaps_single_line_and_color_conversion() -> None:
    params = _aipp_params(
        AippParams(
            AippInputFormat.YUV420SP_U8,
            padding_mode=AippPaddingMode.ROW_COLUMN_COPY,
            padding_value=(1, 2, 3, 4),
            swap_uv=True,
            single_line=True,
            channel_padding_mode=AippChannelPaddingMode.CHANNELS_4,
            channel_padding_value=7,
            mean=(5, 6, 7),
            csc=AippColorSpaceConvParams(
                matrix=(77, 0, 97, -43, -85, 128, 128, -107, -21), input_bias=(16, 128, 128), enable=True
            ),
        )
    )
    uv = _image(shape=(SRC_H // 2, SRC_W))

    mlir = aipp_load_with_uv.dump_mlir(type_args=(_image(), uv, params))

    assert _operands(mlir, "padding") == [1, 1, 2, 3, 4]
    assert _operands(mlir, "swap") == [0, 1, 0]
    assert _operands(mlir, "channel_padding") == [1, 7]
    assert _operands(mlir, "dtc") == [5, 6, 7, 0, 0, 0, 15360, 15360, 15360]
    assert _operands(mlir, "csc") == [1, 77, 0, 97, -43, -85, 128, 128, -107, -21, 16, 128, 128, 0, 0, 0]
    assert _operands(mlir, "single_line") == [1]


@tla.kernel
def conv_expand(image: tla.Tensor, params: tla.Constexpr) -> None:
    ptr = tla.allocate(DST_ELEMENTS, tla.Int8, tla.AddressSpace.l1, 32)
    out_l1 = tla.make_tensor(
        ptr,
        tla.make_layout(tla.make_shape(DST_ELEMENTS), tla.make_stride(1), layoutTag=tla.arch.VectorLayout),
    )
    with tla.cube():
        img2col(out_l1, image, params)


def test_img2col_is_untouched_by_the_image_load() -> None:
    # The new entry adds nothing to img2col: it still takes an Img2colParams only.
    with pytest.raises(tla.TlaCoreAPIError, match="params must be an Img2colParams"):
        conv_expand.dump_mlir(type_args=(_image(), _aipp_params()))


def test_loadimg2local_takes_only_its_own_parameters() -> None:
    params = Img2colParams(fmap_hw=(8, 8), filter_hw=(3, 3))

    with pytest.raises(tla.TlaCoreAPIError, match="load_data_params must be a LoadImageToLocalParams"):
        aipp_load.dump_mlir(type_args=(_image(), params))

    with pytest.raises(tla.TlaCoreAPIError, match="load_data_params must be a LoadImageToLocalParams"):
        aipp_load.dump_mlir(type_args=(_image(), {"horiz_size": 16}))


def test_loadimg2local_yuv420sp_needs_the_uv_plane() -> None:
    params = _aipp_params(AippParams(AippInputFormat.YUV420SP_U8))

    with pytest.raises(tla.TlaCoreAPIError, match="YUV420SP_U8 input needs the interleaved UV plane as src1"):
        aipp_load.dump_mlir(type_args=(_image(), params))


@pytest.mark.parametrize(
    "fmt",
    [AippInputFormat.XRGB8888_U8, AippInputFormat.RGB888_U8, AippInputFormat.YUV400_U8],
)
def test_loadimg2local_single_plane_formats_reject_src1(fmt: AippInputFormat) -> None:
    params = _aipp_params(AippParams(fmt))

    with pytest.raises(tla.TlaCoreAPIError, match=f"src1 is only read by YUV420SP_U8 input, not {fmt.name}"):
        aipp_load_with_uv.dump_mlir(type_args=(_image(), _image(), params))


@pytest.mark.parametrize(
    "params, message",
    [
        (_aipp_params(src_horiz_size=1), "src_horiz_size must be a compile-time integer in 2..4095"),
        (_aipp_params(horiz_size=15), "leaves the 16x16 source image"),
        (_aipp_params(vert_size=17), "leaves the 16x16 source image"),
        (_aipp_params(src_horiz_size=tla.Int32(1)), "src_horiz_size must be a compile-time integer in 2..4095"),
        (_aipp_params(horiz_start_pos=3), "horiz_start_pos must be even"),
        (_aipp_params(horiz_size=1), "horiz_size must be a compile-time integer in 2..4095"),
        (_aipp_params(top_pad_size=33), "top_pad_size must be a compile-time integer in 0..32"),
        (_aipp_params(top_pad_size=1), "constant padding supports left and right padding only"),
        (
            _aipp_params(
                top_pad_size=5, config=AippParams(AippInputFormat.YUV400_U8, padding_mode=AippPaddingMode.BLOCK_COPY)
            ),
            "block and mirrored-block padding cannot exceed the crop size",
        ),
        (
            _aipp_params(
                right_pad_size=9,
                config=AippParams(AippInputFormat.YUV400_U8, padding_mode=AippPaddingMode.MIRROR_BLOCK_COPY),
            ),
            "block and mirrored-block padding cannot exceed the crop size",
        ),
        (
            _aipp_params(
                top_pad_size=2,
                config=AippParams(AippInputFormat.YUV400_U8, padding_mode=AippPaddingMode.BLOCK_COPY, single_line=True),
            ),
            "block and mirrored-block padding cannot exceed the crop size",
        ),
        (
            _aipp_params(
                horiz_size=4095,
                vert_size=4095,
                horiz_start_pos=0,
                vert_start_pos=0,
                src_horiz_size=4095,
                src_vert_size=4095,
            ),
            "more than the 262144 byte scratch",
        ),
    ],
)
def test_loadimg2local_rejects_a_window_outside_the_contract(params: LoadImageToLocalParams, message: str) -> None:
    image = _image(shape=(4095, 4095))

    with pytest.raises(tla.TlaCoreAPIError, match=message):
        aipp_load.dump_mlir(type_args=(image, params))


@pytest.mark.parametrize(
    "aipp, message",
    [
        (AippParams(AippInputFormat.YUV400_U8, swap_rb=True), "swap_rb needs RGB888_U8 or XRGB8888_U8 input"),
        (AippParams(AippInputFormat.XRGB8888_U8, swap_uv=True), "swap_uv needs YUV420SP_U8 input"),
        (AippParams(AippInputFormat.RGB888_U8, swap_ax=True), "swap_ax needs XRGB8888_U8 input"),
        (AippParams(AippInputFormat.YUV400_U8, swap_rb=1), "swap_rb must be a bool or a runtime scalar, got 1"),
        (AippParams(7), "format must be an AippInputFormat or a runtime scalar, got 7"),
        (AippParams(AippInputFormat.YUV400_U8, padding_mode=3), "padding_mode must be an AippPaddingMode"),
        (
            AippParams(AippInputFormat.YUV400_U8, channel_padding_mode=1),
            "channel_padding_mode must be an AippChannelPaddingMode",
        ),
        (AippParams(AippInputFormat.YUV400_U8, padding_value=(0, 0, 0)), "padding_value must be a 4-tuple"),
        (
            AippParams(AippInputFormat.YUV400_U8, padding_value=(0, 0, 0, 300)),
            "padding_value must be an int in -128..127",
        ),
        (
            AippParams(AippInputFormat.YUV400_U8, channel_padding_value=-1.5),
            "channel_padding_value must be an int in",
        ),
        (
            AippParams(AippInputFormat.YUV400_U8, mean=(0, 256, 0)),
            "mean must be a 3-tuple of compile-time integers in 0..255",
        ),
        (AippParams(AippInputFormat.YUV400_U8, mean=(1.5, 0, 0)), "mean must be a 3-tuple"),
        (AippParams(AippInputFormat.YUV400_U8, var=(1.0, float("inf"), 1.0)), "var must be a finite number"),
        (
            AippParams(AippInputFormat.YUV400_U8, csc=AippColorSpaceConvParams(matrix=(40000,) * 9)),
            "csc.matrix must be a 9-tuple of compile-time integers in -32768..32767",
        ),
        (
            AippParams(AippInputFormat.YUV400_U8, csc=AippColorSpaceConvParams(matrix=(0,) * 9, input_bias=(-1, 0, 0))),
            "csc.input_bias must be a 3-tuple of compile-time integers in 0..255",
        ),
        (
            AippParams(AippInputFormat.YUV400_U8, csc=AippColorSpaceConvParams(matrix=(0,) * 9, enable=1)),
            "csc.enable must be a bool or a runtime scalar, got 1",
        ),
        (AippParams(tla.Int32(5)), r"format must be an AippInputFormat or a runtime scalar, got Int32\(5\)"),
        (AippParams(AippInputFormat.YUV400_U8, swap_rb=tla.Int32(1)), "swap_rb needs RGB888_U8"),
        (AippParams(AippInputFormat.YUV400_U8, single_line=tla.Int32(2)), r"single_line must be a bool .* Int32\(2\)"),
    ],
)
def test_loadimg2local_rejects_a_configuration_outside_the_contract(aipp: AippParams, message: str) -> None:
    with pytest.raises(tla.TlaCoreAPIError, match=message):
        aipp_load.dump_mlir(type_args=(_image(), _aipp_params(aipp)))


@pytest.mark.parametrize(
    "params",
    [
        _aipp_params(vert_start_pos=1, config=AippParams(AippInputFormat.YUV420SP_U8)),
        _aipp_params(src_horiz_size=15, config=AippParams(AippInputFormat.YUV420SP_U8)),
    ],
)
def test_loadimg2local_yuv420sp_needs_even_crop_y_and_source_width(params: LoadImageToLocalParams) -> None:
    uv = _image(shape=(SRC_H // 2, SRC_W))

    with pytest.raises(tla.TlaCoreAPIError, match="horiz_start_pos must be even"):
        aipp_load_with_uv.dump_mlir(type_args=(_image(), uv, params))


def test_loadimg2local_rejects_a_config_that_is_not_an_aipp_config() -> None:
    params = LoadImageToLocalParams(
        config=None,
        horiz_size=CROP_W,
        vert_size=CROP_H,
        horiz_start_pos=CROP_X,
        vert_start_pos=CROP_Y,
        src_horiz_size=SRC_W,
        src_vert_size=SRC_H,
    )

    with pytest.raises(tla.TlaCoreAPIError, match="AIPP config must be an AippParams, got NoneType"):
        aipp_load.dump_mlir(type_args=(_image(), params))


@pytest.mark.parametrize(
    "image, message",
    [
        (_image(dtype=tla.Float16), "AIPP src0 must be a GM u8 image plane, got gm/f16"),
        (_image(dtype=tla.Int8), "AIPP src0 must be a GM u8 image plane, got gm/i8"),
        (_image(addrspace=tla.AddressSpace.l1), "AIPP src0 must be a GM u8 image plane, got l1/u8"),
        (_image(shape=(4, SRC_W)), "AIPP src0 holds 64 bytes, fewer than the 256 bytes of the source image"),
        (_image(shape=(16, 8)), "AIPP src0 holds 128 bytes, fewer than the 256 bytes of the source image"),
    ],
)
def test_loadimg2local_rejects_a_source_that_is_not_the_image(image: tla.Tensor, message: str) -> None:
    with pytest.raises(tla.TlaCoreAPIError, match=message):
        aipp_load.dump_mlir(type_args=(image, _aipp_params()))


def test_loadimg2local_rejects_a_rank_3_image() -> None:
    # A rank-3 view is a batch in this DSL, and its leading coordinate does not reach the load.
    with pytest.raises(tla.TlaCoreAPIError, match="AIPP src0 must be a rank-1 or rank-2 image plane, got rank 3"):
        aipp_load_rank3.dump_mlir(type_args=(_image(), _aipp_params()))


def test_loadimg2local_takes_a_runtime_window_entry() -> None:
    # The crop start y is a kernel argument. It reaches the op as an operand,
    # and the compile-time checks that need its value are skipped.
    mlir = aipp_load_runtime_window.dump_mlir(type_args=(_image(), CROP_Y, CROP_X, _aipp_params().config))

    assert "arith.index_cast %arg1 : i32 to index" in mlir
    assert _operands(mlir, "window") == [16, 2, "runtime", 8, 4, 0, 0, 0, 0]


def test_loadimg2local_still_checks_a_static_entry_of_a_runtime_window() -> None:
    # crop x stays compile-time next to the runtime y, so its rule still applies.
    with pytest.raises(tla.TlaCoreAPIError, match="horiz_start_pos must be even"):
        aipp_load_runtime_window.dump_mlir(type_args=(_image(), CROP_Y, 3, _aipp_params().config))


def test_loadimg2local_takes_a_runtime_configuration() -> None:
    # Every field of the configuration is a kernel argument, the format
    # included, so the Y plane stands in for the UV plane a runtime format needs.
    mlir = aipp_load_runtime_config.dump_mlir(
        type_args=(_image(), 9, 0, 0, 0, 0, 1, tla.Float32(0.5), tla.Float16(1.0), 2, 1)
    )

    assert _aipp_op_line(mlir).count("!tla.tensor<") == 3
    assert "arith.index_cast %arg1 : i32 to index" in mlir
    assert "arith.truncf %arg7 : f32 to f16" in mlir
    assert "arith.bitcast %arg8 : f16 to i16" in mlir
    assert "arith.sitofp %arg9 : i32 to f32" in mlir
    assert mlir.count("arith.truncf") == 2
    assert mlir.count("arith.bitcast") == 3
    assert _operands(mlir, "format") == ["runtime"]
    assert _operands(mlir, "padding") == ["runtime", "runtime", 0, 0, 0]
    assert _operands(mlir, "swap") == [0, "runtime", 0]
    assert _operands(mlir, "channel_padding") == [0, 0]
    assert _operands(mlir, "dtc") == ["runtime", 0, 0, "runtime", 0, 0, "runtime", "runtime", 15360]
    assert _operands(mlir, "csc") == ["runtime", 77, 0, 97, -43, -85, 128, 128, -107, -21, 0, 0, 0, 0, 0, 0]
    assert _operands(mlir, "single_line") == ["runtime"]


def test_loadimg2local_runtime_format_needs_the_uv_operand() -> None:
    # With a runtime format the callee cannot tell whether it reads the UV
    # plane, so the plane is always passed: the Y plane when it is not read.
    mlir = aipp_load_runtime_format.dump_mlir(type_args=(_image(), 9, True, 0))

    assert _aipp_op_line(mlir).count("!tla.tensor<") == 3

    with pytest.raises(tla.TlaCoreAPIError, match="a runtime format needs src1"):
        aipp_load_runtime_format.dump_mlir(type_args=(_image(), 9, False, 0))


def test_loadimg2local_still_checks_a_static_entry_next_to_a_runtime_format() -> None:
    # The format is runtime, so the rules it decides are left to the device; the
    # mean stays compile-time next to it, so its range still applies.
    with pytest.raises(tla.TlaCoreAPIError, match="mean must be a 3-tuple of compile-time integers in 0..255"):
        aipp_load_runtime_format.dump_mlir(type_args=(_image(), 9, True, 256))


def test_loadimg2local_rejects_a_runtime_float_scalar_that_is_not_f16_or_f32() -> None:
    # A float scalar of another type has no f16 narrowing on the way to the op.
    params = _aipp_params(AippParams(AippInputFormat.YUV400_U8, min_value=(tla.BFloat16(0.5), 0.0, 0.0)))

    with pytest.raises(tla.TlaCoreAPIError, match="min_value runtime float scalars must be f16 or f32, got bf16"):
        aipp_load.dump_mlir(type_args=(_image(), params))


def test_loadimg2local_runtime_modes_leave_their_rules_to_the_caller() -> None:
    # The padding mode decides whether a top pad is allowed and single_line
    # the row count; with both runtime, a top pad and a one-row destination pass.
    mlir = aipp_load_runtime_modes.dump_mlir(type_args=(_image(), 0, 1, (CROP_W + PAD_LEFT + PAD_RIGHT) * 32))

    assert _operands(mlir, "padding")[0] == "runtime"
    assert _operands(mlir, "single_line") == ["runtime"]


def test_loadimg2local_typed_constants_are_compile_time_values() -> None:
    # A typed constant folds in the IR, so the frontend reads it as the op verifier
    # does: its rules apply, and the two layers agree on the planes.
    params = _aipp_params(AippParams(tla.Int32(9), single_line=tla.Bool(True)))

    mlir = aipp_load.dump_mlir(type_args=(_image(), params))

    assert _aipp_op_line(mlir).count("!tla.tensor<") == 2
    assert _operands(mlir, "format") == [9]
    assert _operands(mlir, "single_line") == [1]

    with pytest.raises(tla.TlaCoreAPIError, match="src1 is only read by YUV420SP_U8 input, not YUV400_U8"):
        aipp_load_with_uv.dump_mlir(type_args=(_image(), _image(), params))

    params = _aipp_params(AippParams(AippInputFormat.YUV400_U8, padding_mode=tla.Int32(0)), top_pad_size=1)

    with pytest.raises(tla.TlaCoreAPIError, match="constant padding supports left and right padding only"):
        aipp_load.dump_mlir(type_args=(_image(), params))


def test_loadimg2local_runtime_bool_switches_reach_the_op_as_0_or_1() -> None:
    # A Bool kernel argument and a comparison both arrive as index operands through
    # arith.extui, and the kernel compiles.
    uv = _image(shape=(SRC_H // 2, SRC_W))

    mlir = aipp_load_bool_switches.dump_mlir(type_args=(_image(), uv, tla.Bool(True), 1))

    assert "arith.cmpi sgt" in mlir
    assert mlir.count("arith.extui") == 3
    assert _operands(mlir, "swap") == [0, "runtime", 0]
    assert _operands(mlir, "single_line") == ["runtime"]
    assert _operands(mlir, "csc")[0] == "runtime"

    tla.compile(aipp_load_bool_switches, _image(), uv, tla.Bool(True), 1, options="--npu-arch 3510")


def test_loadimg2local_xrgb8888_source_needs_four_bytes_per_pixel() -> None:
    params = _aipp_params(AippParams(AippInputFormat.XRGB8888_U8))

    with pytest.raises(tla.TlaCoreAPIError, match=r"fewer than the 1024 bytes"):
        aipp_load.dump_mlir(type_args=(_image(), params))


def test_loadimg2local_yuv420sp_uv_plane_needs_half_the_image() -> None:
    uv = _image(shape=(SRC_H // 4, SRC_W))
    params = _aipp_params(AippParams(AippInputFormat.YUV420SP_U8))

    with pytest.raises(tla.TlaCoreAPIError, match=r"AIPP src1 holds 64 bytes, fewer than the 128 bytes"):
        aipp_load_with_uv.dump_mlir(type_args=(_image(), uv, params))


def test_loadimg2local_yuv420sp_uv_plane_of_an_odd_image_needs_the_rounded_rows() -> None:
    # The last Y row of a 5-row image reads a third UV row: 24 bytes, not 20.
    params = _aipp_params(
        AippParams(AippInputFormat.YUV420SP_U8),
        horiz_start_pos=0,
        vert_start_pos=0,
        horiz_size=8,
        vert_size=4,
        src_horiz_size=8,
        src_vert_size=5,
    )
    image = _image(shape=(5, 8))

    aipp_load_with_uv.dump_mlir(type_args=(image, _image(shape=(3, 8)), params))

    with pytest.raises(tla.TlaCoreAPIError, match="AIPP src1 holds 16 bytes, fewer than the 24 bytes"):
        aipp_load_with_uv.dump_mlir(type_args=(image, _image(shape=(2, 8)), params))


def test_loadimg2local_single_line_reads_one_row_of_the_crop() -> None:
    # Single-line mode reads the vert_start_pos row only, so the crop is one row high
    # whatever vert_size is: the last image row passes, with a one-row block pad.
    params = _aipp_params(
        AippParams(AippInputFormat.YUV400_U8, padding_mode=AippPaddingMode.BLOCK_COPY, single_line=True),
        vert_start_pos=SRC_H - 1,
        vert_size=4,
        top_pad_size=1,
    )

    mlir = aipp_load.dump_mlir(type_args=(_image(), params))

    assert _operands(mlir, "window") == [16, 2, 15, 8, 4, 1, 0, 1, 2]
    assert _operands(mlir, "single_line") == [1]


def test_loadimg2local_rejects_a_plane_that_is_not_one_run_of_bytes() -> None:
    # The load reads one flat run from the base pointer, so a rank-2 plane whose
    # static strides skip bytes is refused instead of being read as if packed.
    strided = _image(strides=(2 * SRC_W, 1))

    with pytest.raises(tla.TlaCoreAPIError, match="AIPP src0 must be one contiguous run of bytes"):
        aipp_load.dump_mlir(type_args=(strided, _aipp_params()))

    params = _aipp_params(AippParams(AippInputFormat.YUV420SP_U8))

    with pytest.raises(tla.TlaCoreAPIError, match="AIPP src1 must be one contiguous run of bytes"):
        aipp_load_with_uv.dump_mlir(type_args=(_image(), strided, params))


@pytest.mark.parametrize(
    "destination, message",
    [
        (
            (tla.Int8, tla.AddressSpace.l0a, DST_ELEMENTS, tla.arch.VectorLayout, 512),
            "AIPP dst must be a contiguous L1 tensor",
        ),
        (
            (tla.Float32, tla.AddressSpace.l1, DST_ELEMENTS, tla.arch.VectorLayout, 32),
            "AIPP dst element type must be u8",
        ),
        (
            (tla.Int8, tla.AddressSpace.l1, 64, tla.arch.VectorLayout, 32),
            "AIPP dst holds 64 bytes, fewer than the 1408 bytes",
        ),
    ],
)
def test_loadimg2local_rejects_a_destination_that_cannot_hold_the_output(
    destination: tuple[Any, ...], message: str
) -> None:
    with pytest.raises(tla.TlaCoreAPIError, match=message):
        aipp_load_typed.dump_mlir(type_args=(_image(), _aipp_params(), *destination))


def test_loadimg2local_rejects_a_fractal_l1_destination() -> None:
    with pytest.raises(tla.TlaCoreAPIError, match="AIPP dst must be a contiguous L1 tensor tagged VectorLayout"):
        aipp_load_zn_dst.dump_mlir(type_args=(_image(), _aipp_params()))


def test_loadimg2local_f16_destination_rejects_a_fill_value_it_cannot_hold() -> None:
    params = _aipp_params(AippParams(AippInputFormat.YUV400_U8, padding_value=(70000.0, 0, 0, 0)))

    with pytest.raises(tla.TlaCoreAPIError, match="padding_value must be representable in f16, got 70000.0"):
        aipp_load_typed.dump_mlir(type_args=(_image(), params, *_L1_F16))
