---
nav_order: 12
---

<!--
Manually maintained Chinese Language reference.
Generated English source of truth: docs/en/api/language/experimental.md
(from python/tla_dsl/tools/generate_kernel_api_reference.py + English docstrings).
Translate/update this file by hand when the English reference changes.
Do not regenerate this file from a glossary.
-->

# 实验性接口

[语言参考](index.md) | [API 速查](../quick_reference.md)

`tla.experimental` 下的接口可能变更或移除，不保证向后兼容。仍使用普通的
`tla.kernel` / `tla.jit` 装饰器；该命名空间不切换另一套编译器。

## 本页符号

| 符号 | 说明 |
|------|------|
| [`tla.experimental.mx_to`](#tlaexperimentalmx_to) | 在 `tla.vector()` 中对张量 tile 执行 MX 转换。 |
| [`tla.experimental.img2col`](#tlaexperimentalimg2col) | 将 L1 特征图 tile 以 img2col 展开搬入 L0A 或 L0B。 |
| [`tla.experimental.loadimg2local`](#tlaexperimentalloadimg2local) | 把 GM 图像的一个裁剪区域经 AIPP 预处理搬入 L1。 |

## `tla.experimental.mx_to`

**源码：** [`catlass.tla.experimental.mx_to`](../../../../catlass/tla/experimental/__init__.py)

功能说明：

在 `tla.vector()` 中对张量 tile 执行 MX 转换。普通 `Tensor` 表示
`f16` / `bf16` / `f32` 等非 MX 数据，`(payload, scale)` 元组表示 MX payload 和 `e8m0` scale。
该操作将结果写入目标张量或元组，并原样返回该对象。普通输入转换为 MX 时，
会按分组轴每 32 个元素推导一个 scale。MX 输入可转换为普通浮点张量，或重新量化为另一种 MX 格式。

调用者无需进入 `tla.vec.func()`。bitcode 循环处理完整 tile；一维和二维张量的行或列支持非连续 stride。
通用 bitcode 路径支持 `zN`、`nZ`、`zZMxScale`、`nNMxScale` 等二维分块布局，MX 到 MX 转换可以改变 scale 分组轴。
MX tile 坐标须从 32 元素分组边界开始，连续打包的 FP4 tile 须从字节边界开始。
普通数据与 MX 之间转换时，普通张量可使用不同的 stride 和连续轴；scale 张量也可以使用与 payload 张量不同的 stride。
通用布局路径逐组暂存数据，可能比连续或受支持的非连续快速路径慢。
对于运行时 shape、stride 或坐标，调用者须确保满足这些对齐要求，payload shape 一致，scale 范围足够，
且二维打包 FP4 tile 的行 stride 为偶数。根据运行时范围推断分块布局的分组轴时，该轴须至少包含 32 个元素。
二维布局的 scale 分组轴须能根据编译时 payload 和 scale 范围无歧义地确定。输入和输出 payload 的存储空间不能相互重叠，也不能与 scale 存储空间重叠。
输入和输出 scale 可共享存储空间，但共享的视图须从同一地址开始。目标布局须将不同的逻辑元素或 scale 分组映射到不同的存储位置。
`VLn` 掩码按照分组顺序选择前 n 个元素（MX 输出按目标分组，否则按输入分组），`ALLF` 不选择任何元素；不支持其他掩码。
未选中的 payload 元素会写入零；输出 scale 仍会写入，扩宽转换会复制输入 scale。
尚未支持的布局会被拒绝。
GM 与 UB 之间的数据搬运仍由调用者显式安排。

函数原型：

```python
tla.experimental.mx_to(src: Tensor | tuple[Tensor, Tensor], dst: Tensor | tuple[Tensor, Tensor], *, round_mode: RoundMode = RoundMode.CAST_ROUND, mask: Any | None = None) -> Tensor | tuple[Tensor, Tensor]
```

参数说明：

- `src`（`Tensor | tuple[Tensor, Tensor]`）：普通 UB tile 或 MX `(payload, scale)` 元组。必填。
- `dst`（`Tensor | tuple[Tensor, Tensor]`）：目标 UB tile 或 MX `(payload, scale)` 元组；原样返回。必填。
- `round_mode`（`RoundMode`）：payload 舍入模式；默认使用 `RoundMode.CAST_ROUND`。可选。
- `mask`（`pattern | None`）：可选 `ALL`、`ALLF` 或 `VLn` 前缀掩码。

约束说明：

- 须在 `@tla.kernel` 函数体及 `tla.vector()` 中调用，且不能在 `tla.vec.func()` 中调用。
- 至少一个参数必须是 MX 元组。普通输入须转换到 MX 元组；MX 输入可转换到普通浮点 tile 或另一个 MX 元组。
- MXFP4 目标仅支持 `RoundMode.CAST_ROUND`。

调用示例：

```python
with tla.vector():
    tla.experimental.mx_to(dense_ub, mx_fp8_ub)
    tla.experimental.mx_to(mx_fp8_ub, dense_out_ub)
    tla.experimental.mx_to(mx_fp8_ub, mx_fp4_ub)
```

---

## `tla.experimental.img2col`

**源码：** [`catlass.tla.experimental.img2col`](../../../../catlass/tla/experimental/__init__.py)

功能说明：

将 L1 特征图 tile 以 img2col 展开搬入 L0A 或 L0B。

函数原型：

```python
tla.experimental.img2col(dst: Tensor, src: Tensor, params: Img2colParams) -> None
```

参数说明：

- `dst`（`Tensor`）：形状为 `(M, K)` 的 L0A `zN` 或 L0B `nZ` tile。形状和
  坐标确定搬入窗口的存储布局和起点。L0B 通路自动将数据排列为 `nZ`。必填。
- `src`（`Tensor`）：L1 特征图 tile，标签 `zNUnAlign`，NC1HWC0 嵌套为
  `((h*w, 1), (C0, c1))`。必填。
- `params`（`Img2colParams`）：卷积几何。必填。
    - `fmap_hw`（`tuple`）：特征图 `(H, W)`。必填。
    - `filter_hw`（`tuple[int, int]`）：卷积核 `(kH, kW)`；须为编译期整数。必填。
    - `stride_hw`（`tuple`）：步长 `(sH, sW)`。默认 `(1, 1)`。
    - `dilation_hw`（`tuple`）：膨胀 `(dH, dW)`。默认 `(1, 1)`。
    - `pad`（`tuple`）：填充 `(left, right, top, bottom)`。默认 `(0, 0, 0, 0)`。
    - `pad_value`（`int`）：填充值的位模式。默认 `0`。
    - `repeat_load_stride`（`int`）：相邻两次搬运的源起点间距。沿 M 时以 16 个元素为单位，
      沿 K 时以一个源 C0 为单位。默认 `0`。
    - `repeat_load_time`（`int`）：搬运次数。默认 `1`。`0` 表示不执行搬运。
    - `repeat_load_axis`：`tla.experimental.height` 沿展开矩阵的 M 轴重复搬运，
      `tla.experimental.width` 沿展开矩阵的 K 轴重复搬运。默认 `tla.experimental.height`。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.cube()` 内调用。
- `src` 与 `dst` 须使用相同的元素类型。L0A 和 L0B 均支持 `f16`、`bf16`、
  `f32`、`i32`、`u32`、`i8`、`u8`、`hif8`、`f8e4m3fn` 和 `f8e5m2`。
- 源通道按 NC1HWC0 的完整通道块组织，通道数须在 1..65535。源 C0/C1、目的 K 范围和坐标须为静态。
  源视图须包含至少 `H * W` 个空间位置。源视图包含多个 C1 时，相邻 C1 的间距须为
  `H * W * C0` 个元素。该约束适用于任何目的 K 窗口。只搬运一个 C1 的空间子区域时，
  可以传入仅包含该 C1 的源视图。
- K 搬运长度为目的逻辑 K 长度向上对齐到源 C0 后的长度。目的存储须容纳该长度。
  例如，FP32 的 8 个通道可以搬入补齐到 16 列的 L0B 存储。K 起点在 L0A 上须按 C0
  对齐，在 L0B 上须按 C0 和 16 个元素中的较大值对齐。每轮 K 窗口均须落在源通道和卷积核共同决定的
  展开矩阵内，包括沿 K 重复搬运的最后一轮。K 搬运长度须在 1..65535，
  目的 K 坐标须在 0..65535。目的 M 范围须在 0..65535，坐标须在 0..32767。
- `fmap_hw` 各分量须在 1..32767，步长各分量须在 1..63，膨胀系数各分量须在
  1..255，填充宽度各分量须在 0..255。编译器校验静态值，运行时值须满足同样约束。
- 卷积核尺寸为编译期整数，范围 1..511。
- `repeat_load_stride` 和 `repeat_load_time` 须为编译期整数，范围分别为
  0..65535 和 0..255。三个 repeat 参数均省略时执行一次搬运。
- 外层分形步长取自目的布局，包括父矩阵子视图。字节步长须为 512 的正整数倍，
  换算为分形数后须能用无符号 16 位整数表示。
- 有效地址包括 tensor 坐标和指针偏移。L1 有效地址须按 32 字节对齐，
  L0A 和 L0B 有效地址须按 512 字节对齐。运行时地址由调用方保证对齐。

调用示例：

```python
with tla.cube():
    # l1_fmap 为 NC1HWC0；l1_filter 为 (K, N) 权重矩阵。
    tla.experimental.img2col(l0_a, l1_fmap, tla.experimental.Img2colParams(
        fmap_hw=(hi, wi), filter_hw=(3, 3), pad=(1, 1, 1, 1)))
    tla.copy(l0_b, l1_filter)
    tla.mmad(l0_c, l0_a, l0_b, init_c=True)
```

---

## `tla.experimental.loadimg2local`

**源码：** [`catlass.tla.experimental.loadimg2local`](../../../../catlass/tla/experimental/__init__.py)

功能说明：

把 GM 图像的一个裁剪区域经 AIPP 预处理搬入 L1。一次调用完成 Ascend C 的 `SetAippFunctions` 和
`LoadImageToLocal` 两件事：裁剪、补边、通道交换、类型转换、通道补齐和色域转换。参数沿用 Ascend C
结构体的字段名和顺序。

函数原型：

```python
tla.experimental.loadimg2local(dst: Tensor, src0: Tensor, load_data_params: LoadImageToLocalParams, *, src1: Tensor | None = None) -> None
```

参数说明：

- `dst`（`Tensor`）：容纳补边后输出图像的连续 L1 `u8`、`i8` 或 `f16` tensor。必填。
- `src0`（`Tensor`）：GM `u8` 图像，为一段连续字节：`YUV420SP_U8` 的 Y 平面，或其它格式的打包
  像素，扁平的 `RowMajor` 或 `VectorLayout` tensor。必填。
- `load_data_params`（`LoadImageToLocalParams`）：加载窗口和预处理配置。尺寸均以像素计，每一项可为
  编译期整数或运行期标量。必填。
    - `horiz_size`、`vert_size`（`int`）：裁剪窗口的宽和高。必填。
    - `horiz_start_pos`、`vert_start_pos`（`int`）：裁剪窗口在源图中的起始 x 和 y。必填。
    - `src_horiz_size`（`int`）：源图宽度。必填。
    - `src_vert_size`（`int`）：源图高度。Ascend C 没有对应字段：编译器用它校验裁剪窗口和平面大小，
      它不进入 op。必填。
    - `top_pad_size`、`bot_pad_size`、`left_pad_size`、`right_pad_size`（`int`）：裁剪窗口四周的
      补边。默认 `0`。
    - `config`（`AippParams`）：预处理配置，即 Ascend C `SetAippFunctions` 的 `config` 入参。必填。
        - `format`（`AippInputFormat`）：源图格式；运行期标量给出其枚举值。必填。
        - `padding_mode`（`AippPaddingMode`）：空间补边方式；运行期标量给出其枚举值。默认
          `AippPaddingMode.CONSTANT`。
        - `padding_value`（`tuple`）：通道 0..3 的常量填充值，目的类型。默认 `(0, 0, 0, 0)`。
        - `swap_rb`、`swap_uv`、`swap_ax`（`bool`）：通道交换，分别适用于 `RGB888_U8` 或
          `XRGB8888_U8`、`YUV420SP_U8`、`XRGB8888_U8` 输入；运行期标量为 0 或 1。色彩空间
          转换关闭时，交换后通道的类型转换使用源通道的系数，与 Ascend C 一致。默认 `False`。
        - `single_line`（`bool`）：只读取 `vert_start_pos` 所在的一行，与 `vert_size` 无关；运行期标量
          为 0 或 1。默认 `False`。
        - `mean`（`tuple[int, int, int]`）：类型转换前减去的逐通道 `u8` 均值；`u8` 目的保留
          源值，`mean` 不生效。默认 `(0, 0, 0)`。
        - `min_value`、`var`（`tuple`）：`f16` 转换的逐通道最小值和缩放，
          `(input - mean - min_value) * var`。默认 `(0.0, 0.0, 0.0)` 和 `(1.0, 1.0, 1.0)`。
        - `channel_padding_mode`（`AippChannelPaddingMode`）：每个像素补齐到 32 字节或 4 个
          通道；运行期标量给出其枚举值。默认 `AippChannelPaddingMode.BYTES_32`。
        - `channel_padding_value`（`int | float`）：补齐通道的填充值，目的类型。默认 `0`。
        - `csc`（`AippColorSpaceConvParams | None`）：色彩空间转换。默认 `None`。
            - `enable`（`bool`）：是否执行该转换；运行期标量为 0 或 1。默认 `False`。
            - `matrix`（`tuple`）：行主序的 9 个 `int16` 矩阵元素。默认 9 个 0。
            - `input_bias`（`tuple`）：YUV 输入在乘矩阵前减去的逐通道 `u8` 偏置。默认 `(0, 0, 0)`。
            - `output_bias`（`tuple`）：RGB 输入加到结果上的逐通道 `u8` 偏置。默认 `(0, 0, 0)`。
- `src1`（`Tensor | None`）：第二个平面：`YUV420SP_U8` 的交错 UV 平面，为与 `src0` 类似的 GM `u8`
  tensor，含 `(src_vert_size + 1) // 2` 行、每行 `src_horiz_size` 字节。`YUV420SP_U8` 须给出；
  `format` 为运行期标量时也须给出，不读 UV 的格式忽略它。其它格式省略。可选。

约束说明：

- 须在 `@tla.kernel` 装饰的 kernel 函数体内调用。
- 须在 `tla.cube()` 内调用。
- `src0` 和 `src1` 须为标签 `RowMajor` 或 `VectorLayout` 的 rank-1 或 rank-2 GM `u8` tensor，且各为
  一段连续字节：编译器拒绝静态可判定的非紧密布局，运行期步长须在运行期保持紧密。`dst` 须为标签
  `VectorLayout` 的连续 L1 `u8`、`i8` 或 `f16` tensor。恰在 `YUV420SP_U8` 时给出 `src1`；`format`
  为运行期标量时也须给出。
- 窗口各项和 `AippParams` 的每个字段可为编译期值或运行期标量，与 Ascend C 一致。`tla.Int32(9)`
  这样的有类型常量是编译期值。运行期的模式给出枚举值，开关为 0 或 1，`tla.Bool` 也可以。
  `min_value`、`var` 的条目和 `f16` 目的的填充值在运行期为数值本身：float 标量收窄到 `f16`，
  整数标量自动转换。
- 编译器校验静态项：源图高度在 1..65535，源图宽度、`horiz_size` 和 `vert_size` 在 2..4095，
  起始位置在 0..4095，裁剪窗口位于源图内（设置 `single_line` 时按一行计），`horiz_start_pos` 为偶数
  （`YUV420SP_U8` 还要求 `vert_start_pos` 和 `src_horiz_size` 为偶数），各方向补边在 0..32，常量补边
  只填充左右两侧，块拷贝和镜像块拷贝的补边不超过裁剪尺寸（设置 `single_line` 时按一行计），`mean` 和
  CSC 偏置在 0..255，`csc.matrix` 在 -32768..32767，各开关须适用于该格式。运行期值须满足同样规则。
- 色彩空间转换关闭时，`XRGB8888_U8` 开启 `swap_ax` 且目的类型为 `i8` 或 `f16`，会越过各
  系数数组读取一个通道的转换系数，与 Ascend C 一致；该通道结果未定义（3510 上 `i8` 的
  均值按 0，`f16` 为 NaN）。
- `src0` 须容纳整幅源图，即 `src_vert_size * src_horiz_size` 个像素，`XRGB8888_U8` 每像素
  4 字节，`RGB888_U8` 3 字节，其它 1 字节；`src1` 须容纳 UV 平面，即 `(src_vert_size + 1) // 2`
  行、每行 `src_horiz_size` 字节。窗口和格式为静态时由编译器校验。
- `dst` 须容纳输出图像：`(`vert_size` + `top_pad_size` + `bot_pad_size`) * (`horiz_size` +
  `left_pad_size` + `right_pad_size`)` 个像素，设置 `single_line` 时为一行。每个像素 32 字节，使用
  `AippChannelPaddingMode.CHANNELS_4` 时为 4 个元素，总长向上取整到 32 字节。
  与 Ascend C 一致，只搬运完整的 32 字节块：输出末尾不满一块时，该块剩余部分保持
  `dst` 原有内容。窗口和补边模式为静态时，编译器校验这些尺寸和下面的暂存区上限。
- 在 3510 上，预处理经由每个 block 256 KiB 的暂存区完成，因此输出须在 256 KiB 以内，
  kernel 的 block 数须少于 36。
- `dst` 须起始于 32 字节对齐的地址。`YUV420SP_U8` 要求 `src0` 和 `src1` 按 2 字节
  对齐，`XRGB8888_U8` 要求 `src0` 按 4 字节对齐。检查时须计入 tensor 偏移。

调用示例：

```python
# 将一幅 32x32 的 YUV420SP 图像以 int8 载入 L1，每像素 32 字节。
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

# 或者每个 block 载入一幅 YUV400 图像的 16 行：裁剪起点为运行期值。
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

# 配置也可以是运行期的，与 SetAippFunctions 的入参一致：
# 这里的 mean_y（Int32）和 scale_y（Float32）是 kernel 参数。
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
