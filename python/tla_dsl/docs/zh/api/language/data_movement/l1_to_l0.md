---
nav_order: 33
---

# L1到L0A与L1到L0B数据搬运（tla.copy）

[语言参考](../index.md) | [API 速查](../../quick_reference.md)

[数据搬运](index.md)

API：`tla.copy`

## 函数原型

```python
tla.copy(dst: Tensor, src: Tensor, params: CopyParams | None = None, *, scale: Tensor | None = None, cache_policy: CachePolicy | None = None) -> None
```

公共说明和约束见 [tla.copy](index.md#tla-copy)。本页只写 **L1->L0** 相关说明。

## 功能说明

把已经在 L1 上的矩阵块送进 Cube 的 L0A 或 L0B，不附带共享指数。之后用 `tla.mmad` 消费这对 L0 tile。若这次 matmul 是 MX（`mmad_mx`），不要用本通路，改用 [同时带 scale](l1_to_l0_mx.md)。

## 参数

- `dst`（`Tensor`，必填）：`l0a` 或 `l0b`。
- `src`（`Tensor`，必填）：L1 tile，布局见本页「支持表」。
- `params`（省略）：这条通路不带附加选项。
- `scale`（仅关键字）：省略。带共享指数的装入写在 [L1->L0（MX scale）](l1_to_l0_mx.md)。
- `cache_policy`（仅关键字）：省略。两端都不是 GM。

## 约束

- 调用形式是 `tla.copy(dst, src)`，须省略 `params`、`scale` 与 `cache_policy`。
- 将完整的 [SmallC0 矩阵](gm_to_l1.md) 搬到 L0A 的连续 `zN` tile 或 L0B 的连续 `nZ` tile。两端逻辑形状和 dtype 保持一致，坐标为零。目的地址按 512 字节对齐，按每个分形 512 字节预留完整空间。搬运时对填充区补零。
- 每个 L0 操作数最多容纳 128 个分形（64 KiB）。可用空间为完整的 64 KiB 时，`zNSmallC0` 到 L0A 最多支持 2048 组。`nZSmallC0` 到 L0A 或 `zNSmallC0` 到 L0B 时，8、16、32 位数据分别最多支持 4096、2048、1024 组。扣除指针偏移后的剩余分配空间必须容纳补齐后的矩阵。
- `nZSmallC0` 只能搬到 L0A。打包的 FP4 仅支持从 `zNSmallC0` 搬到 L0A。`tla.mmad` 的 dtype 约束单独适用。

## 支持表

| `src_addr` | `src_layout` | `dst_addr` | `dst_layout` | `dtypes` |
|----------|------------|----------|------------|--------|
|`l1`|`zN`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`nZ`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zNSmallC0`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`,`f4e2m1`,`f4e1m2`|
|`l1`|`nZSmallC0`|`l0a`|`zN`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`|
|`l1`|`VectorLayout`|`l0a`|`VectorLayout`|`f32`,`f16`,`bf16`,`i8`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zN`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`nZ`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`u32`,`f8e4m3fn`,`f8e5m2`,`hif8`|
|`l1`|`zNSmallC0`|`l0b`|`nZ`|`f32`,`f16`,`bf16`,`i8`,`i1`,`hif8`,`i16`,`i32`,`u8`,`u16`,`u32`,`f8e4m3fn`,`f8e5m2`|

## 调用示例

L0A 的目的是 `zN`。源可以是同形状的 `zN`、`nZ`，或长度 32 的 `VectorLayout`。三个可选参数都省略。

```python
with tla.cube():
    # Float16，两端都是zN
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l0_a = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l0_a, l1_zn)

    # Float16，nZ -> zN
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l0_a_from_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    tla.copy(l0_a_from_nz, l1_nz)

    # Float16，两端都是一维向量
    l1_vec = tla.make_tensor(
        tla.allocate(32, tla.Float16, tla.AddressSpace.l1, 32),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    l0_a_vec = tla.make_tensor(
        tla.allocate(32, tla.Float16, tla.AddressSpace.l0a, 512),
        tla.make_layout(
            tla.make_shape(32),
            tla.make_stride(1),
            layoutTag=tla.arch.VectorLayout,
        ),
    )
    tla.copy(l0_a_vec, l1_vec)
```

L0B 的目的是 `nZ`。源是同形状的 `zN` 或 `nZ`。

```python
with tla.cube():
    # Float16，zN -> nZ
    l1_zn = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.zN),
    )
    l0_b = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0b, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l0_b, l1_zn)

    # Float16，两端都是nZ
    l1_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l1, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    l0_b_from_nz = tla.make_tensor(
        tla.allocate(16 * 32, tla.Float16, tla.AddressSpace.l0b, 512),
        tla.make_layout_with_tag((16, 32), tla.Float16, tla.arch.nZ),
    )
    tla.copy(l0_b_from_nz, l1_nz)
```

---

[数据搬运](index.md)
