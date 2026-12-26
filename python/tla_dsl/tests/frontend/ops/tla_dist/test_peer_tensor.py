# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device peer views preserve GM geometry and use the internal shmem_ptr."""

import pytest

from catlass import compiler_bridge, tla, tla_dist
from catlass.base_dsl import BaseDSL
from catlass.execution_lowering import TlaLoweringError
from catlass.runtime import TlaCoreAPIError
from catlass.tla_dist import _pipeline


@tla.kernel
def _write(x: tla.Tensor, pe: tla.Int32, subview: tla.Constexpr):
    with tla.vector():
        if tla.const_expr(subview == "get_tile"):
            src = tla.get_tile(x, tla.make_coord(1, 3), tla.make_shape(1, 1))
        elif tla.const_expr(subview == "tile_view"):
            src = tla.tile_view(x, tla.make_shape(1, 1), tla.make_coord(1, 3))
        elif tla.const_expr(subview == "tile_peer_tile"):
            src = tla.tile_view(x, tla.make_shape(1, 2), tla.make_coord(1, 1))
        else:
            src = x
        peer = tla_dist.get_peer_tensor(src, pe)
        if tla.const_expr(subview == "tile_peer_tile"):
            # Apply both element offsets once to the remote base: (1, 2) + (0, 1).
            peer = tla.tile_view(peer, tla.make_shape(1, 1), tla.make_coord(0, 1))
        tla.arch.store_bypass_dcache(peer.ptr, tla.Int32(6))
        tla.arch.store_bypass_dcache(peer.ptr_with_coord, tla.Int32(7))


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("subview", [None, "tile_view", "get_tile", "tile_peer_tile"])
@pytest.mark.parametrize(
    "layout, stride", [(tla.arch.RowMajor, (40, 1)), (tla.arch.RowMajor, (80, 1)), (tla.arch.ColumnMajor, (1, 8))]
)
def test_peer_lowering(dynamic, subview, layout, stride):
    view = tla.make_fake_tensor(tla.Int32, (8, 40), stride, layout_tag=layout)
    if dynamic:
        view.mark_layout_dynamic()
    args = (view, tla.Int32(1), subview)
    lowered = BaseDSL()._lower(_write.fn, kind=_write.kind, type_args=args)
    text = lowered.asm(generic=True)
    assert text.count('"tla_dist.shmem_ptr"') == 1
    assert '"tla.make_tensor"' in text
    result = compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=_pipeline.extension)
    ir = result.lowered_mlir
    assert ir.count("call @shmem_ptr_addr(") == 1
    assert "dist_simt_ptr" not in ir
    lines = ir.splitlines()
    base = next(line.split()[0] for line in lines if "call @shmem_ptr_addr(" in line)
    address = base
    if subview:
        add = next(line for line in lines if f"llvm.add {base}, " in line)
        if dynamic:
            # A 1x1 tile still needs the parent pitch, even on a padded matrix.
            assert "memref.extract_strided_metadata" in ir
            assert "llvm.mul" in ir
        else:
            byte_offset = (stride[0] + 3 * stride[1]) * 4
            offset = next(line.split()[0] for line in lines if f"llvm.mlir.constant({byte_offset} : i64)" in line)
            assert f", {offset} :" in add
        address = add.split()[0]
    stores = [line for line in lines if "call @_mlir_ciface_tla_store_bypass_dcache_i32(" in line]
    assert len(stores) == 2
    assert f"({base}," in stores[0]
    assert f"({address}," in stores[1]


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("runtime_width", [False, True])
def test_peer_preserves_tile_metadata(dynamic, runtime_width):
    @tla.kernel
    def view(x: tla.Tensor, width: tla.Int32):
        with tla.vector():
            cols = width if tla.const_expr(runtime_width) else 16
            tile = tla.tile_view(x, tla.make_shape(3, cols), tla.make_coord(2, 2))
            peer = tla_dist.get_peer_tensor(tile, 1)
            tla.arch.store_bypass_dcache(peer.ptr_with_coord, tla.Int32(7))

    x = tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1))
    if dynamic:
        x.mark_layout_dynamic()
    lowered = BaseDSL()._lower(view.fn, kind=view.kind, type_args=(x, tla.Int32(16)))
    kernel = lowered.module.body.operations[0]
    vector = next(op for op in kernel.regions[0].blocks[0].operations if op.operation.name == "tla.vector")
    ops = {op.operation.name: op for op in vector.regions[0].blocks[0].operations}
    tile = ops["tla.tile_view"].results[0]
    peer = ops["tla.make_tensor"]
    assert peer.operands[0].value == ops["tla_dist.shmem_ptr"].results[0].value
    assert peer.results[0].type == tile.type
    if runtime_width:
        # The dynamic column count must be the width argument, not the
        # constant row count from the first dimension.
        shape = ops["tla.make_layout"].operands[0]
        assert str(shape.type) == "!tla.shape<3,?>"
        width_index = shape.owner.operands[0]
        assert width_index.owner.name == "arith.index_cast"
        assert width_index.owner.operands[0] == kernel.regions[0].blocks[0].arguments[-1]
    elif not dynamic:
        # The 3x16 tile starts at (6, 32), so only 2x8 elements are valid.
        assert "!tla.shape<2,8>" in str(tile.type)
        assert "!tla.coord<6,32>" in str(tile.type)
    lowered.module.operation.verify()


@pytest.mark.parametrize("op", ["atomic_cas", "load", "store"])
@pytest.mark.parametrize("remote", [False, True], ids=["local", "peer"])
@pytest.mark.parametrize("offset", [0, 1], ids=["misaligned", "realigned"])
def test_scalar_alignment_across_peer_mapping(op, remote, offset):
    @tla.kernel
    def access(x: tla.Tensor, off: tla.Constexpr):
        with tla.vector():
            layout = tla.make_layout(tla.make_shape(4), tla.make_stride(1))
            view = tla.make_tensor(x.ptr + 1, layout)
            target = tla_dist.get_peer_tensor(view, 1) if tla.const_expr(remote) else view
            ptr = tla.recast_ptr(target.ptr + off, dtype=tla.UInt64)
            if tla.const_expr(op == "atomic_cas"):
                tla.arch.atomic_cas(ptr, 0, 1)
            elif tla.const_expr(op == "load"):
                tla.arch.load_bypass_dcache(ptr)
            else:
                tla.arch.store_bypass_dcache(ptr, 7)

    # Each UInt32 step adds four bytes. The second step restores UInt64 alignment.
    x = tla.make_fake_tensor(tla.UInt32, (8,), (1,), assumed_align=8, layout_tag=tla.arch.RowMajor)
    if offset == 0:
        error = "ptr must be 8-byte aligned for u64" if op == "atomic_cas" else "ptr must be naturally aligned"
        with pytest.raises(TlaCoreAPIError, match=error):
            access.dump_mlir(type_args=(x, offset))
    else:
        access.dump_mlir(type_args=(x, offset))


@pytest.mark.parametrize("dtype", [tla.Int64, tla.UInt64, tla.Float64])
def test_peer_preserves_row_major_64bit_tensor(dtype):
    @tla.kernel
    def write(x: tla.Tensor):
        with tla.vector():
            peer = tla_dist.get_peer_tensor(x, 1)
            word = tla.recast_ptr(peer.ptr, dtype=tla.Int32)
            tla.arch.store_bypass_dcache(word, tla.Int32(7))

    x = tla.make_fake_tensor(dtype, (8, 40), (40, 1), layout_tag=tla.arch.RowMajor)
    lowered = BaseDSL()._lower(write.fn, kind=write.kind, type_args=(x,))
    result = compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=_pipeline.extension)
    assert result.lowered_mlir.count("call @shmem_ptr_addr(") == 1


def test_peer_preserves_packed_tile_shape():
    @tla.kernel
    def view(x: tla.Tensor, width: tla.Int32):
        with tla.vector():
            tile = tla.tile_view(x, tla.make_shape(16, width), tla.make_coord(1, 0))
            peer = tla_dist.get_peer_tensor(tile, 1)
            tla.arch.store_bypass_dcache(peer.ptr, tla.Int32(7))

    x = tla.make_fake_tensor(tla.Int32, ((16, 2), (8, 4)), ((8, 128), (1, 256)), layout_tag=tla.arch.zN)
    lowered = BaseDSL()._lower(view.fn, kind=view.kind, type_args=(x.mark_layout_dynamic(), tla.Int32(16)))
    peer = next(line for line in lowered.asm(generic=True).splitlines() if '"tla.make_tensor"' in line)
    assert "!tla.shape<(16,1),(8,?)>" in peer
    assert "!tla.coord<16,0>" in peer
    compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=_pipeline.extension)


def test_peer_preserves_mx_scale_broadcast_stride():
    @tla.kernel
    def view(x: tla.Tensor):
        with tla.vector():
            peer = tla_dist.get_peer_tensor(x, 1)
            word = tla.recast_ptr(peer.ptr, dtype=tla.Int32)
            tla.arch.store_bypass_dcache(word, tla.Int32(7))

    x = tla.make_fake_tensor(
        tla.Float8E8M0,
        ((1, 32), (2, 2)),
        ((0, 4), (1, 2)),
        origin_shape=(32, 3),
        layout_tag=tla.arch.RowMajorMxScaleA,
        assumed_align=4,
    ).mark_layout_dynamic()
    lowered = BaseDSL()._lower(view.fn, kind=view.kind, type_args=(x,))
    peer = next(line for line in lowered.asm(generic=True).splitlines() if '"tla.make_tensor"' in line)
    assert "!tla.stride<(0,?),(1,2)>" in peer
    compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=_pipeline.extension)


def test_peer_copy_crops_dynamic_extent():
    @tla.kernel
    def read(x: tla.Tensor):
        ptr = tla.allocate(48, tla.Int32, tla.AddressSpace.ub, 32)
        ub = tla.make_tensor(
            ptr, tla.make_layout(tla.make_shape(3, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor)
        )
        with tla.vector():
            tile = tla.tile_view(x, tla.make_shape(3, 16), tla.make_coord(2, 2))
            tla.copy(ub, tla_dist.get_peer_tensor(tile, 1))

    x = tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1)).mark_layout_dynamic()
    lowered = BaseDSL()._lower(read.fn, kind=read.kind, type_args=(x,))
    result = compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=_pipeline.extension)
    # Both the row and column extents are cropped at the source boundary.
    assert result.lowered_mlir.count("llvm.intr.smin") == 2


def test_simt_captures_tile_of_peer_tensor(isolated_compile_cache):
    @tla.kernel
    def read(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            peer = tla_dist.get_peer_tensor(src, 1)
            word = tla.tile_view(peer, tla.make_shape(1, 1), tla.make_coord(1, 3))
            with tla.vec.func(mode="simt", thread_block_dim=1):
                dst[0, 0] = word[0, 0]

    src = tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1)).mark_layout_dynamic()
    dst = tla.make_fake_tensor(tla.Int32, (1, 1), (1, 1))
    compiled = tla.compile(read, dst, src)
    assert compiled.kernel_binary_path.read_bytes().startswith(b"\x7fELF")
    assert compiled.artifacts.LLVM.count("call @shmem_ptr_addr(") == 1


def test_reuse_peer_layout_on_local_storage():
    @tla.kernel
    def write(x: tla.Tensor, y: tla.Tensor):
        with tla.vector():
            tile = tla.tile_view(x, tla.make_shape(1, 1), tla.make_coord(1, 3))
            peer = tla_dist.get_peer_tensor(tile, 1)
            layout = tla.make_layout(tla.make_shape(*peer.shape), tla.make_stride(*peer.stride))
            local = tla.make_tensor(y.ptr, layout)
            other = tla_dist.get_peer_tensor(local, 1)
            tla.arch.store_bypass_dcache(other.ptr_with_coord, tla.Int32(7))

    x, y = (tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1)).mark_layout_dynamic() for _ in range(2))
    lowered = BaseDSL()._lower(write.fn, kind=write.kind, type_args=(x, y))
    lowered.module.operation.verify()
    result = compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=_pipeline.extension)
    assert result.lowered_mlir.count("call @shmem_ptr_addr(") == 2


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize(
    "subview", [None, "tile_view", "get_tile", "nested", "ptr_with_coord", "ptr_add", "recast", "add_recast"]
)
def test_verify_remapping_peer_view(dynamic, subview):
    @tla.kernel
    def remap(x: tla.Tensor):
        with tla.vector():
            peer = tla_dist.get_peer_tensor(x, 1)
            if tla.const_expr(subview == "tile_view"):
                peer = tla.tile_view(peer, tla.make_shape(1, 1), tla.make_coord(1, 3))
            elif tla.const_expr(subview == "get_tile"):
                peer = tla.get_tile(peer, tla.make_coord(1, 3), tla.make_shape(1, 1))
            elif tla.const_expr(subview == "nested"):
                outer = tla.tile_view(peer, tla.make_shape(4, 8), tla.make_coord(1, 1))
                inner = tla.get_tile(outer, tla.make_coord(1, 3), tla.make_shape(2, 4))
                peer = tla.tile_view(inner, tla.make_shape(1, 1), tla.make_coord(1, 1))
            elif tla.const_expr(subview is not None):
                layout = tla.make_layout(tla.make_shape(1, 1), tla.make_stride(1, 1), layoutTag=tla.arch.RowMajor)
                if tla.const_expr(subview == "ptr_with_coord"):
                    ptr = peer.ptr_with_coord
                elif tla.const_expr(subview == "ptr_add"):
                    ptr = peer.ptr + 1
                elif tla.const_expr(subview == "recast"):
                    ptr = tla.recast_ptr(peer.ptr, dtype=tla.Float32)
                else:
                    ptr = tla.recast_ptr(peer.ptr + 1, dtype=tla.Float32)
                peer = tla.make_tensor(ptr, layout)
            tla_dist.get_peer_tensor(peer, 0)

    view = tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1))
    if dynamic:
        view.mark_layout_dynamic()
    lowered = BaseDSL()._lower(remap.fn, kind=remap.kind, type_args=(view,))
    lowered.module.operation.verify()
    assert lowered.asm(generic=True).count('"tla_dist.shmem_ptr"') == 2


@pytest.mark.parametrize("op", ["p", "g", "get_nbi", "put_nbi"])
@pytest.mark.parametrize("simt", [False, True])
def test_verify_mapped_rma_operand(op, simt):
    @tla.kernel
    def transfer(x: tla.Tensor, ub: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            peer = tla_dist.get_peer_tensor(x, pe)
            word = tla.tile_view(peer, tla.make_shape(1, 1), tla.make_coord(1, 2))
            if tla.const_expr(simt):
                with tla.vec.func(mode="simt", thread_block_dim=1):
                    if tla.const_expr(op == "p"):
                        tla_dist.p(word, 7, pe)
                    elif tla.const_expr(op == "g"):
                        tla_dist.g(word, pe)
                    elif tla.const_expr(op == "get_nbi"):
                        tla_dist.get_nbi(x, peer, pe)
                    else:
                        tla_dist.put_nbi(peer, x, pe)
            elif tla.const_expr(op == "p"):
                tla_dist.p(word, 7, pe)
            elif tla.const_expr(op == "g"):
                tla_dist.g(word, pe)
            elif tla.const_expr(op == "get_nbi"):
                tla_dist.get_nbi(ub, peer, pe, tla_dist.params.MTERemoteCopyParams())
            else:
                tla_dist.put_nbi(peer, ub, pe, tla_dist.params.MTERemoteCopyParams())

    x = tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1))
    ub = tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1), addrspace=tla.AddressSpace.ub)
    lowered = BaseDSL()._lower(transfer.fn, kind=transfer.kind, type_args=(x, ub, tla.Int32(1)))
    lowered.module.operation.verify()
    mnemonic = f"simt_{op}" if simt else op
    assert f'"tla_dist.{mnemonic}"' in lowered.asm(generic=True)


@pytest.mark.parametrize("loop", ["for", "while"])
def test_verify_mapped_address_through_control_flow(loop):
    @tla.kernel
    def write(x: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            peer = tla_dist.get_peer_tensor(x, pe)
            current = peer if pe == 0 else x
            if tla.const_expr(loop == "for"):
                for _ in tla.range(pe):
                    tla_dist.p(current, 7, pe)
                    current = peer
            else:
                i = tla.Int32(0)
                while i < pe:
                    current = peer
                    i = i + 1
            tla_dist.p(current, 7, pe)

    x = tla.make_fake_tensor(tla.Int32, (1, 1), (1, 1))
    lowered = BaseDSL()._lower(write.fn, kind=write.kind, type_args=(x, tla.Int32(1)))
    lowered.module.operation.verify()


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize("mapped_operand", ["src", "dst"])
def test_verify_mapped_warp_copy_operand(direction, mapped_operand):
    @tla.kernel
    def copy(x: tla.Tensor, y: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            peer = tla_dist.get_peer_tensor(x, pe)
            dst = peer if tla.const_expr(mapped_operand == "dst") else y
            src = peer if tla.const_expr(mapped_operand == "src") else y
            with tla.vec.func(mode="simt", thread_block_dim=32):
                if tla.const_expr(direction == "get"):
                    tla_dist.get_warp(dst, src, pe)
                else:
                    tla_dist.put_warp(dst, src, pe)

    x, y = (tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1)) for _ in range(2))
    BaseDSL()._lower(copy.fn, kind=copy.kind, type_args=(x, y, tla.Int32(1))).module.operation.verify()


@pytest.mark.parametrize("dynamic", [False, True])
def test_runtime_buffer_selection(dynamic):
    @tla.kernel
    def read(dst: tla.Tensor, a: tla.Tensor, b: tla.Tensor, phase: tla.Int32, pe: tla.Int32, inside: tla.Constexpr):
        with tla.vector():
            if tla.const_expr(inside):
                peer = tla_dist.get_peer_tensor(a, pe) if phase == 0 else tla_dist.get_peer_tensor(b, pe)
            else:
                src = a if phase == 0 else b
                peer = tla_dist.get_peer_tensor(src, pe)
            dst[0, 0] = peer[0, 0]

    dst = tla.make_fake_tensor(tla.Int32, (1, 1), (1, 1))
    a, b = (tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1)) for _ in range(2))
    if dynamic:
        a.mark_layout_dynamic()
        b.mark_layout_dynamic()
    args = (dst, a, b, tla.Int32(0), tla.Int32(1))
    with pytest.raises(TlaLoweringError, match="inside each branch"):
        read.dump_mlir(type_args=(*args, False))

    lowered = BaseDSL()._lower(read.fn, kind=read.kind, type_args=(*args, True))
    result = compiler_bridge.lower_tlair_module_to_mlir(lowered.module, pipeline_extension=_pipeline.extension)
    assert result.lowered_mlir.count("call @shmem_ptr_addr(") == 2


@pytest.mark.parametrize(
    "case, message",
    [
        ("outside", r"tla_dist\.get_peer_tensor must be nested inside tla\.vector"),
        ("simt", "scalar body"),
        ("negative", "non-negative int32"),
        ("overflow", "non-negative int32"),
        ("bool", "integer rank"),
        ("ub", "symmetric GM"),
    ],
)
def test_invalid_peer_view(case, message):
    @tla.kernel
    def invalid(view: tla.Tensor):
        if tla.const_expr(case == "outside"):
            tla_dist.get_peer_tensor(view, 1)
        else:
            with tla.vector():
                if tla.const_expr(case == "simt"):
                    with tla.vec.func(mode="simt", thread_block_dim=1):
                        tla_dist.get_peer_tensor(view, 1)
                elif tla.const_expr(case == "negative"):
                    tla_dist.get_peer_tensor(view, -1)
                elif tla.const_expr(case == "overflow"):
                    tla_dist.get_peer_tensor(view, 1 << 31)
                elif tla.const_expr(case == "bool"):
                    tla_dist.get_peer_tensor(view, True)
                else:
                    tla_dist.get_peer_tensor(view, 0)

    space = tla.AddressSpace.ub if case == "ub" else tla.AddressSpace.gm
    view = tla.make_fake_tensor(tla.Int32, (8, 40), (40, 1), addrspace=space)
    error = TlaCoreAPIError if case == "outside" else TlaLoweringError
    with pytest.raises(error, match=message) as exc:
        invalid.dump_mlir(type_args=(view,))
    assert "tla.tla_dist" not in str(exc.value)
