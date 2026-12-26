# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Device views of directly accessible symmetric memory."""

from __future__ import annotations

from catlass import core_api as _core
from catlass import tla
from catlass._mlir import ir
from catlass._mlir.dialects import tla as _tla
from catlass.base_dsl.op import dsl_user_op
from catlass.base_dsl.typing import Pointer
from catlass.core_api import IndexLike, IndexTree
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.tensor import _dynamic_metadata_values
from catlass.tla.typing import Tensor
from catlass.types import TlaIndexTreeType, TlaLayoutDescriptor

from ._comm import _create_dist_op, _pe_operand, _require_scalar_region

__all__ = ["get_peer_tensor"]


def _shmem_ptr(ptr: Pointer, pe: ir.Value, *, loc: ir.Location | None) -> Pointer:
    """Translate a symmetric storage base while preserving its pointer type."""
    base = _core._as_value(ptr)
    op = _create_dist_op("tla_dist.shmem_ptr", operands=[base, pe], results=[base.type], loc=loc)
    remote = _core._Pointer(op.results[0])
    _core._register_pointer_alignment_source(remote.value, base)
    return remote


def _peer_layout(tensor: Tensor, layout: TlaLayoutDescriptor, *, loc: ir.Location | None) -> _core._Layout:
    """Reuse the source layout's static leaves and supply only its dynamic operands."""

    def pack(metadata: IndexTree, tree: TlaIndexTreeType) -> _core._Shape | _core._Stride:
        values = _dynamic_metadata_values(tree.tree, metadata)
        operands = [_core._as_index_value(value) for value in values]
        if tree.kind == "stride":
            # Existing layouts can contain fixed unit strides and MX scale broadcast strides.
            stride = _tla.make_stride(tree.to_mlir_type(), operands, loc=loc)
            return _core._Stride(stride_value=stride, components=tree.metadata(values))
        shape = _tla.make_shape(tree.to_mlir_type(), operands, loc=loc)
        return _core._Shape(shape_value=shape, components=tree.metadata(values))

    return tla.make_layout(
        pack(tensor.shape, layout.shape),
        pack(tensor.stride, layout.stride),
        origin_shape=pack(tensor.origin_shape, layout.origin_shape) if layout.origin_shape is not None else None,
        layoutTag=_core._LayoutTag(layout.layout_tag),
        loc=loc,
    )


@dsl_user_op
def get_peer_tensor(tensor: Tensor, pe: IndexLike, *, loc: ir.Location | None = None) -> Tensor:
    """Return a borrowed view of a symmetric GM tensor on PE pe.

    Call in the scalar body of tla.vector(). Pass a local symmetric tensor
    or a tile of it. Ensure pe is in range and directly accessible, and keep
    the allocation alive until all accesses complete. The view preserves the
    layout and coordinates. It performs no transfer or synchronization.
    Use ordinary GM operations on the result. A rank-based transfer would
    translate its remote operand a second time.

    The view follows the dtype and stride rules of tla.make_tensor.
    Dynamic GM extents, strides and accumulated element coordinates
    must fit in a signed 32-bit integer.

    A tensor selected by a runtime conditional has no single storage base
    for this operation. Map each input inside its branch, for example
    ``peer = get_peer_tensor(a, pe) if phase == 0 else get_peer_tensor(b, pe)``.
    """
    name = "tla_dist.get_peer_tensor"
    _require_scalar_region(name)
    _core._require_category(name, "tensor", tensor, "tensor", 0)
    source = _core._as_value(tensor)
    desc = _core._tla_tensor_type_for_mlir_value(source)
    if desc.addrspace.lower() != "gm":
        raise TlaLoweringError(f"{name} requires a symmetric GM tensor")
    if not isinstance(source.owner, ir.Block) and source.owner.name == "scf.if":
        raise TlaLoweringError(
            f"{name} cannot map a tensor selected at runtime. Call {name} inside each branch of the conditional."
        )

    # Translate the storage base and carry the accumulated coordinate separately
    # so consumers apply the view offset exactly once.
    remote_ptr = _shmem_ptr(tensor.ptr, _pe_operand(name, pe, loc), loc=loc)
    layout = _peer_layout(tensor, desc.layout, loc=loc)
    coord = tla.make_coord(*_core._tensor_metadata_field(source, "coord"), loc=loc)
    return tla.make_tensor(remote_ptr, layout, coord, loc=loc)
