# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Kernel tensor direction annotations and runtime signature binding.

Kernel parameters mark their profiling direction by annotating the tensor type::

    def kernel(
        gm_a: tla.Tensor[tla.Input],
        gm_d: tla.Tensor[tla.Output],
        gm_wks: tla.Tensor[tla.Workspace],
    ):
        ...

Directions are captured from the function's annotations so the compiler can keep
them aligned with the kernel signature without a separate registration step.
"""

from __future__ import annotations

import ast
from collections import ChainMap
from collections.abc import Sequence
import enum
import inspect
from typing import Any, ForwardRef, Mapping, get_args, get_origin


class TlaTensorDirection(enum.Enum):
    INPUT = 0
    OUTPUT = 1
    INOUT = 2
    WORKSPACE = 3


Input = TlaTensorDirection.INPUT
Output = TlaTensorDirection.OUTPUT
InOut = TlaTensorDirection.INOUT
Workspace = TlaTensorDirection.WORKSPACE


def _lookup(node: ast.expr, namespace: Mapping[str, Any]) -> Any:
    """Resolve names and qualified aliases without executing annotation code."""
    if isinstance(node, ast.Name):
        return namespace.get(node.id)
    if isinstance(node, ast.Attribute):
        owner = _lookup(node.value, namespace)
        return getattr(owner, "__dict__", {}).get(node.attr)
    return None


def _annotation_value(annotation: Any, namespace: Mapping[str, Any]) -> Any:
    """Keep postponed subscripts as AST nodes so nested annotations are parsed once."""
    if isinstance(annotation, ForwardRef):
        annotation = annotation.__forward_arg__
    while isinstance(annotation, str) or isinstance(annotation, ast.Constant):
        if isinstance(annotation, ast.Constant):
            annotation = annotation.value
            continue
        try:
            annotation = ast.parse(annotation, mode="eval").body
        except SyntaxError:
            return None
    if isinstance(annotation, (ast.Name, ast.Attribute)):
        return _lookup(annotation, namespace)
    return annotation


def _subscript_args(node: ast.Subscript) -> Sequence[ast.expr]:
    return node.slice.elts if isinstance(node.slice, ast.Tuple) else (node.slice,)


def _resolve_tensor_direction(annotation: Any, namespace: Mapping[str, Any]) -> TlaTensorDirection:
    from .typing import Tensor, TensorDirectionAnnotation, TypedTensor

    annotation = _annotation_value(annotation, namespace)
    if isinstance(annotation, (TensorDirectionAnnotation, TypedTensor)):
        return annotation.direction or Input
    if isinstance(annotation, ast.Subscript) and _lookup(annotation.value, namespace) is Tensor:
        # Only direct Tensor[...] arguments can specify a direction. The dtype
        # and shape may still refer to unavailable local names.
        for arg in _subscript_args(annotation):
            direction = _lookup(arg, namespace)
            if isinstance(direction, TlaTensorDirection):
                return direction
    return Input


def _sequence_child_annotations(annotation: Any, namespace: Mapping[str, Any], count: int) -> Sequence[Any]:
    annotation = _annotation_value(annotation, namespace)
    if isinstance(annotation, ast.Subscript):
        container = _lookup(annotation.value, namespace)
        origin = get_origin(container) or container
        args = _subscript_args(annotation)
    else:
        origin = get_origin(annotation)
        args = get_args(annotation)
    if (origin is list or origin is Sequence) and len(args) == 1:
        return (args[0],) * count
    if origin is tuple:
        if len(args) == 2 and _annotation_value(args[1], namespace) is Ellipsis:
            return (args[0],) * count
        return args
    return ()


def _collect_tree_directions(
    treedef: Any,
    annotation: Any,
    namespace: Mapping[str, Any],
    directions: list[int],
) -> None:
    from ..base_dsl.utils.tree_utils import Leaf

    if isinstance(treedef, Leaf):
        if treedef.is_runtime:
            directions.append(_resolve_tensor_direction(annotation, namespace).value)
        return
    metadata = treedef.node_metadata
    children = treedef.child_treedefs
    if metadata.fields:
        # Dataclasses and NamedTuples share the field order and annotation
        # cache used when the argument tree classified constexpr fields.
        from ..base_dsl.runtime.jit_arg_adapters import _resolved_field_annotations

        fields = _resolved_field_annotations(metadata.python_type)
        for name, child in zip(metadata.fields, children, strict=True):
            _collect_tree_directions(child, fields.get(name), namespace, directions)
    else:
        args = _sequence_child_annotations(annotation, namespace, len(children))
        for index, child in enumerate(children):
            _collect_tree_directions(child, args[index] if index < len(args) else None, namespace, directions)


def _extract_param_directions(
    signature: inspect.Signature,
    namespace: Mapping[str, Any],
    argument_trees: Sequence[Any | None] | None = None,
) -> tuple[int, ...]:
    """Read ABI slot directions, recursively traversing argument trees when available."""
    from .. import tla

    # A postponed annotation may use names imported in an enclosing local scope.
    # Explicit bindings in the kernel globals take precedence over TLA spellings.
    namespace = ChainMap(namespace, {"tla": tla, "list": list, "tuple": tuple}, vars(tla))
    params = [
        param
        for param in signature.parameters.values()
        if param.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    ]
    if argument_trees is None or len(argument_trees) != len(params):
        return tuple(_resolve_tensor_direction(param.annotation, namespace).value for param in params)
    directions: list[int] = []
    for param, tree in zip(params, argument_trees, strict=True):
        if tree is None:
            directions.append(_resolve_tensor_direction(param.annotation, namespace).value)
        else:
            _collect_tree_directions(tree.treedef, param.annotation, namespace, directions)
    return tuple(directions)


__all__ = ["InOut", "Input", "Output", "Workspace", "TlaTensorDirection"]
