# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime operator metadata reported to the profiling tool.

Bind tensor directions and ACL dtype codes to the compiled signature and
argument trees. Only physical shapes and layouts depend on the launch values.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import inspect
from itertools import chain, repeat
from typing import Any, Mapping, Sequence

from ..utils import _env_truthy
from .argument_binding import RuntimeArgumentTree, RuntimeLeafBinding

# Global static env status, read once per process.
# The native callback still controls L0/L1 at launch.
PROF_INFO_ENABLED = _env_truthy("CATLASS_PYTHON_PROF_INFO", default="0")

_TASK_TYPES: dict[str, int] = {
    "aiv": 1,
    "aic": 2,
    "mix": 3,
}
_DEFAULT_DIRECTION = 0
_WORKSPACE_DIRECTION = 3
_TensorMetadata = tuple[int, int, tuple[int, ...], str]

# aclDataType values from acl/acl_base_rt.h. Keep offline compilation independent of PyACL.
_ACL_DT_UNDEFINED = -1
_ACL_DTYPE_CODES = {
    "f32": 0,
    "f16": 1,
    "i8": 2,
    "i32": 3,
    "u8": 4,
    "ui8": 4,
    "i16": 6,
    "u16": 7,
    "ui16": 7,
    "u32": 8,
    "ui32": 8,
    "i64": 9,
    "u64": 10,
    "ui64": 10,
    "f64": 11,
    "i1": 12,
    "bool": 12,
    "bf16": 27,
    "i4": 29,
    "i4x2": 29,
    "hif8": 34,
    "f8e5m2": 35,
    "f8e4m3fn": 36,
    "f8e8m0": 37,
    "f4e2m1": 40,
    "f4e2m1x2": 40,
    "f4e1m2": 41,
    "f4e1m2x2": 41,
    "complex<f16>": 33,
    "complex<f32>": 16,
}


def _dtype_code(token: str) -> int:
    return _ACL_DTYPE_CODES.get(token.strip().lower().removeprefix("!tla."), _ACL_DT_UNDEFINED)


def _binding_dtype(binding: RuntimeLeafBinding) -> int:
    if binding.kind not in ("pointer", "dynamic_gm"):
        return _ACL_DT_UNDEFINED
    from ... import _tla_type_bridge as bridge
    from ..._mlir import ir as mlir_ir

    ty = binding.mlir_type
    if not isinstance(ty, mlir_ir.Type):
        return _ACL_DT_UNDEFINED
    if bridge.type_is_tensor(ty):
        ty = bridge.tensor_ptr_type_get(ty)
    if not bridge.type_is_ptr(ty):
        return _ACL_DT_UNDEFINED
    return _dtype_code(str(bridge.ptr_pointee_type_get(ty.context, ty)))


# MLIR types compare by identity across contexts. Keep only their textual
# representation, grouped by argument and ordered like flatten_runtime_leaves.
DtypeKey = tuple[tuple[tuple[str, str | None], ...] | None, ...]


def dtype_key(trees: Sequence[RuntimeArgumentTree | None] | None) -> DtypeKey:
    if not trees:
        return ()
    from ..._mlir import ir as mlir_ir

    return tuple(
        None
        if tree is None
        else tuple(
            (binding.kind, str(binding.mlir_type) if isinstance(binding.mlir_type, mlir_ir.Type) else None)
            for binding in tree.bindings
        )
        for tree in trees
    )


def _prefetch_dtypes(trees: Sequence[RuntimeArgumentTree | None] | None) -> tuple[int, ...]:
    # Match flatten_runtime_leaves, including scalar and workspace slots. A
    # legacy argument without a tree represents a single untyped value.
    codes = []
    for tree in trees or ():
        if tree is None:
            codes.append(_ACL_DT_UNDEFINED)
        else:
            codes.extend(_binding_dtype(binding) for binding in tree.bindings)
    return tuple(codes)


@dataclass(frozen=True)
class ProfilingSpec:
    """Compile-time profiling parameters bound to one compiled kernel."""

    task_type: int
    mix_ratio: int
    kernel_name: str
    directions: tuple[int, ...] = ()
    dtype_lists: tuple[int, ...] = ()
    profiling_tensors: Any | None = None

    @classmethod
    def for_kernel(
        cls,
        *,
        entrypoint: str,
        kernel_mode: str,
        signature: inspect.Signature | None,
        argument_trees: Sequence[RuntimeArgumentTree | None] | None = None,
        annotation_globals: Mapping[str, Any] | None = None,
        mix_ratio: int = 1,
        cached_spec: ProfilingSpec | None = None,
    ) -> ProfilingSpec | None:
        """Accept a cached spec only from a module with a matching dtype key."""
        if signature is None:
            return None
        from ...tla.tensor_direction import _extract_param_directions

        task_type = _TASK_TYPES.get(kernel_mode.strip().lower(), 2)
        directions = _extract_param_directions(signature, annotation_globals or {}, argument_trees)
        if (
            cached_spec is not None
            and cached_spec.directions == directions
            and cached_spec.task_type == task_type
            and cached_spec.mix_ratio == mix_ratio
            and cached_spec.kernel_name == entrypoint
            and cached_spec.profiling_tensors is None
        ):
            return cached_spec
        return cls(
            task_type=task_type,
            mix_ratio=int(mix_ratio),
            kernel_name=entrypoint,
            directions=directions,
            dtype_lists=cached_spec.dtype_lists if cached_spec is not None else _prefetch_dtypes(argument_trees),
        )


@lru_cache(maxsize=1)
def _bridge() -> Any | None:
    """Load the optional profiler and initialize its switch callback once."""
    if not PROF_INFO_ENABLED:
        return None

    try:
        from ... import _tla_op_profiling

        return _tla_op_profiling if _tla_op_profiling.initialize_op_profiler() else None
    except (ImportError, OSError):
        return None


def profiling_level() -> int:
    """Return 1 for L1, 0 for L0, or -1 when profiling is inactive."""
    bridge = _bridge()
    if bridge is None:
        return -1
    return bridge.profile_level()


def _tensor_metadata(value: Any, direction: int, dtype_code: int) -> _TensorMetadata | None:
    from ...types import _flatten_int_leaves_tree

    if dtype_code == _ACL_DT_UNDEFINED:
        # ABI-only launches and untyped pointers may have no element type.
        dtype = getattr(value, "dtype", None)
        token = dtype if isinstance(dtype, str) else getattr(dtype, "dtype", None)
        if not isinstance(token, str):
            return None
        dtype_code = _dtype_code(token)
        if dtype_code == _ACL_DT_UNDEFINED:
            return None
    shape = getattr(value, "_flat_shape", None)
    if shape is None:
        try:
            shape = tuple(_flatten_int_leaves_tree(getattr(value, "shape", None)))
        except (TypeError, ValueError):
            return None
    if not shape:
        return None
    return direction, dtype_code, shape, getattr(value, "layout_tag", None) or ""


def collect_runtime_tensors(
    execution_args: Any,
    launch_args: Sequence[Any],
    directions: Sequence[int],
    dtype_lists: tuple[int, ...] = (),
    *,
    rectified: bool = False,
) -> list[_TensorMetadata]:
    """Collect metadata in ABI leaf order, reusing the binds and leaves on launch."""
    trees = execution_args.argument_trees
    if trees is None:
        bindings = repeat(None, len(launch_args))
    else:
        if not rectified:
            launch_args = execution_args.get_rectified_args(launch_args)
        bindings = chain.from_iterable(tree.bindings if tree is not None else (None,) for tree in trees)

    metadata: list[_TensorMetadata] = []
    for slot, (value, binding) in enumerate(zip(launch_args, bindings, strict=True)):
        if binding is not None and binding.kind not in ("pointer", "dynamic_gm"):
            continue
        direction = directions[slot] if slot < len(directions) else _DEFAULT_DIRECTION
        if direction == _WORKSPACE_DIRECTION:
            continue
        code = dtype_lists[slot] if slot < len(dtype_lists) else _ACL_DT_UNDEFINED
        item = _tensor_metadata(value, direction, code)
        if item is not None:
            metadata.append(item)
    return metadata


def profiler_time() -> int:
    """Return the current profiling cycle when collection is active, else zero."""
    bridge = _bridge()
    return bridge.profiler_time() if bridge is not None else 0


def report_profile(
    profiling: ProfilingSpec,
    *,
    block_num: int,
    begin: int,
    end: int,
) -> None:
    if begin == 0 or end == 0 or profiling is None:
        return
    bridge = _bridge()
    if bridge is None:
        return
    block_num = int(block_num)
    if profiling.task_type == _TASK_TYPES["mix"]:
        block_dim = (int(profiling.mix_ratio) << 16) + block_num
    else:
        block_dim = block_num
    # Collection can stop or switch to L0 while the kernel is being submitted.
    tensors = profiling.profiling_tensors if bridge.profile_level() == 1 else None
    tensors = tensors() if callable(tensors) else tensors
    bridge.report_profile(
        int(profiling.task_type),
        block_dim,
        profiling.kernel_name,
        int(begin),
        int(end),
        tensors if tensors is not None else [],
    )


__all__ = [
    "ProfilingSpec",
    "collect_runtime_tensors",
    "profiler_time",
    "profiling_level",
    "report_profile",
]
