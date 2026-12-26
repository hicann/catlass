# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Parameters for remote copies, signals and collectives."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

from catlass import runtime as _runtime
from catlass import tla
from catlass._mlir import ir
from catlass.base_dsl.op import dsl_user_op
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError
from catlass.tla.typing import Tensor


@dataclass
class SignalParams:
    """Supply a 32-byte aligned UB view and a pipeline event ID (0..7).

    Reserve at least 32 bytes for direct ADD and 128 bytes for SET, which can use RDMA.
    """

    ub_workspace: Tensor
    event_id: int


@dataclass
class SyncParams:
    """Collective transport and per-AIV scratch resources.

    For auto and rdma, supply a 32-byte aligned UB view of at least 128 bytes
    and a pipeline event ID (0..7). For mte, omit both and use sync or sync_all.
    """

    transport: str = "auto"
    ub_workspace: Tensor | None = None
    event_id: int | None = None


class RemoteCopyParams:
    """Base type for the transport-specific get_nbi and put_nbi parameters."""


@dataclass
class MTERemoteCopyParams(RemoteCopyParams):
    """MTE tile options.

    GM-to-GM copies need a same-dtype UB workspace (each row padded to 32
    bytes) and an MTE2-to-MTE3 event ID in [0, 7]. Omit both for direct UB
    transfers. Align UB rows to 32 bytes unless using compact UB-to-GM writes.
    Atomic ADD requires FP32 and a GM destination and cannot be combined with compact.
    """

    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    compact: bool = False
    ub_workspace: Tensor | None = None
    event_id: int | None = None


class Action(Enum):
    """Compile-time submission policy for scalar UDMA GET and PUT."""

    IMMEDIATE = 0
    DEFER = 1
    SUBMIT = 2


class Order(IntEnum):
    """UDMA WQE ordering domain restriction used by SHMEM ``odr``."""

    NO = 0b000
    RO = 0b101
    SO = 0b110


@dataclass(frozen=True)
class UDMAOpConfig:
    """Compile-time UDMA WQE configuration.

    ``cqe`` enables completion queue event generation. ``se`` is the
    solicited-event enable field, which SHMEM currently reserves and requires
    to remain 0. ``fence`` controls the WQE fence bit. ``odr`` selects the
    ordering domain restriction used by SHMEM.
    """

    cqe: int = 1
    se: int = 0
    fence: bool = False
    odr: Order = Order.NO

    def __post_init__(self):
        if type(self.cqe) is not int or self.cqe not in (0, 1):
            raise ValueError("cqe must be an integer equal to 0 or 1")
        if type(self.se) is not int or self.se != 0:
            raise ValueError("se is reserved and must be the integer 0")
        if type(self.odr) is not Order:
            raise TypeError("odr must be a params.Order member")
        if type(self.fence) is not bool:
            raise TypeError("fence must be a bool")


# Device control flow accepts dataclass constructors. Keep the handle opaque
# so tracing does not treat its owner or SSA value as loop-carried fields.
@dataclass(init=False, eq=False, repr=False)
class SubmitState:
    """Create a kernel-local UDMA batch state in the scalar body of tla.vector()."""

    __slots__ = ("_owner", "_value")

    @dsl_user_op
    def __init__(self, *, loc: ir.Location | None = None):
        from ._comm import _create_dist_op, _require_scalar_region

        name = "tla_dist.submit_state"
        _require_scalar_region(name)
        self._owner = _runtime._current_frontend_state()
        self._value = _create_dist_op(name, results=[ir.IntegerType.get_signless(64)], loc=loc).results[0]

    def _operand(self) -> ir.Value:
        if self._owner is not _runtime._current_frontend_state():
            raise TlaLoweringError("submit_state must be created in this kernel")
        return self._value


@dataclass
class UDMARemoteCopyParams(RemoteCopyParams):
    """Scalar copies use a UB workspace and MTE3 event. SIMT groups use only qp_idx.

    Action.IMMEDIATE submits each request separately. To batch requests, create
    separate parameters for Action.DEFER and Action.SUBMIT with the same
    SubmitState(), direction, PE, qp_idx, workspace and event_id. Use SUBMIT on
    the last nonempty tile to include it and reset the state. Empty tiles have
    no effect. Call quiet after submission to wait for completion.

    Use a 32-byte aligned, contiguous UB workspace. The caller must reserve
    64 bytes per request for the entire batch, including the final submit.
    Count 256 MiB chunks per contiguous tile or per row for strided tiles.
    Keep the batch below the SQ depth.
    Concurrent batches need separate queues, states, events and UB regions.

    If ``op_config`` is omitted, immediate and submit operations use CQE=1,
    while defer operations use CQE=0, matching the SHMEM overload defaults.
    """

    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None
    action: Action = field(default=Action.IMMEDIATE, kw_only=True)
    submit_state: SubmitState | None = field(default=None, kw_only=True)
    op_config: UDMAOpConfig | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.action) is not Action:
            raise TypeError("action must be a params.Action member")
        if self.action is Action.IMMEDIATE:
            if self.submit_state is not None:
                raise ValueError("IMMEDIATE requires submit_state=None")
        elif type(self.submit_state) is not SubmitState:
            raise TypeError("DEFER and SUBMIT require a SubmitState")
        if self.op_config is None:
            object.__setattr__(self, "op_config", UDMAOpConfig(cqe=0 if self.action is Action.DEFER else 1))
        elif type(self.op_config) is not UDMAOpConfig:
            raise TypeError("op_config must be a params.UDMAOpConfig")
        expected_cqe = 0 if self.action is Action.DEFER else 1
        if self.op_config.cqe != expected_cqe:
            raise ValueError(f"{self.action.name} requires op_config.cqe={expected_cqe}")

    def __setattr__(self, name, value):
        # Assigning in a device branch would change the parameters for both traced paths.
        if name in ("action", "submit_state", "op_config") and name in self.__dict__:
            raise AttributeError(f"{name} is fixed at construction; use separate UDMA parameters")
        super().__setattr__(name, value)


@dataclass
class RDMARemoteCopyParams(RemoteCopyParams):
    """Use the same queue, UB workspace and event for submission and quiet."""

    atomic_mode: tla.params.AtomicMode = tla.params.AtomicMode.NONE
    qp_idx: IndexLike = 0
    ub_workspace: Tensor | None = None
    event_id: int | None = None


__all__ = [
    "Action",
    "MTERemoteCopyParams",
    "Order",
    "RDMARemoteCopyParams",
    "RemoteCopyParams",
    "SignalParams",
    "SubmitState",
    "SyncParams",
    "UDMAOpConfig",
    "UDMARemoteCopyParams",
]
