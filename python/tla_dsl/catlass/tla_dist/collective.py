# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Collective synchronization in the scalar body of tla.vector()."""

from __future__ import annotations

from catlass._mlir import ir
from catlass.base_dsl.op import dsl_user_op
from catlass.core_api import IndexLike
from catlass.execution_lowering import TlaLoweringError

from ._comm import _as_integer_value, _create_dist_op, _require_scalar_region, _workspace_and_event
from .params import SyncParams

__all__ = ["barrier", "barrier_all", "sync", "sync_all"]


def _collective(mnemonic, params, loc, *teams):
    name = f"tla_dist.{mnemonic}"
    _require_scalar_region(name)
    if not isinstance(params, SyncParams):
        raise TlaLoweringError(f"{name} requires SyncParams")
    transport = params.transport
    if not isinstance(transport, str) or transport not in ("auto", "rdma", "mte"):
        raise TlaLoweringError(f"{name}: unsupported collective transport: {transport!r}")
    operands = [_as_integer_value(name, team, loc=loc) for team in teams]
    attributes = {"transport": ir.StringAttr.get(transport)}
    if transport == "mte":
        if mnemonic not in ("sync", "sync_all"):
            raise TlaLoweringError(f"{name} does not support mte")
        if params.ub_workspace is not None or params.event_id is not None:
            raise TlaLoweringError(f"{name}: omit ub_workspace and event_id for mte")
    else:
        workspace, attributes["event_id"] = _workspace_and_event(name, params.ub_workspace, params.event_id)
        operands.append(workspace)
    _create_dist_op(name, operands=operands, attributes=attributes, loc=loc)


@dsl_user_op
def sync(team: IndexLike, *, params: SyncParams, loc: ir.Location | None = None) -> None:
    """Synchronize all participating AIVs in the specified team without draining earlier transfers."""
    _collective("sync", params, loc, team)


@dsl_user_op
def sync_all(*, params: SyncParams, loc: ir.Location | None = None) -> None:
    """Rendezvous all participating AIVs across all PEs without draining earlier transfers."""
    _collective("sync_all", params, loc)


@dsl_user_op
def barrier(team: IndexLike, *, params: SyncParams, loc: ir.Location | None = None) -> None:
    """Drain transport-specific queues, then synchronize all participating AIVs in the specified team."""
    _collective("barrier", params, loc, team)


@dsl_user_op
def barrier_all(*, params: SyncParams, loc: ir.Location | None = None) -> None:
    """Drain transport-specific queues, then synchronize all participating AIVs across all PEs."""
    _collective("barrier_all", params, loc)
