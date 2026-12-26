# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the collective transport and caller-supplied synchronization resources."""

import pytest

from catlass import tla, tla_dist
from catlass.execution_lowering import TlaLoweringError


@pytest.mark.parametrize("transport", ["auto", "rdma"])
def test_collective_resources(compile_ir, transport):
    @tla.kernel
    def kernel(team: tla.Int32):
        buf = tla.allocate(128, tla.UInt8, tla.AddressSpace.ub, 32)
        ub = tla.make_tensor(
            buf, tla.make_layout(tla.make_shape(1, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor)
        )
        params = tla_dist.params.SyncParams(transport, ub, 3)
        with tla.vector():
            tla_dist.sync(team, params=params)
            tla_dist.sync_all(params=params)
            tla_dist.barrier(team, params=params)
            tla_dist.barrier_all(params=params)

    ir = kernel.dump_mlir(type_args=(tla.Int32(1),))
    assert ir.count("event_id = 3 : i32") == 4
    lowered = compile_ir(ir, backend="XSCALE")
    for name in ("sync", "sync_all", "barrier", "barrier_all"):
        assert f"call @tla_dist_{transport}_{name}(" in lowered


def test_mte_sync_omits_resources(compile_ir):
    @tla.kernel
    def kernel():
        params = tla_dist.params.SyncParams("mte")
        with tla.vector():
            tla_dist.sync(team=0, params=params)
            tla_dist.sync_all(params=params)

    ir = kernel.dump_mlir(type_args=())
    assert "event_id" not in ir
    lowered = compile_ir(ir)
    assert "call @tla_dist_mte_sync(" in lowered
    assert "call @tla_dist_mte_sync_all()" in lowered


@pytest.mark.parametrize("operation", [tla_dist.sync, tla_dist.barrier])
def test_missing_team(operation):
    with pytest.raises(TypeError, match="team"):
        operation(params=tla_dist.params.SyncParams("auto"))


@pytest.mark.parametrize(
    "operation,args,params,message",
    [
        (tla_dist.sync, (None,), tla_dist.params.SyncParams("mte"), "integer operand"),
        (tla_dist.barrier, (None,), tla_dist.params.SyncParams("auto"), "integer operand"),
        (tla_dist.sync, (0,), tla_dist.params.SignalParams(None, 0), "requires SyncParams"),
        (tla_dist.sync_all, (), tla_dist.params.SyncParams("udma"), "unsupported collective transport"),
        (tla_dist.sync_all, (), tla_dist.params.SyncParams("mte", event_id=0), "omit ub_workspace"),
        (tla_dist.barrier, (0,), tla_dist.params.SyncParams("mte"), "does not support mte"),
        (tla_dist.barrier_all, (), tla_dist.params.SyncParams("rdma"), "requires both"),
        (tla_dist.sync, (0,), tla_dist.params.SyncParams("auto"), "requires both"),
    ],
)
def test_invalid_collective_params(operation, args, params, message):
    @tla.kernel
    def kernel():
        with tla.vector():
            operation(*args, params=params)

    with pytest.raises(TlaLoweringError, match=message):
        kernel.dump_mlir(type_args=())


def test_quiet_reuses_completed_sync_event(compile_ir):
    @tla.kernel
    def kernel():
        buf = tla.allocate(128, tla.UInt8, tla.AddressSpace.ub, 32)
        ub = tla.make_tensor(
            buf, tla.make_layout(tla.make_shape(1, 128), tla.make_stride(128, 1), layoutTag=tla.arch.RowMajor)
        )
        with tla.vector():
            tla_dist.sync_all(params=tla_dist.params.SyncParams("auto", ub, 3))
            tla_dist.quiet(1, tla_dist.params.RDMARemoteCopyParams(ub_workspace=ub, event_id=3))

    compile_ir(kernel.dump_mlir(type_args=()), backend="HNS_1825")
