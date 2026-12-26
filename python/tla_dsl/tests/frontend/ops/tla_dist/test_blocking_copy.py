# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Blocking GM copies must use the requested workspace, event and queue."""

import re

import pytest

from catlass import execution, tla, tla_dist
from catlass.execution_lowering import TlaLoweringError
from catlass.tla_dist._rdma import get_rdma_config


def _view(stride=16, space=tla.AddressSpace.gm, dtype=tla.Float32):
    return tla.make_fake_tensor(dtype, (3, 16), (stride, 1), addrspace=space, layout_tag=tla.arch.RowMajor)


@pytest.mark.parametrize("copy", [tla_dist.get, tla_dist.put])
def test_scalar_params_required(copy):
    @tla.kernel
    def missing(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            copy(dst, src, 1)

    @tla.kernel
    def invalid(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            copy(dst, src, 1, None)

    with pytest.raises(TlaLoweringError, match="MTERemoteCopyParams"):
        missing.dump_mlir(type_args=(_view(), _view()))
    with pytest.raises(TlaLoweringError, match="MTERemoteCopyParams"):
        invalid.dump_mlir(type_args=(_view(), _view()))


@pytest.mark.parametrize(
    ("params_type", "kwargs", "diagnostic"),
    [
        (tla_dist.params.MTERemoteCopyParams, {}, "both ub_workspace and event_id"),
        (tla_dist.params.UDMARemoteCopyParams, {"event_id": 1, "ub_workspace": None}, "both ub_workspace and event_id"),
        (tla_dist.params.MTERemoteCopyParams, {"event_id": 0, "compact": True}, "compact"),
        (tla_dist.params.UDMARemoteCopyParams, {"event_id": 0, "atomic_mode": tla.params.AtomicMode.ADD}, "atomic"),
        (tla_dist.params.RDMARemoteCopyParams, {"event_id": 0, "atomic_mode": tla.params.AtomicMode.ADD}, "atomic"),
        (tla_dist.params.UDMARemoteCopyParams, {"event_id": 0, "qp_idx": 56}, "qp_idx"),
        (tla_dist.params.UDMARemoteCopyParams, {"event_id": 8}, "event_id"),
        (tla_dist.params.RDMARemoteCopyParams, {"event_id": 3, "qp_idx": -1}, "qp_idx"),
    ],
)
def test_invalid_params(params_type, kwargs, diagnostic):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, ub: tla.Tensor):
        with tla.vector():
            params = params_type(**{"ub_workspace": ub, **kwargs})
            tla_dist.put(dst, src, 1, params)

    with pytest.raises(TlaLoweringError, match=diagnostic):
        kernel.dump_mlir(type_args=(_view(), _view(), _view(space=tla.AddressSpace.ub)))


@pytest.mark.parametrize("action", [tla_dist.params.Action.DEFER, tla_dist.params.Action.SUBMIT])
def test_blocking_copy_rejects_udma_batch(action):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, ub: tla.Tensor):
        with tla.vector():
            params = tla_dist.params.UDMARemoteCopyParams(
                ub_workspace=ub, event_id=1, action=action, submit_state=tla_dist.params.SubmitState()
            )
            tla_dist.put(dst, src, 1, params)

    with pytest.raises(TlaLoweringError, match="Action.IMMEDIATE"):
        kernel.dump_mlir(type_args=(_view(), _view(), _view(space=tla.AddressSpace.ub)))


@pytest.mark.parametrize("direction", ["get", "put"])
@pytest.mark.parametrize(
    "config",
    [
        tla_dist.params.UDMAOpConfig(odr=tla_dist.params.Order.RO),
        tla_dist.params.UDMAOpConfig(odr=tla_dist.params.Order.SO),
        tla_dist.params.UDMAOpConfig(fence=True),
    ],
    ids=["ro", "so", "fence"],
)
def test_blocking_copy_rejects_udma_ordering_config(direction, config):
    copy = getattr(tla_dist, direction)

    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, ub: tla.Tensor):
        with tla.vector():
            params = tla_dist.params.UDMARemoteCopyParams(
                ub_workspace=ub, event_id=1, op_config=config
            )
            copy(dst, src, 1, params)

    with pytest.raises(TlaLoweringError, match="default UDMAOpConfig"):
        kernel.dump_mlir(type_args=(_view(), _view(), _view(space=tla.AddressSpace.ub)))


@tla.kernel
def _exchange(dst: tla.Tensor, src: tla.Tensor, engine: tla.Constexpr, rows: tla.Constexpr, event: tla.Constexpr):
    with tla.vector():
        ready = tla.flag("ready", tla.pipes.MTE3, tla.pipes.MTE2, id=0)
        tla.set_flag(ready)
        tla.wait_flag(ready)
        buf = tla.allocate(rows * 16, tla.Float32, tla.AddressSpace.ub, 32)
        workspace = tla.make_tensor(
            buf, tla.make_layout(tla.make_shape(rows, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor)
        )
        if tla.const_expr(engine == "mte"):
            params = tla_dist.params.MTERemoteCopyParams(ub_workspace=workspace, event_id=event)
        elif tla.const_expr(engine == "udma"):
            params = tla_dist.params.UDMARemoteCopyParams(ub_workspace=workspace, event_id=event, qp_idx=2)
        else:
            params = tla_dist.params.RDMARemoteCopyParams(ub_workspace=workspace, event_id=event, qp_idx=2)
        tla_dist.put(dst, src, 1, params=params)
        tla_dist.get(dst, src, 1, params)


def test_linear_views():
    for src, diagnostic in [
        (_view(stride=24), "contiguous"),
        (_view(dtype=tla.Int32), "identical"),
        (_view(space=tla.AddressSpace.ub), "GM to GM"),
    ]:
        with pytest.raises(TlaLoweringError, match=diagnostic):
            _exchange.dump_mlir(type_args=(_view(), src, "mte", 2, 1))
    with pytest.raises(TlaLoweringError, match="does not support dtype"):
        fp64 = _view(dtype=tla.Float64)
        _exchange.dump_mlir(type_args=(fp64, fp64, "mte", 2, 1))


@pytest.mark.parametrize(("engine", "rows", "event_id"), [("mte", 2, 0), ("mte", 2, 3), ("udma", 4, 3), ("rdma", 2, 3)])
def test_blocking_copy_compiles(engine, rows, event_id):
    if engine == "rdma" and get_rdma_config().backend == "NONE":
        with pytest.raises(execution.TlaKernelCompileError, match="RDMA is not enabled"):
            tla.compile(_exchange, _view(), _view(), engine, rows, event_id)
        return
    compiled = tla.compile(_exchange, _view(), _view(), engine, rows, event_id)
    assert compiled.kernel_binary_path.read_bytes().startswith(b"\x7fELF")
    # Both directions must use the exact same caller-supplied workspace, event and QP.
    ir = compiled.artifacts.LLVM
    constants = dict(re.findall(r"(%\w+) = llvm.mlir.constant\((\d+) : i32\)", ir))
    scratch = set()
    for direction in ("put", "get"):
        call = next(line for line in ir.splitlines() if f"call @dist_{engine}_{direction}(" in line)
        _, _, count, _, qp, ub, size, event = call.split("(", 1)[1].split(")", 1)[0].split(", ")
        scratch.add(ub)
        assert constants[count] == "192"
        assert constants[qp] == ("2" if engine in ("udma", "rdma") else "0")
        assert constants[size] == str(rows * 64)
        assert constants[event] == str(event_id)
    assert len(scratch) == 1


@pytest.mark.parametrize(
    ("engine", "rows", "event", "diagnostic"),
    [
        ("mte", 1, 3, "at least 128 bytes"),
        ("udma", 2, 3, "insufficient contiguous space"),
    ],
)
def test_blocking_copy_resources(engine, rows, event, diagnostic):
    with pytest.raises(execution.TlaKernelCompileError, match=diagnostic):
        tla.compile(_exchange, _view(), _view(), engine, rows, event)


@pytest.mark.parametrize("operation", ["get_nbi", "put_nbi", "quiet", "disjoint", "sync"])
def test_blocking_copy_mixed_events(operation, compile_ir):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor):
        with tla.vector():
            buf = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 32)
            workspace = tla.make_tensor(
                buf, tla.make_layout(tla.make_shape(4, 16), tla.make_stride(16, 1), layoutTag=tla.arch.RowMajor)
            )
            mte = tla_dist.params.MTERemoteCopyParams(ub_workspace=workspace, event_id=3)
            udma = tla_dist.params.UDMARemoteCopyParams(ub_workspace=workspace, event_id=3)
            if tla.const_expr(operation == "get_nbi"):
                tla_dist.get_nbi(dst, src, 1, mte)
                tla_dist.put(dst, src, 1, mte)
            elif tla.const_expr(operation == "put_nbi"):
                tla_dist.get(dst, src, 1, udma)
                tla_dist.put_nbi(dst, src, 1, udma)
            elif tla.const_expr(operation == "quiet"):
                tla_dist.put(dst, src, 1, udma)
                tla_dist.quiet(1, tla_dist.params.RDMARemoteCopyParams(ub_workspace=workspace, event_id=3))
            elif tla.const_expr(operation == "sync"):
                tla_dist.sync_all(params=tla_dist.params.SyncParams("auto", workspace, 3))
                tla_dist.get(dst, src, 1, udma)
            else:
                # The same ID is independent on different pipe pairs.
                tla_dist.get(dst, src, 1, mte)
                tla_dist.put_nbi(dst, src, 1, udma)

    if operation == "sync":
        compile_ir(kernel.dump_mlir(type_args=(_view(), _view())), backend="HNS_1825")
    elif operation == "disjoint":
        tla.compile(kernel, _view(), _view())
    else:
        with pytest.raises(execution.TlaKernelCompileError, match="event_id conflicts"):
            tla.compile(kernel, _view(), _view())
