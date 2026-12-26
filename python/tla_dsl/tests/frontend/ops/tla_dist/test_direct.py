# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This file is a part of the CANN Open Software.
# Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Direct communication operations for completion, signaling and waiting."""

from __future__ import annotations

import inspect

import pytest

from catlass import tla, tla_dist
from catlass.execution_lowering import TlaLoweringError, UnsupportedExecutionLowering
from catlass.runtime import TlaCoreAPIError


def _tensor(dtype=tla.Float32, space=tla.AddressSpace.gm, layout=tla.arch.RowMajor, stride=None):
    return tla.make_fake_tensor(
        dtype,
        (8, 16),
        stride if stride is not None else ((16, 1) if layout == tla.arch.RowMajor else (1, 8)),
        addrspace=space,
        origin_shape=(8, 16),
        coord=(0, 0),
        layout_tag=layout,
    )


_NETWORK_PARAMS = {"rdma": tla_dist.params.RDMARemoteCopyParams, "udma": tla_dist.params.UDMARemoteCopyParams}


def _assert_constant_operand(ir, op, index, value, dtype):
    call = next(line for line in ir.splitlines() if f'"tla_dist.{op}"(' in line)
    operands = call.split("(", 1)[1].split(")", 1)[0].split(", ")
    definition = f"{operands[index]} = arith.constant {value} : {dtype}"
    assert definition in (line.strip() for line in ir.splitlines())


def test_quiet_signature():
    assert tuple(inspect.signature(tla_dist.quiet).parameters) == ("pe", "params", "loc")


def test_has_credit_signature():
    assert tuple(inspect.signature(tla_dist.has_credit).parameters) == ("pe", "wqe_bb_cnt", "params", "loc")


def test_has_credit_frontend():
    @tla.kernel
    def kernel(pe: tla.Int32, blocks: tla.Int64, qp: tla.Int32):
        with tla.vector():
            tla_dist.has_credit(pe, blocks, tla_dist.params.UDMARemoteCopyParams(qp_idx=qp))

    text = kernel.dump_mlir(type_args=(tla.Int32(1), tla.Int64(33), tla.Int32(0)))
    line = next(line for line in text.splitlines() if "tla_dist.has_credit" in line)
    assert line.endswith(": i32, i32, i64")


def test_has_credit_simt_frontend(compile_ir):
    @tla.kernel
    def kernel(pe: tla.Int32, blocks: tla.Int64, qp: tla.Int32):
        with tla.vector():
            with tla.vec.func(mode="simt", thread_block_dim=32):
                tla_dist.has_credit(pe, blocks, tla_dist.params.UDMARemoteCopyParams(qp_idx=qp))

    raw = kernel.dump_mlir(type_args=(tla.Int32(1), tla.Int64(33), tla.Int32(0)))
    line = next(line for line in raw.splitlines() if "tla_dist.simt_has_credit" in line)
    assert line.endswith(": i32, i32, i64")
    assert "tla_dist.simt_has_credit" not in compile_ir(raw)


def test_udma_op_config_rejects_dynamic_cqe():
    @tla.kernel
    def kernel(cqe: tla.Int32):
        with tla.vector():
            tla_dist.params.UDMAOpConfig(cqe=cqe)

    with pytest.raises(UnsupportedExecutionLowering, match="cqe"):
        kernel.dump_mlir(type_args=(tla.Int32(1),))


@pytest.mark.parametrize("count", [0, -1, True, 1 << 31])
def test_has_credit_rejects_invalid_count(count):
    @tla.kernel
    def kernel(pe: tla.Int32):
        with tla.vector():
            tla_dist.has_credit(pe, count, tla_dist.params.UDMARemoteCopyParams())

    with pytest.raises(TlaLoweringError, match="wqe_bb_cnt"):
        kernel.dump_mlir(type_args=(tla.Int32(1),))


@pytest.mark.parametrize("params", [tla_dist.params.MTERemoteCopyParams(), tla_dist.params.RDMARemoteCopyParams()])
def test_has_credit_requires_udma(params):
    @tla.kernel
    def kernel(pe: tla.Int32):
        with tla.vector():
            tla_dist.has_credit(pe, 2, params)

    with pytest.raises(TlaLoweringError, match="requires UDMARemoteCopyParams"):
        kernel.dump_mlir(type_args=(tla.Int32(1),))


@pytest.mark.parametrize("transport", ["rdma", "udma"])
@pytest.mark.parametrize("qp_idx", [-1, 56, True])
@pytest.mark.parametrize("operation", ["get_nbi", "put_nbi", "quiet"])
def test_scalar_queue_index_bounds(operation, transport, qp_idx):
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor):
        params = _NETWORK_PARAMS[transport](ub_workspace=workspace, event_id=0, qp_idx=qp_idx)
        with tla.vector():
            if tla.const_expr(operation == "quiet"):
                tla_dist.quiet(1, params)
            elif tla.const_expr(operation == "get_nbi"):
                tla_dist.get_nbi(dst, src, 1, params)
            else:
                tla_dist.put_nbi(dst, src, 1, params)

    with pytest.raises(TlaLoweringError, match="invalid QP index"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub)))


@pytest.mark.parametrize("qp", [tla.Float32(1), tla.Bool(1)])
def test_quiet_rejects_non_integer_qp_with_integer_payload(qp):
    @tla.kernel
    def kernel():
        with tla.vector():
            tla_dist.quiet(1, tla_dist.params.UDMARemoteCopyParams(qp_idx=qp))

    with pytest.raises(TlaLoweringError, match="integer operand"):
        kernel.dump_mlir(type_args=())


def test_quiet_rejects_runtime_event_id():
    @tla.kernel
    def kernel(dst: tla.Tensor, src: tla.Tensor, workspace: tla.Tensor, event_id: tla.Int32):
        params = tla_dist.params.RDMARemoteCopyParams(ub_workspace=workspace, event_id=event_id)
        with tla.vector():
            tla_dist.quiet(1, params)

    with pytest.raises(TlaLoweringError, match="event_id must be a compile-time integer"):
        kernel.dump_mlir(type_args=(_tensor(), _tensor(), _tensor(space=tla.AddressSpace.ub), tla.Int32(0)))


@pytest.mark.parametrize("transport", ["rdma", "udma"])
def test_quiet_frontend(transport):
    @tla.kernel
    def kernel(workspace: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            params = _NETWORK_PARAMS[transport](ub_workspace=workspace, event_id=2)
            tla_dist.quiet(pe, params)

    text = kernel.dump_mlir(type_args=(_tensor(space=tla.AddressSpace.ub), tla.Int32(1)))
    line = next(line for line in text.splitlines() if "tla_dist.quiet" in line)
    assert f'transport = "{transport}"' in line
    assert ("event_id = 2 : i32" in line) == (transport == "rdma")
    assert tla_dist.quiet.__name__ in tla_dist.__all__


@pytest.mark.parametrize("params", [tla_dist.params.MTERemoteCopyParams(), tla_dist.params.RemoteCopyParams(), None])
def test_quiet_rejects_other_transports(params):
    @tla.kernel
    def kernel(pe: tla.Int32):
        with tla.vector():
            tla_dist.quiet(pe, params)

    with pytest.raises(TlaLoweringError, match="requires UDMARemoteCopyParams or RDMARemoteCopyParams"):
        kernel.dump_mlir(type_args=(tla.Int32(1),))


@pytest.mark.parametrize(
    "transport,scratch,event_id,message",
    [
        ("rdma", False, 0, "requires both"),
        ("rdma", True, None, "requires both"),
        ("rdma", True, -1, "event_id must be in range 0..7"),
        ("rdma", True, 8, "event_id must be in range 0..7"),
        ("rdma", True, True, "event_id must be a compile-time integer"),
    ],
)
def test_quiet_checks_resources(transport, scratch, event_id, message):
    @tla.kernel
    def kernel(workspace: tla.Tensor, pe: tla.Int32):
        with tla.vector():
            params = _NETWORK_PARAMS[transport](ub_workspace=workspace if scratch else None, event_id=event_id)
            tla_dist.quiet(pe, params)

    with pytest.raises(TlaLoweringError, match=message):
        kernel.dump_mlir(type_args=(_tensor(space=tla.AddressSpace.ub), tla.Int32(1)))


@pytest.mark.parametrize(
    "dtype", [tla.Int8, tla.UInt8, tla.Int16, tla.UInt16, tla.Int32, tla.UInt32, tla.Int64, tla.UInt64, tla.Float32]
)
def test_wait_uses_tensor_element_type(compile_ir, dtype):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait(signal_var=word, signal_val=1)
            tla_dist.wait_op(signal_var=word, signal_op=tla_dist.CMP_GT, signal_val=1)

    ir = kernel.dump_mlir(type_args=(_tensor(dtype),))
    assert '"tla_dist.wait"' in ir and '"tla_dist.wait_op"' in ir
    lowered = compile_ir(ir)
    suffix = "float" if dtype is tla.Float32 else dtype.__name__.lower()
    assert f"call @tla_dist_wait_{suffix}(" in lowered
    assert f"call @tla_dist_wait_op_{suffix}(" in lowered


def test_signal_wait_result_and_errors():
    @tla.kernel
    def kernel(word: tla.Tensor, out: tla.Tensor):
        with tla.vector():
            out[0, 0] = tla_dist.signal_wait(signal_var=word, signal_op=tla_dist.ComparisonType.CMP_GE, signal_val=3)

    args = (_tensor(tla.Int32), _tensor(tla.Int32))
    ir = kernel.dump_mlir(type_args=args)
    assert any('"tla_dist.signal_wait"' in line and line.endswith(" -> i32") for line in ir.splitlines())
    with pytest.raises(TlaLoweringError, match="Int32 signal"):
        kernel.dump_mlir(type_args=(_tensor(tla.UInt32), *args[1:]))
    with pytest.raises(TlaLoweringError, match="GM tensor"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32, tla.AddressSpace.ub), *args[1:]))


def test_wait_requires_tensor():
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait(word.ptr, 1)

    with pytest.raises(TlaCoreAPIError, match="expected tensor"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


@pytest.mark.parametrize("cmp", ["EQ", 0])
def test_signal_wait_requires_comparison_enum(cmp):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.signal_wait(word, cmp, 7)

    with pytest.raises(TlaLoweringError, match="signal_op must be a ComparisonType member"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


@pytest.mark.parametrize(
    "name,code", [("CMP_EQ", 0), ("CMP_NE", 1), ("CMP_GT", 2), ("CMP_GE", 3), ("CMP_LT", 4), ("CMP_LE", 5)]
)
def test_comparison_code(name, code):
    cmp = getattr(tla_dist, name)
    assert cmp is tla_dist.ComparisonType[name]

    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait_op(word, cmp, 7)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32),))
    _assert_constant_operand(ir, "wait_op", 1, code, "i32")


@pytest.mark.parametrize(
    "dtype,value,bits",
    [(tla.Int8, -128, -128), (tla.UInt8, 255, -1), (tla.UInt64, 1 << 63, -(1 << 63)), (tla.UInt64, (1 << 64) - 1, -1)],
)
def test_wait_integer_literal_preserves_bits(dtype, value, bits):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait_op(word, tla_dist.CMP_LE, value)

    ir = kernel.dump_mlir(type_args=(_tensor(dtype),))
    _assert_constant_operand(ir, "wait_op", 2, bits, f"i{dtype.width}")


@pytest.mark.parametrize(
    "dtype,value",
    [(tla.Int8, 256), (tla.Int8, -129), (tla.UInt8, -1), (tla.UInt8, tla.Int32(256)), (tla.UInt64, 1 << 64)],
)
def test_wait_rejects_out_of_range_literals(dtype, value):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait_op(word, tla_dist.CMP_EQ, value)

    with pytest.raises(TlaCoreAPIError, match="tla_dist.wait_op: integer scalar .* out of range") as exc:
        kernel.dump_mlir(type_args=(_tensor(dtype),))
    assert "tla.tla_dist" not in str(exc.value)


@pytest.mark.parametrize("value", [True, tla.Bool(False), 1.0])
def test_wait_rejects_non_integer_literals(value):
    @tla.kernel
    def kernel(word: tla.Tensor):
        with tla.vector():
            tla_dist.wait(word, value)

    with pytest.raises(TlaLoweringError, match="integer operand"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32),))


@pytest.mark.parametrize("operation", ["team", "quiet", "signal_wait"])
def test_reject_runtime_bool_operand(operation):
    @tla.kernel
    def kernel(word: tla.Tensor, value: tla.Bool):
        with tla.vector():
            if tla.const_expr(operation == "team"):
                tla_dist.team_my_pe(value)
            elif tla.const_expr(operation == "quiet"):
                tla_dist.quiet(1, tla_dist.params.UDMARemoteCopyParams(qp_idx=value))
            else:
                tla_dist.signal_wait(word, tla_dist.CMP_EQ, value)

    with pytest.raises(TlaLoweringError, match="integer operand"):
        kernel.dump_mlir(type_args=(_tensor(tla.Int32), tla.Bool(True)))


@pytest.mark.parametrize("op,code", [(tla_dist.SIGNAL_SET, 0), (tla_dist.SIGNAL_ADD, 1)])
def test_signal_op(op, code):
    @tla.kernel
    def kernel(words: tla.Tensor, ub: tla.Tensor):
        with tla.vector():
            word = tla.tile_view(words, tla.make_shape(1, 1), tla.make_coord(0, 3))
            params = tla_dist.params.SignalParams(ub_workspace=ub, event_id=3)
            tla_dist.signal_op(word, 7, op, 1, params=params)

    ir = kernel.dump_mlir(type_args=(_tensor(tla.Int32), _tensor(space=tla.AddressSpace.ub)))
    _assert_constant_operand(ir, "signal_op", 1, 7, "i32")
    _assert_constant_operand(ir, "signal_op", 2, code, "i32")
    _assert_constant_operand(ir, "signal_op", 3, 1, "i32")
    assert "event_id = 3 : i32" in ir


@pytest.mark.parametrize(
    "dtype,space,size,op,message",
    [
        (tla.Int32, tla.AddressSpace.gm, 2, tla_dist.SIGNAL_SET, "single-element"),
        (tla.Int32, tla.AddressSpace.ub, 1, tla_dist.SIGNAL_ADD, "symmetric GM"),
        (tla.UInt32, tla.AddressSpace.gm, 1, tla_dist.SIGNAL_SET, "Int32 signal word"),
        (tla.Int32, tla.AddressSpace.gm, 1, tla_dist.CMP_EQ, "SIGNAL_SET or SIGNAL_ADD"),
    ],
)
def test_signal_op_checks_word_and_operation(dtype, space, size, op, message):
    @tla.kernel
    def kernel(word: tla.Tensor, ub: tla.Tensor):
        with tla.vector():
            tla_dist.signal_op(word, 1, op, 1, params=tla_dist.params.SignalParams(ub, 0))

    word = tla.make_fake_tensor(dtype, (1, size), (size, 1), addrspace=space, layout_tag=tla.arch.RowMajor)
    with pytest.raises(TlaLoweringError, match=message):
        kernel.dump_mlir(type_args=(word, _tensor(space=tla.AddressSpace.ub)))


@pytest.mark.parametrize("backend", ["XSCALE", "HNS_1825"])
def test_signal_workspace_and_event_reuse(compile_ir, backend):
    @tla.kernel
    def kernel(words: tla.Tensor, op: tla.Constexpr, size: tla.Constexpr[int]):
        buf = tla.allocate(size, tla.UInt8, tla.AddressSpace.ub, 32)
        ub = tla.make_tensor(
            buf, tla.make_layout(tla.make_shape(1, size), tla.make_stride(size, 1), layoutTag=tla.arch.RowMajor)
        )
        with tla.vector():
            flag = tla.flag("ready", tla.pipes.SCALAR, tla.pipes.MTE3, id=3)
            tla.set_flag(flag)
            tla.wait_flag(flag)
            # The completed flag and signal_op can reuse event 3 on the same pipe pair.
            word = tla.tile_view(words, tla.make_shape(1, 1), tla.make_coord(0, 3))
            tla_dist.signal_op(word, 1, op, 1, params=tla_dist.params.SignalParams(ub, 3))

    word = _tensor(tla.Int32)
    compile_ir(kernel.dump_mlir(type_args=(word, tla_dist.SIGNAL_SET, 128)), backend=backend)
    compile_ir(kernel.dump_mlir(type_args=(word, tla_dist.SIGNAL_ADD, 32)), backend=backend)
    short = kernel.dump_mlir(type_args=(word, tla_dist.SIGNAL_SET, 32))
    compile_ir(short, backend=backend, error="insufficient contiguous space")
