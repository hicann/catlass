from __future__ import annotations

import inspect
import os
import shlex
import struct
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from textwrap import dedent
from typing import NamedTuple
from unittest.mock import Mock

import pytest

import catlass.tla as tla
from catlass import compiler_bridge, execution
from catlass._mlir import ir
from catlass.base_dsl.ast_helpers import DSLOptimizationWarning
from catlass.base_dsl.jit_executor import ExecutionArgs, JitExecutor, JitModule, _launch_profiling
from catlass.base_dsl.runtime import ascend, ascend_stream_adapter, op_profiling as prof
from catlass.base_dsl.runtime.argument_tree import build_runtime_argument_tree
from catlass.base_dsl.runtime.jit_arg_adapters import JitArgAdapterRegistry
from catlass.base_dsl.runtime.print_config import _PrintLaunchConfig


@pytest.fixture(autouse=True)
def profiling_enabled(monkeypatch):
    monkeypatch.setattr(prof, "PROF_INFO_ENABLED", True)
    prof._bridge.cache_clear()
    yield
    prof._bridge.cache_clear()


def _run_python(script, *args, **overrides):
    """Isolate import-time configuration and native callback state."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), CATLASS_PYTHON_PROF_INFO="1")
    env.update(overrides)
    env = {key: str(value) for key, value in env.items() if value is not None}
    return subprocess.run(
        [sys.executable, "-c", dedent(script), *args], env=env, capture_output=True, text=True, check=True
    )


@pytest.mark.parametrize("value,enabled", [(None, False), ("0", False), ("false", False), ("1", True), (" Y ", True)])
def test_profiling_flag_is_read_once_on_offline_import(value, enabled) -> None:
    _run_python(
        """
        import os, sys
        from unittest.mock import patch

        key = "CATLASS_PYTHON_PROF_INFO"
        with patch("os.getenv", wraps=os.getenv) as getenv:
            from catlass.base_dsl.runtime import op_profiling as prof

            enabled = sys.argv[1] == "1"
            os.environ[key] = "0" if enabled else "1"
            assert prof.PROF_INFO_ENABLED is enabled
            if not enabled:
                assert prof.profiling_level() == -1
                assert prof.profiler_time() == 0
            assert "catlass._tla_op_profiling" not in sys.modules
            assert sum(call.args[0] == key for call in getenv.call_args_list) == 1
        """,
        str(int(enabled)),
        CATLASS_PYTHON_PROF_INFO=value,
        ASCEND_HOME_PATH=None,
        LD_LIBRARY_PATH=None,
    )


def _tensor(dtype=tla.Float16, size=8):
    return tla.make_fake_tensor(dtype, (size,), (1,))


def _trees(*values):
    with ir.Context() as ctx:
        return tuple(build_runtime_argument_tree(value, ctx) for value in values)


def _module(kernel, values, *, resolve=False, **kwargs):
    args = ExecutionArgs(
        original_signature=inspect.signature(kernel, eval_str=resolve), argument_trees=_trees(*values), **kwargs
    )
    return JitModule(Path("kernel.o"), "kernel", "aiv", args, _PrintLaunchConfig()).with_profiling(globals())


def test_cached_kernel_rebinds_runtime_directions(tmp_path, monkeypatch) -> None:
    def first(n: tla.Constexpr, dst: tla.Tensor[tla.Output], src: tla.Tensor):
        pass

    def second(src: tla.Tensor, dst: tla.Tensor[tla.Output], n: tla.Constexpr):
        pass

    src, dst = _tensor(tla.Float16, 16), _tensor(tla.Float32, 32)
    dst.mark_layout_dynamic()
    cached = execution._new_jit_compiled_function(
        cache_key="shared",
        cache_dir=tmp_path,
        tlair_mlir="",
        lowered_llvm="",
        entrypoint="shared",
        compiler_bridge_path=None,
        kernel_binary_path=tmp_path / "shared.o",
        compile_option=execution.TlaCompileOption(),
        pass_ir_dump="",
        kernel_abi=object(),
        abi_packer=object(),
        runtime_metadata=execution.KernelRuntimeMetadata("shared"),
        argument_trees=_trees(dst, src),
        original_signature=inspect.signature(first, eval_str=True),
    )

    def rebind(kernel, trees):
        return execution._new_jit_compiled_function_from_cached(
            cached, argument_trees=trees, original_signature=inspect.signature(kernel, eval_str=True)
        ).jit_module

    original = cached.jit_module.profiling_spec
    fresh = _trees(dst, src)
    with monkeypatch.context() as hit:
        hit.setattr(prof, "_prefetch_dtypes", lambda _: pytest.fail("matching types must reuse dtype codes"))
        same = rebind(first, fresh)
        assert same.profiling_spec is original
        assert same.execution_args.argument_trees[0] is fresh[0]
        rebound = rebind(second, fresh).profiling_spec
        assert rebound.directions == (0, 1)
        assert rebound.dtype_lists is original.dtype_lists

    module = rebind(second, _trees(src, dst))
    spec = module.profiling_spec
    assert original.directions == (1, 0)
    assert original.dtype_lists == (0, 1)
    assert spec.dtype_lists == (1, 0)
    tensors = prof.collect_runtime_tensors(module.execution_args, (src, dst), spec.directions, spec.dtype_lists)
    assert tensors == [(0, 1, (16,), "RowMajor"), (1, 0, (32,), "RowMajor")]


def test_prefetched_dtypes_follow_runtime_leaves(native) -> None:
    def kernel(inputs, workspace: tla.Tensor[tla.Workspace], dst: tla.Tensor[tla.Output]):
        pass

    src = _tensor(tla.UInt8)
    src.mark_layout_dynamic()
    samples = ((src, 7, None, _tensor(tla.Float8E4M3FN)), _tensor(tla.Float32), _tensor(tla.Int4x2))
    module = _module(kernel, samples)
    native.initialize_op_profiler.assert_not_called()
    assert module.profiling_spec.dtype_lists == (4, -1, 36, 0, 29)

    class RuntimeTensor:
        layout_tag = "RowMajor"

        def __init__(self, length):
            self._flat_shape = (length,)

        @property
        def dtype(self):
            pytest.fail("a prefetched dtype must not be read at launch")

    values = ((RuntimeTensor(32), 7, None, RuntimeTensor(8)), RuntimeTensor(8), RuntimeTensor(8))
    launch = _launch_profiling(module, module.execution_args.get_rectified_args(values), {})
    assert launch.profiling_tensors() == [
        (0, 4, (32,), "RowMajor"),
        (0, 36, (8,), "RowMajor"),
        (1, 29, (8,), "RowMajor"),
    ]


@dataclass(frozen=True)
class _Pair:
    src: tla.Tensor
    dst: tla.Tensor[tla.Output]


@dataclass(frozen=True)
class _Buffers:
    inner: _Pair
    pair: tuple[tla.Tensor[tla.Input], tla.Tensor[tla.Output]]
    scratch: tla.Tensor[tla.Workspace]
    scale: tla.Float32


def test_dataclass_field_directions_and_non_tensor_leaves() -> None:
    def kernel(bufs: _Buffers):
        pass

    value = _Buffers(
        _Pair(_tensor(size=16), _tensor(tla.Float32, 32)),
        (_tensor(), _tensor(tla.Float32, 4)),
        _tensor(),
        tla.Float32(2),
    )
    module = _module(kernel, (value,))
    spec = module.profiling_spec
    assert spec.directions == (0, 1, 0, 1, 3, 0)
    assert prof.collect_runtime_tensors(module.execution_args, (value,), spec.directions, spec.dtype_lists) == [
        (0, 1, (16,), "RowMajor"),
        (1, 0, (32,), "RowMajor"),
        (0, 1, (8,), "RowMajor"),
        (1, 0, (4,), "RowMajor"),
    ]
    swapped = replace(value, pair=value.pair[::-1])
    args = replace(module.execution_args, argument_trees=_trees(swapped))
    rebound = replace(module, execution_args=args).with_profiling(globals())
    assert rebound.profiling_spec.dtype_lists[2:4] == (0, 1)


@pytest.mark.parametrize("resolve", [False, True])
def test_nested_sequence_directions_follow_runtime_slots(resolve) -> None:
    class Buffers(NamedTuple):
        tile: tla.Constexpr[int]
        scratch: tla.Tensor[tla.Workspace]
        dst: tla.Tensor[tla.Output]

    def kernel(
        empty, inputs: list[tuple[tla.Tensor[tla.InOut], ...]], buffers, outputs: Sequence[tla.Tensor[tla.Output]]
    ):
        pass

    tensor = _tensor()
    values = (None, [(tensor, tensor), (tensor,)], Buffers(8, tensor, tensor), [tensor, tensor])
    assert _module(kernel, values, resolve=resolve).profiling_spec.directions == (2, 2, 2, 3, 1, 1, 1)


def test_native_profiler_is_silent_when_library_is_missing(tmp_path) -> None:
    result = _run_python(
        """
        from catlass import _tla_op_profiling as native
        for _ in range(2):
            assert not native.initialize_op_profiler()
            assert native.profiler_time() == 0
        """,
        ASCEND_HOME_PATH=tmp_path,
        LD_LIBRARY_PATH=None,
    )
    assert "CATLASS profiling disabled" not in result.stderr
    assert "libprofapi.so" not in result.stderr


def test_native_profiler_real_library_exits_cleanly() -> None:
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home or not (Path(home) / "lib64" / "libprofapi.so").is_file():
        pytest.skip("real libprofapi.so is not available")
    _run_python("from catlass import _tla_op_profiling as native\nnative.initialize_op_profiler()")


@pytest.fixture(scope="module")
def profapi_stub(tmp_path_factory):
    home = os.environ.get("ASCEND_HOME_PATH")
    if not home:
        pytest.skip("compiling the profiling stub requires CANN headers")
    lib_dir = tmp_path_factory.mktemp("profapi") / "lib64"
    lib_dir.mkdir()
    library = lib_dir / "libprofapi.so"
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    flags = ["-std=c++17", "-shared", "-fPIC", f"-I{home}/include", f"-I{home}/pkg_inc"]
    subprocess.run([*compiler, *flags, Path(__file__).with_name("profapi_stub.cpp"), "-o", library], check=True)
    return library


@pytest.mark.parametrize("use_home", [True, False])
def test_native_report_includes_acl_format_and_shape(profapi_stub, use_home) -> None:
    result = _run_python(
        """
        import ctypes
        import sys

        import catlass.tla as tla
        from catlass import _tla_op_profiling as native
        from catlass._mlir import ir
        from catlass.base_dsl.jit_executor import ExecutionArgs
        from catlass.base_dsl.runtime import op_profiling as prof
        from catlass.base_dsl.runtime.argument_tree import build_runtime_argument_tree

        args = []
        for layout in (tla.arch.zN, tla.arch.nZ):
            tensor = tla.make_fake_tensor(tla.Float16, ((16, 2), (16, 4)), None, layout_tag=layout, origin_shape=(32, 64))
            tensor.mark_layout_dynamic()
            args.append(tensor)
        args.append(tla.make_fake_tensor(tla.Float32, (32, 64), (64, 1)))
        args.append(tla.make_fake_tensor(tla.Float8E8M0, ((16, 2), (2, 4)), None,
                                         layout_tag=tla.arch.zZMxScale, origin_shape=(32, 8)))
        args.append(tla.make_fake_tensor(tla.Float8E8M0, ((2, 4), (16, 2)), None,
                                         layout_tag=tla.arch.nNMxScale, origin_shape=(8, 32)))
        args.append(tla.make_fake_tensor(tla.ComplexFloat16, (64,), (1,)))
        args.append(tla.make_fake_tensor(tla.ComplexFloat32, (64,), (1,)))
        with ir.Context() as ctx:
            trees = tuple(build_runtime_argument_tree(arg, ctx) for arg in args)
        execution_args = ExecutionArgs(argument_trees=trees)
        codes = prof._prefetch_dtypes(trees)
        collections = []
        def collect():
            collections.append(True)
            return prof.collect_runtime_tensors(execution_args, args, (0, 1, 0, 0, 0, 0, 1), codes)

        plan = prof.ProfilingSpec(1, 1, "kernel", profiling_tensors=collect)
        assert prof.profiling_level() == -1
        switch = ctypes.CDLL(sys.argv[1]).set_profile_switch
        for flags, expected, count in [(0x800, 0, 0), (2, 1, 1), (0x802, 1, 2), (0, -1, 2)]:
            assert native.initialize_op_profiler()
            assert switch(flags) == 0
            assert prof.profiling_level() == expected
            begin, end = prof.profiler_time(), prof.profiler_time()
            assert (begin, end) == ((0, 0) if expected == -1 else (123, 123))
            prof.report_profile(plan, block_num=1, begin=begin, end=end)
            assert len(collections) == count
        # Exercise callback unregistration with collection still active.
        assert switch(2) == 0
        assert prof.profiling_level() == 1
        """,
        profapi_stub,
        ASCEND_HOME_PATH=profapi_stub.parent.parent if use_home else None,
        LD_LIBRARY_PATH=None if use_home else profapi_stub.parent,
    )
    # MX scale tensors use ACL_FORMAT_FRACTAL_NZ_C0_2 and ACL_FLOAT8_E8M0.
    l1_report = [
        "launch",
        "node",
        "0 29 1 16,2,16,4",
        "1 4 1 16,2,16,4",
        "0 2 0 32,64,0,0",  # L1
        "0 52 37 16,2,2,4",  # zZMxScale
        "0 52 37 2,4,16,2",  # nNMxScale
        "0 2 33 64,0,0,0",  # ACL_COMPLEX32
        "1 2 16 64,0,0,0",  # ACL_COMPLEX64
    ]
    assert result.stdout.splitlines() == ["register 0", "launch", *l1_report, *l1_report, "unregister 0"]


@pytest.fixture
def native(monkeypatch):
    from catlass import _tla_op_profiling

    bridge = Mock(spec=_tla_op_profiling)
    bridge.initialize_op_profiler.return_value = True
    bridge.profile_level.return_value = 1
    bridge.profiler_time.return_value = 123
    monkeypatch.setattr("catlass._tla_op_profiling", bridge)
    return bridge


@pytest.fixture
def acl_launch(monkeypatch):
    acl = Mock()
    launch = acl.rt.launch_kernel_with_host_args
    launch.return_value = 0
    monkeypatch.setitem(sys.modules, "acl", acl)
    return launch


def _launch(plan):
    ascend.launch_kernel(function_handle=1, stream=7, block_num=4, payload=b"abcd", dyn_ubuf_bytes=8, profiling=plan)


def test_launch_reports_after_end_timestamp(acl_launch, native) -> None:
    def kernel(self, src: tla.Tensor, n: tla.Constexpr, dst: tla.Tensor[tla.Output]):
        pass

    module = JitModule(Path("kernel.o"), "kernel", "mix", ExecutionArgs(), _PrintLaunchConfig(aiv_subblock_count=2))
    assert module.with_profiling(None).profiling_spec is None
    args = ExecutionArgs(original_signature=inspect.signature(kernel))
    spec = replace(module, execution_args=args).with_profiling(globals()).profiling_spec
    assert spec.directions == (0, 1)
    ticks = iter((100, 200))

    def timestamp():
        tick = next(ticks)
        assert acl_launch.call_count == (0 if tick == 100 else 1)
        return tick

    def collect():
        assert native.profiler_time.call_count == 2
        return prof.collect_runtime_tensors(args, (_tensor(), _tensor()), spec.directions)

    native.profiler_time.side_effect = timestamp
    _launch(replace(spec, profiling_tensors=collect))
    assert acl_launch.call_args.args[3] == [{"id": 2, "value": 8}]
    tensors = [(0, 1, (8,), "RowMajor"), (1, 1, (8,), "RowMajor")]
    native.report_profile.assert_called_once_with(3, (2 << 16) + 4, "kernel", 100, 200, tensors)


@pytest.mark.parametrize("enabled,available", [(False, True), (True, False), (True, True)])
def test_missing_or_inactive_profiler_skips_report(monkeypatch, acl_launch, native, enabled, available) -> None:
    monkeypatch.setattr(prof, "PROF_INFO_ENABLED", enabled)
    if not enabled:
        monkeypatch.setattr(prof, "profiler_time", lambda: pytest.fail("profiling is disabled"))
    native.initialize_op_profiler.return_value = available
    native.profiler_time.return_value = 0
    native.profile_level.return_value = -1
    _launch(prof.ProfilingSpec(1, 1, "kernel"))
    acl_launch.assert_called_once()
    assert prof.profiling_level() == -1
    assert native.initialize_op_profiler.call_count == int(enabled)
    native.report_profile.assert_not_called()


def test_acl_failure_skips_report(acl_launch, native) -> None:
    acl_launch.return_value = 123
    with pytest.raises(execution.TlaRuntimeUnavailableError) as error:
        _launch(prof.ProfilingSpec(1, 1, "kernel"))
    assert error.value.ret == 123
    native.report_profile.assert_not_called()


def test_reporting_failure_only_warns(acl_launch, native) -> None:
    native.report_profile.side_effect = RuntimeError("boom")
    with pytest.warns(DSLOptimizationWarning, match="profiling report failed: boom"):
        _launch(prof.ProfilingSpec(1, 1, "kernel"))
    acl_launch.assert_called_once()


def test_profile_switch_during_launch(acl_launch, native) -> None:
    plan = prof.ProfilingSpec(1, 1, "kernel")
    native.profiler_time.side_effect = [100, 0, 200, 300]
    _launch(plan)
    native.report_profile.assert_not_called()
    # An L0 launch has no tensor collector even if L1 starts before reporting.
    _launch(plan)
    native.report_profile.assert_called_once_with(1, 4, "kernel", 200, 300, [])


@pytest.fixture
def launches(monkeypatch):
    launches = []
    getenv = Mock(wraps=os.getenv)
    monkeypatch.setattr(os, "getenv", getenv)
    monkeypatch.setattr(execution, "load_acl", lambda: None)
    monkeypatch.setattr(execution, "load_binary", lambda **kwargs: (1, 2))
    monkeypatch.setattr(execution, "launch_kernel", lambda **kwargs: launches.append(kwargs))
    monkeypatch.setattr(ascend_stream_adapter, "current_device", lambda: 0)
    yield launches
    assert all(call.args[0] != "CATLASS_PYTHON_PROF_INFO" for call in getenv.call_args_list)


def _executor(kernel, samples, fast):
    """Exercise both ABI packers with the same two pointer slots."""
    pointers = tuple(
        compiler_bridge.KernelAbiArgument(
            index=i,
            kind=compiler_bridge.KernelAbiArgumentKind.POINTER,
            scalar=None,
            mlir_type="!llvm.ptr",
            offset=8 * i,
            storage_size=8,
            alignment=4,
        )
        for i in range(2)
    )
    abi = compiler_bridge.KernelAbiLayout(schema_version=3, entrypoint="kernel", total_size=16, arguments=pointers)
    packer = execution._prepare_abi_packer(abi) if fast else None
    module = _module(kernel, samples, kernel_abi=abi, abi_packer=packer)
    executor = JitExecutor(module)
    assert (executor._fast_plan is not None) == fast
    return executor


@pytest.fixture
def pointers():
    tensors = (_tensor(tla.Float32, 16), _tensor(tla.Float32, 32))
    for i, tensor in enumerate(tensors, 1):
        tensor._external_binding = True
        tensor.data_ptr = i * 0x1000
    return tensors


def _kernel(src: tla.Tensor, dst: tla.Tensor[tla.Output]):
    pass


@pytest.mark.parametrize("fast", [True, False])
def test_disabled_profiling_skips_binding_and_level_queries(monkeypatch, fast, native, launches, pointers) -> None:
    unexpected = Mock(side_effect=AssertionError("disabled profiling must skip binding and level queries"))
    monkeypatch.setattr(prof, "PROF_INFO_ENABLED", False)
    monkeypatch.setattr(prof, "dtype_key", unexpected)
    monkeypatch.setattr(prof, "profiling_level", unexpected)
    monkeypatch.setattr(ExecutionArgs, "generate_launch_payload_with_args", unexpected)
    executor = _executor(_kernel, pointers, fast)
    assert executor.jit_module.profiling_spec is None
    for _ in range(2):
        executor(*pointers, stream=7)
    assert len(launches) == 2
    assert all(launch["profiling"] is None for launch in launches)
    assert not native.mock_calls


@pytest.mark.parametrize("fast,nested", [(True, False), (False, False), (False, True)])
def test_executor_profiles_adapted_args_across_levels(monkeypatch, fast, nested, native, launches, pointers) -> None:
    @dataclass
    class Wrapper:
        value: tla.Tensor

    constructions = []

    @dataclass(frozen=True)
    class Buffers:
        src: tla.Tensor
        tile: tla.Constexpr[int]
        dst: tla.Tensor[tla.Output]

        def __post_init__(self):
            constructions.append(self)

    def nested_kernel(bufs: Buffers):
        pass

    samples = (Buffers(pointers[0], 16, pointers[1]),) if nested else pointers
    wrappers = tuple(map(Wrapper, pointers))
    values = (Buffers(wrappers[0], 16, wrappers[1]),) if nested else wrappers
    executor = _executor(nested_kernel if nested else _kernel, samples, fast)
    native.initialize_op_profiler.assert_called_once_with()
    plan = executor.jit_module.profiling_spec
    calls = []
    monkeypatch.setattr(JitArgAdapterRegistry, "jit_arg_adapter_registry", {})

    @JitArgAdapterRegistry.register_jit_arg_adapter(Wrapper)
    def adapt(wrapper):
        calls.append(wrapper)
        return wrapper.value

    constructions.clear()
    for level, batch in [(-1, True), (0, True), (1, True), (1, False), (-1, False)]:
        calls.clear()
        native.profile_level.return_value = level
        executor(*values, block_num=2, stream=7, batch_schedule=batch, op_name="custom" if level == 1 else None)
        assert launches[-1]["batch_schedule"] is batch
        assert launches[-1]["payload"] == struct.pack("<QQ", 0x1000, 0x2000)
        profiling = launches[-1].get("profiling")
        if level == 1:
            assert profiling.kernel_name == "custom"
            assert profiling.profiling_tensors() == [(0, 0, (16,), "RowMajor"), (1, 0, (32,), "RowMajor")]
        elif level == 0:
            assert profiling is plan
            assert profiling.profiling_tensors is None
        else:
            assert profiling is None
        assert calls == list(wrappers)
        assert not constructions
    assert native.profile_level.call_count == len(launches) == 5
    native.initialize_op_profiler.assert_called_once_with()
