from __future__ import annotations

import pytest

import catlass.tla as tla


@tla.kernel
def trace_pairs(apid: tla.Constexpr[int]) -> None:
    with tla.cube():
        tla.trace_start(0)
        tla.trace_start(tla.pipes.CUBE, apid)
        tla.pipe_barrier(tla.pipes.MTE1)
        tla.trace_end(tla.pipes.CUBE, apid)
        tla.trace_end(tla.pipes.SCALAR, 0)
        tla.trace_start(apid)
        tla.trace_end(apid)


def test_trace_order_default_pipe_and_id_reuse():
    for _ in range(2):
        ir = trace_pairs.dump_mlir(type_args=(1023,))
        markers = [line.strip() for line in ir.splitlines() if "tla.trace_" in line or "tla.pipe_barrier" in line]
        assert [line.split(" loc(")[0] for line in markers] == [
            "tla.trace_start[<scalar>] 0",
            "tla.trace_start[<cube>] 1023",
            "tla.pipe_barrier[<mte1>]",
            "tla.trace_end[<cube>] 1023",
            "tla.trace_end[<scalar>] 0",
            "tla.trace_start[<scalar>] 1023",
            "tla.trace_end[<scalar>] 1023",
        ]


@pytest.mark.parametrize("pipe", [tla.pipes.CUBE, tla.pipes.MTE1, tla.pipes.FIX, tla.pipes.VECTOR, tla.pipes.MTE3])
def test_mixed_trace_rejects_core_specific_pipe_at_kernel_level(pipe):
    @tla.kernel
    def mixed_trace() -> None:
        tla.trace_start(pipe, 1)
        tla.trace_end(pipe, 1)
        with tla.cube():
            tla.pipe_barrier(tla.pipes.CUBE)
        with tla.vector():
            tla.pipe_barrier(tla.pipes.MTE3)

    with pytest.raises(tla.TlaCoreAPIError, match="unsupported trace pipe .* at MIX kernel level") as caught:
        mixed_trace.dump_mlir()
    assert __file__ in str(caught.value)


def test_mixed_trace_rejects_core_specific_end_at_kernel_level():
    @tla.kernel
    def mixed_trace() -> None:
        with tla.cube():
            tla.trace_start(tla.pipes.MTE1, 1)
        with tla.vector():
            tla.pipe_barrier(tla.pipes.MTE3)
        tla.trace_end(tla.pipes.MTE1, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="trace_end: unsupported trace pipe 'mte1' at MIX kernel level"):
        mixed_trace.dump_mlir()


@pytest.mark.parametrize("pipe", [tla.pipes.SCALAR, tla.pipes.MTE2])
def test_mixed_trace_shared_pipe_and_independent_region_ids(pipe):
    @tla.kernel
    def mixed_trace() -> None:
        tla.trace_start(pipe, 1)
        with tla.cube():
            tla.trace_start(tla.pipes.MTE1, 7)
        with tla.vector():
            tla.trace_start(tla.pipes.MTE3, 7)
            tla.trace_end(tla.pipes.MTE3, 7)
        with tla.cube():
            tla.trace_end(tla.pipes.MTE1, 7)
        tla.trace_end(pipe, 1)

    ir = mixed_trace.dump_mlir()
    assert ir.count("tla.trace_start") == ir.count("tla.trace_end") == 3


def test_single_core_trace_accepts_supported_kernel_level_pipe():
    @tla.kernel
    def cube_trace() -> None:
        tla.trace_start(tla.pipes.FIX, 1)
        with tla.cube():
            tla.pipe_barrier(tla.pipes.CUBE)
        tla.trace_end(tla.pipes.FIX, 1)

    assert "tla.trace_start[<fix>] 1" in cube_trace.dump_mlir()


def test_cube_trace_starts_outside_and_ends_inside_region():
    @tla.kernel
    def cube_trace() -> None:
        tla.trace_start(7)
        with tla.cube():
            tla.pipe_barrier(tla.pipes.CUBE)
            tla.trace_end(7)

    ir = cube_trace.dump_mlir()
    assert ir.index("tla.trace_start[<scalar>] 7") < ir.index("tla.cube") < ir.index("tla.trace_end[<scalar>] 7")


def test_vector_trace_starts_inside_and_ends_outside_region():
    @tla.kernel
    def vector_trace() -> None:
        with tla.vector():
            tla.trace_start(tla.pipes.MTE2, 7)
            tla.pipe_barrier(tla.pipes.MTE2)
        tla.trace_end(tla.pipes.MTE2, 7)

    ir = vector_trace.dump_mlir()
    assert ir.index("tla.vector") < ir.index("tla.trace_start[<mte2>] 7") < ir.index("tla.trace_end[<mte2>] 7")


def test_mixed_trace_requires_both_regions_to_close_outer_interval():
    @tla.kernel
    def mixed_trace(close_vector: tla.Constexpr[bool]) -> None:
        tla.trace_start(7)
        with tla.cube():
            tla.trace_end(7)
        with tla.vector():
            tla.pipe_barrier(tla.pipes.MTE3)
            if close_vector:
                tla.trace_end(7)

    assert mixed_trace.dump_mlir(type_args=(True,)).count("tla.trace_end[<scalar>] 7") == 2
    with pytest.raises(tla.TlaCoreAPIError, match="missing trace_end for apid 7 on vector/scalar") as caught:
        mixed_trace.dump_mlir(type_args=(False,))
    assert __file__ in str(caught.value)


def test_single_core_trace_rejects_wrong_kernel_level_pipe():
    @tla.kernel
    def cube_trace() -> None:
        tla.trace_start(tla.pipes.MTE3, 1)
        with tla.cube():
            tla.pipe_barrier(tla.pipes.CUBE)
        tla.trace_end(tla.pipes.MTE3, 1)

    @tla.kernel
    def vector_trace() -> None:
        tla.trace_start(tla.pipes.CUBE, 1)
        with tla.vector():
            tla.pipe_barrier(tla.pipes.MTE3)
        tla.trace_end(tla.pipes.CUBE, 1)

    with pytest.raises(tla.TlaCoreAPIError, match="unsupported trace pipe 'mte3' in cube"):
        cube_trace.dump_mlir()
    with pytest.raises(tla.TlaCoreAPIError, match="unsupported trace pipe 'cube' in vector"):
        vector_trace.dump_mlir()


def test_regionless_trace_defaults_to_vector():
    @tla.kernel
    def regionless_trace(pipe: tla.Constexpr[str]) -> None:
        tla.trace_start(pipe, 1)
        tla.trace_end(pipe, 1)

    assert "tla.trace_start[<mte3>] 1" in regionless_trace.dump_mlir(type_args=("mte3",))
    with pytest.raises(tla.TlaCoreAPIError, match="unsupported trace pipe 'mte1' in vector"):
        regionless_trace.dump_mlir(type_args=("mte1",))


@tla.kernel
def invalid_id(apid: tla.Constexpr[int]) -> None:
    tla.trace_start(apid)


@tla.kernel
def runtime_id(apid: tla.Int32) -> None:
    tla.trace_start(apid)


@pytest.mark.parametrize("apid", [-1, 0x400, 0x800, True])
def test_trace_rejects_invalid_id(apid):
    with pytest.raises(tla.TlaCoreAPIError, match="apid must be"):
        invalid_id.dump_mlir(type_args=(apid,))


def test_trace_rejects_runtime_id():
    with pytest.raises(tla.TlaCoreAPIError, match="compile-time"):
        runtime_id.dump_mlir(type_args=(tla.Int32(0),))


@tla.kernel
def duplicate_start() -> None:
    tla.trace_start(2)
    tla.trace_start(2)


@tla.kernel
def missing_end() -> None:
    tla.trace_start(3)


@tla.kernel
def mismatched_id() -> None:
    tla.trace_start(1)
    tla.trace_end(2)


@tla.kernel
def mismatched_pipe() -> None:
    with tla.vector():
        tla.trace_start(tla.pipes.VECTOR, 2)
        tla.trace_end(2)


@tla.kernel
def mismatched_core() -> None:
    with tla.cube():
        tla.trace_start(2)
    with tla.vector():
        tla.trace_end(2)


@tla.kernel
def all_pipes() -> None:
    tla.trace_start(tla.pipes.ALL, 1)


@tla.kernel
def unsupported_pipe() -> None:
    with tla.vector():
        tla.trace_start(tla.pipes.CUBE, 1)


@tla.kernel
def simt_marker() -> None:
    with tla.vector():
        with tla.vec.func(mode="simt", thread_block_dim=32):
            tla.trace_start(0)


@tla.kernel
def simd_start() -> None:
    with tla.vector():
        with tla.vec.func(mode="simd"):
            tla.trace_start(tla.pipes.VECTOR, 9)


@tla.kernel
def simd_end() -> None:
    with tla.vector():
        tla.trace_start(9)
        with tla.vec.func():
            tla.trace_end(9)


@tla.kernel
def mixed_duplicate_cube() -> None:
    tla.trace_start(4)
    with tla.cube():
        tla.trace_start(4)
        tla.trace_end(4)
    with tla.vector():
        tla.pipe_barrier(tla.pipes.MTE3)
    tla.trace_end(4)


@tla.kernel
def mixed_duplicate_vector() -> None:
    with tla.cube():
        tla.pipe_barrier(tla.pipes.CUBE)
    with tla.vector():
        tla.trace_start(tla.pipes.VECTOR, 4)
    tla.trace_start(tla.pipes.MTE2, 4)
    tla.trace_end(tla.pipes.MTE2, 4)
    with tla.vector():
        tla.trace_end(tla.pipes.VECTOR, 4)


@pytest.mark.parametrize(
    "kernel, message",
    [
        (duplicate_start, "already has an open"),
        (missing_end, "missing trace_end"),
        (mismatched_id, "unmatched trace_start"),
        (mismatched_pipe, "unmatched trace_start"),
        (mismatched_core, "unmatched trace_start"),
        (all_pipes, "unsupported trace pipe"),
        (unsupported_pipe, "unsupported trace pipe"),
        (simt_marker, "SIMT"),
        (simd_start, "SIMD"),
        (simd_end, "SIMD"),
        (mixed_duplicate_cube, "already has an open trace interval on cube"),
        (mixed_duplicate_vector, "already has an open trace interval on vector"),
    ],
)
def test_trace_rejects_misuse(kernel, message):
    with pytest.raises(tla.TlaCoreAPIError, match=message):
        kernel.dump_mlir()


@pytest.mark.parametrize("operation", [tla.trace_start, tla.trace_end])
def test_trace_requires_staging(operation):
    with pytest.raises(tla.TlaIRNotExecutableError):
        operation(0)
