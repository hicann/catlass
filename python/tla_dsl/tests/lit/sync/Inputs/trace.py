import catlass.tla as tla


@tla.kernel
def mixed_trace() -> None:
    with tla.cube():
        tla.trace_start(0)
        tla.pipe_barrier(tla.pipes.CUBE)
        tla.trace_end(0)
        tla.trace_start(1023)
        tla.trace_end(1023)
    with tla.vector():
        p = tla.allocate(64, tla.Float32, tla.AddressSpace.ub, 256)
        t = tla.make_tensor(p, tla.make_layout(tla.make_shape(64), tla.make_stride(1)))
        tla.trace_start(tla.pipes.VECTOR, 9)
        with tla.vec.func(mode="simd"):
            x = t.load()
            y = tla.add(x, x)
            t.store(y)
        tla.trace_end(tla.pipes.VECTOR, 9)


print(mixed_trace.dump_mlir())
