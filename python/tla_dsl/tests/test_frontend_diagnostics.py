import sys

import pytest

from catlass import frontend_diagnostics, runtime, tla


def test_region_error_qualifies_vec_func() -> None:
    @tla.kernel
    def kernel():
        with tla.vec.func(mode="simd"):
            pass

    with pytest.raises(runtime.TlaCoreAPIError, match=r"tla\.vec\.func must be nested inside tla\.vector\(\)"):
        kernel.dump_mlir(type_args=())


def test_region_error_preserves_qualified_operation_name() -> None:
    with runtime._frontend_emission(), pytest.raises(runtime.TlaCoreAPIError) as exc:
        runtime._require_enclosing_region("other_ext.read", "vector", qualified=True)
    assert str(exc.value) == "other_ext.read must be nested inside tla.vector()"


def test_install_excepthook_wraps_the_current_host_hook(monkeypatch) -> None:
    calls: list[tuple[object, object, object]] = []

    def host_hook(exc_type, exc_value, exc_traceback) -> None:
        calls.append((exc_type, exc_value, exc_traceback))

    monkeypatch.setattr(sys, "excepthook", host_hook)
    monkeypatch.setattr(
        frontend_diagnostics,
        "_delegate_excepthook",
        frontend_diagnostics._delegate_excepthook,
    )

    frontend_diagnostics.install_excepthook()

    assert sys.excepthook is frontend_diagnostics._catlass_excepthook
    assert frontend_diagnostics._delegate_excepthook is host_hook

    error = ValueError("host hook must be preserved")
    frontend_diagnostics._catlass_excepthook(ValueError, error, None)
    assert calls == [(ValueError, error, None)]
