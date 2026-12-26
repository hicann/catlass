from __future__ import annotations

import inspect

import pytest

import catlass.tla as tla
from catlass.base_dsl.core import BaseDSL
from catlass.tla import Output, Tensor
from catlass.tla import tensor_direction as direction

OutTensor = Tensor[Output]


@pytest.mark.parametrize("resolve", [False, True])
def test_tensor_directions_and_aliases(resolve) -> None:
    def kernel(
        src: tla.Tensor[tla.Input],
        plain: tla.Tensor,
        dst: Tensor[Output],
        alias: OutTensor,
        typed: tla.Tensor[tla.Float16, (8,), (1,), tla.Output],
        state: tla.Tensor[tla.InOut],
        scratch: tla.Tensor[tla.Workspace],
    ):
        pass

    signature = inspect.signature(kernel, eval_str=resolve)
    assert direction._extract_param_directions(signature, globals()) == (0, 0, 1, 1, 1, 2, 3)


def test_unresolved_return_annotation_preserves_output_directions() -> None:
    def kernel(alias: OutTensor, partial: "tla.Tensor[tla.MissingType, (8,), (1,), tla.Output]"):
        pass

    kernel.__annotations__["return"] = "MissingResult"
    signature = BaseDSL()._get_signature(kernel)
    assert isinstance(signature.parameters["alias"].annotation, str)
    assert direction._extract_param_directions(signature, globals()) == (1, 1)


def test_only_explicit_tensor_annotations_set_directions() -> None:
    class Other:
        Output = object()

    def kernel(
        unrelated: Other.Output,
        nested: list[tla.Output],
        foreign: Other.Tensor[tla.Output],
        unknown: tla.Tensor[Other.Output],
        bare: Output,
        dst: Tensor[Output],
        state: tla.Tensor[tla.InOut],
    ):
        pass

    signature = inspect.signature(kernel)
    assert direction._extract_param_directions(signature, {"Other": Other}) == (0, 0, 0, 0, 0, 1, 2)
