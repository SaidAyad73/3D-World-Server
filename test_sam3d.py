"""CPU-only regression checks for the adapter's memory policy."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sam3d import _MIB, _budget, _page_weights


class AllocationError(RuntimeError):
    """Stand-in for the CUDA allocator exception."""


def test_budget_fails_once_with_stage_and_restores_previous_limit():
    cuda = Mock(OutOfMemoryError=AllocationError)
    cuda.mem_get_info.return_value = (5 * _MIB, 32 * _MIB)
    cuda.memory_allocated.return_value = 0
    cuda.max_memory_allocated.return_value = 14 * _MIB
    cuda.get_per_process_memory_fraction.return_value = 0.75
    with (
        pytest.raises(
            RuntimeError, match="mesh: budget=16 MiB, available=5 MiB, peak=14 MiB"
        ) as err,
        _budget(cuda, 16, lambda: "mesh"),
    ):
        raise AllocationError("unable to allocate")
    assert isinstance(err.value.__cause__, AllocationError)
    assert [c.args for c in cuda.set_per_process_memory_fraction.call_args_list] == [
        (0.5,),
        (0.75,),
    ]


@pytest.mark.parametrize("budget", [0, -1, 33])
def test_invalid_budget_does_not_change_allocator(budget):
    cuda = Mock()
    cuda.mem_get_info.return_value = (30 * _MIB, 32 * _MIB)
    with (
        pytest.raises(ValueError, match="OBJECT_VRAM_MIB"),
        _budget(cuda, budget, lambda: "init"),
    ):
        pytest.fail("Invalid limit accepted")
    cuda.set_per_process_memory_fraction.assert_not_called()


def test_only_active_network_moves_and_custom_decoder_keeps_precision():
    generator, decoder, condition = Mock(), Mock(), Mock()
    sparse_generator = Mock()
    pipeline = SimpleNamespace(
        device="cuda",
        models={
            "ss_generator": generator,
            "slat_generator": sparse_generator,
            "slat_decoder_mesh": decoder,
            "ss_encoder": None,
        },
        condition_embedders={"ss_condition_embedder": condition},
    )
    torch = Mock()
    torch.cuda.memory_allocated.return_value = 0
    torch.nn.Linear = torch.nn.Conv2d = torch.nn.Conv3d = Mock
    for model in (generator, decoder, condition, sparse_generator):
        model.modules.return_value = [model]
    _page_weights(pipeline, torch)
    generator.to.assert_called_once_with(dtype=torch.bfloat16)
    condition.to.assert_called_once_with(dtype=torch.bfloat16)
    decoder.to.assert_not_called()
    sparse_generator.to.assert_not_called()
    activate = decoder.register_forward_pre_hook.call_args.args[0]
    offload = decoder.register_forward_hook.call_args.args[0]
    assert decoder.register_forward_hook.call_args.kwargs["always_call"]
    activate(decoder, ())
    decoder.to.assert_called_once_with("cuda")
    assert pipeline.stage == "slat_decoder_mesh"
    offload(decoder, (), None)
    decoder.cpu.assert_called_once()
    condition.cpu.assert_not_called()
    generator.cpu.assert_not_called()
