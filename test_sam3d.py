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


def test_budget_lru_keeps_resident_and_evicts_only_when_exceeding_budget():
    torch = Mock()
    torch.nn.Linear = torch.nn.Conv2d = torch.nn.Conv3d = Mock
    allocated = [0]
    torch.cuda.memory_allocated.side_effect = lambda: allocated[0]

    def make_module(size_mib):
        m = Mock()
        param = Mock()
        param.numel.return_value = size_mib * _MIB // 4
        param.element_size.return_value = 4
        m.parameters.return_value = [param]
        m.buffers.return_value = []
        m.modules.return_value = [m]
        m.to.side_effect = lambda dev: allocated.__setitem__(0, allocated[0] + size_mib * _MIB)
        m.cpu.side_effect = lambda: allocated.__setitem__(0, max(0, allocated[0] - size_mib * _MIB))
        return m

    m1 = make_module(3000)
    m2 = make_module(3000)
    m3 = make_module(4000)
    pipeline = SimpleNamespace(
        device="cuda",
        models={"m1": m1, "m2": m2, "m3": m3},
        condition_embedders={},
    )
    _page_weights(pipeline, torch, budget_mib=9000, headroom_mib=1000)

    act1 = m1.register_forward_pre_hook.call_args.args[0]
    act2 = m2.register_forward_pre_hook.call_args.args[0]
    act3 = m3.register_forward_pre_hook.call_args.args[0]
    off1 = m1.register_forward_hook.call_args.args[0]

    act1(m1, ())
    off1(m1, (), None)
    assert m1.cpu.call_count == 0
    # Re-activating m1 when already resident performs zero CUDA transfers.
    act1(m1, ())
    assert m1.to.call_count == 1

    # m2 fits alongside m1 (3000 + 3000 + 1000 <= 9000)
    act2(m2, ())
    assert m1.cpu.call_count == 0

    # m3 requires 4000 + 1000 headroom = 5000; 6000 allocated -> evicts LRU m1 first
    act3(m3, ())
    assert m1.cpu.call_count == 1
    assert m2.cpu.call_count == 0

    # Explicit eviction before texture baking clears remaining inactive modules
    pipeline._evict_all()
    assert m2.cpu.call_count == 1
    assert m3.cpu.call_count == 1


def test_persistent_worker_reuses_frame_isolates_errors_and_closes(tmp_path):
    import sys
    from pathlib import Path
    import numpy as np
    import trimesh
    from object_worker import PersistentObjectWorker

    helper = tmp_path / "fake_worker.py"
    helper.write_text(
        """
import json, sys
from pathlib import Path
import numpy as np
import trimesh

print(json.dumps({"ready": True, "cold_load_s": 0.01, "host_rss_mib": 128.0}), flush=True)
cached = None
for line in sys.stdin:
    req = json.loads(line)
    if req["op"] == "shutdown":
        print(json.dumps({"ok": True}), flush=True)
        break
    root = Path(req["dir"])
    if not req["reuse_frame"]:
        assert (root / "image.npy").is_file() and (root / "camera.npy").is_file()
        cached = (np.load(root / "image.npy"), np.load(root / "camera.npy"))
    else:
        assert not (root / "image.npy").exists() and not (root / "camera.npy").exists()
    mask = np.load(root / "mask.npy")
    if mask.sum() == 1:
        print(json.dumps({"ok": False, "kind": "resource", "message": "OOM on mask", "frame_cached": True}), flush=True)
        continue
    (root / "mesh.glb").write_bytes(trimesh.creation.box().export(file_type="glb"))
    print(json.dumps({"ok": True, "elapsed_s": 0.01, "host_rss_mib": 128.0}), flush=True)
""".strip(),
        encoding="utf8",
    )

    # Point PersistentObjectWorker at our synthetic helper script via a tiny wrapper module
    worker = PersistentObjectWorker(
        executable=Path(sys.executable),
        device="cpu",
        checkpoint=helper,
        budget_mib=1024,
    )
    # Override command target cleanly to run the helper script instead of object_worker.py
    orig_start = worker._start

    def start_helper():
        import subprocess

        worker._process = subprocess.Popen(
            [sys.executable, str(helper)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            encoding="utf8",
            bufsize=1,
        )
        banner = worker._process.stdout.readline()
        assert '"ready": true' in banner

    worker._start = start_helper
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    camera = np.ones((4, 4, 3), dtype=np.float32)
    m1 = np.zeros((4, 4), dtype=bool)
    m1[0, 0] = True
    m2 = np.ones((4, 4), dtype=bool)

    with pytest.raises(RuntimeError, match="OOM on mask"):
        worker(image, m1, camera)
    # Worker stays alive and reuses the cached frame for mask 2
    glb = worker(image, m2, camera)
    assert glb.startswith(b"glTF")
    worker.close()
    assert worker._process is None
