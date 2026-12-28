"""Tests for CrossViewAdapter loading, forward math, and VGGT hook integration."""

from pathlib import Path
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn

from crossview import CrossViewAdapter, confidence_quality_map, load_crossview_adapter
from models import _vggt_views


def test_crossview_adapter_forward_and_strength():
    torch.manual_seed(0)
    dim, views, gh, gw, special = 32, 2, 4, 4, 5
    tokens = torch.randn(1, views * (special + gh * gw), dim)
    ctx = {"shape": (views, gh, gw, special), "pool_size": 4, "strength": 1.0}

    std = CrossViewAdapter(dim, gated=False, rank=16, heads=4).eval()
    assert torch.allclose(std(tokens, ctx), tokens)

    nn.init.normal_(std.out.weight, std=0.1)
    delta_full = std(tokens, {**ctx, "strength": 1.0}) - tokens
    delta_quarter = std(tokens, {**ctx, "strength": 0.25}) - tokens
    assert delta_full.abs().max() > 0
    assert torch.allclose(delta_quarter, 0.25 * delta_full, atol=1e-5)

    single = torch.randn(1, special + gh * gw, dim)
    assert torch.allclose(std(single, {"shape": (1, gh, gw, special)}), single)

    gated = CrossViewAdapter(dim, gated=True, rank=16, heads=4).eval()
    nn.init.normal_(gated.out.weight, std=0.1)
    with pytest.raises(ValueError, match="quality"):
        gated(tokens, ctx)
    pred = {
        "world_points_conf": torch.rand(1, views, gh * 14, gw * 14) + 0.1,
        "depth_conf": torch.rand(1, views, gh * 14, gw * 14) + 0.1,
    }
    quality = confidence_quality_map(pred, gh * 14, gw * 14)
    out = gated(tokens, {**ctx, "quality": quality, "strength": 0.5})
    assert out.shape == tokens.shape
    assert torch.isfinite(out).all()


def test_crossview_adapter_loads_finetuned_checkpoints():
    weights_dir = Path(__file__).resolve().parent.parent / "teammates" / "hoda" / "weights"
    if not weights_dir.is_dir():
        pytest.skip("Local finetuned adapter weights directory not present")

    expected = [
        ("crossview_loss_adapter.pt", False),
        ("V73_best.pt", False),
        ("V75_best.pt", True),
    ]
    loaded = 0
    for filename, is_gated in expected:
        ckpt = weights_dir / filename
        if not ckpt.is_file():
            continue
        layers = load_crossview_adapter(ckpt, dim=1024, device="cpu")
        assert len(layers) == 2
        assert all(layer.gated is is_gated for layer in layers)
        tokens = torch.randn(1, 2 * (5 + 4 * 4), 1024)
        ctx = {"shape": (2, 4, 4, 5), "pool_size": 4, "strength": 0.25}
        if is_gated:
            ctx["quality"] = torch.full((2, 1, 4, 4), 0.5)
        with torch.inference_mode():
            out = layers[0](tokens, ctx)
            out = layers[1](out, ctx)
        assert out.shape == tokens.shape
        assert torch.isfinite(out).all()
        loaded += 1
    assert loaded > 0


class _DummyBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.attn = types.SimpleNamespace(proj=nn.Linear(dim, dim))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return tokens


class _DummyVGGT(nn.Module):
    def __init__(self, dim: int = 32, special: int = 5):
        super().__init__()
        self.dim = dim
        self.anchor = nn.Parameter(torch.zeros(1))
        self.aggregator = types.SimpleNamespace(
            patch_start_idx=special,
            global_blocks=nn.ModuleList([_DummyBlock(dim), _DummyBlock(dim)]),
        )
        self.calls = 0

    def forward(self, batch: torch.Tensor) -> dict:
        self.calls += 1
        views, _, height, width = batch.shape
        gh, gw = height // 14, width // 14
        tokens = torch.ones(1, views * (self.aggregator.patch_start_idx + gh * gw), self.dim)
        for block in self.aggregator.global_blocks:
            tokens = block(tokens)
        depth_val = tokens.abs().mean().clamp_min(0.5)
        return {
            "pose_enc": torch.zeros(1, views, 9),
            "depth": torch.full((1, views, height, width, 1), depth_val),
            "depth_conf": torch.ones(1, views, height, width),
            "world_points_conf": torch.ones(1, views, height, width),
        }


def test_vggt_views_hooks_standard_and_gated_and_cleans_up(monkeypatch):
    def fake_pose_enc(pose_enc, hw):
        views = pose_enc.shape[1]
        ext = torch.eye(4)[:3].unsqueeze(0).repeat(views, 1, 1).unsqueeze(0)
        intr = torch.eye(3).unsqueeze(0).repeat(views, 1, 1).unsqueeze(0)
        intr[..., 0, 0] = 500.0
        intr[..., 1, 1] = 500.0
        intr[..., 0, 2] = hw[1] / 2
        intr[..., 1, 2] = hw[0] / 2
        return ext, intr

    vggt_mod = types.ModuleType("vggt")
    utils_mod = types.ModuleType("vggt.utils")
    pose_mod = types.ModuleType("vggt.utils.pose_enc")
    pose_mod.pose_encoding_to_extri_intri = fake_pose_enc
    monkeypatch.setitem(sys.modules, "vggt", vggt_mod)
    monkeypatch.setitem(sys.modules, "vggt.utils", utils_mod)
    monkeypatch.setitem(sys.modules, "vggt.utils.pose_enc", pose_mod)

    images = [np.zeros((28, 28, 3), dtype=np.uint8), np.zeros((28, 28, 3), dtype=np.uint8)]
    model = _DummyVGGT(dim=32)

    # Standard adapter -> single forward pass, hooks cleaned up
    std_adapter = nn.ModuleList([CrossViewAdapter(32, gated=False, rank=16, heads=4) for _ in range(2)])
    views_std = _vggt_views(model, images, adapter=std_adapter)
    assert len(views_std) == 2
    assert model.calls == 1
    assert all(not block._forward_hooks for block in model.aggregator.global_blocks)

    # Gated adapter -> two forward passes (base quality + hooked), hooks cleaned up
    model.calls = 0
    gated_adapter = nn.ModuleList([CrossViewAdapter(32, gated=True, rank=16, heads=4) for _ in range(2)])
    views_gated = _vggt_views(model, images, adapter=gated_adapter)
    assert len(views_gated) == 2
    assert model.calls == 2
    assert all(not block._forward_hooks for block in model.aggregator.global_blocks)


def test_gdrive_adapter_download_and_caching(tmp_path, monkeypatch):
    import httpx
    from crossview import _normalize_download_url, resolve_adapter_path

    share_url = "https://drive.google.com/file/d/abc123_XYZ-9/view?usp=sharing"
    assert (
        _normalize_download_url(share_url)
        == "https://drive.usercontent.google.com/download?id=abc123_XYZ-9&export=download&confirm=t"
    )

    calls = []

    class _FakeResp:
        def __init__(self, content, content_type):
            self.content = content
            self.headers = {"content-type": content_type}

        def raise_for_status(self):
            return None

    def fake_get(url, follow_redirects=True, timeout=120.0):
        calls.append(url)
        return _FakeResp(b"fake-pt-bytes", "application/octet-stream")

    monkeypatch.setattr(httpx, "get", fake_get)
    first = resolve_adapter_path(share_url, cache_dir=tmp_path)
    second = resolve_adapter_path(share_url, cache_dir=tmp_path)
    assert first == second
    assert first.read_bytes() == b"fake-pt-bytes"
    assert len(calls) == 1

    # HTML response (e.g. private Drive link) must fail loudly
    monkeypatch.setattr(httpx, "get", lambda *a, **k: _FakeResp(b"<html>denied</html>", "text/html"))
    with pytest.raises(RuntimeError, match="checkpoint binary"):
        resolve_adapter_path("https://drive.google.com/file/d/other999/view", cache_dir=tmp_path)
