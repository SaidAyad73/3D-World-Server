"""Cross-view attention adapter for frozen VGGT global transformer blocks."""

from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F


class CrossViewAdapter(nn.Module):
    """Low-rank cross-view residual attention module with optional confidence gating."""

    def __init__(self, dim: int, gated: bool = False, rank: int = 64, heads: int = 4):
        super().__init__()
        if rank % heads != 0:
            raise ValueError(f"rank ({rank}) must be divisible by heads ({heads})")
        self.gated = bool(gated)
        self.heads = heads
        self.rank = rank
        if self.gated:
            self.gate = nn.Linear(2, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
            self.source_bias = nn.Parameter(torch.zeros(()))
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, rank)
        self.k = nn.Linear(dim, rank)
        self.v = nn.Linear(dim, rank)
        self.out = nn.Linear(rank, dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.scale = nn.Parameter(torch.tensor(0.5))
        self.geo = nn.Parameter(torch.tensor(1.0))
        self.cover = nn.Parameter(torch.tensor(0.0))

    def forward(self, tokens: torch.Tensor, ctx: dict) -> torch.Tensor:
        pool_size = int(ctx.get("pool_size", 4))
        views, gh, gw, special = ctx["shape"]
        batch_size, total_tokens, dim = tokens.shape
        patches = gh * gw
        if batch_size != 1 or total_tokens != views * (special + patches):
            raise ValueError(
                f"Token shape {tuple(tokens.shape)} does not match context {ctx['shape']}"
            )
        if views < 2:
            return tokens

        normalized = self.norm(tokens).reshape(views, special + patches, dim)
        patch_tokens = normalized[:, special:]
        head_dim = self.rank // self.heads
        queries = self.q(patch_tokens).reshape(views, patches, self.heads, head_dim).float()
        grid = patch_tokens.transpose(1, 2).reshape(views, dim, gh, gw)
        pooled = (
            F.adaptive_avg_pool2d(grid, (min(pool_size, gh), min(pool_size, gw)))
            .flatten(2)
            .transpose(1, 2)
        )
        keys_all = self.k(pooled).reshape(views, -1, self.heads, head_dim)
        values_all = self.v(pooled).reshape(views, -1, self.heads, head_dim)

        quality = None
        source_quality = None
        if self.gated:
            if "quality" not in ctx or ctx["quality"] is None:
                raise ValueError("Gated CrossViewAdapter requires 'quality' in context")
            quality = ctx["quality"].reshape(views, 1, gh, gw)
            source_quality = F.adaptive_avg_pool2d(
                quality, (min(pool_size, gh), min(pool_size, gw))
            ).flatten(1)

        attended = []
        gates = []
        for idx in range(views):
            other = [j for j in range(views) if j != idx]
            keys = keys_all[other].reshape(-1, self.heads, head_dim).float()
            values = values_all[other].reshape(-1, self.heads, head_dim).float()
            weights = torch.einsum("phd,khd->phk", queries[idx], keys) / head_dim**0.5
            if self.gated:
                conf = source_quality[other].flatten()
                weights = (
                    weights
                    + 2 * self.source_bias.tanh() * conf.clamp_min(0.05).log()
                )
                trust = (weights.softmax(-1) * conf).sum(-1).mean(-1)
                features = torch.stack([quality[idx].flatten(), trust], -1)
                gates.append(1 + 0.5 * self.gate(2 * features - 1).float().tanh())
            attended.append(
                torch.einsum("phk,khd->phd", weights.softmax(-1), values).reshape(
                    patches, self.rank
                )
            )

        delta = (
            self.out(torch.stack(attended).to(patch_tokens.dtype)).to(tokens.dtype)
            * self.scale.tanh()
        )
        if self.gated:
            delta = delta * torch.stack(gates).to(delta.dtype)

        extra = torch.cat(
            [
                delta.mean(1, keepdim=True),
                delta.new_zeros(views, special - 1, dim),
                delta,
            ],
            dim=1,
        )
        strength = float(ctx.get("strength", 1.0))
        return tokens + strength * extra.reshape_as(tokens)


def confidence_quality_map(
    prediction: dict, height: int, width: int, patch_size: int = 14
) -> torch.Tensor:
    """Compute per-patch normalized confidence map from a base VGGT forward pass."""
    maps = []
    for key in ("world_points_conf", "depth_conf"):
        if key not in prediction:
            raise KeyError(f"Base VGGT output missing required key '{key}'")
        conf = (
            prediction[key]
            .float()
            .reshape(-1, 1, height, width)
            .clamp_min(1e-6)
        )
        pooled = F.avg_pool2d(conf, patch_size, patch_size)
        median = pooled.median().clamp_min(1e-6)
        maps.append(pooled / (pooled + median))
    return (maps[0] * maps[1]).sqrt()


def load_crossview_adapter(path: str | Path, dim: int, device: str | torch.device) -> nn.ModuleList:
    """Load a CrossViewAdapter checkpoint with strict architecture validation."""
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Cross-view adapter checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint["state"] if isinstance(checkpoint, dict) and "state" in checkpoint else checkpoint
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Invalid cross-view adapter checkpoint state in {checkpoint_path}")

    indices = []
    for key in state:
        prefix = key.split(".", 1)[0]
        if not prefix.isdigit():
            raise ValueError(f"Unexpected state key '{key}' in {checkpoint_path}")
        indices.append(int(prefix))
    num_blocks = max(indices) + 1
    gated = any(key.endswith(".gate.weight") for key in state)

    layers = nn.ModuleList([CrossViewAdapter(dim, gated=gated) for _ in range(num_blocks)])
    layers.load_state_dict(state, strict=True)
    return layers.to(device).eval().requires_grad_(False)
