"""Cross-view attention adapter for frozen VGGT global transformer blocks."""

import hashlib
import re
from pathlib import Path
from urllib.parse import urlparse

import torch
from torch import nn
import torch.nn.functional as F


class CrossViewAdapter(nn.Module):
    """Low-rank cross-view residual attention module with optional confidence gating."""

    def __init__(self, dim: int, gated: bool = False, rank: int = 64, heads: int = 4):
        """Initialize projection layers, output zero-initialization, and optional gate.

        Args:
            dim: Transformer token embedding dimension.
            gated: If ``True``, enable confidence-weighted source bias and residual gating.
            rank: Bottleneck attention dimension; must be divisible by ``heads``.
            heads: Number of attention heads.

        Raises:
            ValueError: If ``rank`` is not divisible by ``heads``.
        """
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
        """Apply pooled cross-view residual attention across views with optional confidence gating.

        Args:
            tokens: Flattened multi-view token tensor of shape
                ``(1, views * (special + gh * gw), dim)``.
            ctx: Context dict containing ``shape`` as ``(views, gh, gw, special)``,
                optional ``pool_size`` (default ``4``), optional ``strength`` (default
                ``1.0``), and required ``quality`` when ``self.gated`` is ``True``.

        Returns:
            Tensor with the same shape and dtype as ``tokens`` containing the residual update.

        Raises:
            ValueError: If token shape does not match ``ctx["shape"]`` or confidence
                ``quality`` is missing for a gated adapter.
        """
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
    """Compute per-patch normalized confidence map from a base VGGT forward pass.

    Args:
        prediction: VGGT output dictionary containing ``world_points_conf`` and ``depth_conf``.
        height: Input image height in pixels.
        width: Input image width in pixels.
        patch_size: Square patch stride for average pooling.

    Returns:
        Per-patch normalized quality tensor formed by the geometric mean of pooled
        world-point and depth confidence maps.

    Raises:
        KeyError: If ``world_points_conf`` or ``depth_conf`` is missing from ``prediction``.
    """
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


_GDRIVE_FILE_RE = re.compile(r"/file/d/([A-Za-z0-9_-]+)|[?&]id=([A-Za-z0-9_-]+)")


def _normalize_download_url(url: str) -> str:
    """Convert Google Drive share links into direct download URLs.

    Args:
        url: Original HTTP(S) URL.

    Returns:
        Direct download URL for Google Drive links, or ``url`` unchanged otherwise.

    Raises:
        ValueError: If a Google Drive URL does not contain a recognizable file ID.
    """
    parsed = urlparse(url)
    host = parsed.netloc.lower()
    if host in ("drive.google.com", "docs.google.com", "drive.usercontent.google.com"):
        match = _GDRIVE_FILE_RE.search(url)
        if not match:
            raise ValueError(f"Could not extract Google Drive file ID from URL: {url}")
        file_id = match.group(1) or match.group(2)
        return (
            f"https://drive.usercontent.google.com/download"
            f"?id={file_id}&export=download&confirm=t"
        )
    return url


def resolve_adapter_path(source: str | Path, cache_dir: str | Path | None = None) -> Path:
    """Return a local checkpoint path, downloading and caching if source is an HTTP(S) URL.

    Args:
        source: Local filesystem path or HTTP(S) URL pointing to an adapter checkpoint.
        cache_dir: Optional directory for caching downloaded checkpoints; defaults to
            ``~/.cache/3d_world``.

    Returns:
        Resolved local ``Path`` to the checkpoint file.

    Raises:
        RuntimeError: If a download returns HTML or empty content instead of a binary checkpoint.
        FileNotFoundError: If a local checkpoint path does not exist.
    """
    text = str(source).strip()
    if text.startswith(("http://", "https://")):
        import httpx

        target_dir = Path(cache_dir) if cache_dir else Path.home() / ".cache" / "3d_world"
        target_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        destination = target_dir / f"crossview_{digest}.pt"
        if destination.is_file() and destination.stat().st_size > 0:
            return destination

        download_url = _normalize_download_url(text)
        response = httpx.get(download_url, follow_redirects=True, timeout=120.0)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        if "text/html" in content_type or not response.content:
            raise RuntimeError(
                f"Adapter download did not return a checkpoint binary (content-type={content_type!r})"
            )
        tmp = destination.with_suffix(".pt.tmp")
        tmp.write_bytes(response.content)
        tmp.replace(destination)
        return destination

    checkpoint_path = Path(text).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Cross-view adapter checkpoint not found: {checkpoint_path}")
    return checkpoint_path


def load_crossview_adapter(
    source: str | Path,
    dim: int,
    device: str | torch.device,
    cache_dir: str | Path | None = None,
) -> nn.ModuleList:
    """Load a CrossViewAdapter checkpoint (local path or URL) with strict validation.

    Args:
        source: Local path or HTTP(S) URL of the adapter checkpoint.
        dim: Transformer token embedding dimension expected by the adapter layers.
        device: Target PyTorch device.
        cache_dir: Optional cache directory used when downloading from a URL.

    Returns:
        Frozen ``nn.ModuleList`` of ``CrossViewAdapter`` modules placed on ``device`` in eval mode.

    Raises:
        ValueError: If the checkpoint state dict is empty, invalid, or contains non-numeric block keys.
    """
    checkpoint_path = resolve_adapter_path(source, cache_dir=cache_dir)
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
