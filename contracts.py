"""Stage contracts. Images use RGB, masks use source pixels, XYZ uses OpenCV axes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Annotated, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Positive = Annotated[float, Field(gt=0)]


class ModelResourceError(RuntimeError):
    """Actionable, publishable model memory diagnostics message."""


@dataclass(frozen=True)
class Capabilities:
    """Declared required/optional input keys, output keys, and optional view limit for a stage."""

    required: tuple[str, ...]
    optional: tuple[str, ...]
    outputs: tuple[str, ...]
    max_views: int | None = None

    def __post_init__(self):
        if set(self.required) & set(self.optional) or not self.outputs:
            raise ValueError("Declare disjoint input requirements and at least one output")
        if self.max_views is not None and self.max_views < 1:
            raise ValueError("max_views must be positive")

    def accepts(self, name: str) -> bool:
        """Return True if the stage accepts the named input as required or optional."""
        return name in self.required or name in self.optional

    def check(self, **values):
        """Validate that all required inputs are present and no unsupported inputs are supplied."""
        for name in self.required:
            if values.get(name) is None:
                raise ValueError(f"Missing required input: {name}")
        for name, value in values.items():
            if value is not None and not self.accepts(name):
                raise ValueError(f"Unsupported input: {name}")


class View(NamedTuple):
    """Reconstructed camera view containing world/camera XYZ maps, pose, intrinsics, and units."""

    world: np.ndarray
    camera: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray
    units: str = "relative"

    @property
    def valid(self) -> np.ndarray:
        """Boolean mask of pixels with finite world/camera XYZ and positive camera depth."""
        return np.isfinite(self.world).all(-1) & np.isfinite(self.camera).all(-1) & (self.camera[..., 2] > 0)


class _StageAdapter(ABC):
    """Base interface for pluggable pipeline stage adapters declaring capabilities."""

    capabilities: Capabilities

    @abstractmethod
    def __call__(self, *args, **kwargs): ...


class SceneReconstructor(_StageAdapter):
    """Stage adapter interface that reconstructs multi-view camera geometry."""


class ObjectSegmenter(_StageAdapter):
    """Stage adapter interface that produces binary instance masks for an image."""


class SceneAnalyzer(_StageAdapter):
    """Stage adapter interface that lists reconstructable object phrases from an image."""


class ObjectReconstructor(_StageAdapter):
    """Stage adapter interface that reconstructs a single object mesh as GLB bytes."""


class PhysicsEstimator(_StageAdapter):
    """Stage adapter interface that estimates physics component properties for an object."""


class Candidate(BaseModel):
    """User-selected object candidate referencing a frame, optional mask, label, and physics."""

    id: str
    frame: str
    mask: str | None = None
    label: str = Field(min_length=1, max_length=100)
    material: str = Field(default="unknown", max_length=100)
    physics: dict | None = None


class Selection(BaseModel):
    """Non-empty list of object candidates submitted to finalize a scene."""

    objects: list[Candidate] = Field(min_length=1)


class Estimate(BaseModel):
    """Input payload for standalone object physics property estimation."""

    model_config = ConfigDict(allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=100)
    size: tuple[Positive, Positive, Positive]
    units: str
    material: str = "unknown"
