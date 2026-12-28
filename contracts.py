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
        return name in self.required or name in self.optional

    def check(self, **values):
        for name in self.required:
            if values.get(name) is None:
                raise ValueError(f"Missing required input: {name}")
        for name, value in values.items():
            if value is not None and not self.accepts(name):
                raise ValueError(f"Unsupported input: {name}")


class View(NamedTuple):
    world: np.ndarray
    camera: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray
    units: str = "relative"

    @property
    def valid(self) -> np.ndarray:
        return np.isfinite(self.world).all(-1) & np.isfinite(self.camera).all(-1) & (self.camera[..., 2] > 0)


class _StageAdapter(ABC):
    capabilities: Capabilities

    @abstractmethod
    def __call__(self, *args, **kwargs): ...


class SceneReconstructor(_StageAdapter): pass
class ObjectSegmenter(_StageAdapter): pass
class SceneAnalyzer(_StageAdapter): pass
class ObjectReconstructor(_StageAdapter): pass
class PhysicsEstimator(_StageAdapter): pass


class Candidate(BaseModel):
    id: str
    frame: str
    mask: str | None = None
    label: str = Field(min_length=1, max_length=100)
    material: str = Field(default="unknown", max_length=100)
    physics: dict | None = None


class Selection(BaseModel):
    objects: list[Candidate] = Field(min_length=1)


class Estimate(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=100)
    size: tuple[Positive, Positive, Positive]
    units: str
    material: str = "unknown"
