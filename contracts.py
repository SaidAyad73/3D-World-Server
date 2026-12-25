"""Stage contracts. Images use RGB, masks use source pixels, XYZ uses OpenCV axes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Annotated, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class ModelResourceError(RuntimeError):
    """An actionable, publishable model memory diagnostics message."""


@dataclass(frozen=True)
class Capabilities:
    required: tuple[str, ...]
    optional: tuple[str, ...]
    outputs: tuple[str, ...]
    max_views: int | None = None

    def __post_init__(self):
        if set(self.required) & set(self.optional) or not self.outputs:
            raise ValueError(
                "Declare disjoint input requirements and at least one output"
            )
        if self.max_views is not None and self.max_views < 1:
            raise ValueError("max_views must be positive")

    def accepts(self, name):
        """An unlisted input is unsupported."""
        return name in self.required or name in self.optional

    def check(self, **values):
        """Check presence without treating zeros or NumPy arrays as booleans."""
        for name in self.required:
            if values.get(name) is None:
                raise ValueError(f"Missing required input: {name}")
        for name, value in values.items():
            if value is not None and not self.accepts(name):
                raise ValueError(f"Unsupported input: {name}")


class View(NamedTuple):
    """Pixel-aligned points, camera-to-world pose and source calibration."""

    world: np.ndarray
    camera: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray
    units: str = "relative"

    @property
    def valid(self):
        return (
            np.isfinite(self.world).all(-1)
            & np.isfinite(self.camera).all(-1)
            & (self.camera[..., 2] > 0)
        )


class SceneReconstructor(ABC):
    capabilities: Capabilities

    @abstractmethod
    def __call__(self, images: list[np.ndarray]) -> list[View]:
        """Estimate geometry in one shared coordinate system."""


class ObjectSegmenter(ABC):
    capabilities: Capabilities

    @abstractmethod
    def __call__(
        self, image, points=None, box=None, prior=None, text=None
    ) -> list[np.ndarray]:
        """Return aligned boolean masks for the source frame."""


class SceneAnalyzer(ABC):
    capabilities: Capabilities

    @abstractmethod
    def __call__(self, image: np.ndarray) -> list[str]:
        """Propose distinct reconstructable object phrases for the source frame."""


class ObjectReconstructor(ABC):
    capabilities: Capabilities

    @abstractmethod
    def __call__(self, image, mask=None, camera_xyz=None) -> bytes:
        """Return GLB bytes with pose baked into OpenCV camera space in input units."""


class PhysicsEstimator(ABC):
    capabilities: Capabilities

    @abstractmethod
    def __call__(self, label, size, units="relative", material="unknown") -> dict:
        """Estimate the supported components from object evidence."""


class Candidate(BaseModel):
    id: str
    frame: str
    mask: str | None = None
    label: str = Field(min_length=1, max_length=100)


class Selection(BaseModel):
    objects: list[Candidate] = Field(min_length=1)


Positive = Annotated[float, Field(gt=0)]


class Estimate(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=100)
    size: tuple[Positive, Positive, Positive]
    units: str
    material: str = "unknown"
