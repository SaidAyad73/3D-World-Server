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
    """Declared required/optional input keys, output keys, and optional view limit for a stage.

    Attributes:
        required: Input keys that must be supplied when invoking the adapter.
        optional: Additional input keys the adapter accepts when provided.
        outputs: Output types or features produced by the adapter.
        max_views: Optional positive maximum number of views supported per call.
    """

    required: tuple[str, ...]
    optional: tuple[str, ...]
    outputs: tuple[str, ...]
    max_views: int | None = None

    def __post_init__(self):
        """Validate that required/optional keys are disjoint, outputs exist, and max_views is positive.

        Raises:
            ValueError: If required and optional sets overlap, ``outputs`` is empty,
                or ``max_views`` is less than 1.
        """
        if set(self.required) & set(self.optional) or not self.outputs:
            raise ValueError("Declare disjoint input requirements and at least one output")
        if self.max_views is not None and self.max_views < 1:
            raise ValueError("max_views must be positive")

    def accepts(self, name: str) -> bool:
        """Return whether the stage accepts the named input.

        Args:
            name: Input parameter key to query.

        Returns:
            ``True`` if ``name`` is in ``required`` or ``optional``.
        """
        return name in self.required or name in self.optional

    def check(self, **values):
        """Validate supplied keyword inputs against declared capabilities.

        Args:
            **values: Candidate input arguments mapped by key name.

        Raises:
            ValueError: If a required input is missing or ``None``, or if a non-``None``
                value is passed for an unsupported key.
        """
        for name in self.required:
            if values.get(name) is None:
                raise ValueError(f"Missing required input: {name}")
        for name, value in values.items():
            if value is not None and not self.accepts(name):
                raise ValueError(f"Unsupported input: {name}")


class View(NamedTuple):
    """Reconstructed camera view containing world/camera XYZ maps, pose, intrinsics, and units.

    Attributes:
        world: ``H x W x 3`` world-space point map.
        camera: ``H x W x 3`` OpenCV camera-space point map.
        pose: ``4 x 4`` camera-to-world homogeneous transform matrix.
        intrinsics: ``3 x 3`` camera intrinsics matrix.
        units: Spatial unit identifier (``"relative"`` or ``"m"``).
    """

    world: np.ndarray
    camera: np.ndarray
    pose: np.ndarray
    intrinsics: np.ndarray
    units: str = "relative"

    @property
    def valid(self) -> np.ndarray:
        """Boolean mask of pixels with finite world/camera XYZ and positive camera depth.

        Returns:
            Boolean array of shape ``(H, W)``.
        """
        return np.isfinite(self.world).all(-1) & np.isfinite(self.camera).all(-1) & (self.camera[..., 2] > 0)


class _StageAdapter(ABC):
    """Base interface for pluggable pipeline stage adapters declaring capabilities.

    Attributes:
        capabilities: Static ``Capabilities`` descriptor published by the adapter class.
    """

    capabilities: Capabilities

    @abstractmethod
    def __call__(self, *args, **kwargs):
        """Execute the stage adapter with inputs matching its declared ``capabilities``."""
        ...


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
    """User-selected object candidate referencing a frame, optional mask, label, and physics.

    Attributes:
        id: Unique object identifier within the selection.
        frame: Artifact reference of the source image frame.
        mask: Optional artifact reference of the binary segmentation mask.
        label: Human-readable object label (1 to 100 characters).
        material: Optional material hint, defaulting to ``"unknown"``.
        physics: Optional caller-supplied physics component overrides.
    """

    id: str
    frame: str
    mask: str | None = None
    label: str = Field(min_length=1, max_length=100)
    material: str = Field(default="unknown", max_length=100)
    physics: dict | None = None


class Selection(BaseModel):
    """Non-empty list of object candidates submitted to finalize a scene.

    Attributes:
        objects: List containing at least one ``Candidate``.
    """

    objects: list[Candidate] = Field(min_length=1)


class Estimate(BaseModel):
    """Input payload for standalone object physics property estimation.

    Attributes:
        label: Object label (1 to 100 characters).
        size: Positive ``(x, y, z)`` bounding extents.
        units: Unit label describing ``size``.
        material: Material hint, defaulting to ``"unknown"``.
    """

    model_config = ConfigDict(allow_inf_nan=False)
    label: str = Field(min_length=1, max_length=100)
    size: tuple[Positive, Positive, Positive]
    units: str
    material: str = "unknown"
