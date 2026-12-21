from typing import Annotated, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class Provider(Protocol):
    def geometry(
        self, images: list[np.ndarray]
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]: ...
    def segment(self, image, points, box, prior) -> list[np.ndarray]: ...
    def object(self, image, mask, camera_xyz) -> bytes: ...


class Candidate(BaseModel):
    id: str
    frame: str
    mask: str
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
