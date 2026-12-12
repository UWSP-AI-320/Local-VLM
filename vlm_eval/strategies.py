"""What to send to the model for one sample: the images and the prompt.

A strategy returns a ModelInput (send this to the model) or a Decision (the
answer is known without the model, for example "blank" when the detector
found no animal).

- FrameStrategy:        the base pipeline: one full photo per request, no detector.
- DetectorCropStrategy: the MegaDetector pipeline (detector_strategy.py).

The runner depends only on the InputStrategy protocol, so a new strategy needs
no change in the runner or the scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
from PIL import Image

from . import images, prompting
from .classes import HINTS_VERSION, ClassCatalog


@dataclass(frozen=True)
class ModelInput:
    prompt: str
    images: list[Image.Image]
    jpeg_quality: int = 92

    def encoded(self) -> list[str]:
        return [images.to_base64_jpeg(img, self.jpeg_quality) for img in self.images]


@dataclass(frozen=True)
class Decision:
    """An answer made without the model."""
    label: str
    reason: str


class InputStrategy(Protocol):
    name: str

    def build(self, row: pd.Series, catalog: ClassCatalog) -> ModelInput | Decision: ...


@dataclass(frozen=True)
class FrameStrategy:
    """One full photo per request, resized to `side` (up or down); no detector.

    answer_codes: if given, the answer list has only these codes (for example the
    species list of a camera site). Never make this list from the labels of the
    photos that you score: that gives the model test-label information.
    """
    side: int
    enhanced: bool
    species_hints: bool = False
    answer_codes: tuple[str, ...] | None = None

    @property
    def name(self) -> str:
        hints = f"_hints{HINTS_VERSION}" if self.species_hints else ""
        return (f"frame_px{self.side}{'_enh' if self.enhanced else ''}{hints}"
                f"{'_present' if self.answer_codes else ''}")

    def excluded_codes(self, catalog: ClassCatalog) -> tuple[str, ...]:
        if not self.answer_codes:
            return ()
        return tuple(c for c in catalog.codes if c not in self.answer_codes)

    def build(self, row: pd.Series, catalog: ClassCatalog) -> ModelInput:
        img = images.prepare(images.load_rgb(Path(row["paths"][0])), self.side, self.enhanced)
        prompt = prompting.frame_prompt(catalog, field_marks=self.species_hints,
                                        exclude=self.excluded_codes(catalog))
        return ModelInput(prompt, [img])
