"""What to send to the model for one sample: the images and the prompt.

A strategy returns a ModelInput (send this to the model) or a Decision (the
answer is known without the model, for example "blank" when the detector
found no animal).

- OriginalFrameStrategy: the first run (vlm_zero_shot.ipynb): one photo, the
                   original prompt, no enlargement. Keep it unchanged, so the
                   first results can be reproduced.
- DetectorCropStrategy (detector_strategy.py): the MegaDetector pipeline.
- FrameStrategy:   one enlarged, enhanced photo per request.
- CaptureStrategy: all photos of one capture event per request, plus an
                   optional enlarged "motion zoom". The dataset label belongs
                   to the capture event, so this unit matches the label.

The runner depends only on the InputStrategy protocol, so a new strategy (for
example a detector crop) needs no change in the runner or the scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd
from PIL import Image

from . import images, motion, prompting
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
class OriginalFrameStrategy:
    """Exactly the input of the first run: one photo, made smaller only if larger than max_side."""
    max_side: int = 640

    @property
    def name(self) -> str:
        return f"px{self.max_side}"

    def build(self, row: pd.Series, catalog: ClassCatalog) -> ModelInput:
        img = images.thumbnail(images.load_rgb(Path(row["paths"][0])), self.max_side)
        return ModelInput(prompting.original_frame_prompt(catalog), [img], jpeg_quality=90)


@dataclass(frozen=True)
class FrameStrategy:
    """One full photo per request, resized to `side` (up or down); no detector.

    answer_codes: if given, the answer list has only these codes (for example the
    classes of a photo set, like a species list of a site).
    """
    side: int
    enhanced: bool
    species_hints: bool = False
    answer_codes: tuple[str, ...] | None = None

    @property
    def name(self) -> str:
        hints = f"_hints{HINTS_VERSION}" if self.species_hints else ""
        return (f"frame_px{self.side}{'_enh' if self.enhanced else ''}{hints}"
                f"{'_site' if self.answer_codes else ''}")

    def excluded_codes(self, catalog: ClassCatalog) -> tuple[str, ...]:
        if not self.answer_codes:
            return ()
        return tuple(c for c in catalog.codes if c not in self.answer_codes)

    def build(self, row: pd.Series, catalog: ClassCatalog) -> ModelInput:
        img = images.prepare(images.load_rgb(Path(row["paths"][0])), self.side, self.enhanced)
        prompt = prompting.frame_prompt(catalog, field_marks=self.species_hints,
                                        exclude=self.excluded_codes(catalog))
        return ModelInput(prompt, [img])


@dataclass(frozen=True)
class CaptureStrategy:
    side: int
    enhanced: bool
    zoom: bool
    max_frames: int = 3

    @property
    def name(self) -> str:
        return (f"capture_px{self.side}{'_enh' if self.enhanced else ''}"
                f"{'_zoom' if self.zoom else ''}")

    def build(self, row: pd.Series, catalog: ClassCatalog) -> ModelInput:
        originals = [images.load_rgb(Path(p)) for p in row["paths"][: self.max_frames]]
        frames = [images.prepare(img, self.side, self.enhanced) for img in originals]
        zoom = self._zoom(originals) if self.zoom else None
        prompt = prompting.capture_prompt(catalog, len(frames), has_zoom=zoom is not None)
        return ModelInput(prompt, frames + ([zoom] if zoom is not None else []))

    def _zoom(self, originals: list[Image.Image]) -> Image.Image | None:
        found = motion.find_motion(originals)
        if found is None:
            return None
        crop = originals[found.frame].crop(found.box)
        return images.prepare(crop, self.side, self.enhanced)


def make_strategy(unit: str, side: int, enhanced: bool, zoom: bool) -> InputStrategy:
    if unit == "frame":
        return FrameStrategy(side, enhanced)
    if unit == "capture":
        return CaptureStrategy(side, enhanced, zoom)
    raise ValueError(f"Unknown unit: {unit}")
