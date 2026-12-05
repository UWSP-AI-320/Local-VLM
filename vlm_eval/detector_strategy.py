"""The MegaDetector pipeline strategy.

For each sample (a capture event or one photo):
- no animal box at or above the threshold in any frame -> Decision("blank");
- else -> the VLM gets the full photo with the best box drawn (optional) and
  enlarged crops of the best boxes, and chooses the species.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import pandas as pd
from PIL import Image

from . import images, prompting
from .classes import HINTS_VERSION, ClassCatalog
from .detection import Detection, animal_detections
from .strategies import Decision, ModelInput

BOX_COLOUR = "red"
LOW_BOX_COLOUR = "yellow"   # below the threshold (preview only)


@dataclass(frozen=True)
class DetectorCropStrategy:
    detections: Mapping[str, list[Detection]] = field(repr=False, compare=False)
    detector_name: str = "mdv5a"
    threshold: float = 0.1
    side: int = 672
    enhanced: bool = True
    context: bool = True
    max_crops: int = 2
    allow_blank: bool = False
    species_hints: bool = True
    context_side: int = 448   # the full photo shows only where the animal is
    answer_codes: tuple[str, ...] | None = None   # e.g. the classes of a photo set
    margin: float = 0.25

    @property
    def name(self) -> str:
        return (f"{self.detector_name}_t{self.threshold:.2f}_crop{self.side}"
                f"{'_enh' if self.enhanced else ''}"
                f"{f'_ctx{self.context_side}' if self.context else ''}"
                f"_x{self.max_crops}{'_blankok' if self.allow_blank else ''}"
                f"{f'_hints{HINTS_VERSION}' if self.species_hints else ''}"
                f"{'_site' if self.answer_codes else ''}")

    def excluded_codes(self, catalog: ClassCatalog) -> tuple[str, ...]:
        """Codes that are not in the answer list."""
        outside = tuple(c for c in catalog.codes
                        if self.answer_codes and c not in self.answer_codes and c != "blank")
        return outside + (() if self.allow_blank else ("blank",))

    def has_animal(self, row: pd.Series) -> bool:
        """True if the VLM will get this sample (fast: reads no image)."""
        return bool(animal_detections(list(row["paths"]), self.detections, self.threshold))

    def build(self, row: pd.Series, catalog: ClassCatalog) -> ModelInput | Decision:
        paths = list(row["paths"])
        picks = self._pick(animal_detections(paths, self.detections, self.threshold))
        if not picks:
            found = animal_detections(paths, self.detections)
            best = f"{found[0][1].conf:.2f}" if found else "none"
            return Decision("blank", f"detector: no animal box >= {self.threshold:.2f} "
                                     f"(best animal box: {best})")
        frames = {i: images.load_rgb(Path(paths[i])) for i, _ in picks}
        crops = [self._prepare(images.square_crop(frames[i], d.box, self.margin)) for i, d in picks]
        model_images = crops
        if self.context:
            i, best = picks[0]
            full = images.draw_boxes(self._enhance(images.resize_to(frames[i], self.context_side)),
                                     [(best.box, BOX_COLOUR)])
            model_images = [full] + crops
        outside = tuple(c for c in self.excluded_codes(catalog) if c != "blank")
        prompt = prompting.detector_prompt(catalog, len(crops), self.context, self.allow_blank,
                                           field_marks=self.species_hints, exclude=outside)
        return ModelInput(prompt, model_images)

    def preview(self, row: pd.Series, catalog: ClassCatalog, height: int = 260) -> Image.Image:
        """All frames with their animal boxes (red: used, yellow: below the threshold),
        then the images that the model gets."""
        paths = list(row["paths"])
        boxed = []
        for i, p in enumerate(paths):
            dets = [d for j, d in animal_detections(paths, self.detections) if j == i]
            boxes = [(d.box, BOX_COLOUR if d.conf >= self.threshold else LOW_BOX_COLOUR)
                     for d in dets]
            boxed.append(images.draw_boxes(self._enhance(images.load_small(Path(p), 640)), boxes))
        built = self.build(row, catalog)
        extra = built.images if isinstance(built, ModelInput) else []
        return images.hstack(boxed + extra, height=height)

    def _pick(self, found: list[tuple[int, Detection]]) -> list[tuple[int, Detection]]:
        """The best box of each frame first (different views), then the next best boxes."""
        per_frame, rest, seen = [], [], set()
        for i, d in found:
            (rest if i in seen else per_frame).append((i, d))
            seen.add(i)
        return (per_frame + rest)[: self.max_crops]

    def _enhance(self, img: Image.Image) -> Image.Image:
        return images.enhance(img) if self.enhanced else img

    def _prepare(self, crop: Image.Image) -> Image.Image:
        return images.prepare(crop, self.side, self.enhanced)
