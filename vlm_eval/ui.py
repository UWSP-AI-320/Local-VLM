"""Notebook control panels (ipywidgets).

- Controls / RunConfig:                 vlm_zero_shot.ipynb (the first run)
- DetectorControls / DetectorRunConfig: the MegaDetector notebooks, one per photo source
  (vlm_md_validation, vlm_md_test, vlm_md_own_photos). Each notebook gives
  its own source list (VALIDATION_SOURCES, TEST_SOURCES, OWN_SOURCES).
- DirectControls / DirectRunConfig: vlm_own_photos_direct.ipynb (no detector).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import ipywidgets as w
from IPython.display import display

MODEL_CHOICES = ["qwen3.5:9b", "qwen3.5:4b", "qwen3-vl:8b-instruct", "qwen3-vl:4b-instruct",
                 "gemma4:e4b"]
DETECTOR_CHOICES = ["MDV5A", "MDV5B", "MDV1000-REDWOOD", "MDV1000-SPRUCE"]


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def _source_tag(source: str, per_class: int, total: int = 0, min_per_class: int = 0) -> str:
    if source.endswith("balanced"):
        return f"{source}{per_class}"
    if source.endswith("representative"):
        return f"{source}{total}m{min_per_class}"
    return source


# --- vlm_zero_shot.ipynb (first run) ----------------------------------------
SOURCES = {
    "Audit photos (330)": "audit",
    "Grouped test, balanced (N per class)": "test_balanced",
    "Grouped test, full (7,704)": "test_full",
}


@dataclass(frozen=True)
class RunConfig:
    model: str
    source: str
    per_class: int
    max_side: int
    limit: int | None

    def output_csv(self, output_dir: Path) -> Path:
        return Path(output_dir) / (f"vlm_{_safe(self.model)}_{_source_tag(self.source, self.per_class)}"
                                   f"_px{self.max_side}.csv")


class Controls:
    def __init__(self, default_model: str, default_max_side: int):
        self.model = w.Combobox(value=default_model, options=MODEL_CHOICES,
                                description="Model", ensure_option=False,
                                layout=w.Layout(width="420px"))
        self.source = w.Dropdown(options=list(SOURCES), value="Audit photos (330)",
                                 description="Images", layout=w.Layout(width="420px"))
        self.per_class = w.IntSlider(value=50, min=5, max=300, step=5,
                                     description="N per class", layout=w.Layout(width="420px"))
        self.max_side = w.Dropdown(options=[448, 640, 896], value=default_max_side,
                                   description="Max side px")
        self.limit = w.IntText(value=0, description="Limit (0=all)")
        self._box = w.VBox([self.model, self.source, self.per_class, self.max_side, self.limit])

    def show(self) -> None:
        display(self._box)

    def current(self) -> RunConfig:
        return RunConfig(model=self.model.value.strip(), source=SOURCES[self.source.value],
                         per_class=self.per_class.value, max_side=self.max_side.value,
                         limit=self.limit.value or None)


# --- MegaDetector notebooks -----------------------------------------------------
VALIDATION_SOURCES = {
    "Balanced (N per class)": "val_balanced",
    "Representative (real class balance, about N total)": "val_representative",
}
TEST_SOURCES = {
    "Audit photos (330)": "audit",
    "Balanced (N per class)": "test_balanced",
    "Representative (real class balance, about N total)": "test_representative",
    "Full grouped test split": "test_full",
}
OWN_SOURCES = {
    "Balanced (N per class)": "own_balanced",
    "All photos": "own_all",
}
DEFAULT_PER_CLASS = 100   # limit per class for now; increase when the results are promising
SITE_LIST_HELP = "Answer list: only the classes in this photo set"
UNITS = {"Capture event (all frames)": "capture", "Single photo": "frame"}


@dataclass(frozen=True)
class DetectorRunConfig:
    model: str
    source: str
    per_class: int
    total: int
    min_per_class: int
    unit: str
    detector: str
    threshold: float
    crop_side: int
    enhance: bool
    context: bool
    max_crops: int
    allow_blank: bool
    species_hints: bool
    site_list: bool
    limit: int | None

    def output_csv(self, output_dir: Path, strategy_name: str) -> Path:
        tag = _source_tag(self.source, self.per_class, self.total, self.min_per_class)
        return Path(output_dir) / f"vlm_md_{_safe(self.model)}_{tag}_{self.unit}_{strategy_name}.csv"

    @property
    def is_own_photos(self) -> bool:
        return self.source.startswith("own")

    @property
    def has_b0(self) -> bool:
        """B0 test predictions exist only for the grouped test split (and the audit)."""
        return self.source.startswith(("test", "audit"))


class DetectorControls:
    """Control panel for one MegaDetector notebook. `sources` is that notebook's list.

    Widgets that do not apply to any of the sources are not shown.
    """

    def __init__(self, default_model: str, sources: Mapping[str, str]):
        self._sources = dict(sources)
        wide, style = w.Layout(width="540px"), {"description_width": "130px"}
        self.model = w.Combobox(value=default_model, options=MODEL_CHOICES, description="VLM",
                                ensure_option=False, layout=wide, style=style)
        self.source = w.Dropdown(options=list(self._sources), description="Images",
                                 layout=wide, style=style)
        self.per_class = w.IntSlider(value=DEFAULT_PER_CLASS, min=5, max=1500, step=5,
                                     description="N per class", layout=wide, style=style)
        self.total = w.IntSlider(value=500, min=100, max=500, step=50,
                                 description="N total (representative)", layout=wide, style=style)
        self.min_per_class = w.IntSlider(value=5, min=0, max=50, step=1,
                                         description="Min per class (representative)", layout=wide,
                                         style=style)
        self.unit = w.Dropdown(options=list(UNITS), description="Unit", layout=wide, style=style)
        self.detector = w.Combobox(value="MDV5A", options=DETECTOR_CHOICES, description="Detector",
                                   ensure_option=False, layout=wide, style=style)
        self.threshold = w.FloatSlider(value=0.1, min=0.05, max=0.9, step=0.05,
                                       description="Detection threshold", layout=wide, style=style,
                                       readout_format=".2f")
        self.crop_side = w.Dropdown(options=[448, 672, 896], value=672, description="Crop px",
                                    style=style)
        self.max_crops = w.IntSlider(value=2, min=1, max=3, description="Crops per sample",
                                     style=style)
        self.enhance = w.Checkbox(value=True, description="Enhance contrast")
        self.context = w.Checkbox(value=True, description="Add the full photo with the box")
        self.allow_blank = w.Checkbox(value=False, description="VLM can answer blank (detector error)")
        self.species_hints = w.Checkbox(value=True, description="Species features in the prompt")
        self.site_list = w.Checkbox(value=True, description=SITE_LIST_HELP)
        self.limit = w.IntText(value=0, description="Limit (0=all)", style=style)
        codes = list(self._sources.values())
        sample_widgets = (
            ([self.per_class] if any(c.endswith("balanced") for c in codes) else [])
            + ([self.total, self.min_per_class] if any(c.endswith("representative") for c in codes) else [])
            + ([self.unit] if not all(c.startswith("own") for c in codes) else []))
        self._box = w.VBox([self.model, self.source, *sample_widgets, self.detector,
                            self.threshold, self.crop_side, self.max_crops, self.enhance,
                            self.context, self.allow_blank, self.species_hints,
                            *([self.site_list] if all(c.startswith("own") for c in codes) else []),
                            self.limit])

    def show(self) -> None:
        display(self._box)

    def current(self) -> DetectorRunConfig:
        source = self._sources[self.source.value]
        # Own photos have no capture events: each photo is one sample.
        unit = "frame" if source.startswith("own") else UNITS[self.unit.value]
        return DetectorRunConfig(
            model=self.model.value.strip(), source=source,
            per_class=self.per_class.value, total=self.total.value,
            min_per_class=self.min_per_class.value, unit=unit,
            detector=self.detector.value.strip(), threshold=round(self.threshold.value, 2),
            crop_side=self.crop_side.value, enhance=self.enhance.value,
            context=self.context.value, max_crops=self.max_crops.value,
            allow_blank=self.allow_blank.value, species_hints=self.species_hints.value,
            site_list=self.site_list.value and source.startswith("own"),
            limit=self.limit.value or None)


# --- vlm_own_photos_direct.ipynb (no detector) -------------------------------------
@dataclass(frozen=True)
class DirectRunConfig:
    model: str
    source: str
    per_class: int
    image_side: int
    enhance: bool
    species_hints: bool
    site_list: bool
    limit: int | None

    def output_csv(self, output_dir: Path, strategy_name: str) -> Path:
        tag = _source_tag(self.source, self.per_class)
        return Path(output_dir) / f"vlm_direct_{_safe(self.model)}_{tag}_{strategy_name}.csv"

    @property
    def detector_run_tag(self) -> str:
        """The name part of the MegaDetector runs on the same photos (for the comparison)."""
        return f"vlm_md_{_safe(self.model)}_{_source_tag(self.source, self.per_class)}_frame_"


class DirectControls:
    """Control panel for the VLM without a detector (one full photo per request)."""

    def __init__(self, default_model: str, sources: Mapping[str, str] = OWN_SOURCES):
        self._sources = dict(sources)
        wide, style = w.Layout(width="540px"), {"description_width": "130px"}
        self.model = w.Combobox(value=default_model, options=MODEL_CHOICES, description="VLM",
                                ensure_option=False, layout=wide, style=style)
        self.source = w.Dropdown(options=list(self._sources), description="Images",
                                 layout=wide, style=style)
        self.per_class = w.IntSlider(value=DEFAULT_PER_CLASS, min=5, max=1500, step=5,
                                     description="N per class", layout=wide, style=style)
        self.image_side = w.Dropdown(options=[768, 1024, 1280], value=1024,
                                     description="Image px (long side)", style=style)
        self.enhance = w.Checkbox(value=True, description="Enhance contrast")
        self.species_hints = w.Checkbox(value=True, description="Species features in the prompt")
        self.site_list = w.Checkbox(value=True, description=SITE_LIST_HELP)
        self.limit = w.IntText(value=0, description="Limit (0=all)", style=style)
        self._box = w.VBox([self.model, self.source, self.per_class, self.image_side,
                            self.enhance, self.species_hints, self.site_list, self.limit])

    def show(self) -> None:
        display(self._box)

    def current(self) -> DirectRunConfig:
        return DirectRunConfig(
            model=self.model.value.strip(), source=self._sources[self.source.value],
            per_class=self.per_class.value, image_side=self.image_side.value,
            enhance=self.enhance.value, species_hints=self.species_hints.value,
            site_list=self.site_list.value, limit=self.limit.value or None)
