"""Notebook control panels (ipywidgets) and the run names.

There are two datasets (lowres, highres) and two pipelines:

- base:         the VLM gets each full photo (BaseControls / BaseRunConfig).
- megadetector: MegaDetector finds the animal, the VLM gets crops
                (DetectorControls / DetectorRunConfig).

The dataset and the number of photos per class come from the notebook and the
settings, not from the panel, so that every notebook uses the same photos.

Run file names: <dataset>_<pipeline>_<model>_n<per class>_<strategy>.csv
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import ipywidgets as w
from IPython.display import display

MODEL_CHOICES = ["qwen3.5:9b", "qwen3.5:4b", "qwen3-vl:8b-instruct", "qwen3-vl:4b-instruct",
                 "gemma4:e4b"]
DETECTOR_CHOICES = ["MDV5A", "MDV5B", "MDV1000-REDWOOD", "MDV1000-SPRUCE"]
PIPELINES = ("base", "megadetector")
PRESENT_CLASSES_HELP = "Answer list: only the classes in this photo set (uses test labels)"
WIDE, STYLE = w.Layout(width="540px"), {"description_width": "130px"}


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-")


def run_prefix(dataset: str, pipeline: str, model: str, sample_tag: str) -> str:
    """The start of the run file names of one dataset, pipeline, model and sample ("all", "n50")."""
    return f"{dataset}_{pipeline}_{_safe(model)}_{sample_tag}_"


def evaluation_prefixes(datasets, model: str, sample_tag) -> dict[str, str]:
    """{"<dataset> / <pipeline>": run prefix} for each dataset and pipeline.

    sample_tag: a function dataset -> sample tag (for example Settings.sample_tag).
    """
    return {f"{d} / {p}": run_prefix(d, p, model, sample_tag(d))
            for d in datasets for p in PIPELINES}


def comparison_stem(model: str) -> str:
    """The file name (without suffix) of the comparison of all evaluations."""
    return f"comparison_{_safe(model)}"


@dataclass(frozen=True)
class RunConfig:
    """Values that both pipelines share."""
    pipeline: ClassVar[str] = ""
    dataset: str
    sample_tag: str
    model: str
    enhance: bool
    species_hints: bool
    present_classes: bool
    limit: int | None

    @property
    def prefix(self) -> str:
        return run_prefix(self.dataset, self.pipeline, self.model, self.sample_tag)

    @property
    def other_prefix(self) -> str:
        """The run names of the other pipeline on the same photos."""
        other = next(p for p in PIPELINES if p != self.pipeline)
        return run_prefix(self.dataset, other, self.model, self.sample_tag)

    def output_csv(self, output_dir: Path, strategy_name: str) -> Path:
        return Path(output_dir) / f"{self.prefix}{strategy_name}.csv"


@dataclass(frozen=True)
class BaseRunConfig(RunConfig):
    pipeline: ClassVar[str] = "base"
    image_side: int = 1024


@dataclass(frozen=True)
class DetectorRunConfig(RunConfig):
    pipeline: ClassVar[str] = "megadetector"
    detector: str = "MDV5A"
    threshold: float = 0.1
    crop_side: int = 672
    context: bool = True
    max_crops: int = 2
    allow_blank: bool = False


class _Panel:
    """The widgets that both panels share."""

    def __init__(self, dataset: str, sample_tag: str, default_model: str,
                 present_classes: bool = False):
        self._dataset, self._sample_tag = dataset, sample_tag
        self.model = w.Combobox(value=default_model, options=MODEL_CHOICES, description="VLM",
                                ensure_option=False, layout=WIDE, style=STYLE)
        self.enhance = w.Checkbox(value=True, description="Enhance contrast")
        self.species_hints = w.Checkbox(value=True, description="Species features in the prompt")
        self.present_classes = w.Checkbox(value=present_classes,
                                          description=PRESENT_CLASSES_HELP, layout=WIDE)
        self.limit = w.IntText(value=0, description="Limit (0=all)", style=STYLE)

    def _shared(self) -> dict:
        return dict(dataset=self._dataset, sample_tag=self._sample_tag,
                    model=self.model.value.strip(), enhance=self.enhance.value,
                    species_hints=self.species_hints.value,
                    present_classes=self.present_classes.value,
                    limit=self.limit.value or None)

    def _show(self, specific: list) -> None:
        display(w.VBox([self.model, *specific, self.enhance, self.species_hints, self.present_classes,
                        self.limit]))


class BaseControls(_Panel):
    """The base pipeline: one full photo per request, no detector."""

    def __init__(self, dataset: str, sample_tag: str, default_model: str, default_side: int,
                 present_classes: bool = False):
        super().__init__(dataset, sample_tag, default_model, present_classes)
        sides = sorted({640, 768, 1024, 1280, default_side})
        self.image_side = w.Dropdown(options=sides, value=default_side,
                                     description="Image px (long side)", style=STYLE)

    def show(self) -> None:
        self._show([self.image_side])

    def current(self) -> BaseRunConfig:
        return BaseRunConfig(**self._shared(), image_side=self.image_side.value)


class DetectorControls(_Panel):
    """The MegaDetector pipeline: MegaDetector finds the animal, the VLM gets crops."""

    def __init__(self, dataset: str, sample_tag: str, default_model: str,
                 present_classes: bool = False):
        super().__init__(dataset, sample_tag, default_model, present_classes)
        self.detector = w.Combobox(value="MDV5A", options=DETECTOR_CHOICES, description="Detector",
                                   ensure_option=False, layout=WIDE, style=STYLE)
        self.threshold = w.FloatSlider(value=0.1, min=0.05, max=0.9, step=0.05,
                                       description="Detection threshold", layout=WIDE, style=STYLE,
                                       readout_format=".2f")
        self.crop_side = w.Dropdown(options=[448, 672, 896], value=672, description="Crop px",
                                    style=STYLE)
        self.max_crops = w.IntSlider(value=2, min=1, max=3, description="Crops per sample",
                                     style=STYLE)
        self.context = w.Checkbox(value=True, description="Add the full photo with the box")
        self.allow_blank = w.Checkbox(value=False, description="VLM can answer blank (detector error)")

    def show(self) -> None:
        self._show([self.detector, self.threshold, self.crop_side, self.max_crops,
                    self.context, self.allow_blank])

    def current(self) -> DetectorRunConfig:
        return DetectorRunConfig(
            **self._shared(), detector=self.detector.value.strip(),
            threshold=round(self.threshold.value, 2), crop_side=self.crop_side.value,
            context=self.context.value, max_crops=self.max_crops.value,
            allow_blank=self.allow_blank.value)
