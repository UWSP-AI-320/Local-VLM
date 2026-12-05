"""Settings for a VLM run. This module holds values only, no logic."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Settings:
    """Paths and model settings. Change the values in the notebook, not here."""

    # The CNN project repository (classes, splits, B0 predictions, audit sheets).
    cnn_repo: Path = PROJECT_ROOT.parent / "snapshot-wisconsin-cnn"
    # The extracted dataset: one folder per class, e.g. all/DEER/2007873_0.jpeg
    images_root: Path = Path.home() / "OneDrive - UWSP" / "snapshot_wisconsin" / "all"
    # Own full-resolution photos: one sub-folder per class (MegaDetector notebook).
    own_images_root: Path = Path.home() / "OneDrive - UWSP" / "snapshot_wisconsin" / "combinedFiltered"
    # Where this project writes its predictions and scores.
    output_dir: Path = PROJECT_ROOT / "results"

    ollama_url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    max_side: int = 640          # first run: largest image side sent (images are 329 px)
    num_ctx: int = 4096          # context window; a small value saves VRAM
    timeout_s: float = 300.0     # seconds to wait for one answer
    min_ollama_version: str = "0.12.7"   # minimum for Qwen3-VL; newer models can need more

    # B0 run that supplies per-image metadata (label, day/night, common/uncommon).
    metadata_run: str = "B0_baseline_grouped_s42.csv"
    b0_runs_glob: str = "B0_baseline_grouped_s*.csv"

    @property
    def grouped_split(self) -> Path:
        return self.cnn_repo / "splits" / "grouped.csv"

    @property
    def class_index_cache(self) -> Path:
        return self.output_dir / "cache" / "class_index.csv"

    @property
    def detections_dir(self) -> Path:
        return self.output_dir / "detections"

    @property
    def classes_json(self) -> Path:
        return self.cnn_repo / "configs" / "classes.json"

    @property
    def predictions_dir(self) -> Path:
        return self.cnn_repo / "results" / "predictions"

    @property
    def audit_dir(self) -> Path:
        return self.cnn_repo / "results" / "audit"

    @property
    def metrics_module(self) -> Path:
        return self.cnn_repo / "src" / "metrics.py"
