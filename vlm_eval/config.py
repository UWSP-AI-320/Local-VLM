"""Settings for a VLM run: paths, model, and sample size.

The paths come from config.yml (see local_config.py) or from the defaults here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .local_config import PROJECT_ROOT, load_local_paths

# Empty folders in the project (kept in git with .gitkeep). Put the photos there,
# or write their location in config.yml.
_DATA_ROOT = PROJECT_ROOT / "data"


def _local_path(name: str, default: Path) -> Path:
    """The path in config.yml (see config.example.yml), or the default path."""
    return getattr(load_local_paths(), name) or default


@dataclass
class Settings:
    """Paths and model settings.

    Order of precedence for a path: an argument to Settings(...) in the notebook,
    then config.yml, then the default below. Do not change the defaults here.
    """

    # The extracted dataset: one folder per class, e.g. all/DEER/2007873_0.jpeg
    images_root: Path = field(default_factory=lambda: _local_path(
        "images_root", _DATA_ROOT / "all"))
    # Own full-resolution photos: one sub-folder per class (the highres dataset).
    own_images_root: Path = field(default_factory=lambda: _local_path(
        "own_images_root", _DATA_ROOT / "combinedFiltered"))
    # Where this project writes its predictions and scores.
    output_dir: Path = field(default_factory=lambda: _local_path(
        "output_dir", PROJECT_ROOT / "results"))

    ollama_url: str = "http://localhost:11434"
    model: str = "qwen3.5:9b"
    num_ctx: int = 4096          # context window; a small value saves VRAM
    timeout_s: float = 300.0     # seconds to wait for one answer
    min_ollama_version: str = "0.12.7"   # minimum for Qwen3-VL; newer models can need more

    # Photos per class in each evaluation. None: every photo of the dataset.
    # lowres: all 7,704 frames of the CNN grouped test split, the same test set as B0, the
    #         ablations and the pretrained ensemble of the CNN project.
    # highres: 50 per class (229 photos), the set that was shared with the team
    #         (snapshot_wisconsin/highres_eval_n50). A class with fewer photos keeps all.
    sample_sizes: dict[str, int | None] = field(
        default_factory=lambda: {"lowres": None, "highres": 50})
    seed: int = 0                # the same seed gives the same photos in each notebook
    # Answer list: True = only the classes that occur in the photo set of the dataset.
    # This list comes from the labels of the test photos, so the scores are not a clean
    # test: report it. lowres has all 15 classes, so True or False gives the same prompt.
    present_classes_only: dict[str, bool] = field(
        default_factory=lambda: {"lowres": False, "highres": True})

    # B0 run that supplies per-image metadata (label, day/night, common/uncommon).
    metadata_run: str = "B0_baseline_grouped_s42.csv"
    b0_runs_glob: str = "B0_baseline_grouped_s*.csv"

    def per_class(self, dataset: str) -> int | None:
        """Photos per class of a dataset (None: all photos)."""
        return self.sample_sizes[dataset]

    def sample_tag(self, dataset: str) -> str:
        """The sample part of the file names: "all" or "n<per class>"."""
        n = self.per_class(dataset)
        return "all" if n is None else f"n{n}"

    def sample_text(self, dataset: str) -> str:
        n = self.per_class(dataset)
        return "all photos" if n is None else f"at most {n} photos per class, seed {self.seed}"

    @property
    def detections_dir(self) -> Path:
        return self.output_dir / "detections"

    # Files copied from the CNN project (see README, "Files from the CNN project").
    @property
    def classes_json(self) -> Path:
        return PROJECT_ROOT / "configs" / "classes.json"

    @property
    def predictions_dir(self) -> Path:
        """The B0 prediction files."""
        return PROJECT_ROOT / "baseline"
