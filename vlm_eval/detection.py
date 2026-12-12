"""Animal detection with MegaDetector, and a cache of the detections.

MegaDetector finds animals, people and vehicles in camera-trap images. It does
not know the species. Detection is a separate pass before the VLM:

1. The detector runs on every frame once, and the cache (a CSV file) keeps the
   boxes with a confidence of at least min_conf.
2. The VLM pass reads the cache. The threshold is applied there, so you can
   change the threshold without running the detector again.

Running the detector first also keeps the GPU free for the VLM later: an 8 GB
GPU cannot hold MegaDetector and a 9B VLM at the same time.
"""

from __future__ import annotations

import csv
import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Protocol

import pandas as pd
from tqdm.auto import tqdm

ANIMAL = "1"   # MegaDetector categories: 1 animal, 2 person, 3 vehicle


@dataclass(frozen=True)
class Detection:
    category: str
    conf: float
    box: tuple[float, float, float, float]   # x, y, width, height; 0-1 of the image size

    @property
    def is_animal(self) -> bool:
        return self.category == ANIMAL


class Detector(Protocol):
    name: str

    def detect(self, path: Path) -> list[Detection]: ...


class MegaDetector:
    """The `megadetector` package. The model weights download on first use."""

    def __init__(self, model: str = "MDV5A", min_conf: float = 0.05):
        self.model = model
        self.min_conf = min_conf
        self._detector = None

    @property
    def name(self) -> str:
        return self.model.lower()

    def device(self) -> str:
        import torch
        return f"GPU ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU"

    def detect(self, path: Path) -> list[Detection]:
        from megadetector.visualization import visualization_utils as vis_utils
        if self._detector is None:
            from megadetector.detection import run_detector
            self._detector = run_detector.load_detector(self.model)
        image = vis_utils.load_image(str(path))
        result = self._detector.generate_detections_one_image(
            image, image_id=Path(path).name, detection_threshold=self.min_conf)
        if result.get("failure"):
            raise RuntimeError(result["failure"])
        return [Detection(d["category"], float(d["conf"]), tuple(float(v) for v in d["bbox"]))
                for d in result.get("detections") or []]

    def release(self) -> None:
        """Free the GPU memory, so that Ollama can use it."""
        self._detector = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class DetectionCache:
    """Detections per image file, saved in a CSV file. The key is the file name."""

    COLUMNS = ["file", "category", "conf", "x", "y", "w", "h"]
    NO_DETECTION = ""   # category of the marker row for an image without detections

    def __init__(self, csv_path: Path):
        self.csv_path = Path(csv_path)

    def done_files(self) -> set[str]:
        if not self.csv_path.is_file():
            return set()
        return set(pd.read_csv(self.csv_path, usecols=["file"], dtype=str)["file"])

    def run(self, detector: Detector, paths: Iterable[str], max_consecutive_errors: int = 5) -> None:
        """Detect on every image that is not in the cache yet."""
        done = self.done_files()
        todo = sorted({p for p in paths if Path(p).name not in done})
        print(f"{len(done)} images already in the cache, {len(todo)} to do -> {self.csv_path.name}")
        errors = consecutive = 0
        for path in tqdm(todo, desc=detector.name):
            try:
                detections = detector.detect(Path(path))
            except Exception as exc:  # one bad image must not stop a long run
                errors += 1
                consecutive += 1
                print(f"Error on {Path(path).name}: {type(exc).__name__}: {exc}")
                if consecutive >= max_consecutive_errors:
                    raise RuntimeError(f"{consecutive} errors in a row; stopped.") from exc
                continue
            consecutive = 0
            self._append(Path(path).name, detections)
        if errors:
            print(f"{errors} images failed. Run this cell again to try them again.")

    def load(self) -> dict[str, list[Detection]]:
        if not self.csv_path.is_file():
            return {}
        df = pd.read_csv(self.csv_path, dtype={"file": str, "category": str},
                         keep_default_na=False)
        out: dict[str, list[Detection]] = {}
        for row in df.itertuples(index=False):
            dets = out.setdefault(row.file, [])
            if row.category != self.NO_DETECTION:
                dets.append(Detection(row.category, float(row.conf),
                                      (float(row.x), float(row.y), float(row.w), float(row.h))))
        return out

    def _append(self, file: str, detections: list[Detection]) -> None:
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.csv_path.is_file()
        rows = [[file, d.category, round(d.conf, 4), *(round(v, 5) for v in d.box)]
                for d in detections] or [[file, self.NO_DETECTION, 0, 0, 0, 0, 0]]
        with self.csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if new_file:
                writer.writerow(self.COLUMNS)
            writer.writerows(rows)


def animal_detections(paths: list[str], detections: Mapping[str, list[Detection]],
                      min_conf: float = 0.0) -> list[tuple[int, Detection]]:
    """(frame index, detection) for the animal boxes of a sample, best first."""
    found = [(i, d) for i, p in enumerate(paths) for d in detections.get(Path(p).name, [])
             if d.is_animal and d.conf >= min_conf]
    return sorted(found, key=lambda item: -item[1].conf)


def max_animal_conf(paths: list[str], detections: Mapping[str, list[Detection]]) -> float:
    found = animal_detections(paths, detections)
    return found[0][1].conf if found else 0.0
