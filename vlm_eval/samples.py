"""Select the samples to classify and find their images on disk.

A sample is one row with: image_id (the key), label, capture_id, is_common,
is_night and paths (a list of image files).

- Frame unit:   one photo per sample; image_id is the photo id (e.g. 2007873_0).
- Capture unit: one capture event per sample; image_id is the capture id, and
                paths holds all its frames. The label is the capture label.

Test metadata comes from a saved B0 prediction file of the grouped split.
Validation metadata comes from splits/grouped.csv and the class folders, so
that settings can be tuned without the test set. "Own photos" come from a
separate folder with one sub-folder per class (full-resolution photos that no
public model has seen); each photo is its own sample.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

from . import images
from .classes import ClassCatalog

META_COLUMNS = ["image_id", "label", "capture_id", "is_common", "is_night"]


# --- frame metadata --------------------------------------------------------
def load_test_metadata(predictions_csv: Path, images_root: Path) -> pd.DataFrame:
    """One row per grouped test photo (label, day/night) from a B0 prediction file."""
    meta = pd.read_csv(predictions_csv, usecols=META_COLUMNS,
                       dtype={"image_id": str, "capture_id": str})
    meta = meta.drop_duplicates("image_id").reset_index(drop=True)
    return _with_paths(meta, images_root)


def load_split_metadata(grouped_csv: Path, split: str, images_root: Path,
                        catalog: ClassCatalog, cache_csv: Path) -> pd.DataFrame:
    """One row per photo of a split. is_night is filled later, only for selected rows."""
    index = load_class_index(images_root, catalog, cache_csv)
    ids = pd.read_csv(grouped_csv, dtype=str)
    ids = ids.loc[ids["split"] == split, "image_id"]
    meta = index[index["image_id"].isin(set(ids))].copy()
    meta["capture_id"] = meta["image_id"].str.rsplit("_", n=1).str[0]
    meta["is_common"] = meta["label"].isin(catalog.common)
    meta["is_night"] = pd.NA
    return _with_paths(meta[META_COLUMNS].reset_index(drop=True), images_root)


def load_class_index(images_root: Path, catalog: ClassCatalog, cache_csv: Path) -> pd.DataFrame:
    """image_id -> label for all images of the project classes in the full folder (cached)."""
    if Path(cache_csv).is_file():
        return pd.read_csv(cache_csv, dtype=str)
    rows = []
    for code in catalog.codes:
        with os.scandir(Path(images_root) / code) as entries:
            rows += [(e.name.rsplit(".", 1)[0], code) for e in entries if e.name.endswith(".jpeg")]
    index = pd.DataFrame(rows, columns=["image_id", "label"])
    Path(cache_csv).parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(cache_csv, index=False)
    return index


def class_shares(index: pd.DataFrame) -> pd.Series:
    """Share of each class among all images of the project classes (the real balance)."""
    return index["label"].value_counts(normalize=True)


IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


def load_folder_metadata(root: Path, catalog: ClassCatalog) -> pd.DataFrame:
    """Own photos: one row per image in the sub-folders that match a class code.

    Folder names are matched without case ("BLANK" -> "blank"). Folders of other
    classes are left out (see excluded_folders). Each photo is its own sample.
    """
    by_lower = {code.lower(): code for code in catalog.codes}
    rows = []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        code = by_lower.get(folder.name.lower())
        if code is None:
            continue
        for f in sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES):
            sample_id = f"{folder.name}/{f.stem}"
            rows.append({"image_id": sample_id, "label": code, "capture_id": sample_id,
                         "is_common": code in catalog.common, "is_night": pd.NA,
                         "paths": [str(f)]})
    meta = pd.DataFrame(rows)
    names = meta["paths"].map(lambda ps: Path(ps[0]).name)
    if names.duplicated().any():
        raise ValueError("Two photos have the same file name; the detection cache needs unique "
                         f"names: {names[names.duplicated()].iloc[0]}")
    return meta


def excluded_folders(root: Path, catalog: ClassCatalog) -> dict[str, int]:
    """Sub-folders that are not a project class, with their number of images."""
    codes = {code.lower() for code in catalog.codes}
    return {p.name: sum(1 for f in p.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
            for p in sorted(Path(root).iterdir()) if p.is_dir() and p.name.lower() not in codes}


def _with_paths(meta: pd.DataFrame, images_root: Path) -> pd.DataFrame:
    meta["paths"] = [[str(Path(images_root) / lab / f"{iid}.jpeg")]
                     for lab, iid in zip(meta["label"], meta["image_id"])]
    return meta


# --- which photos ------------------------------------------------------------
def audit_frames(meta: pd.DataFrame, audit_template_csv: Path) -> pd.DataFrame:
    """The 330 photos of the team label audit (100 per student + 30 shared)."""
    ids = pd.read_csv(audit_template_csv, dtype={"image_id": str})["image_id"].drop_duplicates()
    return meta.set_index("image_id").loc[ids].reset_index()


def balanced_frames(meta: pd.DataFrame, per_class: int, seed: int = 0) -> pd.DataFrame:
    """At most per_class photos per class, one photo per capture event."""
    one_per_capture = meta.sample(frac=1.0, random_state=seed).drop_duplicates("capture_id")
    parts = [g.head(per_class) for _, g in one_per_capture.groupby("label", sort=True)]
    return pd.concat(parts).sort_values(["label", "image_id"]).reset_index(drop=True)


def representative_frames(meta: pd.DataFrame, shares: pd.Series, total: int,
                          min_per_class: int = 5, seed: int = 0) -> pd.DataFrame:
    """About `total` photos with the class balance of the full dataset, one per capture.

    Each class gets round(total x share) photos, but at least min_per_class, so
    that rare classes are still measured. A class with too few captures keeps
    all of them, and a message says so.
    """
    one_per_capture = meta.sample(frac=1.0, random_state=seed).drop_duplicates("capture_id")
    parts, short = [], []
    for label, group in one_per_capture.groupby("label", sort=True):
        wanted = max(min_per_class, round(total * float(shares.get(label, 0.0))))
        if len(group) < wanted:
            short.append(f"{label} {len(group)} of {wanted}")
        parts.append(group.head(wanted))
    if short:
        print("Not enough capture events for: " + ", ".join(short))
    return pd.concat(parts).sort_values(["label", "image_id"]).reset_index(drop=True)


Loader = Callable[[], pd.DataFrame]


@dataclass
class SampleSelector:
    """Selects the photos of a source. Loaders run only when their source is used.

    Sources: audit; test_full, test_balanced, test_representative;
    val_balanced, val_representative; own_all, own_balanced.
    """

    test_meta: Loader | None = None
    audit_template_csv: Path | None = None
    val_meta: Loader | None = None
    own_meta: Loader | None = None
    real_shares: Callable[[], pd.Series] | None = None

    def select(self, source: str, per_class: int = 20, total: int = 300,
               min_per_class: int = 5, seed: int = 0) -> pd.DataFrame:
        if source == "audit" and self.test_meta is not None and self.audit_template_csv:
            return audit_frames(self.test_meta(), self.audit_template_csv)
        dataset, _, mode = source.partition("_")
        loaders = {"test": self.test_meta, "val": self.val_meta, "own": self.own_meta}
        if loaders.get(dataset) is None:
            raise ValueError(f"Unknown or unavailable source: {source}")
        meta = loaders[dataset]()
        if mode in ("full", "all"):
            return meta.copy()
        if mode == "balanced":
            return balanced_frames(meta, per_class, seed)
        if mode == "representative" and self.real_shares is not None:
            return representative_frames(meta, self.real_shares(), total, min_per_class, seed)
        raise ValueError(f"Unknown source: {source}")


def select_frames(source: str, test_meta_loader, val_meta_loader, audit_template_csv: Path,
                  per_class: int = 50, seed: int = 0) -> pd.DataFrame:
    """Short form for vlm_zero_shot.ipynb (audit, test_balanced, test_full, val_balanced)."""
    selector = SampleSelector(test_meta=test_meta_loader, audit_template_csv=audit_template_csv,
                              val_meta=val_meta_loader)
    return selector.select(source, per_class=per_class, seed=seed)


# --- unit --------------------------------------------------------------------
def to_captures(frames: pd.DataFrame, images_root: Path) -> pd.DataFrame:
    """One row per capture event of the selected photos, with all its frames."""
    rows = []
    for capture_id, group in frames.groupby("capture_id", sort=False):
        first = group.iloc[0]
        folder = Path(images_root) / first["label"]
        paths = sorted((str(p) for p in folder.glob(f"{capture_id}_*.jpeg")),
                       key=lambda p: int(Path(p).stem.rsplit("_", 1)[1]))
        night = group["is_night"].dropna()
        rows.append({"image_id": str(capture_id), "label": first["label"],
                     "capture_id": str(capture_id), "is_common": bool(first["is_common"]),
                     "is_night": bool(night.mean() >= 0.5) if len(night) else pd.NA,
                     "paths": paths or first["paths"]})
    return pd.DataFrame(rows)


def fill_is_night(sample: pd.DataFrame) -> pd.DataFrame:
    """Compute is_night (infrared frame) where it is missing, from the first image."""
    sample = sample.copy()
    values = sample["is_night"].astype(object)
    missing = values.isna()
    if missing.any():
        values[missing] = [images.is_infrared(images.load_small(Path(p[0])))
                           for p in sample.loc[missing, "paths"]]
    sample["is_night"] = values.astype(bool)
    return sample


def damaged_files(sample: pd.DataFrame) -> list[str]:
    """JPEG files of the sample that end too early. They are still used (see images.py)."""
    return [p for ps in sample["paths"] for p in ps
            if Path(p).suffix.lower() in (".jpg", ".jpeg") and images.is_truncated_jpeg(Path(p))]


def missing_files(sample: pd.DataFrame) -> pd.DataFrame:
    """Rows with an image file that is not on disk (wrong images_root, or not synced)."""
    return sample[~sample["paths"].map(lambda ps: all(Path(p).is_file() for p in ps))]
