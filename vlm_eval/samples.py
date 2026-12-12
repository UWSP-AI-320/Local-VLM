"""Select the photos to classify and find their image files.

A sample is one photo, with: image_id (the key), label, capture_id, is_common,
is_night and paths (a list with one image file).

There are two datasets (see DATASETS):

- lowres:  the Snapshot Wisconsin grouped test split (329 x 329 px). The labels,
           day/night and common/uncommon come from a saved B0 prediction file.
- highres: the own full-resolution photos (combinedFiltered), one sub-folder per
           class. No public model has seen them.

The number of photos comes from Settings.sample_sizes. lowres uses every frame
of the grouped test split (the same test set as the CNN project). highres uses at
most 50 random photos per class, one per capture, with a fixed seed. The same
settings always give the same photos, so the base run and the MegaDetector run of
a dataset use the same photos.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import images
from .classes import ClassCatalog
from .config import Settings

META_COLUMNS = ["image_id", "label", "capture_id", "is_common", "is_night"]
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")

DATASETS = {
    "lowres": "Snapshot Wisconsin grouped test split (329 x 329 px)",
    "highres": "Own full-resolution photos (combinedFiltered)",
}


# --- datasets ------------------------------------------------------------------
def load_dataset(dataset: str, settings: Settings, catalog: ClassCatalog) -> pd.DataFrame:
    """All photos of a dataset, one row per photo."""
    if dataset == "lowres":
        return load_test_metadata(settings.predictions_dir / settings.metadata_run,
                                  settings.images_root)
    if dataset == "highres":
        return load_folder_metadata(settings.own_images_root, catalog)
    raise ValueError(f"Unknown dataset: {dataset}. Use one of: {', '.join(DATASETS)}")


def dataset_root(dataset: str, settings: Settings) -> Path:
    """The image folder of a dataset."""
    return settings.images_root if dataset == "lowres" else settings.own_images_root


def load_test_metadata(predictions_csv: Path, images_root: Path) -> pd.DataFrame:
    """One row per grouped test photo (label, day/night) from a B0 prediction file."""
    meta = pd.read_csv(predictions_csv, usecols=META_COLUMNS,
                       dtype={"image_id": str, "capture_id": str})
    meta = meta.drop_duplicates("image_id").reset_index(drop=True)
    meta["paths"] = [[str(Path(images_root) / lab / f"{iid}.jpeg")]
                     for lab, iid in zip(meta["label"], meta["image_id"])]
    return meta


def load_folder_metadata(root: Path, catalog: ClassCatalog) -> pd.DataFrame:
    """Own photos: one row per image in the sub-folders that match a class code.

    Folder names are matched without case ("BLANK" -> "blank"). Folders of other
    classes are left out (see excluded_folders). Each photo is its own capture.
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


# --- which photos ------------------------------------------------------------
def balanced_sample(meta: pd.DataFrame, per_class: int | None, seed: int = 0) -> pd.DataFrame:
    """At most per_class random photos per class, one photo per capture event.

    A class with fewer photos keeps all of them. per_class None: every photo (all frames).
    """
    if per_class is None:
        return meta.sort_values(["label", "image_id"]).reset_index(drop=True)
    one_per_capture = meta.sample(frac=1.0, random_state=seed).drop_duplicates("capture_id")
    parts = [g.head(per_class) for _, g in one_per_capture.groupby("label", sort=True)]
    return pd.concat(parts).sort_values(["label", "image_id"]).reset_index(drop=True)


def select_sample(dataset: str, settings: Settings, catalog: ClassCatalog) -> pd.DataFrame:
    """The evaluation photos of a dataset (Settings.sample_sizes), with is_night."""
    meta = load_dataset(dataset, settings, catalog)
    return fill_is_night(balanced_sample(meta, settings.per_class(dataset), settings.seed))


# --- checks ------------------------------------------------------------------
def fill_is_night(sample: pd.DataFrame) -> pd.DataFrame:
    """Compute is_night (infrared photo) where it is missing."""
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
    """Rows with an image file that is not on disk (wrong path, or not synced)."""
    return sample[~sample["paths"].map(lambda ps: all(Path(p).is_file() for p in ps))]
