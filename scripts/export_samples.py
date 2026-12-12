"""Write the evaluation photos of each dataset to splits/, and check them against results/.

Usage (PowerShell, in the project folder, with the virtual environment active):
    python scripts\\export_samples.py           # write splits/<dataset>_n<per class>_seed<seed>.csv
    python scripts\\export_samples.py --check   # only compare with the saved files

Each notebook selects its photos with samples.select_sample (settings.sample_sizes
photos per class, settings.seed). This script saves that list, so that a
reader can see which photos each result uses without the images, and so that a
later change in the image folders (for example a photo moved to another class
folder) is found. The check compares the list with splits/ and with the image_id
column of every run file of the dataset in results/.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlm_eval import classes, config, runner, samples  # noqa: E402

SPLITS_DIR = ROOT / "splits"
COLUMNS = ["image_id", "label", "capture_id", "is_common", "is_night", "file"]


def split_path(dataset: str, settings: config.Settings) -> Path:
    return SPLITS_DIR / f"{dataset}_{settings.sample_tag(dataset)}_seed{settings.seed}.csv"


def sample_table(dataset: str, settings: config.Settings,
                 catalog: classes.ClassCatalog) -> pd.DataFrame:
    """The photos of a dataset, with the image file relative to the dataset folder."""
    sample = samples.select_sample(dataset, settings, catalog)
    root = samples.dataset_root(dataset, settings)
    sample["file"] = [Path(ps[0]).relative_to(root).as_posix() for ps in sample["paths"]]
    return sample[COLUMNS]


def run_files(dataset: str, output_dir: Path, sample_tag: str) -> list[Path]:
    """The per-photo run files of a dataset (not the summary, confusion and other tables)."""
    return runner.result_files(output_dir, f"{dataset}_", f"*_{sample_tag}_*")


def differences(expected: pd.Series, found: pd.Series) -> str:
    """An empty string if the two sets of image_ids are equal, else a short description."""
    missing, extra = set(expected) - set(found), set(found) - set(expected)
    if not missing and not extra:
        return ""
    return f"{len(missing)} missing, {len(extra)} extra (for example {sorted(missing | extra)[:3]})"


def check(dataset: str, table: pd.DataFrame, settings: config.Settings) -> bool:
    ok = True
    saved = split_path(dataset, settings)
    targets = ([saved] if saved.is_file() else []) + run_files(
        dataset, settings.output_dir, settings.sample_tag(dataset))
    for path in targets:
        found = pd.read_csv(path, usecols=["image_id"], dtype={"image_id": str})["image_id"]
        problem = differences(table["image_id"], found)
        print(f"  {'OK  ' if not problem else 'DIFF'} {path.relative_to(ROOT)} {problem}")
        ok = ok and not problem
    return ok


def main(argv: list[str]) -> int:
    only_check = "--check" in argv
    settings = config.Settings()
    catalog = classes.ClassCatalog.from_json(settings.classes_json)
    SPLITS_DIR.mkdir(exist_ok=True)
    all_ok = True
    for dataset in samples.DATASETS:
        table = sample_table(dataset, settings, catalog)
        print(f"{dataset}: {len(table)} photos, {table['label'].nunique()} classes")
        all_ok = check(dataset, table, settings) and all_ok
        if not only_check:
            table.to_csv(split_path(dataset, settings), index=False)
            print(f"  wrote {split_path(dataset, settings).relative_to(ROOT)}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
