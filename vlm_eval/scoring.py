"""Metrics and comparisons.

The project rule is to compute every metric with the CNN project's shared
metrics module. vlm_eval/metrics.py is an unchanged copy of it (see README,
"Files from the CNN project"), so the numbers here use the same definitions as
the B0 results. The functions get the module as an argument (`metrics`).
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from .classes import ClassCatalog
from .prompting import CONFIDENCE_LEVELS


def _encode(res: pd.DataFrame, catalog: ClassCatalog) -> tuple[np.ndarray, np.ndarray]:
    return catalog.encode(res["label"]), catalog.encode(res["pred_label"])


def _headline(y_true: np.ndarray, y_pred: np.ndarray, metrics: ModuleType) -> dict[str, float]:
    return {"macro_f1": metrics.macro_f1(y_true, y_pred),
            "accuracy": metrics.accuracy(y_true, y_pred)}


def _per_class_report(res: pd.DataFrame, catalog: ClassCatalog, metrics: ModuleType) -> pd.DataFrame:
    """Per-class metrics of the classes that have photos in res."""
    y_true, y_pred = _encode(res, catalog)
    report = metrics.per_class_report(y_true, y_pred, list(catalog.codes))
    return report[report["support"] > 0]


def summarize(res: pd.DataFrame, catalog: ClassCatalog, metrics: ModuleType) -> pd.DataFrame:
    """Headline numbers. Invalid and error answers count as wrong."""
    y_true, y_pred = _encode(res, catalog)
    night = res["is_night"].to_numpy(dtype=bool)
    rows = {
        "images": len(res),
        **_headline(y_true, y_pred, metrics),
        "macro_f1_day": metrics.subgroup_macro_f1(y_true, y_pred, ~night) if (~night).any() else np.nan,
        "macro_f1_night": metrics.subgroup_macro_f1(y_true, y_pred, night) if night.any() else np.nan,
        "recall_common": metrics.group_recall(y_true, y_pred, catalog.ids(catalog.common)),
        "recall_uncommon": metrics.group_recall(y_true, y_pred, catalog.ids(catalog.uncommon)),
        **_confidence_metrics(res),
        "mean_seconds_per_image": float(res["seconds"].mean()),
    }
    return pd.DataFrame({"metric": list(rows), "value": list(rows.values())})


def _confidence_metrics(res: pd.DataFrame) -> dict[str, float]:
    """Share and accuracy of the model's answers at each confidence level.

    Detector decisions have no confidence, so the shares can add up to less than 1.
    """
    out = {}
    for level in CONFIDENCE_LEVELS:
        at_level = res["confidence"] == level
        out[f"{level}_confidence_share"] = float(at_level.mean())
        out[f"accuracy_{level}_confidence"] = _accuracy(res[at_level])
    return out


def _accuracy(res: pd.DataFrame) -> float:
    return float((res["pred_label"] == res["label"]).mean()) if len(res) else np.nan


def compare_runs(runs: dict[str, pd.DataFrame], catalog: ClassCatalog,
                 metrics: ModuleType) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Several runs on exactly the same samples (the images that all runs have).

    Returns (overall table, per-class F1 table with one column per run).
    """
    common = set.intersection(*(set(r["image_id"]) for r in runs.values()))
    overall, f1 = [], {}
    for name, res in runs.items():
        res = res[res["image_id"].isin(common)]
        overall.append({"run": name, "samples": len(res), **_headline(*_encode(res, catalog), metrics),
                        "accuracy_high_confidence": _accuracy(res[res["confidence"] == "high"])})
        f1[name] = _per_class_report(res, catalog, metrics).set_index("class")["f1"]
    return pd.DataFrame(overall), pd.DataFrame(f1)


def per_class(res: pd.DataFrame, catalog: ClassCatalog, metrics: ModuleType) -> pd.DataFrame:
    return _per_class_report(res, catalog, metrics).reset_index(drop=True)


def compare_with_b0(res: pd.DataFrame, predictions_dir: Path, runs_glob: str,
                    catalog: ClassCatalog, metrics: ModuleType) -> pd.DataFrame:
    """VLM vs. each B0 seed, scored on exactly the same photos (lowres dataset only)."""
    ids = set(res["image_id"])
    rows = []
    for csv_path in sorted(Path(predictions_dir).glob(runs_glob)):
        b0 = pd.read_csv(csv_path, dtype={"image_id": str, "capture_id": str})
        b0 = b0[b0["image_id"].isin(ids)]
        rows.append(_score_row(csv_path.stem, b0, catalog, metrics))
    rows.append(_score_row(f"VLM {res['model'].iloc[0]}", res, catalog, metrics))
    return pd.DataFrame(rows)


def _score_row(name: str, res: pd.DataFrame, catalog: ClassCatalog, metrics: ModuleType) -> dict:
    return {"model": name, "images": len(res), **_headline(*_encode(res, catalog), metrics)}


# --- MegaDetector pipeline ---------------------------------------------------
def threshold_table(labels: pd.Series, max_confs: pd.Series, thresholds) -> pd.DataFrame:
    """How the detector alone separates blank from animal samples, per threshold.

    labels: dataset label per sample; max_confs: best animal-box confidence per sample.
    A sample is "animal" if max_conf >= threshold, else "blank".
    """
    is_blank = labels.eq("blank").to_numpy()
    rows = []
    for t in thresholds:
        found = max_confs.to_numpy() >= t
        tp_blank = int((~found & is_blank).sum())
        pred_blank = int((~found).sum())
        blank_precision = tp_blank / pred_blank if pred_blank else np.nan
        blank_recall = tp_blank / is_blank.sum() if is_blank.any() else np.nan
        rows.append({
            "threshold": t,
            "animal_recall": float(found[~is_blank].mean()) if (~is_blank).any() else np.nan,
            "blank_recall": blank_recall,
            "blank_precision": blank_precision,
            "blank_f1": (2 * blank_precision * blank_recall / (blank_precision + blank_recall)
                         if (blank_precision or 0) > 0 and (blank_recall or 0) > 0 else 0.0),
            "sent_to_vlm": float(found.mean()),
        })
    return pd.DataFrame(rows)


def pipeline_breakdown(res: pd.DataFrame) -> pd.DataFrame:
    """Where each answer came from, and whether it is correct."""
    blank = res["label"].eq("blank")
    by_detector = res["decided_by"].eq("detector")
    correct = res["pred_label"].eq(res["label"])
    groups = {
        "blank, detector said blank (correct)": blank & by_detector,
        "animal, detector missed it (wrong)": ~blank & by_detector,
        "blank, detector found an 'animal' (VLM answered)": blank & ~by_detector,
        "animal, VLM species correct": ~blank & ~by_detector & correct,
        "animal, VLM species wrong": ~blank & ~by_detector & ~correct,
    }
    out = pd.DataFrame({"case": list(groups), "samples": [int(m.sum()) for m in groups.values()]})
    out["share"] = out["samples"] / max(len(res), 1)
    return out


def high_confidence_summary(res: pd.DataFrame, catalog: ClassCatalog,
                            metrics: ModuleType) -> dict[str, float]:
    """The scores on the photos that the model answered with "high" confidence only.

    high_confidence_share is the share of all photos in this subset. Detector "blank"
    answers have no confidence, so they are not in the subset.
    """
    subset = res[res["confidence"] == "high"]
    values = summarize(subset, catalog, metrics).set_index("metric")["value"] if len(subset) else {}
    keys = ["images", "macro_f1", "accuracy", "macro_f1_day", "macro_f1_night", "recall_common",
            "recall_uncommon", "mean_seconds_per_image"]
    return {"high_confidence_share": len(subset) / max(len(res), 1),
            **{k: (values[k] if len(subset) else np.nan) for k in keys},
            "classes_present": int(subset["label"].nunique()),
            "night_images": int(subset["is_night"].astype(bool).sum())}


# --- all runs ------------------------------------------------------------------
def summary_table(output_dir: Path, prefixes: dict[str, str]) -> pd.DataFrame:
    """One row per saved run summary. prefixes: {display name: run-name prefix}."""
    rows = []
    for name, prefix in prefixes.items():
        for path in sorted(Path(output_dir).glob(f"{prefix}*_summary.csv")):
            values = pd.read_csv(path).set_index("metric")["value"]
            run = path.stem.removesuffix("_summary")
            label = f"{name} (present classes only)" if "_present" in run else name
            rows.append({"evaluation": label, "run": run,
                         **values.to_dict()})
    return pd.DataFrame(rows)
