"""Metrics and comparisons.

The project rule is to compute every metric with the CNN project's shared
module (src/metrics.py). load_shared_metrics() loads that file directly, so
the numbers here use the same definitions as the B0 and ablation results.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

from .classes import ClassCatalog
from .prompting import INVALID
from .runner import ERROR


def load_shared_metrics(metrics_py: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("shared_metrics", metrics_py)
    if spec is None or spec.loader is None:
        raise FileNotFoundError(f"Shared metrics module not found: {metrics_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode(res: pd.DataFrame, catalog: ClassCatalog) -> tuple[np.ndarray, np.ndarray]:
    y_true = res["label"].map(catalog.index_of).to_numpy()
    y_pred = res["pred_label"].map(catalog.index_of).to_numpy()
    return y_true, y_pred


def summarize(res: pd.DataFrame, catalog: ClassCatalog, metrics: ModuleType) -> pd.DataFrame:
    """Headline numbers. Invalid and error answers count as wrong."""
    y_true, y_pred = _encode(res, catalog)
    night = res["is_night"].to_numpy(dtype=bool)
    rows = {
        "images": len(res),
        "macro_f1": metrics.macro_f1(y_true, y_pred),
        "accuracy": metrics.accuracy(y_true, y_pred),
        "macro_f1_day": metrics.subgroup_macro_f1(y_true, y_pred, ~night) if (~night).any() else np.nan,
        "macro_f1_night": metrics.subgroup_macro_f1(y_true, y_pred, night) if night.any() else np.nan,
        "recall_common": metrics.group_recall(y_true, y_pred, catalog.ids(catalog.common)),
        "recall_uncommon": metrics.group_recall(y_true, y_pred, catalog.ids(catalog.uncommon)),
        "invalid_rate": float((res["pred_label"] == INVALID).mean()),
        "error_rate": float((res["pred_label"] == ERROR).mean()),
        "low_confidence_rate": float((res["confidence"] == "low").mean()),
        # The model's "high" answers only (detector decisions have no confidence):
        "high_confidence_share": float((res["confidence"] == "high").mean()),
        "accuracy_high_confidence": _accuracy(res[res["confidence"] == "high"]),
        "accuracy_low_confidence": _accuracy(res[res["confidence"] == "low"]),
        "mean_seconds_per_image": float(res["seconds"].mean()),
    }
    return pd.DataFrame({"metric": list(rows), "value": list(rows.values())})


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
        y_true, y_pred = _encode(res, catalog)
        overall.append({"run": name, "samples": len(res),
                        "macro_f1": metrics.macro_f1(y_true, y_pred),
                        "accuracy": metrics.accuracy(y_true, y_pred),
                        "accuracy_high_confidence": _accuracy(res[res["confidence"] == "high"])})
        report = metrics.per_class_report(y_true, y_pred, list(catalog.codes))
        f1[name] = report[report["support"] > 0].set_index("class")["f1"]
    return pd.DataFrame(overall), pd.DataFrame(f1)


def per_class(res: pd.DataFrame, catalog: ClassCatalog, metrics: ModuleType) -> pd.DataFrame:
    y_true, y_pred = _encode(res, catalog)
    report = metrics.per_class_report(y_true, y_pred, list(catalog.codes))
    return report[report["support"] > 0].reset_index(drop=True)


def compare_with_b0(res: pd.DataFrame, predictions_dir: Path, runs_glob: str,
                    catalog: ClassCatalog, metrics: ModuleType, unit: str = "frame") -> pd.DataFrame:
    """VLM vs. each B0 seed, scored on exactly the same photos or capture events.

    For the capture unit, the B0 answer for a capture is the class with the
    largest sum of top-3 probabilities over the capture's frames.
    """
    ids = set(res["image_id"])
    rows = []
    for csv_path in sorted(Path(predictions_dir).glob(runs_glob)):
        b0 = pd.read_csv(csv_path, dtype={"image_id": str, "capture_id": str})
        if unit == "capture":
            b0 = b0_per_capture(b0[b0["capture_id"].isin(ids)])
        else:
            b0 = b0[b0["image_id"].isin(ids)]
        rows.append(_score_row(csv_path.stem, b0["label"], b0["pred_label"], catalog, metrics))
    rows.append(_score_row(f"VLM {res['model'].iloc[0]}", res["label"], res["pred_label"],
                           catalog, metrics))
    return pd.DataFrame(rows)


def b0_per_capture(b0: pd.DataFrame) -> pd.DataFrame:
    """One B0 prediction per capture event from its frame predictions."""
    long = pd.concat([
        b0[["capture_id", f"top{k}_label", f"top{k}_prob"]].set_axis(["capture_id", "cls", "prob"], axis=1)
        for k in (1, 2, 3)
    ])
    best = long.groupby(["capture_id", "cls"])["prob"].sum().reset_index()
    best = best.sort_values("prob", ascending=False).drop_duplicates("capture_id")
    labels = b0.drop_duplicates("capture_id")[["capture_id", "label"]]
    return labels.merge(best.rename(columns={"cls": "pred_label"}), on="capture_id")


def _score_row(name, labels, preds, catalog, metrics) -> dict:
    y_true = labels.map(catalog.index_of).to_numpy()
    y_pred = preds.map(catalog.index_of).to_numpy()
    return {"model": name, "images": len(y_true),
            "macro_f1": metrics.macro_f1(y_true, y_pred),
            "accuracy": metrics.accuracy(y_true, y_pred)}


def load_human_labels(audit_dir: Path) -> pd.DataFrame:
    """Filled-in rows of results/audit/audit_<student>.csv (empty if none yet)."""
    frames = []
    for path in sorted(Path(audit_dir).glob("audit_*.csv")):
        if path.name == "audit_template.csv":
            continue
        df = pd.read_csv(path, dtype=str, keep_default_na=False)
        df = df[df["your_label"].str.strip() != ""]
        frames.append(df.assign(student=path.stem.removeprefix("audit_")))
    if not frames:
        return pd.DataFrame(columns=["image_id", "student", "your_label"])
    return pd.concat(frames, ignore_index=True)


def compare_with_humans(res: pd.DataFrame, humans: pd.DataFrame) -> pd.DataFrame:
    """Agreement rates on the audited photos, one row per student."""
    if humans.empty:
        return pd.DataFrame()
    merged = humans.merge(res[["image_id", "label", "pred_label"]], on="image_id", how="inner")
    human = merged["your_label"].str.strip().str.lower()
    merged = merged.assign(
        human_eq_dataset=human == merged["label"].str.lower(),
        vlm_eq_dataset=merged["pred_label"].str.lower() == merged["label"].str.lower(),
        vlm_eq_human=merged["pred_label"].str.lower() == human,
        human_unknown=human == "unknown",
    )
    known = merged[~merged["human_unknown"]]
    out = known.groupby("student")[["human_eq_dataset", "vlm_eq_dataset", "vlm_eq_human"]].mean()
    out.insert(0, "photos", known.groupby("student").size())
    out.loc["ALL"] = [len(known), *known[["human_eq_dataset", "vlm_eq_dataset", "vlm_eq_human"]].mean()]
    return out.reset_index()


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
