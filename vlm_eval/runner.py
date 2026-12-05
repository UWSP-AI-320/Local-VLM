"""The resumable classification loop.

Each answer is appended to the output CSV at once. If the run stops (kernel
interrupt, crash, laptop sleep), run it again: the samples already in the CSV
are skipped, and samples with an error are tried again.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from .classes import ClassCatalog
from .clients import VisionClassifier
from .prompting import parse_answer
from .strategies import Decision, InputStrategy

ERROR = "error"
OUTPUT_COLUMNS = ["image_id", "label", "capture_id", "is_common", "is_night", "n_images",
                  "pred_label", "confidence", "decided_by", "seconds", "raw_response", "error",
                  "model", "strategy", "timestamp"]
DETECTOR = "detector"
MODEL = "model"


class PredictionRunner:
    def __init__(self, classifier: VisionClassifier, strategy: InputStrategy,
                 catalog: ClassCatalog, output_csv: Path, max_consecutive_errors: int = 5):
        self._classifier = classifier
        self._strategy = strategy
        self._catalog = catalog
        self.output_csv = Path(output_csv)
        self._max_consecutive_errors = max_consecutive_errors

    def classify_one(self, row: pd.Series) -> dict:
        """Classify one sample (a photo or a capture). Errors are recorded, not raised."""
        record = {col: row[col] for col in ["image_id", "label", "capture_id", "is_common", "is_night"]}
        record.update(model=self._classifier.name, strategy=self._strategy.name,
                      timestamp=datetime.now().isoformat(timespec="seconds"))
        try:
            built = self._strategy.build(row, self._catalog)
            if isinstance(built, Decision):
                record.update(n_images=0, pred_label=built.label, confidence="",
                              decided_by=DETECTOR, seconds=0.0, raw_response=built.reason,
                              error="")
                return record
            reply = self._classifier.classify(built.prompt, built.encoded())
            answer = parse_answer(reply.text, self._catalog)
            record.update(n_images=len(built.images), pred_label=answer.label,
                          confidence=answer.confidence, decided_by=MODEL,
                          seconds=round(reply.seconds, 3), raw_response=reply.text, error="")
        except Exception as exc:  # one bad sample must not stop a long run
            record.update(n_images=0, pred_label=ERROR, confidence="", decided_by="",
                          seconds=None, raw_response="", error=f"{type(exc).__name__}: {exc}"[:300])
        return record

    def done_ids(self) -> set[str]:
        if not self.output_csv.is_file():
            return set()
        done = pd.read_csv(self.output_csv, usecols=["image_id", "pred_label"], dtype=str)
        return set(done.loc[done["pred_label"] != ERROR, "image_id"])

    def run(self, sample: pd.DataFrame, limit: int | None = None) -> pd.DataFrame:
        """Classify every sample that has no valid answer yet."""
        done = self.done_ids()
        todo = sample[~sample["image_id"].isin(done)]
        if limit is not None:
            todo = todo.head(limit)
        print(f"{len(done)} samples already done, {len(todo)} to do -> {self.output_csv.name}")

        consecutive_errors = 0
        for _, row in tqdm(todo.iterrows(), total=len(todo), desc=self._classifier.name):
            record = self.classify_one(row)
            self._append(record)
            consecutive_errors = consecutive_errors + 1 if record["pred_label"] == ERROR else 0
            if consecutive_errors >= self._max_consecutive_errors:
                raise RuntimeError(
                    f"{consecutive_errors} errors in a row. Last error: {record['error']}. "
                    "Check that Ollama runs, then run this cell again to resume.")
        return self.load_results()

    def load_results(self) -> pd.DataFrame:
        """The latest answer for each sample (a retry replaces an earlier error)."""
        return load_results(self.output_csv)

    def _append(self, record: dict) -> None:
        """Append one row. An existing file keeps its own columns (older runs had fewer)."""
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        new_file = not self.output_csv.is_file()
        columns = OUTPUT_COLUMNS if new_file else self._existing_columns()
        with self.output_csv.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore", restval="")
            if new_file:
                writer.writeheader()
            writer.writerow(record)

    def _existing_columns(self) -> list[str]:
        with self.output_csv.open(newline="", encoding="utf-8") as fh:
            return next(csv.reader(fh))


# --- saved runs ------------------------------------------------------------------
DERIVED_SUFFIXES = ("_summary", "_per_class", "_confusion", "_breakdown", "_wrong", "_vs_b0",
                    "_vs_humans", "_vs_detector", "_vs_detector_per_class")


def load_results(path: Path) -> pd.DataFrame:
    """One saved run: the latest answer for each sample."""
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame(columns=OUTPUT_COLUMNS)
    res = pd.read_csv(path, dtype={"image_id": str, "capture_id": str}, keep_default_na=False)
    res = res.drop_duplicates("image_id", keep="last").reset_index(drop=True)
    for col in ["is_common", "is_night"]:
        res[col] = res[col].astype(str).str.lower().eq("true")
    res["seconds"] = pd.to_numeric(res["seconds"], errors="coerce")
    if "decided_by" not in res:
        res["decided_by"] = MODEL
    return res


def result_files(output_dir: Path, prefix: str) -> list[Path]:
    """The saved runs whose file name starts with prefix (not the derived score files)."""
    return sorted(p for p in Path(output_dir).glob(f"{prefix}*.csv")
                  if not p.stem.endswith(DERIVED_SUFFIXES))
