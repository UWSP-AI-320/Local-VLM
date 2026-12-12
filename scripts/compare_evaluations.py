"""Write the comparison of the four evaluations (each dataset with each pipeline).

Usage (PowerShell, in the project folder, with the virtual environment active):
    python scripts\\compare_evaluations.py                 # the default model
    python scripts\\compare_evaluations.py qwen3.5:4b      # another model

It reads the saved score files of the notebooks and writes to results/:
    comparison_<model>.csv                headline metrics, one row per run
    comparison_<model>_per_class_f1.csv   F1 per class, one column per run
    comparison_<model>.md                 the tables as text
    high_confidence_<model>.csv           the scores on the "high" confidence answers only
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlm_eval import classes, config, metrics, samples, scoring, ui  # noqa: E402

HEADLINE = ["images", "macro_f1", "accuracy", "macro_f1_day", "macro_f1_night", "recall_common",
            "recall_uncommon", "high_confidence_share", "accuracy_high_confidence",
            "medium_confidence_share", "accuracy_medium_confidence", "low_confidence_share",
            "accuracy_low_confidence", "mean_seconds_per_image"]


def per_class_f1(output_dir: Path, runs: pd.DataFrame) -> pd.DataFrame:
    columns = {}
    for _, run in runs.iterrows():
        path = output_dir / f"{run['run']}_per_class.csv"
        if path.is_file():
            columns[run["evaluation"]] = pd.read_csv(path).set_index("class")["f1"]
    return pd.DataFrame(columns)


def high_confidence(output_dir: Path, runs: pd.DataFrame, settings: config.Settings) -> pd.DataFrame:
    """One row per run: the scores on the photos that the model answered with high confidence."""
    catalog = classes.ClassCatalog.from_json(settings.classes_json)
    rows = []
    for _, run in runs.iterrows():
        path = output_dir / f"{run['run']}.csv"
        if path.is_file():
            res = pd.read_csv(path, dtype={"image_id": str, "capture_id": str})
            rows.append({"evaluation": run["evaluation"], "run": run["run"],
                         **scoring.high_confidence_summary(res, catalog, metrics)})
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame) -> str:
    """A pandas table as a Markdown table (no extra package)."""
    header = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for index, row in df.iterrows():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join([str(index), *cells]) + " |")
    return "\n".join(lines)


def main(model: str | None = None) -> None:
    settings = config.Settings()
    model = model or settings.model
    out = settings.output_dir
    stem = ui.comparison_stem(model)
    runs = scoring.summary_table(out, ui.evaluation_prefixes(samples.DATASETS, model,
                                                             settings.sample_tag))
    if runs.empty:
        print(f"No runs for {model} yet.")
        return
    headline = runs[["evaluation", "run", *[c for c in HEADLINE if c in runs]]]
    f1 = per_class_f1(out, runs)
    high = high_confidence(out, runs, settings)
    high.to_csv(out / f"high_confidence_{stem.removeprefix('comparison_')}.csv", index=False,
                float_format="%.4f")
    headline.to_csv(out / f"{stem}.csv", index=False, float_format="%.4f")
    f1.to_csv(out / f"{stem}_per_class_f1.csv", float_format="%.4f")
    samples_text = "; ".join(f"{d}: {settings.sample_text(d)}" for d in samples.DATASETS)
    text = (f"# {model} ({samples_text})\n\n"
            + markdown_table(headline.drop(columns="run").set_index("evaluation"))
            + "\n\n## F1 per class\n\n" + markdown_table(f1.rename_axis("class"))
            + "\n\n## High-confidence answers only\n\n"
            + markdown_table(high.drop(columns="run").set_index("evaluation")) + "\n")
    (out / f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote results/{stem}.csv, _per_class_f1.csv, .md and high_confidence_*.csv")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
