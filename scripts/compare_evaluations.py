"""Write the comparison of the four evaluations (each dataset with each pipeline).

Usage (PowerShell, in the project folder, with the virtual environment active):
    python scripts\\compare_evaluations.py                 # the default model
    python scripts\\compare_evaluations.py qwen3.5:4b      # another model

It reads the saved score files of the notebooks and writes to results/:
    comparison_<model>_n<per class>.csv               headline metrics, one row per run
    comparison_<model>_n<per class>_per_class_f1.csv  F1 per class, one column per run
    comparison_<model>_n<per class>.md                the two tables as text
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlm_eval import config, samples, scoring, ui  # noqa: E402

HEADLINE = ["images", "macro_f1", "accuracy", "macro_f1_day", "macro_f1_night", "recall_common",
            "recall_uncommon", "high_confidence_share", "accuracy_high_confidence",
            "medium_confidence_share", "accuracy_medium_confidence", "low_confidence_share",
            "accuracy_low_confidence", "mean_seconds_per_image"]


def evaluation_prefixes(model: str, per_class: int) -> dict[str, str]:
    return {f"{d} / {p}": ui.run_prefix(d, p, model, per_class)
            for d in samples.DATASETS for p in ui.PIPELINES}


def per_class_f1(output_dir: Path, runs: pd.DataFrame) -> pd.DataFrame:
    columns = {}
    for _, run in runs.iterrows():
        path = output_dir / f"{run['run']}_per_class.csv"
        if path.is_file():
            columns[run["evaluation"]] = pd.read_csv(path).set_index("class")["f1"]
    return pd.DataFrame(columns)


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
    stem = f"comparison_{ui._safe(model)}_n{settings.per_class}"
    runs = scoring.summary_table(out, evaluation_prefixes(model, settings.per_class))
    if runs.empty:
        print(f"No runs for {model} with {settings.per_class} photos per class yet.")
        return
    headline = runs[["evaluation", "run", *[c for c in HEADLINE if c in runs]]]
    f1 = per_class_f1(out, runs)
    headline.to_csv(out / f"{stem}.csv", index=False, float_format="%.4f")
    f1.to_csv(out / f"{stem}_per_class_f1.csv", float_format="%.4f")
    text = (f"# {model}, at most {settings.per_class} photos per class\n\n"
            + markdown_table(headline.drop(columns="run").set_index("evaluation"))
            + "\n\n## F1 per class\n\n" + markdown_table(f1.rename_axis("class")) + "\n")
    (out / f"{stem}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote results/{stem}.csv, _per_class_f1.csv and .md")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
