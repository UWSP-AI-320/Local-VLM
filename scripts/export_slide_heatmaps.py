"""Export the confusion matrices as slide-size PNG files (300 dpi, text 14 pt or larger).

Usage (PowerShell, in the project folder, with the virtual environment active):
    python scripts\\export_slide_heatmaps.py                 # the default model
    python scripts\\export_slide_heatmaps.py qwen3.5:4b      # another model

It reads results/<run>_confusion.csv and writes to results/slides/:
    lowres_<pipeline>_wide.png       15 x 15 matrix, 11.5 x 5 in
    lowres_<pipeline>_outcomes.png   correct / "No animal" / other animal, 5.5 x 5 in
    highres_<pipeline>.png           7 x 7 matrix, 5.5 x 5 in
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlm_eval import config, slide_heatmaps as slides, ui  # noqa: E402

PIPELINE_TITLES = {"base": "base", "megadetector": "MegaDetector"}


def find_matrix(output_dir: Path, dataset: str, pipeline: str, model: str, per_class: int):
    """The newest matrix of this dataset and pipeline, or None if there is no run."""
    pattern = f"{ui.run_prefix(dataset, pipeline, model, per_class)}*_confusion.csv"
    paths = sorted(output_dir.glob(pattern), key=lambda p: p.stat().st_mtime)
    return slides.load_matrix(paths[-1]) if paths else None


def lowres_figures(matrix, pipeline: str):
    """(file name, figure, format) for the 15-class dataset."""
    name = PIPELINE_TITLES[pipeline]
    yield (f"lowres_{pipeline}_wide.png",
           slides.plot_heatmap(slides.matrix_table(matrix),
                               f"Low res, {name}: answers for each true animal (%)",
                               slides.WIDE_SLIDE),
           slides.WIDE_SLIDE)
    yield (f"lowres_{pipeline}_outcomes.png",
           slides.plot_heatmap(slides.outcome_table(matrix),
                               f"Low res, {name}: answers (%)",
                               slides.HALF_SLIDE_FLAT_LABELS, column_label="Model answer",
                               min_percent=0),
           slides.HALF_SLIDE_FLAT_LABELS)


def highres_figures(matrix, pipeline: str):
    """(file name, figure, format) for the own photos (7 classes)."""
    yield (f"highres_{pipeline}.png",
           slides.plot_heatmap(slides.matrix_table(matrix),
                               f"High res, {PIPELINE_TITLES[pipeline]}: answers (%)",
                               slides.HALF_SLIDE, row_label="True animal (photos)"),
           slides.HALF_SLIDE)


FIGURES = {"lowres": lowres_figures, "highres": highres_figures}


def main(model: str | None = None) -> None:
    settings = config.Settings()
    model = model or settings.model
    for dataset, make_figures in FIGURES.items():
        for pipeline in ui.PIPELINES:
            matrix = find_matrix(settings.output_dir, dataset, pipeline, model,
                                 settings.per_class)
            if matrix is None:
                print(f"No {dataset} / {pipeline} run for {model}.")
                continue
            for name, fig, slide_format in make_figures(matrix, pipeline):
                slides.save_figure(fig, settings.output_dir / "slides" / name, slide_format)
                print(f"Wrote results/slides/{name}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
