"""Slide versions of the confusion matrices: exact size, large text, short names.

confusion.py makes the detailed figures for the report. This module makes the same
row % in the size of the space on a slide, so that a font size in SlideFormat is the
font size that shows on the slide (insert the PNG at 100 %, do not resize it).

- matrix_table(matrix)    each true animal x each answer
- outcome_table(matrix)   each true animal x (correct, "No animal", other animal)
- plot_heatmap(table, title, slide_format)   draws one of these tables
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .confusion import INK, INK2, STYLE, ConfusionMatrix

BLANK = "blank"
# One- or two-word names, because the full names do not fit at 14 pt.
SLIDE_NAMES = {
    "DEER": "Deer", "SQUIRRELSANDCHIPMUNKS": "Squirrel", "RACCOON": "Raccoon",
    "TURKEY": "Turkey", "COTTONTAIL": "Cottontail", "COYOTE": "Coyote", "ELK": "Elk",
    BLANK: "No animal", "BEAR": "Bear", "SNOWSHOEHARE": "Hare", "FOXRED": "Red fox",
    "OPOSSUM": "Opossum", "PORCUPINE": "Porcupine", "FOXGRAY": "Gray fox", "BOBCAT": "Bobcat",
}
MIN_PERCENT = 0.5        # matrix cells under this value are left empty (as in confusion.py)
WHITE_TEXT_FROM = 70     # white numbers only on cells that are dark enough for a projector


@dataclass(frozen=True)
class SlideFormat:
    """Size in inches and font sizes in points, as they show on the slide."""

    width: float
    height: float
    title_pt: float = 16
    text_pt: float = 14
    dpi: int = 300
    column_rotation: float = 45


HALF_SLIDE = SlideFormat(5.5, 5.0)
WIDE_SLIDE = SlideFormat(11.5, 5.0)
HALF_SLIDE_FLAT_LABELS = SlideFormat(5.5, 5.0, column_rotation=0)


def load_matrix(path: Path) -> ConfusionMatrix:
    """The counts that ConfusionMatrix.to_csv wrote."""
    return ConfusionMatrix(pd.read_csv(path, index_col=0), row_split=None, col_split=None)


def _row_names(counts: pd.DataFrame) -> list[str]:
    """Animal names. The photo count is added if the classes have different counts."""
    totals = counts.sum(axis=1)
    names = [SLIDE_NAMES.get(c, c) for c in counts.index]
    if totals.nunique() == 1:
        return names
    return [f"{name} ({n})" for name, n in zip(names, totals)]


def matrix_table(matrix: ConfusionMatrix) -> pd.DataFrame:
    """Row % for each true animal and each answer."""
    table = matrix.percent.rename(columns=SLIDE_NAMES)
    table.index = _row_names(matrix.counts)
    return table


def outcome_table(matrix: ConfusionMatrix) -> pd.DataFrame:
    """Row % per true animal in three outcomes, the most missed animal first.

    The blank photos are not in this table: for them, "No animal" is the correct answer.
    """
    pct = matrix.percent
    table = pd.DataFrame({
        "Correct": [pct.loc[c, c] for c in pct.index],
        "No animal": pct[BLANK].to_numpy(),
    }, index=pct.index)
    table["Other animal"] = 100 - table.sum(axis=1)
    table.index = _row_names(matrix.counts)
    return table.drop(index=SLIDE_NAMES[BLANK], errors="ignore").sort_values(
        "No animal", ascending=False, kind="stable")


def plot_heatmap(table: pd.DataFrame, title: str, slide_format: SlideFormat,
                 row_label: str = "True animal",
                 column_label: str = "Predicted animal",
                 min_percent: float = MIN_PERCENT) -> Figure:
    """The figure in the exact size of slide_format. The numbers replace a colour bar.

    Cells under min_percent are left empty. Use 0 to show each number.
    """
    text = slide_format.text_pt
    rotation = slide_format.column_rotation
    style = {**STYLE, "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"]}
    with mpl.rc_context(style):
        fig = Figure(figsize=(slide_format.width, slide_format.height), layout="constrained")
        ax = fig.add_subplot()
        ax.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, k), value in np.ndenumerate(table.to_numpy()):
            if value >= min_percent:
                ax.text(k, i, f"{value:.0f}", ha="center", va="center_baseline", fontsize=text,
                        color="white" if value >= WHITE_TEXT_FROM else INK)
        ax.set_xticks(range(table.shape[1]), table.columns, fontsize=text, rotation=rotation,
                      ha="right" if rotation else "center",
                      rotation_mode="anchor" if rotation else "default")
        ax.set_yticks(range(table.shape[0]), table.index, fontsize=text)
        ax.tick_params(length=0, colors=INK)
        ax.set_xlabel(column_label, fontsize=text, color=INK2)
        ax.set_ylabel(row_label, fontsize=text, color=INK2)
        ax.spines[:].set_visible(False)
        fig.suptitle(title, fontsize=slide_format.title_pt, fontweight="bold", color=INK)
        fig.canvas.draw()     # fix the layout while the style is active
    return fig


def save_figure(fig: Figure, path: Path, slide_format: SlideFormat) -> None:
    """Write the PNG. No tight bounding box: it would change the size and the font scale."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=slide_format.dpi)
