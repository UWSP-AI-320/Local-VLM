"""Confusion matrices in the same style as the CNN project's Figure 2.

The CNN figure is made by scripts/generate_figures.py (fig2) in the CNN
repository. This module copies its style, so that the VLM matrices and the B0
matrix can be compared side by side:

- rows = true animal, columns = predicted animal, in the classes.json order;
- the cell colour and text are the row % ("Blues" scale, 0-100);
- lines separate the common classes (with blank) from the uncommon classes;
- cells under 0.5 % are left empty.

Usage (all notebooks):

    matrices = ConfusionMatrixFactory(catalog, metrics)
    matrix = matrices.create(results)                     # all 15 classes (Snapshot Wisconsin)
    matrix = matrices.create(results, present_only=True)  # only the classes of this data
    matrix.to_csv(path)
    matrix.plot(title, note=..., save_to=...)

present_only=True is for a photo set with fewer classes (the own photos): the
rows are the classes in the labels, and the columns are those classes, then
(after a line) the other answers of the model.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .classes import ClassCatalog

# Same names as the CNN figures (generate_figures.NAMES).
FIGURE_NAMES = {
    "DEER": "White-tailed deer", "SQUIRRELSANDCHIPMUNKS": "Squirrels & chipmunks",
    "RACCOON": "Raccoon", "TURKEY": "Wild turkey", "COTTONTAIL": "Eastern cottontail",
    "COYOTE": "Coyote", "ELK": "Elk", "blank": "No animal (blank)", "BEAR": "Black bear",
    "SNOWSHOEHARE": "Snowshoe hare", "FOXRED": "Red fox", "OPOSSUM": "Virginia opossum",
    "PORCUPINE": "Porcupine", "FOXGRAY": "Gray fox", "BOBCAT": "Bobcat",
}
OTHER = "other"                      # invalid or error answers
OTHER_NAME = "Invalid / error"

# Same style values as the CNN figures (generate_figures.py).
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK,
}
STANDARD_NOTE = ("Lines separate the 7 common species and blank (top/left) from the 7 uncommon "
                 "species. Cells under 0.5% are left empty.")
PRESENT_NOTE = ("Rows: the classes in this photo set. Columns right of the line: answers that "
                "are not a class of this set. Cells under 0.5% are left empty.")


@contextmanager
def _style():
    with plt.rc_context(STYLE):
        yield


@dataclass(frozen=True)
class ConfusionMatrix:
    """Counts per (true class, predicted class). Make it with ConfusionMatrixFactory."""

    counts: pd.DataFrame          # rows: true classes; columns: predicted classes (+ other)
    row_split: int | None         # horizontal line before this row (None: no line)
    col_split: int | None         # vertical line before this column (None: no line)
    unit: str = "samples"
    standard_note: str = STANDARD_NOTE

    @property
    def percent(self) -> pd.DataFrame:
        """Row % (each true class sums to 100)."""
        totals = self.counts.sum(axis=1).replace(0, np.nan)
        return (self.counts.div(totals, axis=0) * 100).fillna(0)

    def to_csv(self, path: Path) -> None:
        self.counts.rename_axis("true \\ predicted").to_csv(path)

    def plot(self, title: str, note: str = "", save_to: Path | None = None):
        """The figure in the CNN Figure 2 style. Returns the matplotlib figure."""
        pct = self.percent
        rows = [FIGURE_NAMES.get(c, c) for c in pct.index]
        cols = [OTHER_NAME if c == OTHER else FIGURE_NAMES.get(c, c) for c in pct.columns]
        with _style():
            full = len(rows) == len(FIGURE_NAMES)   # the 15-class CNN Figure 2 layout
            size = ((7.6 + 0.45 * (len(cols) - len(rows)), 6.6) if full
                    else (2.6 + 0.48 * len(cols), 2.4 + 0.42 * len(rows)))
            fig, ax = plt.subplots(figsize=size)
            im = ax.imshow(pct.to_numpy(), cmap="Blues", vmin=0, vmax=100)
            ax.grid(False)
            for (i, k), v in np.ndenumerate(pct.to_numpy()):
                if v >= 0.5:
                    ax.text(k, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                            color="white" if v >= 55 else INK)
            ax.set_xticks(range(len(cols)), cols, rotation=50, ha="right", fontsize=7.5)
            ax.set_yticks(range(len(rows)), rows, fontsize=7.5)
            ax.set_xlabel("Predicted animal")
            ax.set_ylabel("True animal")
            for spine in ax.spines.values():
                spine.set_visible(False)
            if self.row_split:
                ax.axhline(self.row_split - 0.5, color=INK2, lw=0.8)
            if self.col_split:
                ax.axvline(self.col_split - 0.5, color=INK2, lw=0.8)
            bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            bar.set_label(f"% of the true animal's {self.unit}", color=INK2)
            bar.outline.set_visible(False)
            ax.set_title(title)
            text = " ".join(filter(None, [self.standard_note, note]))
            if full:
                ax.text(0, -0.30, text, fontsize=7, color=INK2, transform=ax.transAxes, wrap=True)
            else:   # under the rotated tick labels and the axis title
                fig.canvas.draw()
                box = ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
                    fig.transFigure.inverted())
                fig.text(box.x0, box.y0 - 0.02, text, fontsize=7, color=INK2, ha="left",
                         va="top", wrap=True)
            if save_to is not None:
                fig.savefig(save_to, bbox_inches="tight")
        return fig


class ConfusionMatrixFactory:
    """Makes ConfusionMatrix objects with the project's class order and metrics.

    The counts come from the shared metrics module (src/metrics.py), like B0.
    """

    def __init__(self, catalog: ClassCatalog, metrics: ModuleType):
        self._catalog = catalog
        self._metrics = metrics
        self._order = self._class_order(catalog)

    def create(self, results: pd.DataFrame, unit: str = "samples",
               present_only: bool = False) -> ConfusionMatrix:
        """results: one row per sample with 'label' and 'pred_label' columns.

        Answers that are not a class (invalid, error) go to an 'other' column,
        which is shown only if it is not empty.
        """
        codes = list(self._catalog.codes)
        y_true = results["label"].map(self._catalog.index_of).to_numpy()
        y_pred = results["pred_label"].map(self._catalog.index_of).to_numpy()
        cm = self._metrics.confusion(y_true, y_pred, len(codes) + 1)
        counts = pd.DataFrame(cm, index=codes + [OTHER], columns=codes + [OTHER])
        counts = counts.loc[self._order, self._order + [OTHER]]
        if counts[OTHER].sum() == 0:
            counts = counts.drop(columns=OTHER)
        if present_only:
            return self._present_only(counts, unit)
        n_common = len(self._catalog.common)
        return ConfusionMatrix(counts, row_split=n_common, col_split=n_common, unit=unit)

    def _present_only(self, counts: pd.DataFrame, unit: str) -> ConfusionMatrix:
        rows = [c for c in counts.index if counts.loc[c].sum() > 0]
        extra = [c for c in counts.columns if c not in rows and counts[c].sum() > 0]
        counts = counts.loc[rows, rows + extra]
        return ConfusionMatrix(counts, row_split=None, col_split=len(rows) if extra else None,
                               unit=unit, standard_note=PRESENT_NOTE)

    @staticmethod
    def _class_order(catalog: ClassCatalog) -> list[str]:
        """classes.json order: the common classes (with blank) first, then the uncommon."""
        common = [c for c in catalog.codes if c in catalog.common]
        return common + [c for c in catalog.codes if c not in catalog.common]
