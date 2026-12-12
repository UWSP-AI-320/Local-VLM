"""Confusion matrices in the same style as the CNN project's Figure 2.

The CNN figure is made by scripts/generate_figures.py (fig2) in the CNN
repository. This module copies its style, so that the VLM matrices and the B0
matrix can be compared side by side:

- rows = true animal, columns = predicted animal, in the classes.json order
  (the common classes with blank first, then the uncommon classes);
- the cell colour and text are the row % ("Blues" scale, 0-100);
- cells under 0.5 % are left empty.

The rows are the classes in the labels (all 15 for Snapshot Wisconsin, fewer for
the own photos). The columns are those classes, then (after a line) the other
classes that the model answered. Invalid and error answers get no column.

Usage (all notebooks):

    matrices = ConfusionMatrixFactory(catalog, metrics)
    matrix = matrices.create(results, unit="photos")
    matrix.to_csv(path)
    matrix.plot(title, note=..., save_to=...)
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
NOTE = ("Rows: the classes in this photo set. Columns right of the line: answers that "
                "are not a class of this set. Cells under 0.5% are left empty.")


@contextmanager
def _style():
    with plt.rc_context(STYLE):
        yield


@dataclass(frozen=True)
class ConfusionMatrix:
    """Counts per (true class, predicted class). Make it with ConfusionMatrixFactory."""

    counts: pd.DataFrame          # rows: true classes; columns: predicted classes (+ other)
    col_split: int | None = None  # vertical line before this column (None: no line)
    unit: str = "samples"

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
            if self.col_split:
                ax.axvline(self.col_split - 0.5, color=INK2, lw=0.8)
            bar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
            bar.set_label(f"% of the true animal's {self.unit}", color=INK2)
            bar.outline.set_visible(False)
            ax.set_title(title)
            text = " ".join(filter(None, [NOTE, note]))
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

    The counts come from the shared metrics module (vlm_eval/metrics.py), like B0.
    """

    def __init__(self, catalog: ClassCatalog, metrics: ModuleType):
        self._catalog = catalog
        self._metrics = metrics
        self._order = self._class_order(catalog)

    def create(self, results: pd.DataFrame, unit: str = "samples") -> ConfusionMatrix:
        """results: one row per sample with 'label' and 'pred_label' columns.

        The rows are the classes in the labels. The columns are those classes, then
        the other classes that the model answered. Invalid and error answers (no class)
        get no column: the scores still count them as wrong.
        """
        codes = list(self._catalog.codes)
        y_true = self._catalog.encode(results["label"])
        y_pred = self._catalog.encode(results["pred_label"])
        cm = self._metrics.confusion(y_true, y_pred, len(codes) + 1)
        counts = pd.DataFrame(cm, index=codes + [OTHER], columns=codes + [OTHER])
        counts = counts.loc[self._order, self._order + [OTHER]]
        rows = [c for c in counts.index if counts.loc[c].sum() > 0]
        extra = [c for c in counts.columns
                 if c not in rows and c != OTHER and counts[c].sum() > 0]
        return ConfusionMatrix(counts.loc[rows, rows + extra],
                               col_split=len(rows) if extra else None, unit=unit)

    @staticmethod
    def _class_order(catalog: ClassCatalog) -> list[str]:
        """classes.json order: the common classes (with blank) first, then the uncommon."""
        common = [c for c in catalog.codes if c in catalog.common]
        return common + [c for c in catalog.codes if c not in catalog.common]
