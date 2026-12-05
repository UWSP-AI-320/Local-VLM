"""Image galleries for the notebooks. Confusion matrices: confusion.py."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def show_gallery(rows: pd.DataFrame, render, ncols: int = 4, panel: tuple[float, float] = (4.0, 3.2),
                 title: str = ""):
    """Model inputs with the dataset label and the VLM answer.

    render: a function image_id -> PIL image (for example, what the model saw).
    """
    n = len(rows)
    if n == 0:
        print("Nothing to show.")
        return None
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel[0] * ncols, panel[1] * nrows),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), rows.iterrows()):
        ax.imshow(render(r["image_id"]))
        ok = r["pred_label"] == r["label"]
        ax.set_title(f"{r['image_id']}  {'night' if r['is_night'] else 'day'}\n"
                     f"true {r['label']} | answer {r['pred_label']} ({r['confidence'] or '-'})",
                     fontsize=8, color="green" if ok else "red")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
