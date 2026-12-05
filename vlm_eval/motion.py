"""Find the area that changes between the frames of one capture event.

A trail camera takes its frames about one second apart. The background stays
the same, but a moving animal does not. The area with the largest change is a
good place to zoom in. This is a simple, fast alternative to an animal
detector; it does not know what an animal is, so moving leaves, shadows or a
change in light can also give a "motion" area.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class MotionBox:
    frame: int                       # index of the frame with the largest change
    box: tuple[int, int, int, int]   # (left, top, right, bottom) in pixels
    strength: float                  # peak change, relative to the frame brightness


def _box_blur(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over a k x k window (same size output), with an integral image."""
    pad = k // 2
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(np.cumsum(p, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = a.shape
    return (c[k:k + h, k:k + w] - c[:h, k:k + w] - c[k:k + h, :w] + c[:h, :w]) / (k * k)


def find_motion(frames: list[Image.Image], window: int = 15, crop_fraction: float = 0.4,
                min_strength: float = 0.12) -> MotionBox | None:
    """The most changed area, or None if the frames show no clear change."""
    if len(frames) < 2:
        return None
    grays = [np.asarray(f.convert("L"), dtype=np.float32) for f in frames]
    if len({g.shape for g in grays}) != 1:
        return None
    # Divide by the mean brightness, because the camera can change its exposure.
    grays = [g / max(float(g.mean()), 1.0) for g in grays]
    background = np.median(np.stack(grays), axis=0)
    changes = [_box_blur(np.abs(g - background), window) for g in grays]
    frame = int(np.argmax([c.max() for c in changes]))
    peak = float(changes[frame].max())
    if peak < min_strength:
        return None
    y, x = np.unravel_index(int(np.argmax(changes[frame])), changes[frame].shape)
    h, w = changes[frame].shape
    side = int(round(crop_fraction * min(h, w)))
    left = int(np.clip(x - side // 2, 0, w - side))
    top = int(np.clip(y - side // 2, 0, h - side))
    return MotionBox(frame, (left, top, left + side, top + side), peak)
