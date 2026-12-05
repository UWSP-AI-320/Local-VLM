"""Load, enlarge, enhance and encode images.

The Snapshot Wisconsin images are only 329 x 329 pixels. A vision-language
model cuts an image into patches, so an enlarged image gives the model more
patches (tokens) to look at small animals. Enlarging adds no new detail.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFile, ImageOps

IR_GRAY_THRESHOLD = 2.0   # same rule as the CNN project's scripts/tag_day_night.py

# Some camera files end a few bytes early (no JPEG end marker). In the own photos,
# at most 0.7% of the image (the bottom edge) is missing, so open these files and
# do not stop. This setting applies to all Pillow use in the process, MegaDetector
# included. samples.damaged_files() lists these files.
ImageFile.LOAD_TRUNCATED_IMAGES = True


def is_truncated_jpeg(path: Path) -> bool:
    """True if a JPEG file has no end marker (the file ends too early)."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        if fh.tell() < 4:
            return True
        fh.seek(-2, 2)
        return fh.read(2) != b"\xff\xd9"


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB").copy()


def load_small(path: Path, max_side: int = 512) -> Image.Image:
    """Fast load of a smaller copy (JPEG draft mode); for checks such as day/night."""
    with Image.open(path) as img:
        img.draft("RGB", (max_side, max_side))
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_side, max_side))
        return img.copy()


def resize_to(img: Image.Image, side: int) -> Image.Image:
    """Resize (up or down) so that the longest side is `side` pixels."""
    scale = side / max(img.size)
    if abs(scale - 1.0) < 1e-3:
        return img
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    return img.resize(size, Image.Resampling.LANCZOS)


def gray_score(img: Image.Image) -> float:
    """Mean colour difference between channels; 0 for infrared (grayscale) frames."""
    x = np.asarray(img, dtype=np.int16)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return float(((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3).mean())


def is_infrared(img: Image.Image) -> bool:
    return gray_score(img) < IR_GRAY_THRESHOLD


def enhance(img: Image.Image) -> Image.Image:
    """Stretch the contrast. Keeps the colour balance (red fox vs. gray fox)."""
    return ImageOps.autocontrast(img, cutoff=1, preserve_tone=True)


def prepare(img: Image.Image, side: int, enhanced: bool) -> Image.Image:
    return resize_to(enhance(img) if enhanced else img, side)


def thumbnail(img: Image.Image, max_side: int) -> Image.Image:
    """Make the image smaller if a side is larger than max_side; never larger."""
    img = img.copy()
    img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return img


def square_crop(img: Image.Image, box: tuple[float, float, float, float], margin: float = 0.25,
                min_px: int = 24) -> Image.Image:
    """A square crop around a normalized box (x, y, w, h), with a margin on each side."""
    x, y, w, h = box
    bw, bh = w * img.width, h * img.height
    side = max(bw, bh) * (1 + 2 * margin)
    side = int(round(min(max(side, min_px), img.width, img.height)))
    cx, cy = (x + w / 2) * img.width, (y + h / 2) * img.height
    left = int(round(min(max(cx - side / 2, 0), img.width - side)))
    top = int(round(min(max(cy - side / 2, 0), img.height - side)))
    return img.crop((left, top, left + side, top + side))


def draw_boxes(img: Image.Image, boxes: list[tuple[tuple[float, float, float, float], str]],
               width: int | None = None) -> Image.Image:
    """Draw normalized boxes (x, y, w, h) with a colour each."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    width = width or max(2, round(max(img.size) / 220))
    for (x, y, w, h), colour in boxes:
        draw.rectangle([x * img.width, y * img.height, (x + w) * img.width, (y + h) * img.height],
                       outline=colour, width=width)
    return out


def to_base64_jpeg(img: Image.Image, quality: int = 92) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def hstack(images: list[Image.Image], height: int = 300, gap: int = 6) -> Image.Image:
    """Images side by side at the same height (for previews in the notebook)."""
    scaled = [img.resize((round(img.width * height / img.height), height)) for img in images]
    out = Image.new("RGB", (sum(i.width for i in scaled) + gap * (len(scaled) - 1), height), "white")
    x = 0
    for img in scaled:
        out.paste(img, (x, 0))
        x += img.width + gap
    return out
