"""The photos of a dataset folder with one sub-folder per class."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png")


@dataclass
class Photo:
    """One photo. `folder` is the name of the class folder that holds it now."""
    path: Path

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def folder(self) -> str:
        return self.path.parent.name


class PhotoStore:
    """Finds the photos in the class folders and moves them between the folders."""

    def __init__(self, root: Path):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Photo folder not found: {self.root}")

    def folders(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith("."))

    def photos(self) -> list[Photo]:
        """All photos, folder by folder, in file-name order."""
        found = [Photo(f) for folder in self.folders()
                 for f in sorted((self.root / folder).iterdir())
                 if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES]
        names = [p.name for p in found]
        if len(names) != len(set(names)):
            duplicate = next(n for n in names if names.count(n) > 1)
            raise ValueError(f"Two photos have the same file name: {duplicate}. "
                             "The review log needs unique file names.")
        return found

    def move(self, photo: Photo, folder: str) -> None:
        """Move the photo into `folder` (made if it does not exist). Never overwrites."""
        target_dir = self.root / folder
        target_dir.mkdir(exist_ok=True)
        target = target_dir / photo.name
        if target.exists():
            raise FileExistsError(f"{folder} already has a file named {photo.name}")
        shutil.move(str(photo.path), str(target))
        photo.path = target
