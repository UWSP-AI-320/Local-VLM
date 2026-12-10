"""The review session: which photo is next, and what a button does.

This module has no user interface, so it can be tested without a window.
"""

from __future__ import annotations

from .log import Decision, ReviewLog
from .store import Photo, PhotoStore


class ReviewSession:
    def __init__(self, store: PhotoStore, log: ReviewLog):
        self.store, self.log = store, log
        self.photos = store.photos()
        self._by_name = {p.name: p for p in self.photos}
        self.folder_filter: str | None = None   # None: all folders
        self.skipped: set[str] = set()

    # --- position ---------------------------------------------------------------
    def todo(self) -> list[Photo]:
        done = self.log.reviewed()
        return [p for p in self.photos
                if p.name not in done and p.name not in self.skipped
                and (self.folder_filter is None or p.folder == self.folder_filter)]

    def current(self) -> Photo | None:
        todo = self.todo()
        return todo[0] if todo else None

    def progress(self) -> tuple[int, int]:
        """(reviewed, total) for the photos in the folder filter."""
        scope = [p for p in self.photos
                 if self.folder_filter is None or p.folder == self.folder_filter]
        done = self.log.reviewed()
        return sum(p.name in done for p in scope), len(scope)

    # --- actions ------------------------------------------------------------------
    def confirm(self, photo: Photo) -> None:
        self.log.add(Decision.now(photo.name, photo.folder, photo.folder))

    def change(self, photo: Photo, folder: str) -> None:
        """Move the photo to the correct folder, then save the decision."""
        if folder == photo.folder:
            self.confirm(photo)
            return
        old = photo.folder
        self.store.move(photo, folder)
        self.log.add(Decision.now(photo.name, old, folder))

    def skip(self, photo: Photo) -> None:
        """Leave the photo for later (until the app starts again)."""
        self.skipped.add(photo.name)

    def undo(self) -> Decision | None:
        """Undo the latest decision. A moved photo goes back to its old folder."""
        last = self.log.pop_last()
        if last is None:
            return None
        photo = self._by_name.get(last.file_name)
        if photo is not None and last.new_folder != last.old_folder and photo.folder == last.new_folder:
            self.store.move(photo, last.old_folder)
        self.skipped.discard(last.file_name)
        return last
