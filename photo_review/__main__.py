"""Start the review window.

    python -m photo_review                      # the default high-resolution folder
    python -m photo_review "D:\\other\\folder"   # another folder with class sub-folders

The decisions are saved in review_log.csv in the photo folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

from .app import ReviewApp
from .log import ReviewLog
from .session import ReviewSession
from .store import PhotoStore

DEFAULT_ROOT = Path.home() / "OneDrive - UWSP" / "snapshot_wisconsin" / "combinedFiltered"
LOG_NAME = "review_log.csv"


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ROOT
    store = PhotoStore(root)
    session = ReviewSession(store, ReviewLog(root / LOG_NAME))
    ReviewApp(session).run()


if __name__ == "__main__":
    main()
