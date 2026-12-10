"""The saved review decisions: one CSV row per reviewed photo.

The log is keyed by file name (unique in the dataset), so it stays correct when
a photo moves to another folder. A new decision for a photo replaces the old one.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

CONFIRMED = "confirmed"
CHANGED = "changed"


@dataclass(frozen=True)
class Decision:
    file_name: str
    old_folder: str
    new_folder: str        # the same as old_folder when confirmed
    decision: str          # CONFIRMED or CHANGED
    timestamp: str

    @classmethod
    def now(cls, file_name: str, old_folder: str, new_folder: str) -> "Decision":
        kind = CONFIRMED if old_folder == new_folder else CHANGED
        return cls(file_name, old_folder, new_folder, kind,
                   datetime.now().isoformat(timespec="seconds"))


COLUMNS = [f.name for f in fields(Decision)]


class ReviewLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._decisions: list[Decision] = self._read()

    def _read(self) -> list[Decision]:
        if not self.path.is_file():
            return []
        with self.path.open(newline="", encoding="utf-8") as fh:
            return [Decision(**row) for row in csv.DictReader(fh)]

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(asdict(d) for d in self._decisions)
        tmp.replace(self.path)

    def reviewed(self) -> set[str]:
        return {d.file_name for d in self._decisions}

    def add(self, decision: Decision) -> None:
        self._decisions = [d for d in self._decisions if d.file_name != decision.file_name]
        self._decisions.append(decision)
        self._write()

    def pop_last(self) -> Decision | None:
        """Remove and return the latest decision (for undo)."""
        if not self._decisions:
            return None
        last = self._decisions.pop()
        self._write()
        return last

    def counts(self) -> dict[str, int]:
        return {kind: sum(d.decision == kind for d in self._decisions)
                for kind in (CONFIRMED, CHANGED)}
