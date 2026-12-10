"""The review window (tkinter, in the Python standard library).

Keys:
    Enter or C   confirm: the photo is in the correct folder
    N            needs change: then press the key of the correct folder (Esc: cancel)
    S            skip the photo for now
    U or Ctrl+Z  undo the latest decision (a moved photo goes back)
"""

from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, simpledialog

from PIL import Image, ImageOps, ImageTk

from .log import CHANGED, CONFIRMED
from .session import ReviewSession
from .store import Photo

CHOICE_KEYS = "1234567890abdefghijklmopqrtvwxyz"
ALL_FOLDERS = "All folders"
GREEN, RED, GRAY = "#2e7d32", "#c62828", "#555555"
FONT, BIG = ("Segoe UI", 11), ("Segoe UI", 14, "bold")


def load_fitted(path: Path, width: int, height: int) -> Image.Image:
    """Open a photo quickly (JPEG draft mode) and fit it in width x height."""
    with Image.open(path) as img:
        img.draft("RGB", (width, height))
        img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((max(width, 1), max(height, 1)), Image.Resampling.LANCZOS)
    return img


class ReviewApp:
    def __init__(self, session: ReviewSession):
        self.session = session
        self.photo: Photo | None = None
        self._tk_image = None
        self._choosing = False
        self._resize_job = None

        self.root = tk.Tk()
        self.root.title(f"Photo review: {session.store.root}")
        self.root.geometry("1400x950")
        self._build()
        self.root.bind("<Key>", self._on_key)
        self.root.bind("<Control-z>", lambda e: self.undo())
        self.canvas.bind("<Configure>", self._on_resize)
        self.show_next()

    # --- layout ---------------------------------------------------------------------
    def _build(self) -> None:
        top = tk.Frame(self.root, padx=8, pady=6)
        top.pack(fill="x")
        tk.Label(top, text="Folder:", font=FONT).pack(side="left")
        self.filter_var = tk.StringVar(value=ALL_FOLDERS)
        options = [ALL_FOLDERS, *self.session.store.folders()]
        menu = tk.OptionMenu(top, self.filter_var, *options, command=self._on_filter)
        menu.config(font=FONT)
        menu.pack(side="left", padx=6)
        self.progress = tk.Label(top, font=FONT)
        self.progress.pack(side="right")

        self.info = tk.Label(self.root, font=BIG, pady=4)
        self.info.pack(fill="x")
        self.canvas = tk.Canvas(self.root, bg="black", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        self.actions = tk.Frame(self.root, pady=8)
        self.actions.pack(fill="x")
        buttons = [("Confirm  [Enter / C]", GREEN, self.confirm),
                   ("Needs change  [N]", RED, self.start_change),
                   ("Skip  [S]", GRAY, self.skip),
                   ("Undo  [U / Ctrl+Z]", GRAY, self.undo)]
        for text, colour, command in buttons:
            tk.Button(self.actions, text=text, bg=colour, fg="white", font=BIG, width=20,
                      command=command).pack(side="left", expand=True, padx=6)

        self.choices = tk.Frame(self.root, pady=8)   # shown after "Needs change"

    def _build_choices(self) -> None:
        for child in self.choices.winfo_children():
            child.destroy()
        tk.Label(self.choices, text="Move to the correct folder:", font=BIG).pack(anchor="w", padx=8)
        grid = tk.Frame(self.choices)
        grid.pack(fill="x", padx=8, pady=4)
        self._choice_keys = {}
        for i, folder in enumerate(self.session.store.folders()):
            key = CHOICE_KEYS[i] if i < len(CHOICE_KEYS) else ""
            if key:
                self._choice_keys[key] = folder
            current = self.photo is not None and folder == self.photo.folder
            button = tk.Button(grid, text=f"[{key}]  {folder}" if key else folder, font=FONT,
                               width=28, anchor="w", command=lambda f=folder: self.change(f),
                               state="disabled" if current else "normal")
            button.grid(row=i // 4, column=i % 4, padx=4, pady=3, sticky="w")
        bottom = tk.Frame(self.choices)
        bottom.pack(fill="x", padx=8)
        tk.Button(bottom, text="New folder...", font=FONT, command=self._new_folder).pack(side="left")
        tk.Button(bottom, text="Cancel  [Esc]", font=FONT, command=self.cancel_change).pack(side="left", padx=8)

    # --- display ----------------------------------------------------------------------
    def show_next(self) -> None:
        self.photo = self.session.current()
        self._update_progress()
        if self.photo is None:
            self.canvas.delete("all")
            self._tk_image = None
            self.info.config(text="All photos in this selection are reviewed.", fg=GREEN)
            return
        self.info.config(text=f"Folder: {self.photo.folder}     File: {self.photo.name}", fg="black")
        self._draw()

    def _draw(self) -> None:
        if self.photo is None:
            return
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if width < 10 or height < 10:
            self.root.after(50, self._draw)
            return
        try:
            img = load_fitted(self.photo.path, width, height)
        except Exception as exc:  # a damaged file must not stop the review
            self.canvas.delete("all")
            self.canvas.create_text(width // 2, height // 2, fill="white", font=BIG,
                                    text=f"Cannot open the photo:\n{exc}")
            return
        self._tk_image = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(width // 2, height // 2, image=self._tk_image)

    def _update_progress(self) -> None:
        done, total = self.session.progress()
        counts = self.session.log.counts()
        self.progress.config(text=f"{done} of {total} reviewed     confirmed: {counts[CONFIRMED]}"
                                  f"     changed: {counts[CHANGED]}")

    def _on_resize(self, _event) -> None:
        if self._resize_job:
            self.root.after_cancel(self._resize_job)
        self._resize_job = self.root.after(150, self._draw)

    def _on_filter(self, value: str) -> None:
        self.session.folder_filter = None if value == ALL_FOLDERS else value
        self.cancel_change()
        self.show_next()

    # --- actions ----------------------------------------------------------------------
    def confirm(self) -> None:
        if self.photo is not None and not self._choosing:
            self.session.confirm(self.photo)
            self.show_next()

    def start_change(self) -> None:
        if self.photo is None or self._choosing:
            return
        self._choosing = True
        self._build_choices()
        self.actions.pack_forget()
        self.choices.pack(fill="x")

    def cancel_change(self) -> None:
        self._choosing = False
        self.choices.pack_forget()
        self.actions.pack(fill="x")

    def change(self, folder: str) -> None:
        if self.photo is None:
            return
        try:
            self.session.change(self.photo, folder)
        except OSError as exc:
            messagebox.showerror("Cannot move the photo", str(exc))
            return
        self.cancel_change()
        self.show_next()

    def _new_folder(self) -> None:
        name = simpledialog.askstring("New folder", "Name of the new class folder:", parent=self.root)
        name = (name or "").strip().upper()
        if not name or any(c in name for c in '\\/:*?"<>|'):
            return
        self.change(name)

    def skip(self) -> None:
        if self.photo is not None and not self._choosing:
            self.session.skip(self.photo)
            self.show_next()

    def undo(self) -> None:
        if self._choosing:
            return
        try:
            last = self.session.undo()
        except OSError as exc:
            messagebox.showerror("Cannot undo", str(exc))
            return
        if last is None:
            return
        if self.session.folder_filter not in (None, last.old_folder):
            self.filter_var.set(ALL_FOLDERS)
            self.session.folder_filter = None
        self.show_next()

    def _on_key(self, event) -> None:
        key = (event.char or "").lower()
        if self._choosing:
            if event.keysym == "Escape":
                self.cancel_change()
            elif key in self._choice_keys:
                self.change(self._choice_keys[key])
            return
        if event.keysym == "Return" or key == "c":
            self.confirm()
        elif key == "n":
            self.start_change()
        elif key == "s":
            self.skip()
        elif key == "u":
            self.undo()

    def run(self) -> None:
        self.root.mainloop()
