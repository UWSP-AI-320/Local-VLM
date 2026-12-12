"""Record the software versions of a run, so that another person can repeat it.

    python -m vlm_eval.provenance            # writes results/environment.json

The record holds: Python and package versions, the Ollama server version and the
digest of each model, the git commit of this repository,
and the evaluation settings. scripts/run_notebooks.py writes it after each run.
Each part is optional: if Ollama does not run, or git is not installed, that
part is "unknown" and the other parts are still written.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from importlib import metadata
from pathlib import Path

import requests

from .config import PROJECT_ROOT, Settings
from .local_config import portable_path

UNKNOWN = "unknown"
PACKAGES = ("requests", "pillow", "numpy", "pandas", "scikit-learn", "matplotlib",
            "megadetector", "torch", "torchvision", "nbclient", "nbformat", "pyyaml", "ipywidgets")


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str]:
    """The installed version of each package, or "not installed"."""
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def git_commit(repo: Path) -> str:
    """The commit hash of a git repository, with "-dirty" if it has changes."""
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        dirty = _git(repo, "status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.CalledProcessError):
        return UNKNOWN
    return commit + ("-dirty" if dirty else "")


def ollama_info(base_url: str, timeout_s: float = 5.0) -> dict:
    """The Ollama version and the digest of each installed model."""
    base_url = base_url.rstrip("/")
    try:
        version = requests.get(f"{base_url}/api/version", timeout=timeout_s).json()["version"]
        models = requests.get(f"{base_url}/api/tags", timeout=timeout_s).json().get("models", [])
    except (requests.RequestException, ValueError, KeyError):
        return {"version": UNKNOWN, "models": {}}
    return {"version": version, "models": {m["name"]: m.get("digest", UNKNOWN) for m in models}}


def collect(settings: Settings) -> dict:
    """All provenance values as one dictionary."""
    return {
        "written": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "ollama": ollama_info(settings.ollama_url),
        "git_commit": git_commit(PROJECT_ROOT),
        "settings": {k: portable_path(v, k) if isinstance(v, Path) else str(v)
                     for k, v in asdict(settings).items()},
    }


def write(settings: Settings | None = None, path: Path | None = None) -> Path:
    """Write the provenance record as JSON and return its path."""
    settings = settings or Settings()
    path = path or settings.output_dir / "environment.json"
    path.write_text(json.dumps(collect(settings), indent=2) + "\n", encoding="utf-8")
    return path


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


if __name__ == "__main__":
    print(f"Wrote {write()}")
