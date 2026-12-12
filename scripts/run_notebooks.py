"""Run the four evaluation notebooks without a browser, then write the comparison.

Usage (PowerShell, in the project folder, with the virtual environment active):
    python scripts\\run_notebooks.py                    # all four notebooks
    python scripts\\run_notebooks.py highres_base       # only these notebooks

Each notebook runs with its default control-panel values and settings.sample_sizes
photos per class. The executed copies go to notebooks/executed/, so the
notebooks themselves do not change. The progress goes to
notebooks/executed/run_log.txt. A failed notebook does not stop the others.
At the end, scripts/compare_evaluations.py writes the comparison tables, and
vlm_eval.provenance writes the software versions to results/environment.json.
Ollama must run, and the computer must not sleep.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

import compare_evaluations

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vlm_eval import provenance, samples, ui  # noqa: E402

NOTEBOOKS = ROOT / "notebooks"
OUT = NOTEBOOKS / "executed"
LOG = OUT / "run_log.txt"

# The base runs come first: they need no detector.
RUNS = [f"{dataset}_{pipeline}" for pipeline in ui.PIPELINES for dataset in samples.DATASETS]


def log(message: str) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S}  {message}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def run(name: str) -> bool:
    nb = nbformat.read(NOTEBOOKS / f"{name}.ipynb", as_version=4)
    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOKS)}})
    start = time.time()
    ok = True
    try:
        client.execute()
    except Exception as exc:  # keep the partly executed copy for the error message
        ok = False
        log(f"{name}: FAILED: {type(exc).__name__}: {str(exc).strip().splitlines()[-1][:300]}")
    nbformat.write(nb, OUT / f"{name}.ipynb")
    log(f"{name}: {'done' if ok else 'stopped'} after {(time.time() - start) / 60:.1f} min "
        f"-> notebooks/executed/{name}.ipynb")
    return ok


def main() -> None:
    OUT.mkdir(exist_ok=True)
    names = sys.argv[1:] or RUNS
    log(f"start: {', '.join(names)}")
    unknown = [n for n in names if n not in RUNS]
    if unknown:
        raise SystemExit(f"Unknown notebook: {', '.join(unknown)}. Use: {', '.join(RUNS)}")
    results = {name: run(name) for name in names}
    log("finished: " + ", ".join(f"{n} {'ok' if ok else 'FAILED'}" for n, ok in results.items()))
    compare_evaluations.main()
    log(f"software versions -> {provenance.write().relative_to(ROOT).as_posix()}")


if __name__ == "__main__":
    main()
