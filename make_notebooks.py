"""Builds the four evaluation notebooks: each dataset with each pipeline.

    python make_notebooks.py notebooks

| Notebook                        | Dataset                          | Pipeline                   |
| lowres_base.ipynb               | Snapshot Wisconsin test (329 px) | VLM on the full photo      |
| lowres_megadetector.ipynb       | Snapshot Wisconsin test (329 px) | MegaDetector + VLM on crops |
| highres_base.ipynb              | Own photos (combinedFiltered)    | VLM on the full photo      |
| highres_megadetector.ipynb      | Own photos (combinedFiltered)    | MegaDetector + VLM on crops |

The photos of each dataset come from settings.sample_sizes (low res: all frames of the
grouped test split; high res: 50 per class, seed 0), so the two pipelines of a dataset see
the same photos.
To change a step, change it here and run this script again.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    title: str
    text: str
    default_side: int          # image px for the base pipeline
    path_names: tuple[str, ...]
    has_b0: bool
    own_photos: bool

    def notebook(self, pipeline: str) -> str:
        return f"{self.name}_{pipeline}.ipynb"


DATASETS = {
    "lowres": DatasetSpec(
        name="lowres", title="Snapshot Wisconsin grouped test split (low resolution)",
        text="""The photos are the grouped **test split** of the CNN project (`all/<CLASS>/`, 329 x 329 px).
The labels, day/night and common/uncommon come from the B0 prediction file (`baseline/`). The notebook compares
the result with B0 on the same photos.""",
        default_side=640, path_names=("images_root", "output_dir"),
        has_b0=True, own_photos=False),
    "highres": DatasetSpec(
        name="highres", title="Own full-resolution photos (high resolution)",
        text="""The photos are in `settings.own_images_root` (default: `data/combinedFiltered`),
1280 x 720 up to 4608 x 2592 px. They are not on the internet, so no pretrained model has seen
them. Folder names are matched without case (`BLANK` = `blank`); folders that are not a project
class are left out. **The labels can contain errors**: check `..._wrong.csv`.""",
        default_side=1024, path_names=("own_images_root", "output_dir"),
        has_b0=False, own_photos=True),
}

PIPELINE_TEXT = {
    "base": """**Pipeline: base model.** The VLM (default: Qwen3.5 9B in Ollama) gets **each full photo**
(resized to "Image px" on the long side) and chooses the class, "blank" included. There is no
detector and no training.""",
    "megadetector": """**Pipeline: MegaDetector + VLM.** There is no training.

```
photo ──► MegaDetector ──► no animal box ≥ threshold ──► "blank"
                      └──► animal box(es) ──► crops ──► VLM ──► species
```

1. **MegaDetector** finds animals and gives each box a confidence (0-1). Its boxes are saved in
   `results/detections/`, so a second run does not detect again.
2. If no animal box is at or above the **threshold**, the answer is **blank**, without the VLM.
3. Otherwise the VLM gets the full photo with the best box drawn on it, and enlarged crops of the
   best boxes. It chooses the species.""",
}

IMPORTS = """
import sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

%load_ext autoreload
%autoreload 2

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from vlm_eval import (classes, clients, config, confusion, detection, detector_strategy, images,
                      local_config, metrics, plots, prompting, runner, samples, scoring,
                      strategies, ui)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
"""


class NotebookBuilder:
    """Collects numbered sections, markdown cells and code cells."""

    def __init__(self) -> None:
        self.cells: list[dict] = []
        self._section = 0

    def md(self, text: str) -> None:
        self.cells.append({"cell_type": "markdown", "metadata": {},
                           "source": text.strip("\n").splitlines(keepends=True)})

    def section(self, title: str, text: str = "") -> None:
        self._section += 1
        self.md(f"## {self._section}. {title}" + (f"\n\n{text.strip()}" if text else ""))

    def code(self, text: str) -> None:
        self.cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                           "outputs": [], "source": text.strip("\n").splitlines(keepends=True)})

    def notebook(self) -> dict:
        for i, cell in enumerate(self.cells):
            cell["id"] = f"cell-{i:02d}"
        return {"cells": self.cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                            "name": "python3"},
                             "language_info": {"name": "python"}}}


def build(ds: DatasetSpec, pipeline: str) -> dict:
    md_pipe = pipeline == "megadetector"
    nb = NotebookBuilder()
    other = "base" if md_pipe else "megadetector"
    nb.md(f"""# {ds.title}: {'MegaDetector + VLM' if md_pipe else 'base model'}

{PIPELINE_TEXT[pipeline]}

**Dataset.** {ds.text}

**Photos.** `settings.sample_sizes`: low res uses every frame of the CNN grouped test split
(7,704 photos, the same test set as B0); high res uses at most 50 photos per class, selected at
random with `settings.seed`. `{ds.notebook(other)}` uses the same photos, and the last sections compare the two pipelines and all four evaluations.

Run the cells in order. If you change a value in the control panel, run the cells again from
section 2.""")
    nb.code(IMPORTS)

    # --- settings
    nb.section("Settings and control panel",
               "If a path shows `MISSING`, write the correct path in `config.yml` "
               "(copy `config.example.yml`), then restart the kernel.")
    num_ctx = "\n    num_ctx=8192,   # the full photo and up to 3 crops" if md_pipe else ""
    present = 'present_classes=settings.present_classes_only[DATASET]'
    panel = (f'ui.DetectorControls(DATASET, settings.sample_tag(DATASET), settings.model, {present})' if md_pipe else
             f'ui.BaseControls(DATASET, settings.sample_tag(DATASET), settings.model, '
             f'default_side={ds.default_side}, {present})')
    nb.code(f"""
DATASET = "{ds.name}"
settings = config.Settings(   # the paths come from config.yml
    # sample_sizes={{"lowres": None, "highres": 50}},{num_ctx}
)
for name in {list(ds.path_names)}:
    path = getattr(settings, name)
    print(f"{{name:16}} {{'OK     ' if path.exists() else 'MISSING'}} {{local_config.portable_path(path, name)}}")

controls = {panel}
controls.show()
""")

    # --- select
    nb.section("Select the photos")
    extra = ""
    if ds.own_photos:
        extra = """
print("Folders left out (not a project class):",
      samples.excluded_folders(settings.own_images_root, catalog))
damaged = samples.damaged_files(sample)
if damaged:
    print(f"{len(damaged)} photos end a few bytes early (damaged JPEG). They are used, "
          "because only the bottom edge can be missing.")"""
    nb.code(f"""
cfg = controls.current()
catalog = classes.ClassCatalog.from_json(settings.classes_json)
matrices = confusion.ConfusionMatrixFactory(catalog, metrics)

sample = samples.select_sample(DATASET, settings, catalog)
sample_by_id = sample.set_index("image_id", drop=False)
missing = samples.missing_files(sample)
print(cfg)
print(f"{{len(sample)}} photos ({{settings.sample_text(DATASET)}}), "
      f"{{int(sample['is_night'].sum())}} at night, {{len(missing)}} with missing files")
# settings.present_classes_only: limit the answers to the classes of this photo set.
answer_codes = tuple(sorted(sample["label"].unique())) if cfg.present_classes else None
if answer_codes:
    print(f"Answer list: only the {{len(answer_codes)}} classes in this photo set. This list comes "
          "from the test labels, so the scores are not a clean test.")
else:
    print("Answer list: all 15 classes")
display(sample["label"].value_counts().rename("photos").to_frame().T){extra}
""")

    # --- detector
    if md_pipe:
        nb.section("Run MegaDetector (step 1)", """This cell first asks Ollama to free the GPU, because the
GPU cannot hold both models. The cell does not detect again the images that are already in
`results/detections/<detector>.csv`, so you can stop and continue at any time.""")
        nb.code("""
try:
    clients.OllamaClient(settings.ollama_url, cfg.model, "", {}).unload()
    print("Ollama: model unloaded from the GPU.")
except Exception:
    print("Ollama is not running (no GPU memory to free).")

all_paths = sorted({p for ps in sample["paths"] for p in ps})
detector = detection.MegaDetector(cfg.detector, min_conf=0.05)
print("MegaDetector runs on:", detector.device())
cache = detection.DetectionCache(settings.detections_dir / f"{detector.name}.csv")
cache.run(detector, all_paths)
detector.release()
detections = cache.load()
""")
        nb.section("Detection threshold", """This needs no VLM. For each threshold, the table shows how
MegaDetector alone separates blank photos from animal photos:

- `animal_recall`: share of animal photos with a box at or above the threshold (these go to the VLM).
- `blank_recall` / `blank_precision`: how well "no box" finds the blank photos.
- `sent_to_vlm`: share of photos that need the VLM (time).

The threshold in the control panel is the one used for the run.""")
        nb.code("""
max_confs = sample["paths"].map(lambda ps: detection.max_animal_conf(list(ps), detections))
display(scoring.threshold_table(sample["label"], max_confs,
                                [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]).round(3))
recall_by_class = (sample.assign(found=max_confs >= cfg.threshold)
                   .query("label != 'blank'").groupby("label")["found"].mean())
print(f"Animal recall per class at threshold {cfg.threshold}:")
display(recall_by_class.round(2).sort_values().to_frame().T)
""")
        strategy = """
strategy = detector_strategy.DetectorCropStrategy(
    detections=detections, detector_name=detector.name, threshold=cfg.threshold,
    side=cfg.crop_side, enhanced=cfg.enhance, context=cfg.context, max_crops=cfg.max_crops,
    allow_blank=cfg.allow_blank, species_hints=cfg.species_hints, answer_codes=answer_codes)

def render(image_id):
    return strategy.preview(sample_by_id.loc[image_id], catalog)
"""
        look = """A row shows the photo with the animal boxes (red: at or above the threshold; yellow:
below it), then the images that the VLM gets. A row with only the photo is answered "blank" by the
detector."""
        figsize, gallery = "(18, 3.2)", "ncols=1, panel=(18, 3.2)"
    else:
        strategy = """
strategy = strategies.FrameStrategy(side=cfg.image_side, enhanced=cfg.enhance,
                                    species_hints=cfg.species_hints, answer_codes=answer_codes)

def render(image_id):
    return images.hstack(strategy.build(sample_by_id.loc[image_id], catalog).images, height=300)
"""
        look = "The images show what the VLM gets."
        figsize, gallery = "(9, 3.6)", "ncols=2, panel=(7, 3.6)"

    nb.section("Look at what the model will see", "This needs no VLM. " + look)
    nb.code(strategy + f"""
for image_id in sample["image_id"].sample(min(4, len(sample)), random_state=2):
    row = sample_by_id.loc[image_id]
    plt.figure(figsize={figsize})
    plt.imshow(render(image_id))
    plt.title(f"{{image_id}}  {{row['label']}}  {{'night' if row['is_night'] else 'day'}}")
    plt.axis("off")
    plt.show()
""")

    nb.section("Connect to Ollama" + (" (step 2)" if md_pipe else ""))
    example = ('next((r for _, r in sample.iterrows() if strategy.has_animal(r)), None)'
               if md_pipe else 'sample.iloc[0]')
    nb.code(f"""
client = clients.OllamaClient(
    base_url=settings.ollama_url,
    model=cfg.model,
    system_prompt=prompting.SYSTEM_PROMPT,
    schema=prompting.response_schema(catalog, exclude=strategy.excluded_codes(catalog)),
    num_ctx=settings.num_ctx,
    timeout_s=settings.timeout_s,
)
print("Ollama version:", client.check_ready(settings.min_ollama_version))
print("Thinking switched off:", client.supports_thinking())

run = runner.PredictionRunner(client, strategy, catalog, cfg.output_csv(settings.output_dir, strategy.name))
print("Output file:", local_config.portable_path(run.output_csv))
example = {example}
if example is not None:
    print("\\n--- Prompt ---\\n" + strategy.build(example, catalog).prompt)
""")

    nb.section("Smoke test (4 photos)", """The first answer is slow, because Ollama loads the model into
the GPU. This test does not write to the output file. After it, run `ollama ps` in PowerShell: the
PROCESSOR column must show `100% GPU`.""")
    if md_pipe:
        trial = """with_box = [r for _, r in sample.iterrows() if strategy.has_animal(r)]
trial = pd.DataFrame(with_box).sample(min(4, len(with_box)), random_state=1)
n_vlm = len(with_box)"""
    else:
        trial = """trial = sample.sample(min(4, len(sample)), random_state=1)
n_vlm = len(sample)"""
    nb.code(f"""
{trial}
trial_res = pd.DataFrame([run.classify_one(row) for _, row in trial.iterrows()])
display(trial_res[["image_id", "label", "pred_label", "confidence", "n_images", "seconds", "error"]])

speed = trial_res["seconds"].iloc[1:].mean()
if pd.notna(speed):
    print(f"About {{speed:.1f}} s per VLM photo -> about {{speed * n_vlm / 60:.0f}} min for "
          f"{{n_vlm}} photos that need the VLM")
plots.show_gallery(trial_res, render, {gallery}, title="Smoke test")
plt.show()
""")

    nb.section("Run", "The notebook saves each answer immediately. To stop, use **Interrupt**. To continue, run this cell again.")
    nb.code("""
results = run.run(sample, limit=cfg.limit)
print(f"{len(results)} photos in {run.output_csv.name}")
""")

    breakdown_text = (" The breakdown shows where the errors come from: the detector (a missed "
                      "animal) or the VLM (a wrong species).") if md_pipe else ""
    nb.section("Scores", "Invalid answers and errors count as wrong." + breakdown_text)
    bd = """
breakdown = scoring.pipeline_breakdown(results)
breakdown.to_csv(settings.output_dir / f"{stem}_breakdown.csv", index=False, float_format="%.4f")
display(breakdown.round(3))
missed = int(breakdown.loc[breakdown["case"].str.startswith("animal, detector missed"), "samples"].sum())
note = f"The blank column includes {missed} animals that the detector missed."
""" if md_pipe else "\nnote = \"\"\n"
    title = "MegaDetector + {cfg.model}" if md_pipe else "{cfg.model} (base)"
    nb.code(f"""
results = run.load_results()
results = results[results["image_id"].isin(sample["image_id"])].reset_index(drop=True)
stem = run.output_csv.stem

summary = scoring.summarize(results, catalog, metrics)
per_class = scoring.per_class(results, catalog, metrics)
matrix = matrices.create(results, unit="photos")
summary.to_csv(settings.output_dir / f"{{stem}}_summary.csv", index=False, float_format="%.4f")
per_class.to_csv(settings.output_dir / f"{{stem}}_per_class.csv", index=False, float_format="%.4f")
matrix.to_csv(settings.output_dir / f"{{stem}}_confusion.csv")
display(summary.round(4))
display(per_class.round(3))
{bd}
matrix.plot(f"{title}, {ds.name}, {{len(results)}} photos (row %)", note=note,
            save_to=settings.output_dir / f"{{stem}}_confusion.png")
plt.show()
""")

    if ds.has_b0:
        nb.section("Compare with B0 on the same photos")
        nb.code("""
vs_b0 = scoring.compare_with_b0(results, settings.predictions_dir, settings.b0_runs_glob,
                                catalog, metrics)
vs_b0.to_csv(settings.output_dir / f"{stem}_vs_b0.csv", index=False, float_format="%.4f")
display(vs_b0.round(4))
""")

    nb.section(f"Compare with the {other} pipeline (same photos)", f"""This uses the saved runs of
`{ds.notebook(other)}` with the same model. The table scores all runs on the photos that every run has.""")
    nb.code(f"""
other_runs = runner.result_files(settings.output_dir, cfg.other_prefix)
if not other_runs:
    print("No {other} run on these photos yet. Run {ds.notebook(other)}, then run this cell again.")
else:
    runs = {{"{pipeline} (this notebook)": results}}
    runs.update({{p.stem: runner.load_results(p) for p in other_runs}})
    overall, f1 = scoring.compare_runs(runs, catalog, metrics)
    overall.to_csv(settings.output_dir / f"{{stem}}_vs_pipeline.csv", index=False, float_format="%.4f")
    f1.to_csv(settings.output_dir / f"{{stem}}_vs_pipeline_per_class.csv", float_format="%.4f")
    display(overall.round(4))
    print("F1 per class:")
    display(f1.round(3))
""")

    nb.section("Look at the mistakes", "Every wrong answer goes to `..._wrong.csv` with its image file, "
               "so you can check by eye if the label or the model is wrong.")
    nb.code(f"""
wrong = results[results["pred_label"] != results["label"]]
print(f"{{len(wrong)}} wrong of {{len(results)}}")

review = wrong.merge(sample[["image_id", "paths"]], on="image_id")
root = samples.dataset_root(DATASET, settings)   # file names relative to the photo folder
review = review.assign(files=review["paths"].map(
    lambda ps: " | ".join(Path(p).relative_to(root).as_posix() for p in ps)))[
    ["image_id", "label", "pred_label", "confidence", "decided_by", "raw_response", "files"]]
review.to_csv(settings.output_dir / f"{{stem}}_wrong.csv", index=False)
print(f"List for review: {{stem}}_wrong.csv")

display(wrong.groupby(["decided_by", "label", "pred_label"]).size()
        .sort_values(ascending=False).head(12).rename("count").to_frame())
if len(wrong):
    plots.show_gallery(wrong.sample(min(8, len(wrong)), random_state=0), render, {gallery},
                       title="Wrong answers")
    plt.show()
""")

    nb.section("Compare all four evaluations", "One row per saved run of each dataset and pipeline, "
               "with this model and the photos of settings.sample_sizes.")
    nb.code("""
prefixes = ui.evaluation_prefixes(samples.DATASETS, cfg.model, settings.sample_tag)
display(scoring.summary_table(settings.output_dir, prefixes).round(3))
""")
    return nb.notebook()


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks")
    out.mkdir(exist_ok=True)
    for ds in DATASETS.values():
        for pipeline in ("base", "megadetector"):
            path = out / ds.notebook(pipeline)
            path.write_text(json.dumps(build(ds, pipeline), indent=1), encoding="utf-8")
            print("wrote", path)


if __name__ == "__main__":
    main()
