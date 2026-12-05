"""Builds the notebooks from shared cells: the three MegaDetector notebooks (one per
photo source) and vlm_own_photos_direct.ipynb (the own photos without a detector)."""
import json, sys
from pathlib import Path

PIPELINE = """```
frames of a sample ──► MegaDetector ──► no animal box ≥ threshold ──► "blank"
                                   └──► animal box(es) ──► crops ──► VLM ──► species
```

1. **MegaDetector** finds animals in each frame and gives each box a confidence (0-1). It does
   not know the species. It runs once, and its boxes are saved in `results/detections/`, so you
   can change the threshold later without running it again. All three MegaDetector notebooks
   share this cache.
2. If no animal box is at or above the **threshold**, the answer is **blank**, without the VLM.
3. Otherwise the **VLM** (default: Qwen3.5 9B in Ollama) gets the full photo with the best box
   drawn on it, and enlarged crops of the best boxes. It chooses the species."""

KINDS = {
    "validation": dict(
        file="vlm_md_validation.ipynb",
        title="MegaDetector + VLM: Snapshot Wisconsin validation split",
        purpose="""**Use this notebook to tune.** Compare the threshold and the VLM settings here.
Then run the best settings once in `vlm_md_test.ipynb`. Do not tune on the test images.

**Image sources** (control panel):

- *Balanced*: N capture events per class; every class counts the same (macro-F1).
- *Representative*: about N capture events with the **class balance of the full dataset**
  (46% deer, 32% blank, ...), but at least "Min per class" of each class. Accuracy on this
  sample is close to what you would get on new camera data. N is at most 500, because the CNN
  pipeline capped deer at 5,000 images.

The unit is the **capture event** (all frames of one camera trigger) by default, because the
dataset label belongs to the capture event.""",
        sources="VALIDATION_SOURCES", data="snapshot", b0=False, humans=False, threshold_note=False),
    "test": dict(
        file="vlm_md_test.ipynb",
        title="MegaDetector + VLM: Snapshot Wisconsin grouped test split",
        purpose="""**Use this notebook for the final results**, with the settings that you selected in
`vlm_md_validation.ipynb`. Run each test source once.

**Image sources** (control panel):

- *Audit photos*: the 330 photos of the team label audit. With the *Single photo* unit, the
  notebook compares the answers with the team labels.
- *Balanced*: N capture events per class.
- *Representative*: about N capture events with the class balance of the full dataset, but at
  least "Min per class" of each class (N is at most 500).
- *Full grouped test split*: all 7,704 test photos.

The notebook compares the result with B0 on the same samples.""",
        sources="TEST_SOURCES", data="snapshot", b0=True, humans=True, threshold_note=True),
    "own": dict(
        file="vlm_md_own_photos.ipynb",
        title="MegaDetector + VLM: own full-resolution photos",
        purpose="""**A zero-shot test on new photos.** The photos in `settings.own_images_root`
(`snapshot_wisconsin/combinedFiltered`) are not on the internet, so no pretrained model has seen
them. They are full resolution (1280 x 720 up to 4608 x 2592), not 329 x 329.

- Each photo is one sample (there are no capture events).
- Folder names are matched without case (`BLANK` = `blank`). Folders that are not one of the
  15 project classes are left out; the notebook lists them.
- **The labels can contain errors.** Section "Look at the mistakes" writes every wrong answer
  with its file to `..._wrong.csv`, so you can check if the label or the model is wrong.
- There is no B0 result for these photos.

Use the threshold and the settings that you selected on the validation split.

**Image sources** (control panel): *Balanced* (N photos per class, default 100: a class with
fewer photos keeps all of them), or *All photos*.

**Answer list** (control panel): "only the classes in this photo set" gives the VLM only the
classes that occur in these photos, like a species list of a camera site. Without it, the VLM
can also answer classes that do not occur here (for example bobcat or snowshoe hare). Compare
both: the output file names end with `_site` when the option is on.

`vlm_own_photos_direct.ipynb` runs the same photos without MegaDetector.""",
        sources="OWN_SOURCES", data="own", b0=False, humans=False, threshold_note=True),
}


def build(kind: str) -> dict:
    k = KINDS[kind]
    cells, n = [], [0]

    def md(s):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})

    def section(title, text=""):
        n[0] += 1
        md(f"## {n[0]}. {title}" + (f"\n\n{text.strip()}" if text else ""))

    fill = {}

    def code(s):
        for key, value in fill.items():
            s = s.replace("{" + key + "}", value)
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": s.strip("\n").splitlines(keepends=True)})

    md(f"# {k['title']}\n\nA two-step pipeline. There is **no training**.\n\n{PIPELINE}\n\n{k['purpose']}\n\n"
       "Run the cells in order. If you change a value in the control panel, run the cells again "
       "from section 2.")
    code("""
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

from vlm_eval import (classes, clients, config, confusion, detection, detector_strategy, plots,
                      prompting, runner, samples, scoring, ui)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
""")
    path_names = '["own_images_root", "output_dir"]' if k["data"] == "own" else '["cnn_repo", "images_root", "output_dir"]'
    section("Settings and control panel",
            "If a path shows `MISSING`, remove the `#` in front of that line and write the correct path.")
    code(f"""
settings = config.Settings(
    # cnn_repo=Path(r"C:\\Users\\naedr\\git\\snapshot-wisconsin-cnn"),
    # images_root=Path(r"C:\\Users\\naedr\\OneDrive - UWSP\\snapshot_wisconsin\\all"),
    # own_images_root=Path(r"C:\\Users\\naedr\\OneDrive - UWSP\\snapshot_wisconsin\\combinedFiltered"),
    num_ctx=8192,   # the full photo and up to 3 crops
)
for name in {path_names}:
    path = getattr(settings, name)
    print(f"{{name:16}} {{'OK     ' if path.exists() else 'MISSING'}} {{path}}")

controls = ui.DetectorControls(settings.model, ui.{k['sources']})
controls.show()
""")

    # ---- select
    if kind == "validation":
        section("Select the images", "The first time, the notebook makes a list of all image files of "
                "the 15 class folders (`results/cache/class_index.csv`). This can take a minute or two.")
        selector = """class_index = lambda: samples.load_class_index(settings.images_root, catalog, settings.class_index_cache)
selector = samples.SampleSelector(
    val_meta=lambda: samples.load_split_metadata(
        settings.grouped_split, "val", settings.images_root, catalog, settings.class_index_cache),
    real_shares=lambda: samples.class_shares(class_index()),
)"""
    elif kind == "test":
        section("Select the images", "For the representative source, the first run makes a list of all "
                "image files of the 15 class folders (`results/cache/class_index.csv`).")
        selector = """class_index = lambda: samples.load_class_index(settings.images_root, catalog, settings.class_index_cache)
selector = samples.SampleSelector(
    test_meta=lambda: samples.load_test_metadata(
        settings.predictions_dir / settings.metadata_run, settings.images_root),
    audit_template_csv=settings.audit_dir / "audit_template.csv",
    real_shares=lambda: samples.class_shares(class_index()),
)"""
    else:
        section("Select the photos")
        selector = """selector = samples.SampleSelector(
    own_meta=lambda: samples.load_folder_metadata(settings.own_images_root, catalog))
print("Folders left out (not a project class):",
      samples.excluded_folders(settings.own_images_root, catalog))"""
    damaged = ("""
damaged = samples.damaged_files(sample)
if damaged:
    print(f"{len(damaged)} photos end a few bytes early (damaged JPEG). They are used, "
          "because only the bottom edge can be missing:")
    for path in damaged:
        print("  ", Path(path).relative_to(settings.own_images_root))""" if kind == "own" else "")
    to_unit = ("sample = frames   # each photo is one sample" if kind == "own" else
               "sample = samples.to_captures(frames, settings.images_root) if cfg.unit == \"capture\" else frames")
    balance = "" if kind == "own" else """
if cfg.source.endswith("representative"):
    balance = pd.DataFrame({"full dataset %": samples.class_shares(class_index()) * 100,
                            "this sample %": sample["label"].value_counts(normalize=True) * 100})
    display(balance.round(1).T)"""
    code(f"""
cfg = controls.current()
catalog = classes.ClassCatalog.from_json(settings.classes_json)
metrics = scoring.load_shared_metrics(settings.metrics_module)
matrices = confusion.ConfusionMatrixFactory(catalog, metrics)

{selector}
frames = selector.select(cfg.source, per_class=cfg.per_class, total=cfg.total,
                         min_per_class=cfg.min_per_class)
{to_unit}
sample = samples.fill_is_night(sample)
sample_by_id = sample.set_index("image_id", drop=False)
all_paths = sorted({{p for ps in sample["paths"] for p in ps}})
missing = samples.missing_files(sample)

print(cfg)
print(f"{{len(sample)}} samples ({{cfg.unit}}), {{len(all_paths)}} image files, "
      f"{{int(sample['is_night'].sum())}} at night, {{len(missing)}} with missing files")
display(sample["label"].value_counts().rename("samples").to_frame().T){balance}{damaged}
""")

    # ---- detector
    section("Run MegaDetector (step 1)", """This cell first asks Ollama to free the GPU, because the
GPU cannot hold both models. Images that are already in `results/detections/<detector>.csv` are
skipped, so you can stop and continue at any time.

On a GPU, MegaDetector takes well under a second per image (large photos take longer to load).
On the CPU it takes a few seconds per image. The first run downloads the model weights.""")
    code("""
try:
    clients.OllamaClient(settings.ollama_url, cfg.model, "", {}).unload()
    print("Ollama: model unloaded from the GPU.")
except Exception:
    print("Ollama is not running (no GPU memory to free).")

detector = detection.MegaDetector(cfg.detector, min_conf=0.05)
print("MegaDetector runs on:", detector.device())
cache = detection.DetectionCache(settings.detections_dir / f"{detector.name}.csv")
cache.run(detector, all_paths)
detector.release()
detections = cache.load()
""")

    note = ("\n\nSelect the threshold in `vlm_md_validation.ipynb`, not here. This table only shows how "
            "the detector behaves on these images.") if k["threshold_note"] else (
            "\n\nSelect a threshold from this table, set it in the control panel, and run the cells "
            "again from section 2. MegaDetector does not run again.")
    section("Detection threshold", """This needs no VLM. For each threshold, the table shows how
MegaDetector alone separates blank samples from animal samples:

- `animal_recall`: share of animal samples with a box at or above the threshold (these go to the VLM).
  An animal sample below the threshold becomes a wrong "blank".
- `blank_recall` / `blank_precision`: how well "no box" finds the blank samples.
- `sent_to_vlm`: share of samples that need the VLM (time).""" + note)
    code("""
max_confs = sample["paths"].map(lambda ps: detection.max_animal_conf(list(ps), detections))
thresholds = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
display(scoring.threshold_table(sample["label"], max_confs, thresholds).round(3))

recall_by_class = (sample.assign(found=max_confs >= cfg.threshold)
                   .query("label != 'blank'").groupby("label")["found"].mean())
print(f"Animal recall per class at threshold {cfg.threshold}:")
display(recall_by_class.round(2).sort_values().to_frame().T)
""")

    site = ('site_codes = tuple(sorted(sample["label"].unique())) if cfg.site_list else None\n'
            'print("Answer list:", site_codes or "all 15 classes")\n' if kind == "own" else "")
    site_arg = ",\n    answer_codes=site_codes" if kind == "own" else ""
    present = ", present_only=True" if kind == "own" else ""
    fill.update(site=site, site_arg=site_arg, present=present)
    section("Look at what the model will see", """This needs no VLM. Each row shows the frames with the
animal boxes (red: at or above the threshold; yellow: below it), then the images that the VLM gets.
A row with only frames is answered "blank" by the detector.""")
    code("""
{site}strategy = detector_strategy.DetectorCropStrategy(
    detections=detections, detector_name=detector.name, threshold=cfg.threshold,
    side=cfg.crop_side, enhanced=cfg.enhance, context=cfg.context, max_crops=cfg.max_crops,
    allow_blank=cfg.allow_blank, species_hints=cfg.species_hints{site_arg})

def render(image_id):
    return strategy.preview(sample_by_id.loc[image_id], catalog)

for image_id in sample["image_id"].sample(min(4, len(sample)), random_state=2):
    row = sample_by_id.loc[image_id]
    plt.figure(figsize=(18, 3.2))
    plt.imshow(render(image_id))
    plt.title(f"{image_id}  {row['label']}  {'night' if row['is_night'] else 'day'}")
    plt.axis("off")
    plt.show()
""")

    section("Connect to Ollama (step 2)")
    code("""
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
print("Output file:", run.output_csv)

example = next((r for _, r in sample.iterrows() if strategy.has_animal(r)), None)
if example is not None:
    print("\\n--- Prompt for a sample with a detection ---\\n" + strategy.build(example, catalog).prompt)
""")

    section("Smoke test (4 samples with a detection)", """The first answer is slow, because Ollama loads
the model into the GPU. This test does not write to the output file. After it, run `ollama ps`
in PowerShell: the PROCESSOR column must show `100% GPU`.""")
    code("""
with_box = [r for _, r in sample.iterrows() if strategy.has_animal(r)]
trial = pd.DataFrame(with_box).sample(min(4, len(with_box)), random_state=1)
trial_res = pd.DataFrame([run.classify_one(row) for _, row in trial.iterrows()])
display(trial_res[["image_id", "label", "pred_label", "confidence", "n_images", "seconds", "error"]])

speed = trial_res["seconds"].iloc[1:].mean()
if pd.notna(speed):
    n_vlm = len(with_box)
    print(f"About {speed:.1f} s per VLM sample -> about {speed * n_vlm / 60:.0f} min for the "
          f"{n_vlm} samples with a box (the other {len(sample) - n_vlm} need no VLM)")
plots.show_gallery(trial_res, render, ncols=1, panel=(18, 3.2), title="Smoke test")
plt.show()
""")

    section("Run", "Each answer is saved at once. To stop, use **Interrupt**. To continue, run this cell again.")
    code("""
results = run.run(sample, limit=cfg.limit)
print(f"{len(results)} samples in {run.output_csv.name}")
""")

    section("Scores", """Invalid answers and errors count as wrong. The breakdown shows where the errors
come from: the detector (a missed animal) or the VLM (a wrong species).""")
    code("""
results = run.load_results()
results = results[results["image_id"].isin(sample["image_id"])].reset_index(drop=True)
stem = run.output_csv.stem

summary = scoring.summarize(results, catalog, metrics)
per_class = scoring.per_class(results, catalog, metrics)
matrix = matrices.create(results, unit="capture events" if cfg.unit == "capture" else "photos"{present})
breakdown = scoring.pipeline_breakdown(results)

summary.to_csv(settings.output_dir / f"{stem}_summary.csv", index=False, float_format="%.4f")
per_class.to_csv(settings.output_dir / f"{stem}_per_class.csv", index=False, float_format="%.4f")
matrix.to_csv(settings.output_dir / f"{stem}_confusion.csv")
breakdown.to_csv(settings.output_dir / f"{stem}_breakdown.csv", index=False, float_format="%.4f")

display(summary.round(4))
display(breakdown.round(3))
display(per_class.round(3))
missed = int(breakdown.loc[breakdown["case"].str.startswith("animal, detector missed"), "samples"].sum())
matrix.plot(f"MegaDetector + {cfg.model} confusion matrix, {len(results)} {matrix.unit} (row %)",
            note=f"The blank column includes {missed} animals that the detector missed.",
            save_to=settings.output_dir / f"{stem}_confusion.png")
plt.show()
""")

    if k["b0"]:
        section("Compare with B0 on the same samples", """For the capture unit, B0 gets one answer per
capture event: the class with the largest sum of its top-3 probabilities over the frames.""")
        code("""
vs_b0 = scoring.compare_with_b0(results, settings.predictions_dir, settings.b0_runs_glob,
                                catalog, metrics, unit=cfg.unit)
vs_b0.to_csv(settings.output_dir / f"{stem}_vs_b0.csv", index=False, float_format="%.4f")
display(vs_b0.round(4))
""")
    if k["humans"]:
        section("Compare with the team's audit labels", "This needs the audit photos, the *Single photo* "
                "unit, and filled-in `results/audit/audit_<name>.csv` files in the CNN repository.")
        code("""
humans = scoring.load_human_labels(settings.audit_dir)
use = cfg.source == "audit" and cfg.unit == "frame"
vs_humans = scoring.compare_with_humans(results, humans) if use else pd.DataFrame()
if vs_humans.empty:
    print("Skipped: needs the audit photos, the single-photo unit and filled-in audit labels.")
else:
    vs_humans.to_csv(settings.output_dir / f"{stem}_vs_humans.csv", index=False, float_format="%.4f")
    display(vs_humans.round(3))
""")

    section("Look at the mistakes", "Every wrong answer goes to `..._wrong.csv` with its image files, "
            "so you can check by eye if the label or the model is wrong.")
    code("""
wrong = results[results["pred_label"] != results["label"]]
print(f"{len(wrong)} wrong of {len(results)}")

review = wrong.merge(sample[["image_id", "paths"]], on="image_id")
review = review.assign(files=review["paths"].map(" | ".join))[
    ["image_id", "label", "pred_label", "confidence", "decided_by", "raw_response", "files"]]
review.to_csv(settings.output_dir / f"{stem}_wrong.csv", index=False)
print(f"List for review: {stem}_wrong.csv")

display(wrong.groupby(["decided_by", "label", "pred_label"]).size()
        .sort_values(ascending=False).head(12).rename("count").to_frame())
plots.show_gallery(wrong.sample(min(8, len(wrong)), random_state=0), render, ncols=1,
                   panel=(18, 3.2), title="Wrong answers")
plt.show()
""")

    section("Compare all runs", "One row per saved run of all notebooks.")
    code("""
rows = []
for path in sorted(settings.output_dir.glob("vlm_*_summary.csv")):
    s = pd.read_csv(path).set_index("metric")["value"]
    rows.append({"run": path.stem.removesuffix("_summary"), **s.to_dict()})
display(pd.DataFrame(rows).round(3))
""")

    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    return nb


DIRECT_FILE = "vlm_own_photos_direct.ipynb"


def build_direct() -> dict:
    """The own photos without MegaDetector: the VLM gets each full photo."""
    cells, n = [], [0]

    def md(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})

    def section(title, text=""):
        n[0] += 1
        md(f"## {n[0]}. {title}" + (f"\n\n{text.strip()}" if text else ""))

    def code(text):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                      "source": text.strip("\n").splitlines(keepends=True)})

    md("""# VLM without a detector: own full-resolution photos

The VLM (default: Qwen3.5 9B in Ollama) gets **each full photo** (resized to "Image px" on the
long side) and chooses the class, "blank" included. There is no MegaDetector and no training.

This is the comparison run for `vlm_md_own_photos.ipynb`: it uses the same photos (the same
selection with the same seed), and section 8 compares both runs on exactly the same photos.

- *Balanced* (default 100 per class; a class with fewer photos keeps all of them) or *All photos*.
- **Answer list**: "only the classes in this photo set" gives the VLM only the classes that occur
  in these photos, like a species list of a camera site. Compare both settings.
- The labels can contain errors: the mistakes section writes every wrong answer with its file
  to `..._wrong.csv`.

Run the cells in order. If you change a value in the control panel, run the cells again from section 2.""")
    code("""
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

from vlm_eval import (classes, clients, config, confusion, images, plots, prompting, runner,
                      samples, scoring, strategies, ui)

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
""")
    section("Settings and control panel",
            "If a path shows `MISSING`, remove the `#` in front of that line and write the correct path.")
    code("""
settings = config.Settings(
    # own_images_root=Path(r"C:\\Users\\naedr\\OneDrive - UWSP\\snapshot_wisconsin\\combinedFiltered"),
)
for name in ["own_images_root", "output_dir"]:
    path = getattr(settings, name)
    print(f"{name:16} {'OK     ' if path.exists() else 'MISSING'} {path}")

controls = ui.DirectControls(settings.model)
controls.show()
""")
    section("Select the photos")
    code("""
cfg = controls.current()
catalog = classes.ClassCatalog.from_json(settings.classes_json)
metrics = scoring.load_shared_metrics(settings.metrics_module)
matrices = confusion.ConfusionMatrixFactory(catalog, metrics)

selector = samples.SampleSelector(
    own_meta=lambda: samples.load_folder_metadata(settings.own_images_root, catalog))
print("Folders left out (not a project class):",
      samples.excluded_folders(settings.own_images_root, catalog))
sample = selector.select(cfg.source, per_class=cfg.per_class)
sample = samples.fill_is_night(sample)
sample_by_id = sample.set_index("image_id", drop=False)

site_codes = tuple(sorted(sample["label"].unique())) if cfg.site_list else None
strategy = strategies.FrameStrategy(side=cfg.image_side, enhanced=cfg.enhance,
                                    species_hints=cfg.species_hints, answer_codes=site_codes)
print(cfg)
print("Answer list:", site_codes or "all 15 classes")
print(f"{len(sample)} photos, {int(sample['is_night'].sum())} at night")
display(sample["label"].value_counts().rename("photos").to_frame().T)
""")
    section("Look at what the model will see", "This needs no VLM.")
    code("""
def render(image_id):
    return images.hstack(strategy.build(sample_by_id.loc[image_id], catalog).images, height=300)

for image_id in sample["image_id"].sample(min(4, len(sample)), random_state=2):
    row = sample_by_id.loc[image_id]
    plt.figure(figsize=(9, 3.6))
    plt.imshow(render(image_id))
    plt.title(f"{image_id}  {row['label']}  {'night' if row['is_night'] else 'day'}")
    plt.axis("off")
    plt.show()
""")
    section("Connect to Ollama")
    code("""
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
print("Output file:", run.output_csv)
print("\\n--- Prompt ---\\n" + strategy.build(sample.iloc[0], catalog).prompt)
""")
    section("Smoke test (4 photos)", """The first answer is slow, because Ollama loads the model into the
GPU. This test does not write to the output file. After it, run `ollama ps` in PowerShell: the
PROCESSOR column must show `100% GPU`.""")
    code("""
trial = sample.sample(min(4, len(sample)), random_state=1)
trial_res = pd.DataFrame([run.classify_one(row) for _, row in trial.iterrows()])
display(trial_res[["image_id", "label", "pred_label", "confidence", "seconds", "error"]])

speed = trial_res["seconds"].iloc[1:].mean()
if pd.notna(speed):
    print(f"About {speed:.1f} s per photo -> about {speed * len(sample) / 60:.0f} min for {len(sample)} photos")
plots.show_gallery(trial_res, render, ncols=2, panel=(7, 3.6), title="Smoke test")
plt.show()
""")
    section("Run", "Each answer is saved at once. To stop, use **Interrupt**. To continue, run this cell again.")
    code("""
results = run.run(sample, limit=cfg.limit)
print(f"{len(results)} photos in {run.output_csv.name}")
""")
    section("Scores", """Invalid answers and errors count as wrong. `accuracy_high_confidence` is the
accuracy of the answers that the model gave with "high" confidence; `high_confidence_share` is
their share.""")
    code("""
results = run.load_results()
results = results[results["image_id"].isin(sample["image_id"])].reset_index(drop=True)
stem = run.output_csv.stem

summary = scoring.summarize(results, catalog, metrics)
per_class = scoring.per_class(results, catalog, metrics)
matrix = matrices.create(results, unit="photos", present_only=True)

summary.to_csv(settings.output_dir / f"{stem}_summary.csv", index=False, float_format="%.4f")
per_class.to_csv(settings.output_dir / f"{stem}_per_class.csv", index=False, float_format="%.4f")
matrix.to_csv(settings.output_dir / f"{stem}_confusion.csv")

display(summary.round(4))
display(per_class.round(3))
matrix.plot(f"{cfg.model} without a detector, {len(results)} own photos (row %)",
            save_to=settings.output_dir / f"{stem}_confusion.png")
plt.show()
""")
    section("Compare with the MegaDetector runs on the same photos", """This uses the saved runs of
`vlm_md_own_photos.ipynb` with the same model and the same photos (same source and N per class).
All runs are scored on the photos that every run has.""")
    code("""
detector_runs = runner.result_files(settings.output_dir, cfg.detector_run_tag)
if not detector_runs:
    print("No MegaDetector run on these photos yet. Run vlm_md_own_photos.ipynb with the same "
          "source and N per class, then run this cell again.")
else:
    runs = {"no detector (this notebook)": results}
    runs.update({p.stem.removeprefix(cfg.detector_run_tag): runner.load_results(p) for p in detector_runs})
    overall, f1 = scoring.compare_runs(runs, catalog, metrics)
    overall.to_csv(settings.output_dir / f"{stem}_vs_detector.csv", index=False, float_format="%.4f")
    f1.to_csv(settings.output_dir / f"{stem}_vs_detector_per_class.csv", float_format="%.4f")
    display(overall.round(4))
    print("F1 per class:")
    display(f1.round(3))
""")
    section("Look at the mistakes", "Every wrong answer goes to `..._wrong.csv` with its image file, "
            "so you can check by eye if the label or the model is wrong.")
    code("""
wrong = results[results["pred_label"] != results["label"]]
print(f"{len(wrong)} wrong of {len(results)}")

review = wrong.merge(sample[["image_id", "paths"]], on="image_id")
review = review.assign(files=review["paths"].map(" | ".join))[
    ["image_id", "label", "pred_label", "confidence", "raw_response", "files"]]
review.to_csv(settings.output_dir / f"{stem}_wrong.csv", index=False)
print(f"List for review: {stem}_wrong.csv")

display(wrong.groupby(["label", "pred_label"]).size().sort_values(ascending=False)
        .head(12).rename("count").to_frame())
plots.show_gallery(wrong.sample(min(8, len(wrong)), random_state=0), render, ncols=2,
                   panel=(7, 3.6), title="Wrong answers")
plt.show()
""")
    section("Compare all runs", "One row per saved run of all notebooks.")
    code("""
rows = []
for path in sorted(settings.output_dir.glob("vlm_*_summary.csv")):
    s = pd.read_csv(path).set_index("metric")["value"]
    rows.append({"run": path.stem.removesuffix("_summary"), **s.to_dict()})
display(pd.DataFrame(rows).round(3))
""")
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:02d}"
    return nb


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "notebooks")
    for kind, k in KINDS.items():
        (out / k["file"]).write_text(json.dumps(build(kind), indent=1), encoding="utf-8")
        print("wrote", out / k["file"])
    (out / DIRECT_FILE).write_text(json.dumps(build_direct(), indent=1), encoding="utf-8")
    print("wrote", out / DIRECT_FILE)
