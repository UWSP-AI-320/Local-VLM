# Local-VLM: zero-shot Snapshot Wisconsin

#### Notice: It took approximately 5.4 hours (321 minutes) to run all four notebooks on an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB of VRAM. Do not try to run this project on a computer with less compute.

This project uses a local vision-language model (VLM, default: Qwen3.5 9B) to classify
trail-camera photos into the 15 classes of the Snapshot Wisconsin CNN project. There is
no training (zero-shot). The model runs in [Ollama](https://ollama.com) on the local GPU.
Jupyter notebooks are the user interface.

## Project Requirements

| Requirement                                                   | Where                                                                                                                                                                                                                                             |
| ------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| README tells how to get the data and how to make every result | [Get the data](#get-the-data), [Reproduce every result](#reproduce-every-result)                                                                                                                                                                  |
| `requirements.txt`                                            | `requirements.txt` (minimum versions), `requirements-lock.txt` (exact versions of the published results), `requirements-megadetector.txt`                                                                                                         |
| Code in `src/` (Dataset with image IDs, model, loop, metrics) | `vlm_eval/` is the source package. The metrics come from `vlm_eval/metrics.py`, an unchanged copy of the shared module `src/metrics.py` of the CNN repository (used by `vlm_eval/scoring.py`). There is no training loop: the model is zero-shot. |
| One script or notebook per experiment, with fixed seeds       | One notebook per evaluation (`notebooks/`). Photo selection: `settings.seed = 0`. Ollama: `temperature = 0`, `seed = 0` (`vlm_eval/clients.py`).                                                                                                  |
| `results/` with the metrics of every run                      | `results/<run>_summary.csv`, `results/comparison_<model>.csv`                                                                                                                                                                                     |
| `splits/` with the split files                                | `splits/<dataset>_<sample>_seed0.csv`: the photos of each evaluation (`scripts/export_samples.py`)                                                                                                                                                |
| `logs/` with the weekly logs                                  | `logs/dean_log.md`                                                                                                                                                                                                                                |
| No images, no weights over 100 MB, no passwords               | No photos are in git: `data/` has only empty folders (`.gitignore`), and the photos stay in OneDrive. MegaDetector and Ollama download their weights. Local paths are in `config.yml`, which git ignores.                                         |
| No tuning on the test set                                     | The model is zero-shot: we do no training and no tuning. The only possible source of data leakage is the prompt.                                                                                                                   |
| Every number comes from code in the repository                | The notebooks write all result files. `scripts/compare_evaluations.py` writes the comparison table.                                                                                                                                               |

## The four evaluations

There are two datasets and two pipelines. Each combination has one notebook:

| Notebook                               | Dataset                                                                           | Pipeline                                             |
| -------------------------------------- | --------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `notebooks/lowres_base.ipynb`          | Low resolution: Snapshot Wisconsin grouped test split (329 x 329 px)              | Base model: the VLM gets the full photo              |
| `notebooks/lowres_megadetector.ipynb`  | Low resolution                                                                    | MegaDetector + VLM: the VLM gets crops of the animal |
| `notebooks/highres_base.ipynb`         | High resolution: own photos (`combinedFiltered`, 1280 x 720 up to 4608 x 2592 px) | Base model                                           |
| `notebooks/highres_megadetector.ipynb` | High resolution                                                                   | MegaDetector + VLM                                   |

**Photos:** `settings.sample_sizes` in `vlm_eval/config.py` sets the number of photos per class
for each dataset. The low-resolution dataset uses **all 7,704 frames** of the CNN grouped test
split (the same test set as B0). The high-resolution dataset uses at most **50 photos per class**,
selected at random with a fixed seed (`settings.seed`), one photo per capture. A class with fewer
photos keeps all of them. The two notebooks of a dataset thus use the same photos:

| Dataset         | Photos                     | Sample tag in the file names | Classes                                                                           |
| --------------- | -------------------------- | ---------------------------- | --------------------------------------------------------------------------------- |
| Low resolution  | 7,704 (all test frames)    | `all`                        | 15 (from 150 BOBCAT up to 753 DEER, RACCOON and COYOTE)                           |
| High resolution | 229 (at most 50 per class) | `n50`                        | 7: DEER, RACCOON, SQUIRRELSANDCHIPMUNKS and blank 50, BEAR 21, TURKEY 7, COYOTE 1 |

**Answer list** (`settings.present_classes_only` in `vlm_eval/config.py`):

- Low resolution: all 15 classes.
- High resolution: only the 7 classes that occur in the 229 photos. The file names end with
  `_present`. This list comes from the labels of the test photos, so the model gets
  information that a real camera does not have. The high-resolution scores are thus not a
  clean test: they show the best case for a camera site with a known species list.

The last sections of each notebook compare the two pipelines on the same photos and show the
four evaluations in one table. `scripts/compare_evaluations.py` writes this comparison to
`results/comparison_<model>.csv` and `.md`.

`make_notebooks.py` makes the four notebooks. To change a step, change it there and run
`python make_notebooks.py notebooks`.

## Get the data

You need the photos of the two datasets:

1. **Low-resolution photos (`all/`).** Download `snapshot_wisconsin_images.tar` (14.31 GB) from the
   University of Minnesota Data Repository: <https://hdl.handle.net/11299/199819> (Willi et al., 2018,
   CC0 1.0). Extract it. The result is one folder per class, for example `all/DEER/2007873_0.jpeg`.
   The CNN repository README ("Data Download and Preparation") gives more details.
   This project uses the original 329 x 329 px files, not the 128 px files of the CNN project.
2. **High-resolution photos (`combinedFiltered/`).** These are the team's own photos. They are not
   public. Ask the team for access. One sub-folder per class.

Put the photos in the empty folders `data/all` and `data/combinedFiltered` of this repository
(the default locations). Or, to keep them in another location (for example in OneDrive), copy
`config.example.yml` to `config.yml` and write the paths in it. Git ignores `config.yml`.
`config.example.yml` gives the rules (for example, use single quotes for Windows paths):

```yaml
paths:
  images_root: 'C:\Users\me\OneDrive - UWSP\snapshot_wisconsin\all'
  own_images_root: 'C:\Users\me\OneDrive - UWSP\snapshot_wisconsin\combinedFiltered'
```

After a change in `config.yml`, restart the Jupyter kernel. The "Settings" cell of each notebook
shows `OK` or `MISSING` for each path.

Then do this check. It selects the photos again and compares them with `splits/` and with the
saved results. Each line must show `OK`:

```powershell
python scripts\export_samples.py --check
```

If a line shows `DIFF`, the photo folders are different from the folders of the published results.
For example, a person moved a photo to another class folder after the run.

## Versions used for the published results

| Item                        | Version                                                              |
| --------------------------- | -------------------------------------------------------------------- |
| Operating system            | Windows 11                                                           |
| GPU                         | NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)                            |
| Python                      | 3.13.11 (3.11 or later is necessary)                                 |
| Python packages             | `requirements-lock.txt`                                              |
| PyTorch (MegaDetector only) | 2.15.0+cu132                                                         |
| MegaDetector                | megadetector 10.0.29, model MDV5A                                    |
| Ollama                      | 0.40.21                                                              |
| VLM                         | `qwen3.5:9b`                                                         |
| Photo selection             | Low res: all test frames. High res: 50 per class, seed 0 (`splits/`) |

After each run, `scripts/run_notebooks.py` writes these values to `results/environment.json`,
with the digest of each Ollama model and the git commit of this repository. To write the file
without a run: `python -m vlm_eval.provenance`. Ollama can change a model under the same tag
(`qwen3.5:9b`). If the digest is different from the one in `results/environment.json`, the
answers can be different.

## Setup (one time)

Do these steps in PowerShell.

### 1. Install Ollama

1. Download and install the latest Ollama for Windows from <https://ollama.com/download>.
2. If Ollama is already installed, update it. Newer models need a recent version.

### 2. Download the model (approximately 6.6 GB)

```powershell
ollama pull qwen3.5:9b
```

Qwen3.5 can write "thinking" text before it answers. The code switches this off
for each model that supports it, because a one-word answer does not need it, and it is slow.

### 3. Create the Python environment

```powershell
git clone https://github.com/UWSP-AI-320/Local-VLM.git
cd Local-VLM
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
# or, for the exact versions of the published results:
# python -m pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu132
python -m ipykernel install --user --name local-vlm --display-name "Python (Local-VLM)"
```

If PowerShell does not let the activation script run, use
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate again.

### 4. Install MegaDetector (only for the `*_megadetector.ipynb` notebooks)

MegaDetector uses PyTorch. Install the CUDA build of PyTorch **first** (the same build
as the CNN project, see its `docs/pipeline.md`), then MegaDetector. If you install
MegaDetector first, pip installs a CPU-only PyTorch, and detection is approximately
10 times slower.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements-megadetector.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

The last command must print `CUDA available: True`. The MegaDetector notebooks also
print the device that MegaDetector uses. The model weights (approximately 280 MB)
download automatically the first time.

### 5. Set the photo locations

Do the steps in [Get the data](#get-the-data).

### 6. Keep the images on the laptop (OneDrive only)

If the photos are in OneDrive and OneDrive keeps them "online-only", OneDrive
downloads each image when the notebook opens it, and the run becomes slow. In File Explorer,
right-click the photo folder (for example `OneDrive - UWSP\snapshot_wisconsin`) and select
Always keep on this device.

## Run a notebook

1. Start the Ollama app (it starts with Windows after installation, as an icon in the system tray).
2. Close applications that use the GPU, and connect the laptop to power.
3. Open the notebook:

   ```powershell
   cd Local-VLM
   .\.venv\Scripts\Activate.ps1
   jupyter lab
   ```

   You can also open the notebook in VS Code and select the kernel **Python (Local-VLM)**.

4. Run the cells in order. If you change a value in the control panel, run the cells
   again from section 2.

If a run stops, run the "Run" cell again. The notebook continues from the last sample.
For a long run, set Windows to **not sleep** when you connect the laptop to power.

## Run all four notebooks

To run the four notebooks without a browser, and then write the comparison:

```powershell
cd Local-VLM
.\run_all_notebooks.cmd
```

The script uses the Python of `.venv`. The executed copies go to `notebooks/executed/`, and the
progress goes to `notebooks/executed/run_log.txt`. To run only some notebooks, give their names,
for example `.\run_all_notebooks.cmd highres_base highres_megadetector`. A run continues from the
last saved answer, so you can start it again after a stop.

## Reproduce every result

Do the setup and [Get the data](#get-the-data) first. Then each result file comes from one command:

| Result                                                                     | Command (PowerShell, in the project folder, virtual environment active)         | Time on the RTX 4060                                 |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------- | ---------------------------------------------------- |
| `splits/*.csv` (the photos of each evaluation)                             | `python scripts\export_samples.py`                                              | under 1 min                                          |
| `results/lowres_base_*`                                                    | `python scripts\run_notebooks.py lowres_base`                                   | approximately 2.5 h (approximately 1.15 s per photo) |
| `results/lowres_megadetector_*`, `results/detections/mdv5a.csv`            | `python scripts\run_notebooks.py lowres_megadetector`                           | approximately 2.5 h (approximately 1.1 s per photo)  |
| `results/highres_base_*`                                                   | `python scripts\run_notebooks.py highres_base`                                  | approximately 11 min                                 |
| `results/highres_megadetector_*`                                           | `python scripts\run_notebooks.py highres_megadetector`                          | approximately 10 min                                 |
| `results/comparison_qwen3.5-9b*`, `results/high_confidence_qwen3.5-9b.csv` | `python scripts\compare_evaluations.py` (also at the end of `run_notebooks.py`) | seconds                                              |
| `results/environment.json`                                                 | `python -m vlm_eval.provenance` (also at the end of `run_notebooks.py`)         | seconds                                              |

To make all of them in one step: `.\run_all_notebooks.cmd`.

A run continues from the saved answers in `results/`. To make a result again from the start,
move its `<run>.csv` file out of `results/` first. Otherwise the notebook only scores the saved answers.

With the same Ollama version, model digest and settings, the answers are the same (temperature 0,
fixed seed). A different GPU or Ollama version can change a small number of answers. The
GPU calculations are not exactly the same.

## The MegaDetector pipeline

1. **MegaDetector** finds the animal boxes in each photo. The notebook first asks Ollama to free
   the GPU, because the 8 GB GPU cannot hold both models. The notebook saves the boxes in
   `results/detections/<detector>.csv`, with all boxes at a confidence of 0.05 or more.
2. **No animal box** at or above the threshold: the answer is "blank", without the VLM.
3. **Animal box**: the VLM gets the full photo with the box and enlarged crops, and chooses the
   species.
4. **Scores**, with a breakdown: blank found by the detector, animal missed by the detector,
   and correct or wrong species from the VLM.

The threshold table in each MegaDetector notebook shows, without the VLM, how the detector
separates blank photos from animal photos at each threshold.

### Settings (control panel)

| Setting                         | Default                    | Why                                                                                                                                                                                                                                   |
| ------------------------------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| VLM                             | qwen3.5:9b                 | You can also type another Ollama model.                                                                                                                                                                                               |
| Image px (base pipeline)        | 640 low res, 1024 high res | The notebook resizes the full photo to this size on the long side.                                                                                                                                                                              |
| Detector                        | MDV5A                      | MegaDetector v5a. You can also type `MDV5B` or an `MDV1000-…` model.                                                                                                                                                                  |
| Detection threshold             | 0.10                       | Lower: fewer missed animals, but more false boxes go to the VLM. On the first validation run, no blank capture had an animal box above 0.073, so 0.10 kept all blanks.                                                                |
| Crop px                         | 672                        | The notebook enlarges the crops to this size.                                                                                                                                                                                                  |
| Crops per sample                | 2                          | The best boxes first.                                                                                                                                                                                                                 |
| Enhance contrast                | On                         | Makes dark, foggy and washed-out infrared photos clearer.                                                                                                                                                                             |
| Add the full photo with the box | On                         | Gives the VLM the size and the place of the animal (at 448 px).                                                                                                                                                                       |
| VLM can answer blank            | Off                        | On: the VLM can reject a false box (a log, leaves). Off: the VLM must choose a species.                                                                                                                                               |
| Species features in the prompt  | On                         | Adds short identification features to each class (text in `classes.FIELD_MARKS`). File names end with `_hints2`. If you change the text, increase `classes.HINTS_VERSION`, so that a new run does not resume a run with the old text. |
| Answer list: only the classes in this photo set (uses test labels) | Off low res, on high res | `settings.present_classes_only`. On: the VLM can answer only the classes of the photo set. The file names end with `_present`. The list comes from the test labels, so report it. |
| Limit (0=all)                   | 0                          | Classifies only this number of photos that have no answer yet, for a quick test. 0 classifies all photos.                                                                                                                             |

Use the same settings in all four notebooks, so that the comparison is fair.

### Check that the models are on the GPU

- MegaDetector: the notebook prints `MegaDetector runs on: GPU (...)`. If it prints `CPU`,
  install the CUDA build of PyTorch (setup step 4).
- Ollama: after the smoke test, run `ollama ps` in PowerShell. The `PROCESSOR` column
  must show `100% GPU`. If it does not, close other GPU applications, select
  `qwen3.5:4b`, or select a smaller crop size (448).

## Labels of the high-resolution photos

The labels of the own photos can contain errors. Each notebook writes every wrong answer to
`<run>_wrong.csv`, with its image file, so that you can check the label by eye. The team checked
the labels of the own photos by eye before the final runs (`combinedFiltered/review_log.csv`).
A photo that moves to another class folder gets a new `image_id` (folder/file name), so earlier
runs do not include its new label. `python scripts\export_samples.py --check` finds such changes.

## Output files

All files go to `results/`. A run name is
`<dataset>_<pipeline>_<model>_<sample>_<settings>`, where `<sample>` is `all` or `n<per class>`,
for example `highres_megadetector_qwen3.5-9b_n50_mdv5a_t0.10_crop672_enh_ctx448_x2_hints2`.

| File                                                   | Content                                                                                                                                                                                        |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `<run>.csv`                                            | One row per photo, with `decided_by` (detector or model)                                                                                                                                       |
| `<run>_summary.csv`                                    | Macro-F1, accuracy, day/night macro-F1, common/uncommon recall, speed, and the share and accuracy of the model's "high", "medium" and "low" confidence answers                   |
| `<run>_per_class.csv`                                  | Precision, recall and F1 per class                                                                                                                                                             |
| `<run>_confusion.csv` / `.png`                         | Confusion matrix (counts in the CSV; row % in the figure, in the same style as the CNN project's `figures/fig2_confusion_b0.png`)                                                              |
| `<run>_breakdown.csv`                                  | MegaDetector pipeline: where the errors come from                                                                                                                                              |
| `<run>_vs_pipeline.csv`, `_vs_pipeline_per_class.csv`  | This run and the other pipeline on the same photos                                                                                                                                             |
| `<run>_vs_b0.csv`                                      | Low-resolution dataset: VLM and each B0 seed on the same photos                                                                                                                                |
| `<run>_wrong.csv`                                      | Each wrong answer with its image file, to check the label by eye                                                                                                                               |
| `comparison_<model>.csv` / `_per_class_f1.csv` / `.md` | The four evaluations in one table (`scripts/compare_evaluations.py`)                                                                                                                           |
| `high_confidence_<model>.csv`                          | The scores on the photos that the model answered with "high" confidence (`scripts/compare_evaluations.py`)                                                                                     |
| `detections/<detector>.csv`                            | MegaDetector boxes for each image file                                                                                                                                                         |
| `environment.json`                                     | Software versions, model digests and the git commit of this repository for the last run (`vlm_eval/provenance.py`)                                                                             |

The photo lists are in `splits/<dataset>_<sample>_seed<seed>.csv` (`scripts/export_samples.py`),
for example `splits/highres_n50_seed0.csv` and `splits/lowres_all_seed0.csv`: image ID, label,
capture ID, common/uncommon, day/night and the image file relative to the dataset folder.

Do not copy these files into `results/audit/` of the CNN repository.
`scripts/evaluate.py` reads every `audit_*.csv` file in that folder as a student.

## Code structure

Each module has one responsibility. The notebooks only connect them.

```text
vlm_eval/
  config.py             Settings: paths, model values and the sample size (no logic)
  local_config.py       Reads the photo locations from config.yml
  metrics.py            The CNN project's shared metrics module (unchanged copy)
  classes.py            Class codes, readable names and species features
  samples.py            The two datasets and the photos to classify
  images.py             Load, resize, enhance, crop and encode images
  prompting.py          Prompts, JSON answer schema, answer parser
  strategies.py         Base pipeline: what to send for one photo (FrameStrategy)
  detection.py          MegaDetector and the detection cache
  detector_strategy.py  MegaDetector pipeline: "blank", or crops for the VLM
  clients.py            Ollama connection (VisionClassifier protocol)
  runner.py             Resumable classification loop
  scoring.py            Metrics (shared module), B0 and run comparisons
  confusion.py          ConfusionMatrixFactory: confusion matrices in the CNN Figure 2 style
  plots.py              Image galleries
  ui.py                 Notebook control panels and run names
  provenance.py         Software versions and git commit of a run (results/environment.json)
notebooks/
  lowres_base.ipynb
  lowres_megadetector.ipynb
  highres_base.ipynb
  highres_megadetector.ipynb
scripts/
  run_notebooks.py          Runs the four notebooks, then the comparison
  compare_evaluations.py    Writes the comparison of the four evaluations
  export_samples.py         Writes and checks the photo lists in splits/
configs/classes.json    The class list (copy from the CNN project)
baseline/               The B0 prediction files (copies from the CNN project)
data/                   Empty photo folders (the default photo locations)
splits/                 The photos of each evaluation (image IDs, no images)
results/                The result files of each run
logs/                   Weekly logs
config.example.yml      Example of config.yml (photo locations)
make_notebooks.py       Makes the four notebooks
run_all_notebooks.cmd   Starts scripts/run_notebooks.py from Windows
```

The runner depends on two protocols:

- `VisionClassifier` (`classify(prompt, images)`): to use another server, for example
  LM Studio, add one client class in `clients.py`.
- `InputStrategy` (`build(row, catalog)`): returns the model input, or a `Decision`
  that needs no model (for example "blank" from the detector). To send other inputs,
  add one strategy class.

`detection.Detector` (`detect(path)`) is a third protocol: to try another detector,
add one class in `detection.py`.

### How the model answers

The request sends a JSON schema that lists the permitted class codes. Ollama uses this
schema to limit the output, so the model can only answer with a valid code. In the
MegaDetector pipeline, "blank" is not in the list unless "VLM can answer blank" is on.
The model also gives its confidence: "high" (the features are clear), "medium" (the class
is probable, but some features are unclear) or "low" (a guess). The prompt gives these
definitions (`prompting.CONFIDENCE_RULES`).
Temperature is 0, so the same input gives the same answer.
