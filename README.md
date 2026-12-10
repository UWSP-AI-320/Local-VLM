# Local VLM test: zero-shot Snapshot Wisconsin

This project uses a local vision-language model (VLM, default: Qwen3.5 9B) to classify
trail-camera photos into the 15 classes of the Snapshot Wisconsin CNN project. There is
no training (zero-shot). The model runs in [Ollama](https://ollama.com) on the laptop GPU.
Jupyter notebooks are the user interface.

The results are a **reference point** for the CNN paper. They are not a primary model,
because the project rule says that primary models are trained from scratch.

## The four evaluations

There are two datasets and two pipelines. Each combination has one notebook:

| Notebook | Dataset | Pipeline |
| --- | --- | --- |
| `notebooks/lowres_base.ipynb` | Low resolution: Snapshot Wisconsin grouped test split (329 x 329 px) | Base model: the VLM gets the full photo |
| `notebooks/lowres_megadetector.ipynb` | Low resolution | MegaDetector + VLM: the VLM gets crops of the animal |
| `notebooks/highres_base.ipynb` | High resolution: own photos (`combinedFiltered`, 1280 x 720 up to 4608 x 2592 px) | Base model |
| `notebooks/highres_megadetector.ipynb` | High resolution | MegaDetector + VLM |

**Photos per class:** each notebook uses at most **50 photos per class**, selected at random
with a fixed seed (`settings.per_class` and `settings.seed` in `vlm_eval/config.py`). A class
with fewer photos keeps all of them. The two notebooks of a dataset thus use the same photos:

| Dataset | Photos | Classes with fewer than 50 photos (all are used) |
| --- | --- | --- |
| Low resolution | 750 (15 classes x 50) | none |
| High resolution | 229 | BEAR 21, TURKEY 7, COYOTE 1 |

The last sections of each notebook compare the two pipelines on the same photos and show the
four evaluations in one table. `scripts/compare_evaluations.py` writes this comparison to
`results/comparison_<model>_n50.csv` and `.md`.

`make_notebooks.py` makes the four notebooks. To change a step, change it there and run
`python make_notebooks.py notebooks`.

## What the project uses from the CNN repository

The project reads these files and does not change them:

| File | Use |
| --- | --- |
| `configs/classes.json` | The 15 class codes, common and uncommon |
| `results/predictions/B0_baseline_grouped_s42.csv` | Label, day/night and common/uncommon for each grouped test image (low-resolution dataset) |
| `results/predictions/B0_baseline_grouped_s*.csv` | B0 scores on the same images |
| `src/metrics.py` | The shared metrics module (same metric definitions as B0) |

The project also reads the original JPEGs in `snapshot_wisconsin/all/<CLASS>/`.
All of them are 329 x 329 pixels.

## Setup (one time)

Do these steps in PowerShell.

### 1. Install Ollama

1. Download and install the latest Ollama for Windows from <https://ollama.com/download>.
2. If Ollama is already installed, update it. Newer models need a recent version.

### 2. Download the model (approximately 6.6 GB)

```powershell
ollama pull qwen3.5:9b
```

Optional models for comparison:

| Model | Download | Why |
| --- | --- | --- |
| `qwen3.5:4b` | approximately 3.3-4 GB | Faster, smaller; useful if the 9B model does not fit on the GPU |
| `qwen3-vl:8b-instruct` | approximately 6.1 GB | The previous Qwen vision model, for comparison |
| `gemma4:e4b` | see the Ollama page | A model from another company (Google) |

Qwen3.5 can write "thinking" text before it answers. The code switches this off
for each model that supports it, because a one-word answer does not need it, and it is slow.

Do not use `gemma4:12b` on this laptop. At 4-bit it is approximately 7.7-8 GB, so it
does not fit completely in 8 GB of VRAM, and it becomes slow.

### 3. Create the Python environment

```powershell
cd C:\Users\naedr\git\Local-LLM-Test
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m ipykernel install --user --name local-llm-test --display-name "Python (Local-LLM-Test)"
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

### 5. Keep the images on the laptop (OneDrive)

The images are in OneDrive. If OneDrive keeps them "online-only", each image is
downloaded when the notebook opens it, and the run becomes slow. In File Explorer,
right-click `OneDrive - UWSP\snapshot_wisconsin` and select **Always keep on this device**.

## Run a notebook

1. Start the Ollama app (it starts with Windows after installation, as an icon in the system tray).
2. Close applications that use the GPU, and connect the laptop to power.
3. Open the notebook:

   ```powershell
   cd C:\Users\naedr\git\Local-LLM-Test
   .\.venv\Scripts\Activate.ps1
   jupyter lab
   ```

   You can also open the notebook in VS Code and select the kernel **Python (Local-LLM-Test)**.
4. Run the cells in order. If you change a value in the control panel, run the cells
   again from section 2.

If a run stops, run the "Run" cell again. The notebook continues from the last sample.
For a long run, set Windows to **not sleep** when the laptop is connected to power.

## Run all four notebooks

To run the four notebooks without a browser, and then write the comparison:

```powershell
cd C:\Users\naedr\git\Local-LLM-Test
.\run_all_notebooks.cmd
```

The executed copies go to `notebooks/executed/`, and the progress goes to
`notebooks/executed/run_log.txt`. To run only some notebooks, give their names, for example
`.\run_all_notebooks.cmd highres_base highres_megadetector`. A run continues from the last
saved answer, so you can start it again after a stop.

## The MegaDetector pipeline

1. **MegaDetector** finds the animal boxes in each photo. The notebook first asks Ollama to free
   the GPU, because the 8 GB GPU cannot hold both models. The boxes are saved in
   `results/detections/<detector>.csv`, with all boxes at a confidence of 0.05 or more.
2. **No animal box** at or above the threshold: the answer is "blank", without the VLM.
3. **Animal box**: the VLM gets the full photo with the box and enlarged crops, and chooses the
   species.
4. **Scores**, with a breakdown: blank found by the detector, animal missed by the detector,
   and correct or wrong species from the VLM.

The threshold table in each MegaDetector notebook shows, without the VLM, how the detector
separates blank photos from animal photos at each threshold.

### Settings (control panel)

| Setting | Default | Why |
| --- | --- | --- |
| VLM | qwen3.5:9b | You can also type another Ollama model. |
| Image px (base pipeline) | 640 low res, 1024 high res | The full photo is resized to this size on the long side. |
| Detector | MDV5A | MegaDetector v5a. You can also type `MDV5B` or an `MDV1000-…` model. |
| Detection threshold | 0.10 | Lower: fewer missed animals, but more false boxes go to the VLM. On the first validation run, no blank capture had an animal box above 0.073, so 0.10 kept all blanks. |
| Crop px | 672 | The crops are enlarged to this size. |
| Crops per sample | 2 | The best boxes first. |
| Enhance contrast | On | Makes dark, foggy and washed-out infrared photos clearer. |
| Add the full photo with the box | On | Gives the VLM the size and the place of the animal (at 448 px). |
| VLM can answer blank | Off | On: the VLM can reject a false box (a log, leaves). Off: the VLM must choose a species. |
| Answer list: only the classes in this photo set | On | The VLM can answer only the classes that occur in the selected photos, like a species list of a camera site. On the low-resolution dataset all 15 classes occur, so the list does not change. File names end with `_site`. |
| Species features in the prompt | On | Adds short identification features to each class (text in `classes.FIELD_MARKS`). File names end with `_hints2`. If you change the text, increase `classes.HINTS_VERSION`, so that a new run does not resume a run with the old text. |

Use the same settings in all four notebooks, so that the comparison is fair.

### Check that the models are on the GPU

- MegaDetector: the notebook prints `MegaDetector runs on: GPU (...)`. If it prints `CPU`,
  install the CUDA build of PyTorch (setup step 4).
- Ollama: after the smoke test, run `ollama ps` in PowerShell. The `PROCESSOR` column
  must show `100% GPU`. If it does not, close other GPU applications, select
  `qwen3.5:4b`, or select a smaller crop size (448).

## Review the labels of the high-resolution photos

The labels of the own photos can contain errors. The review window shows each photo of
`combinedFiltered`, one at a time, with its folder. Start it with a double-click on
`review_photos.cmd`, or in PowerShell:

```powershell
cd C:\Users\naedr\git\Local-LLM-Test
.\.venv\Scripts\Activate.ps1
python -m photo_review
```

| Button | Key | What it does |
| --- | --- | --- |
| Confirm | Enter or C | The photo is in the correct folder. |
| Needs change | N | Shows the class folders. Press the key of the correct folder (or click it): the photo moves into that folder. "New folder..." makes a new class folder. Esc cancels. |
| Skip | S | Shows the photo again the next time that you start the window. |
| Undo | U or Ctrl+Z | Cancels the latest decision. A moved photo goes back to its old folder. |

- "Folder" at the top shows only the photos of one folder.
- Each decision is saved at once in `combinedFiltered/review_log.csv`. If you close the window,
  the next start continues with the first photo that has no decision.
- The window never overwrites a file. If the target folder has a file with the same name,
  it shows an error and the photo stays.
- Do the review before you run the high-resolution notebooks. A moved photo gets a new
  `image_id` (folder/file name), so earlier runs do not include its new label.

## Output files

All files go to `results/`. A run name is
`<dataset>_<pipeline>_<model>_n<per class>_<settings>`, for example
`highres_megadetector_qwen3.5-9b_n50_mdv5a_t0.10_crop672_enh_ctx448_x2_hints2_site`.

| File | Content |
| --- | --- |
| `<run>.csv` | One row per photo, with `decided_by` (detector or model) |
| `<run>_summary.csv` | Macro-F1, accuracy, day/night macro-F1, common/uncommon recall, invalid rate, speed, and the share and accuracy of the model's "high", "medium" and "low" confidence answers |
| `<run>_per_class.csv` | Precision, recall and F1 per class |
| `<run>_confusion.csv` / `.png` | Confusion matrix (counts in the CSV; row % in the figure, in the same style as the CNN project's `figures/fig2_confusion_b0.png`) |
| `<run>_breakdown.csv` | MegaDetector pipeline: where the errors come from |
| `<run>_vs_pipeline.csv`, `_vs_pipeline_per_class.csv` | This run and the other pipeline on the same photos |
| `<run>_vs_b0.csv` | Low-resolution dataset: VLM and each B0 seed on the same photos |
| `<run>_wrong.csv` | Each wrong answer with its image file, to check the label by eye |
| `comparison_<model>_n50.csv` / `_per_class_f1.csv` / `.md` | The four evaluations in one table (`scripts/compare_evaluations.py`) |
| `slides/*.png` | Confusion matrices in slide size, 300 dpi, text 14 pt or larger (`scripts/export_slide_heatmaps.py`) |
| `detections/<detector>.csv` | MegaDetector boxes for each image file |

Files from earlier experiments (names that start with `vlm_`) are not used by the notebooks.

Do not copy these files into `results/audit/` of the CNN repository.
`scripts/evaluate.py` reads every `audit_*.csv` file in that folder as a student.

## Code structure

Each module has one responsibility. The notebooks only connect them.

```text
vlm_eval/
  config.py             Settings: paths, model values and the sample size (no logic)
  classes.py            Class codes and readable names
  samples.py            The two datasets and the photos to classify (50 per class)
  images.py             Load, resize, enhance, crop and encode images
  prompting.py          Prompts, JSON answer schema, answer parser
  strategies.py         Base pipeline: what to send for one photo (FrameStrategy)
  detection.py          MegaDetector and the detection cache
  detector_strategy.py  MegaDetector pipeline: "blank", or crops for the VLM
  clients.py            Ollama connection (VisionClassifier protocol)
  runner.py             Resumable classification loop
  scoring.py            Metrics (shared module), B0 and run comparisons
  confusion.py          ConfusionMatrixFactory: confusion matrices in the CNN Figure 2 style
  slide_heatmaps.py     The same matrices in slide size, with large text
  plots.py              Image galleries
  ui.py                 Notebook control panels and run names
notebooks/
  lowres_base.ipynb
  lowres_megadetector.ipynb
  highres_base.ipynb
  highres_megadetector.ipynb
scripts/
  run_notebooks.py        Runs the four notebooks, then the comparison
  compare_evaluations.py  Writes the comparison of the four evaluations
  export_slide_heatmaps.py  Writes the slide-size confusion matrices
photo_review/
  store.py              The photos in the class folders, and the move to another folder
  log.py                The saved decisions (review_log.csv)
  session.py            Which photo is next, and what each button does (no window)
  app.py                The review window (tkinter)
make_notebooks.py       Makes the four notebooks
run_all_notebooks.cmd   Starts scripts/run_notebooks.py from Windows
review_photos.cmd       Starts the photo review window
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
