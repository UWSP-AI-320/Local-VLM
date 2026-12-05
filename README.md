# Local VLM test: zero-shot Snapshot Wisconsin

This project uses a local vision-language model (VLM, default: Qwen3.5 9B) to classify
Snapshot Wisconsin trail-camera photos into the 15 classes of the CNN project. There is
no training (zero-shot). The model runs in [Ollama](https://ollama.com) on the laptop GPU.
Jupyter notebooks are the user interface.

The results are a **reference point** for the CNN paper. They are not a primary model,
because the project rule says that primary models are trained from scratch.

## The notebooks

| Notebook | What it does |
| --- | --- |
| `notebooks/vlm_zero_shot.ipynb` | **The first run.** One photo per request, the original prompt, no enlargement. It gives the same requests as the first run, so it reproduces `results/vlm_qwen3.5-9b_audit_px640.csv`. |
| `notebooks/vlm_md_validation.ipynb` | **MegaDetector + VLM on the Snapshot Wisconsin validation split.** Use it to select the threshold and the settings. |
| `notebooks/vlm_md_test.ipynb` | **MegaDetector + VLM on the Snapshot Wisconsin grouped test split** (audit photos, balanced, representative or full). Final results, with the B0 and audit comparisons. |
| `notebooks/vlm_md_own_photos.ipynb` | **MegaDetector + VLM on your own full-resolution photos** (`combinedFiltered`), which no pretrained model has seen. |
| `notebooks/vlm_own_photos_direct.ipynb` | **VLM without a detector on your own photos**: the VLM gets each full photo. It compares itself with the MegaDetector runs on the same photos. |

In the three MegaDetector notebooks, MegaDetector finds the animal boxes. No animal box →
"blank" without the VLM. Animal box → the VLM gets the full photo with the box and enlarged
crops, and chooses the species. The notebooks share the code, the detection cache and the
results folder. `make_md_nbs.py` makes the three MegaDetector notebooks and
`vlm_own_photos_direct.ipynb`: to change a step, change it there and run
`python make_md_nbs.py notebooks`.

**Samples per class:** the default is 100 per class (the "Balanced" sources), to test ideas
quickly. A class with fewer images keeps all of them. When the results are promising,
increase "N per class" or select "All photos" / "Full grouped test split".

## What the project uses from the CNN repository

The project reads these files and does not change them:

| File | Use |
| --- | --- |
| `configs/classes.json` | The 15 class codes, common and uncommon |
| `results/predictions/B0_baseline_grouped_s42.csv` | Label, day/night and common/uncommon for each grouped test image |
| `results/predictions/B0_baseline_grouped_s*.csv` | B0 scores on the same images |
| `results/audit/audit_template.csv` and `audit_<name>.csv` | The 330 audit photos and the team labels |
| `splits/grouped.csv` | The validation images (`vlm_md_validation.ipynb`) |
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

### 4. Install MegaDetector (only for the `vlm_md_*.ipynb` notebooks)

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
prints the device that MegaDetector uses. The model weights (approximately 280 MB)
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

## The MegaDetector notebooks

### Steps in each notebook

1. **Select the images** (the sources of that notebook) and the unit:
   - *Capture event* (default): all frames of one camera trigger are one sample. The
     dataset label belongs to the capture event, and the animal is often visible in
     only one frame.
   - *Single photo*: the CNN unit and the audit unit. The own photos always use this unit.
2. **Run MegaDetector** on all frames. The notebook first asks Ollama to free the GPU,
   because the 8 GB GPU cannot hold both models. The boxes are saved in
   `results/detections/<detector>.csv`, with all boxes at a confidence of 0.05 or more.
3. **Choose the threshold** with the table (in the validation notebook). This needs no VLM,
   so it is fast.
4. **Look at what the VLM gets** (section 5): the frames with the boxes (red: used,
   yellow: below the threshold), the full photo with the box, and the crops.
5. **Run the VLM** only on the samples with an animal box.
6. **Scores**, with a breakdown: blank found by the detector, animal missed by the
   detector, and correct or wrong species from the VLM.

### Image sources

| Notebook: source | What it is |
| --- | --- |
| Validation or test: balanced | N capture events per class: every class counts the same (macro-F1). |
| Validation or test: representative | About N capture events with the class balance of the full dataset (46% deer, 32% blank, 8% squirrels, ... 0.2% bobcat), but at least "Min per class" of each class. Accuracy on this sample is close to what you get on new camera data. The CNN pipeline capped deer at 5,000 images, so each split has only about 250 deer capture events. Thus, N is at most 500. |
| Test: audit photos | The 330 photos of the team label audit. With the *Single photo* unit, the notebook compares the answers with the team labels. |
| Test: full grouped test split | All 7,704 test photos. |
| Own photos: balanced (default, 100 per class) or all | Full-resolution photos in `settings.own_images_root` (`snapshot_wisconsin/combinedFiltered`). They are not on the internet, so no pretrained model has seen them. Each photo is one sample. Folder names are matched without case (`BLANK` = `blank`); folders that are not a project class (HUMAN, OTHERBIRD, PSSM, SKUNKSTRIPED) are left out. The labels can contain errors: check `..._wrong.csv`. |

"Min per class" changes the balance a little: with N = 500 and a minimum of 5, the 7
uncommon classes get 5 samples each, not 1-2. Set it to 0 for the exact real balance.

### Settings (control panel)

| Setting | Default | Why |
| --- | --- | --- |
| Detector | MDV5A | MegaDetector v5a. You can also type `MDV5B` or an `MDV1000-…` model (for example `MDV1000-REDWOOD`). |
| Detection threshold | 0.10 | Lower: fewer missed animals, but more false boxes go to the VLM. On the first validation run (300 capture events), no blank capture had an animal box above 0.073, so 0.10 kept all blanks and found 84% of the animals (0.20: 79%). Check it with the table in section 4. |
| Crop px | 672 | The crops are enlarged to this size. |
| Crops per sample | 2 | The best box of each frame first. |
| Enhance contrast | On | Makes dark, foggy and washed-out infrared photos clearer. |
| Add the full photo with the box | On | Gives the VLM the size and the place of the animal (at 448 px, because it needs less detail than the crops). |
| VLM can answer blank | Off | On: the VLM can reject a false box (a log, leaves). Off: the VLM must choose a species. Compare both on validation. |
| Answer list: only the classes in this photo set | On | Own photos only. The VLM can answer only the classes that occur in the photo set, like a species list of a camera site. Without it, the VLM can also answer classes that do not occur there. On the first run of all own photos, the VLM's wrong guesses were mostly such classes (bobcat, snowshoe hare, elk). File names end with `_site`. |
| Species features in the prompt | On | Adds short identification features to each class (for example: porcupine quills, bobcat short tail, gray-fox black tail stripe). On the first validation run, the VLM confused porcupine with bobcat and bear, elk with deer, gray fox with coyote, and cottontail with snowshoe hare. The text is in `classes.FIELD_MARKS`. Version 2 adds night features (a deer close to the camera can look almost white; the raccoon mask and tail rings) and says when *not* to choose bobcat or snowshoe hare. File names end with `_hints2`. If you change the text, increase `classes.HINTS_VERSION`, so that a new run does not resume a run with the old text. |

### Tune on validation, report on test

The audit photos and the test images are test data. Do not select settings with them.

1. In `vlm_md_validation.ipynb`, run **Balanced** (20 per class = 300 capture events) and
   **Representative**. Choose the threshold with the table, then compare VLM settings. The
   last section ("Compare all runs") shows the runs of all notebooks in one table.
2. Set the same settings in `vlm_md_test.ipynb` and run each test source once. The notebook
   compares the result with B0 on the same samples. For the capture unit, B0 also gets one
   answer per capture event (the largest sum of its top-3 probabilities over the frames).
3. Set the same settings in `vlm_md_own_photos.ipynb` and run it.

The first validation run makes a list of all image files of the 15 class folders
(`results/cache/class_index.csv`). This can take a minute or two.

### Check that the models are on the GPU

- MegaDetector: section 3 prints `MegaDetector runs on: GPU (...)`. If it prints `CPU`,
  install the CUDA build of PyTorch (setup step 4).
- Ollama: after the smoke test, run `ollama ps` in PowerShell. The `PROCESSOR` column
  must show `100% GPU`. If it does not, close other GPU applications, select
  `qwen3.5:4b`, or select a smaller crop size (448).

## Output files

All files go to `results/`.

| File | Content |
| --- | --- |
| `vlm_<model>_<images>_px640.csv` | First-run notebook: one row per photo |
| `vlm_md_<model>_<images>_<unit>_<settings>.csv` | MegaDetector notebooks: one row per sample, with `decided_by` (detector or model) |
| `..._summary.csv` | Macro-F1, accuracy, day/night macro-F1, common/uncommon recall, invalid rate, speed, and `accuracy_high_confidence` / `high_confidence_share` / `accuracy_low_confidence` (the model's own confidence: on the first own-photo run, "high" answers were 93% correct and "low" answers 1%) |
| `..._per_class.csv` | Precision, recall and F1 per class |
| `..._confusion.csv` / `.png` | Confusion matrix (counts in the CSV; row % in the figure, in the same style as the CNN project's `figures/fig2_confusion_b0.png`). For the own photos, the matrix has only the classes in the photo set, and a separate column group for the other answers. |
| `..._vs_detector.csv`, `..._vs_detector_per_class.csv` | `vlm_own_photos_direct.ipynb`: the run without a detector and the MegaDetector runs on the same photos |
| `..._breakdown.csv` | MegaDetector notebooks: where the errors come from |
| `..._vs_b0.csv` | VLM and each B0 seed on the same samples |
| `..._vs_humans.csv` | Agreement with the team audit labels (single-photo unit, when filled in) |
| `..._wrong.csv` | MegaDetector notebooks: each wrong answer with its image files, to check the label by eye |
| `detections/<detector>.csv` | MegaDetector boxes for each image file |

Do not copy these files into `results/audit/` of the CNN repository.
`scripts/evaluate.py` reads every `audit_*.csv` file in that folder as a student.

## Code structure

Each module has one responsibility. The notebooks only connect them.

```text
vlm_eval/
  config.py             Settings: paths and model values (no logic)
  classes.py            Class codes and readable names
  samples.py            Which samples to classify (test, audit, validation), and their files
  images.py             Load, resize, enhance, crop and encode images
  prompting.py          Prompts, JSON answer schema, answer parser
  strategies.py         What to send for one sample (first-run strategy and others)
  detection.py          MegaDetector and the detection cache
  detector_strategy.py  MegaDetector pipeline: "blank", or crops for the VLM
  motion.py             Changed area between frames (used by CaptureStrategy only)
  clients.py            Ollama connection (VisionClassifier protocol)
  runner.py             Resumable classification loop
  scoring.py            Metrics (shared module), B0, human and detector comparisons
  confusion.py          ConfusionMatrixFactory: confusion matrices in the CNN Figure 2 style
  plots.py              Image galleries
  ui.py                 Notebook control panels
notebooks/
  vlm_zero_shot.ipynb
  vlm_md_validation.ipynb
  vlm_md_test.ipynb
  vlm_md_own_photos.ipynb
  vlm_own_photos_direct.ipynb
make_md_nbs.py          Makes the vlm_md_*.ipynb notebooks and vlm_own_photos_direct.ipynb
```

The runner depends on two protocols:

- `VisionClassifier` (`classify(prompt, images)`): to use another server, for example
  LM Studio, add one client class in `clients.py`.
- `InputStrategy` (`build(row, catalog)`): returns the model input, or a `Decision`
  that needs no model (for example "blank" from the detector). To send other inputs,
  add one strategy class.

`detection.Detector` (`detect(path)`) is a third protocol: to try another detector,
add one class in `detection.py`.

`FrameStrategy` (one full photo per request) is used by `vlm_own_photos_direct.ipynb`.
`CaptureStrategy` and `motion.py` are from the motion-zoom experiment; no notebook uses them now.

### How the model answers

The request sends a JSON schema that lists the permitted class codes. Ollama uses this
schema to limit the output, so the model can only answer with a valid code. In the
MegaDetector notebooks, "blank" is not in the list unless "VLM can answer blank" is on.
Temperature is 0, so the same input gives the same answer.
