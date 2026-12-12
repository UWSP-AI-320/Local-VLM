# Project log: Dean Montour

Compiled on 2026-12-11 from the git history of both repositories, the time stamps in the run
files and the review log of the own photos. Each line shows its source. Prepared with help
from Claude (AI tool); Weeks 2 and 3 come from the
folder `AI320Exploration` (file dates and saved results; this folder is not a git repository).

## Week 1 (Oct 26 to 30)

### Done

- Created initial exploration repo.
- Cloned down CNN repo
- Got dataset from snapshot wisconsin locally

### Broke or blocked

- No record.

### Next

- Write code to explore baseline and optimizations

## Week 2 (Nov 2 to 6)

### Done

- Wrote the data-exploration code in `AI320Exploration/Exploration/` (files dated Nov 6):
  `dataset_index.py` (file index of all images: label, event ID, frame, size) and
  `image_stats.py` (pixel statistics; a frame is grayscale/infrared if the mean channel
  difference is below 3.0).
- Wrote `AI320Exploration/Models/snapshot_dataset.py` (PyTorch Dataset) and the first version
  of `Models/basic_cnn.ipynb` (the Lab 5 CNN with 3 input channels, a third conv block,
  class weights, split by event).

### Broke or blocked

- On Windows, a DataLoader with `num_workers > 0` must import the Dataset from a module, so
  the Dataset is in a `.py` file and not in the notebook.

### Next

- Run the exploration on the full dataset and train the basic CNN.

## Week 3 (Nov 9 to 13)

### Done

- Ran `Exploration/data_exploration.ipynb` on all 497,160 images (index dated Nov 9). Results:
  165,723 capture events, 42 classes; deer 222,502 images (44.75%), blank 156,561 (31.49%);
  largest/smallest class ratio 74,167 : 1; 19 classes have fewer than 500 images.
  No event has frames in more than one class folder. All images are 329 x 329 RGB.
  In a stratified sample of 6,597 images, 66.1% were night (infrared) frames.
- Recommended from the exploration: split by event, not by image (frames of one event are
  almost identical), and use macro-F1 because of the imbalance.
- Trained the basic CNN (best checkpoint `Models/checkpoints/basic_cnn_best.pt`, Nov 9).
  The notebook has no saved outputs, so the score is not recorded.
- Ran a model-wise double-descent experiment (`Models/double_descent.py` / `.ipynb`,
  Nov 9 to 10): 5-layer CNN of Nakkiran et al. (2020), 14 widths (804 to 1.57 M parameters),
  41 classes, 32 px, at most 5,000 images per class, 15% label noise on the training set,
  200 epochs (`Models/results/double_descent_baa2682efa.csv`). Final test error fell from
  0.730 (width 1) to 0.457 (width 64). There was only a small bump (0.514 at width 10,
  0.522 at width 12), not a clear peak. Wide models had their best test error early
  (0.415 at epoch 10 for width 64), then got worse. They memorized the noisy labels.

### Broke or blocked

- Training at many widths is slow.

### Next

- Move to the team pipeline (B0) and to the VLM comparison.

## Week 4 (Nov 16 to 20) and Week 5 (Nov 23 to 25)

### Done

- Created Organization for multiple repos.
- Unclear team direction in this week waiting for snapshot Wisconsin meeting.
- Out of town back to back weekends

### Broke or blocked

- No record.

### Next

- No record.

## Week 6 (Nov 30 to Dec 4, plus Sat Dec 5)

### Done

- Built the VLM evaluation: Qwen3.5 9B in Ollama, zero-shot, on the 15 project classes
  (Local-LLM-Test commit `0736c77`, Dec 4, 53 files).
- First runs on the CNN validation split (Dec 4): base model at 896 px with zoom, and
  MegaDetector v5a + VLM at threshold 0.20 (300 photos each, `val_balanced20` runs).
- Set the detection threshold to 0.10: no blank capture in the first validation run had an
  animal box above 0.073.
- Ran MegaDetector + VLM on all 2,487 own high-res photos (Dec 4, `own_all` run, hints v1).
- Wrote species features in the prompt, version 2 (`hints2`); ran it on 366 balanced own
  photos, base and MegaDetector, and a 5-example few-shot test (Dec 5 morning).
- Ran the low-res test photos (1,352, base and MegaDetector) and a larger validation run
  (1,354 photos) on Dec 5.

### Broke or blocked

- The 8 GB laptop GPU cannot hold MegaDetector and the VLM together. Fix: the notebook
  unloads the Ollama model before MegaDetector runs.
- At 329 px the VLM is weak: low-res macro-F1 was far below B0.

### Next

- Make one fixed photo sample for each dataset, and one notebook for each dataset and pipeline.
- Check the labels of the own photos by eye.

## Week 7 (Dec 7 to 11)

### Done

- Built a photo-review app (`photo_review/`, `review_photos.cmd`; in commit `8cdd405`, removed
  from the working tree later) to check the own photos one by one.
- Reviewed the labels of 2,543 own photos by eye; moved 56 to another class
  (`snapshot_wisconsin/combinedFiltered/review_log.csv`, Dec 7).
- Made the first four evaluations: 50 photos per class, seed 0; low res 750 photos,
  high res 229 photos (Dec 7). Replaced on Dec 11 (see below). Wrote the comparison of the four evaluations
  (Snapshot Wisconsin project document, Dec 7).
- Low-res results on the 750 photos: macro-F1 0.370 (base) and 0.358 (MegaDetector). B0 on
  the same 750 photos: 0.548 to 0.575.
- Committed the 50-per-class results (Local-LLM-Test commit `8cdd405`, Dec 10).
- Labelled my 130 label-audit images (100 own + 30 shared) in the CNN repository
  (`results/audit/audit_dean.csv`, commit `9925269`, Dec 11).
- Dec 11: removed the answer-list option, because it made the answer list from the labels of
  the test photos (7 of 15 classes on high res). Removed the high-res results that used it. Added code for the high-confidence table
  (`scoring.high_confidence_summary`, `scripts/compare_evaluations.py`); it gives the same
  numbers as the old file.
- Dec 11: ran the four notebooks again without the answer-list option (all four ok, 14:39 to
  15:02; `notebooks/executed/run_log.txt`). High-res accuracy: base 0.738, MegaDetector 0.786
  (before: 0.751 and 0.856). High-confidence answers with MegaDetector: 45.0% of the photos,
  accuracy 1.000. Made the high-res slide figures again (removed later the same day).
- Dec 11: changed the low-res evaluation to all 7,704 frames of the CNN grouped test split, the
  same test set as B0 (before: 750 photos, one frame per capture). Ran all four notebooks again
  (16:36 to 21:38; low res 149 and 151 min). Low res: macro-F1 0.379 (base) and 0.357
  (MegaDetector), accuracy 0.433 and 0.415. B0 on the same photos: macro-F1 0.576 to 0.597.
  With MegaDetector, the "high" confidence answers (18.5% of the photos) had accuracy 0.867.
  Removed the old results, so only the latest results are in `results/`.
- Dec 11: removed the paths of this computer from the result files and the notebook output.
- Dec 11: added the 21-image error gallery to the CNN repository
  (`scripts/make_error_gallery.py`, `figures/error_gallery/gallery.png`); my 7 images are
  in the second row.

### Broke or blocked

- No record.

### Next

- Present the VLM lane at the final presentation
