"""Zero-shot vision-language-model (VLM) evaluation on Snapshot Wisconsin.

The package has one module for each responsibility:

- config             paths and model settings (no logic)
- classes            the class list and readable animal names
- samples            which samples to classify (photos or capture events), and their files
- images             load, resize, enhance, crop and encode images
- prompting          the prompts, the JSON answer schema, and the answer parser
- strategies         what to send for one sample (the first-run strategy, and others)
- detection          MegaDetector, and the cache of its boxes
- detector_strategy  the MegaDetector pipeline: "blank" or crops for the VLM
- motion             the area that changes between frames (used by CaptureStrategy)
- clients            the connection to the local model server (Ollama)
- runner             the resumable classification loop
- scoring            metrics and comparisons (B0, human audit labels, detector)
- confusion          ConfusionMatrixFactory: matrices in the CNN Figure 2 style
- plots              image galleries for the notebooks
- ui                 the notebook control panels

Notebooks: vlm_zero_shot.ipynb (the first run) and vlm_megadetector.ipynb.
"""
