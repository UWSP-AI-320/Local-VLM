"""Zero-shot vision-language-model (VLM) evaluation on Snapshot Wisconsin.

The package has one module for each responsibility:

- config             paths, model settings and the sample size
- local_config       reads the photo locations from config.yml
- metrics            the CNN project's shared metrics module (unchanged copy)
- classes            the class list and readable animal names
- samples            the two datasets (lowres, highres) and the photos to classify
- images             load, resize, enhance, crop and encode images
- prompting          the prompts, the JSON answer schema, and the answer parser
- strategies         what to send for one photo (base pipeline: the full photo)
- detection          MegaDetector, and the cache of its boxes
- detector_strategy  the MegaDetector pipeline: "blank" or crops for the VLM
- clients            the connection to the local model server (Ollama)
- runner             the resumable classification loop
- scoring            metrics and comparisons (B0, other pipeline, all runs)
- confusion          ConfusionMatrixFactory: matrices in the CNN Figure 2 style
- plots              image galleries for the notebooks
- ui                 the notebook control panels and the run names

Notebooks: one per dataset and pipeline (see make_notebooks.py).
"""
