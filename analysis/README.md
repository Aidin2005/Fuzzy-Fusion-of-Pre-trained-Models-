# Analysis

Every number reported for the study, extracted programmatically from the executed notebooks in
`../results/colab_v2` (no manual transcription, with one exception noted below).

- `scripts/extract_results.py` reads the notebook outputs, writes `data/`, and checks the numbers against each other
  (e.g. single-model accuracies from notebook 1 equal those in notebook 2; the cleaning report adds up).
- `scripts/refit_fusion.py` re-fits the fusion stage from `../results/preds/preds_seed42.npz` with five seeds,
  computes image-clustered bootstrap intervals, and checks the confusion matrices read from the notebook figure.
- `scripts/make_tables.py` writes LaTeX tables and number macros to `tables/`.
- `scripts/make_figures.py` writes the figures to `figures/` (vector PDF and PNG).

Exception: `data/confusion_matrices.csv` was read from the confusion-matrix figure rendered by notebook 2. The soft
voting matrices agree exactly with those recomputed from the predictions (checked by `refit_fusion.py`); the FRS
matrices belong to the reported run, which a re-fit does not reproduce exactly.
