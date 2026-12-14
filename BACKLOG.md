# Backlog

Deferred items, roughly by priority.

- **Cine segmentations.** Kaggle only has ED/ES frames (compact export, `scripts/export_edes.py`). Options:
  - an on-demand "segment this cine" button in the app (local CPU, ~2 min/case, cached);
  - uploading full cine for a stratified subset.
  Needed for temporal analyses (segmentation/feature consistency over the cardiac cycle).
- **Features tab in the app.** PCA-of-patch-token RGB maps, UMAP of embeddings coloured by vendor/pathology.
- **MAE reconstruction error** as an additional failure-detection score (needs the pretrained CineMA MAE model).
