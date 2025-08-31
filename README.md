```markdown
# BONTAZ — Local PatchCore Anomaly Detection (PyQt desktop UI)

This is the final desktop version of the BONTAZ anomaly-detection project.
It runs locally on Windows 11 (or other OS) with Python 3.11.13 and provides a two-page GUI desktop application built with PyQt5:

- Main (Simple operator) — batch upload into dataset, optional augmentation, quick single-image inference (Good / Anomaly + heatmap).
- Settings (Technical) — dataset inspection, train (build memory bank), calibrate threshold, manual threshold save, diagnostics plots for "bad" images.

Everything runs locally (no Docker, no FastAPI). The UI delegates heavy tasks to background worker threads so the GUI remains responsive.

Important
- The first time you run training the ResNet50 weights may download (via torchvision) — this requires internet.
- Training and feature extraction are CPU-bound unless you installed a CUDA build of PyTorch. If you have a GPU and CUDA-enabled PyTorch installed, the code will use it automatically.

How to install and run (Windows)
1. Clone or copy the project folder to your PC.
2. Open PowerShell in the project folder and create & activate a venv:
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
3. Upgrade pip and install dependencies:
   pip install --upgrade pip
   pip install -r requirements.txt
4. Launch the desktop app:
   python app.py

Quick workflow
1. Main page:
   - Enter run name (e.g. demo_run) and label (good/bad).
   - Click "Select files" to choose multiple images and "Save to dataset" to store them to `data/dataset/<run>/<label>/`.
   - Optionally open "Augmentation" panel, choose preset or custom options, preview and apply augmentation (augmented files are saved next to originals).
   - Use "Infer single image" to run local inference (requires a trained model).

2. Settings page:
   - Train a model from `data/dataset/<run>/good` (build memory bank saved to `data/models/<model_name>`).
   - Calibrate threshold using percentile on validation good images.
   - Manual threshold override/save.
   - Diagnostics: compute and plot y_scores for `bad/` images (line plot + histogram), view threshold marker.

CLI helpers
- train.py, calibrate_threshold.py, infer.py, augment_dataset.py, data/ingest.py are included if you prefer command-line usage.

Files included
- app.py (entrypoint)
- gui.py (PyQt GUI widgets)
- gui_workers.py (background QThread workers)
- utils/patch_core.py (PatchCoreModel)
- utils/augment.py (augmentation utilities)
- train.py, calibrate_threshold.py, infer.py, augment_dataset.py, data/ingest.py
- requirements.txt

Notes & suggestions
- Use a held-out validation set of good images (not the same images used for memory bank) when calibrating thresholds.
- If too many false positives, try:
  - Increasing sample_fraction when building memory bank,
  - Using the normal-data augmentation preset to expand intra-class variation,
  - Using top-k aggregation and area filter (available in GUI),
  - Adding more varied good images (lighting, position).
- If you want, I can:
  - Add a one-click PowerShell demo script that runs augment → train → calibrate → example inference,
  - Add PCA compression, PaDiM-style Mahalanobis scoring, or ROC/AUC automatic suggestion.

Enjoy — run `python app.py` to start the desktop BONTAZ GUI.
```