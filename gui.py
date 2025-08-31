from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QListWidget, QFileDialog, QLineEdit, QComboBox, QTabWidget, QGroupBox,
    QFormLayout, QSpinBox, QDoubleSpinBox, QCheckBox, QTextEdit, QMessageBox,
    QProgressBar, QSizePolicy, QScrollArea, QListWidgetItem
)
from PyQt5.QtCore import Qt, QSize
from PyQt5.QtGui import QPixmap, QIcon
from pathlib import Path
import shutil
import os

import io
# diagnostic.py
# import sys
import PIL
# diagnostic.py
import sys
# ...existing code...
# ...existing code...
from PIL import Image
import importlib

try:
    # preferred
    from PIL.ImageQt import ImageQt
except Exception:
    # try to import the module and find a usable symbol
    _imqt = importlib.import_module("PIL.ImageQt")
    if hasattr(_imqt, "ImageQt"):
        ImageQt = getattr(_imqt, "ImageQt")
    elif hasattr(_imqt, "Image"):
        # some builds expose a function named 'Image' that returns a QImage-like object
        def ImageQt(pil_img):
            return _imqt.Image(pil_img)
    else:
        # Pure-Pillow fallback: convert PIL Image -> QImage directly
        from PyQt5.QtGui import QImage
        def ImageQt(pil_img):
            if pil_img.mode not in ("RGBA", "RGB"):
                pil_img = pil_img.convert("RGBA")
            if pil_img.mode == "RGB":
                # QImage expects 3-byte RGB layout
                data = pil_img.tobytes("raw", "RGB")
                w, h = pil_img.size
                return QImage(data, w, h, QImage.Format_RGB888)
            # RGBA
            data = pil_img.tobytes("raw", "RGBA")
            w, h = pil_img.size
            # Use Format_RGBA8888 on newer Qt; fall back to Format_ARGB32 if necessary
            try:
                fmt = QImage.Format_RGBA8888
            except AttributeError:
                fmt = QImage.Format_ARGB32
            return QImage(data, w, h, fmt)
# ...existing code...
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from utils.patch_core import PatchCoreModel
from utils.augment import apply_random_augmentations, apply_deterministic_augmentations, save_augmented_images

from gui_workers import (
    TrainWorker, CalibrateWorker, InferWorker, AugmentWorker, ComputeBadScoresWorker
)

DATA_ROOT = Path("data")
DATASET_ROOT = DATA_ROOT / "dataset"
MODELS_ROOT = DATA_ROOT / "models"
HEAT_ROOT = DATA_ROOT / "heatmaps"

# # ...existing code...
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BONTAZ — Anomaly Detection (Desktop)")
        self.setMinimumSize(1000, 700)
        self._ensure_dirs()
        self._init_ui()
# ...existing code...

    def _ensure_dirs(self):
        DATA_ROOT.mkdir(exist_ok=True)
        DATASET_ROOT.mkdir(parents=True, exist_ok=True)
        MODELS_ROOT.mkdir(parents=True, exist_ok=True)
        HEAT_ROOT.mkdir(parents=True, exist_ok=True)

    def _init_ui(self):
        tabs = QTabWidget()
        tabs.addTab(MainTab(), "Main (Simple)")
        tabs.addTab(SettingsTab(), "Settings (Technical)")
        self.setCentralWidget(tabs)

class MainTab(QWidget):
    def __init__(self):
        super().__init__()
        self.saved_paths = []
        self.init_ui()

    def init_ui(self):
        layout = QHBoxLayout()
        left = QVBoxLayout()
        right = QVBoxLayout()

        # Upload group
        upload_group = QGroupBox("1) Batch upload to dataset")
        ug_layout = QVBoxLayout()
        form = QFormLayout()
        self.run_input = QLineEdit("demo_run")
        self.label_combo = QComboBox()
        self.label_combo.addItems(["good", "bad"])
        form.addRow("Run name:", self.run_input)
        form.addRow("Label:", self.label_combo)
        ug_layout.addLayout(form)
        btn_row = QHBoxLayout()
        self.select_btn = QPushButton("Select files")
        self.select_btn.clicked.connect(self.select_files)
        self.save_btn = QPushButton("Save to dataset")
        self.save_btn.clicked.connect(self.save_to_dataset)
        btn_row.addWidget(self.select_btn)
        btn_row.addWidget(self.save_btn)
        ug_layout.addLayout(btn_row)
        self.files_list = QListWidget()
        ug_layout.addWidget(self.files_list)
        upload_group.setLayout(ug_layout)
        left.addWidget(upload_group)

        # Augmentation panel
        aug_group = QGroupBox("Optional: Augmentation (preview & apply)")
        aug_layout = QFormLayout()
        self.preset_checkbox = QCheckBox("Use 'Normal-data' preset (conservative)")
        self.preset_checkbox.setChecked(True)
        aug_layout.addRow(self.preset_checkbox)
        self.aug_mode_combo = QComboBox()
        self.aug_mode_combo.addItems(["Random per-image", "Deterministic lists"])
        aug_layout.addRow("Mode:", self.aug_mode_combo)
        self.per_image_spin = QSpinBox(); self.per_image_spin.setRange(1, 200); self.per_image_spin.setValue(5)
        aug_layout.addRow("Per-image (random):", self.per_image_spin)
        self.seed_spin = QSpinBox(); self.seed_spin.setRange(0, 999999); self.seed_spin.setValue(42)
        aug_layout.addRow("Seed (0 none):", self.seed_spin)
        self.det_rot = QLineEdit("")
        self.det_trans = QLineEdit("")  # format: x;y,x;y
        self.det_scale = QLineEdit("")
        self.det_shear = QLineEdit("")
        self.det_bright = QLineEdit("")
        self.det_contrast = QLineEdit("")
        self.det_noise = QLineEdit("")
        self.det_gamma = QLineEdit("")
        self.det_blur = QLineEdit("")
        self.det_jpeg = QLineEdit("")
        aug_layout.addRow("Det rotations:", self.det_rot)
        aug_layout.addRow("Det translations (x;y,...):", self.det_trans)
        aug_layout.addRow("Det scales:", self.det_scale)
        aug_layout.addRow("Det shears:", self.det_shear)
        aug_layout.addRow("Det brightness:", self.det_bright)
        aug_layout.addRow("Det contrast:", self.det_contrast)
        aug_layout.addRow("Det noise sigma:", self.det_noise)
        aug_layout.addRow("Det gamma:", self.det_gamma)
        aug_layout.addRow("Det blur radius:", self.det_blur)
        aug_layout.addRow("Det jpeg quality:", self.det_jpeg)

        preview_row = QHBoxLayout()
        self.preview_btn = QPushButton("Preview augmentations")
        self.preview_btn.clicked.connect(self.preview_augmentations)
        self.apply_aug_btn = QPushButton("Apply augmentation & save")
        self.apply_aug_btn.clicked.connect(self.apply_and_save_augmentation)
        preview_row.addWidget(self.preview_btn)
        preview_row.addWidget(self.apply_aug_btn)
        left.addWidget(aug_group)
        aug_group.setLayout(aug_layout)
        left.addLayout(preview_row)

        # Quick inference
        infer_group = QGroupBox("2) Quick inference (single image)")
        ig_layout = QFormLayout()
        self.model_name_infer = QLineEdit("demo_model")
        ig_layout.addRow("Model name:", self.model_name_infer)
        self.infer_select_btn = QPushButton("Select image to infer")
        self.infer_select_btn.clicked.connect(self.select_infer_image)
        ig_layout.addRow(self.infer_select_btn)
        self.topk_spin = QDoubleSpinBox(); self.topk_spin.setRange(0.001, 0.5); self.topk_spin.setValue(0.01); self.topk_spin.setSingleStep(0.001)
        ig_layout.addRow("Top-k fraction:", self.topk_spin)
        self.area_filter_chk = QCheckBox("Use area filter")
        self.area_filter_chk.setChecked(True)
        ig_layout.addRow(self.area_filter_chk)
        self.area_thresh_spin = QSpinBox(); self.area_thresh_spin.setRange(1, 20000); self.area_thresh_spin.setValue(200)
        ig_layout.addRow("Area threshold:", self.area_thresh_spin)
        self.infer_btn = QPushButton("Run inference")
        self.infer_btn.clicked.connect(self.run_infer_single)
        ig_layout.addRow(self.infer_btn)
        self.infer_result = QLabel("")
        ig_layout.addRow("Result:", self.infer_result)
        infer_group.setLayout(ig_layout)
        left.addWidget(infer_group)

        # Right: preview area and status/log
        preview_group = QGroupBox("Preview / Heatmap")
        pv_layout = QVBoxLayout()
        self.preview_label = QLabel("No preview")
        self.preview_label.setFixedSize(480, 360)
        self.preview_label.setStyleSheet("background: #eee; border: 1px solid #ccc;")
        pv_layout.addWidget(self.preview_label, alignment=Qt.AlignCenter)
        preview_group.setLayout(pv_layout)
        right.addWidget(preview_group)

        # Log
        log_group = QGroupBox("Status / Log")
        lg_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        lg_layout.addWidget(self.log_text)
        log_group.setLayout(lg_layout)
        right.addWidget(log_group)

        layout.addLayout(left, 1)
        layout.addLayout(right, 1)
        self.setLayout(layout)

    def log(self, msg):
        self.log_text.append(msg)

    def select_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select image files", "", "Images (*.png *.jpg *.jpeg)")
        if files:
            self.files_list.clear()
            self.selected_files = files
            for f in files:
                item = QListWidgetItem(f)
                self.files_list.addItem(item)
            self.log(f"Selected {len(files)} files for upload")

    def save_to_dataset(self):
        if not hasattr(self, "selected_files") or not self.selected_files:
            QMessageBox.warning(self, "No files", "Select files first")
            return
        run = self.run_input.text().strip()
        label = self.label_combo.currentText()
        dest = DATASET_ROOT / run / label
        dest.mkdir(parents=True, exist_ok=True)
        saved = []
        for p in self.selected_files:
            src = Path(p)
            out_path = dest / src.name
            if out_path.exists():
                base = out_path.stem; ext = out_path.suffix
                i = 1
                while (dest / f"{base}_{i}{ext}").exists():
                    i += 1
                out_path = dest / f"{base}_{i}{ext}"
            shutil.copy2(src, out_path)
            saved.append(out_path)
        self.saved_paths = saved
        self.log(f"Saved {len(saved)} files to {dest}")
        self.files_list.clear()
        for p in saved:
            self.files_list.addItem(str(p))

    def preview_augmentations(self):
        if not getattr(self, "saved_paths", None):
            QMessageBox.warning(self, "No saved images", "Save images to dataset first")
            return
        # open first image and create preview augmentations
        first = self.saved_paths[0]
        img = Image.open(first).convert("RGB")
        use_preset = self.preset_checkbox.isChecked()
        mode = self.aug_mode_combo.currentText()
        if mode == "Random per-image":
            per = int(self.per_image_spin.value())
            seed = int(self.seed_spin.value()) if int(self.seed_spin.value()) != 0 else None
            if use_preset:
                cfg = dict(rotations_range=(-10,10), brightness_range=(0.95,1.05), contrast_range=(0.98,1.02),
                           flip_prob=0.2, noise_sigma=(0.0,1.0), translate_px=(-5,5), scale_range=(0.99,1.01),
                           shear_range=(-1,1), gamma_range=(0.98,1.02), blur_range=(0.0,0.5), jpeg_quality=(92,100))
                imgs = apply_random_augmentations(img, count=min(per,8), seed=seed, **cfg)
            else:
                imgs = apply_random_augmentations(img, count=min(per,8), seed=seed)
        else:
            # deterministic parsing
            rotations = [float(x.strip()) for x in self.det_rot.text().split(",") if x.strip()] or None
            translations = []
            if self.det_trans.text().strip():
                for pair in self.det_trans.text().split(","):
                    if ";" in pair:
                        xs, ys = pair.split(";")
                        translations.append((int(xs.strip()), int(ys.strip())))
                    else:
                        translations.append((int(pair.strip()), 0))
            translations = translations or None
            scales = [float(x.strip()) for x in self.det_scale.text().split(",") if x.strip()] or None
            shears = [float(x.strip()) for x in self.det_shear.text().split(",") if x.strip()] or None
            flips = [x.strip() for x in self.det_jpeg.text().split(",") if x.strip()] or None  # minor reuse
            brightness = [float(x.strip()) for x in self.det_bright.text().split(",") if x.strip()] or None
            contrast = [float(x.strip()) for x in self.det_contrast.text().split(",") if x.strip()] or None
            noise = [float(x.strip()) for x in self.det_noise.text().split(",") if x.strip()] or None
            gammas = [float(x.strip()) for x in self.det_gamma.text().split(",") if x.strip()] or None
            blurs = [float(x.strip()) for x in self.det_blur.text().split(",") if x.strip()] or None
            jpeg_quals = [int(x.strip()) for x in self.det_jpeg.text().split(",") if x.strip()] or None
            imgs = apply_deterministic_augmentations(img, rotations=rotations, flips=flips,
                                                     brightness=brightness, contrast=contrast,
                                                     noise_sigmas=noise, translations=translations,
                                                     scales=scales, shears=shears,
                                                     gammas=gammas, blurs=blurs, jpeg_qualities=jpeg_quals)[:8]
        # show first thumbnail in preview_label (compose grid)
        if not imgs:
            QMessageBox.information(self, "No aug images", "No augmented images generated with given settings")
            return
        # show first augmented image
        thumb = imgs[0].copy()
        thumb.thumbnail((480,360))
        qimg = ImageQt(thumb)
        pix = QPixmap.fromImage(qimg)
        self.preview_label.setPixmap(pix)
        self.log("Preview augmentations generated")

    def apply_and_save_augmentation(self):
        if not getattr(self, "saved_paths", None):
            QMessageBox.warning(self, "No saved images", "Save images to dataset first")
            return
        use_preset = self.preset_checkbox.isChecked()
        mode = self.aug_mode_combo.currentText()
        per_image = int(self.per_image_spin.value())
        seed = int(self.seed_spin.value()) if int(self.seed_spin.value()) != 0 else None
        dest = DATASET_ROOT / self.run_input.text().strip() / self.label_combo.currentText()
        total = 0
        # run in simple loop (small sets). For heavy augmentation use CLI or implement background worker.
        for sp in self.saved_paths:
            img = Image.open(sp).convert("RGB")
            if mode == "Random per-image":
                if use_preset:
                    cfg = dict(rotations_range=(-10,10), brightness_range=(0.95,1.05), contrast_range=(0.98,1.02),
                                flip_prob=0.2, noise_sigma=(0.0,1.0), translate_px=(-5,5), scale_range=(0.99,1.01),
                                shear_range=(-1,1), gamma_range=(0.98,1.02), blur_range=(0.0,0.5), jpeg_quality=(92,100))
                    auged = apply_random_augmentations(img, count=per_image, seed=seed, **cfg)
                else:
                    auged = apply_random_augmentations(img, count=per_image, seed=seed)
            else:
                rotations = [float(x.strip()) for x in self.det_rot.text().split(",") if x.strip()] or None
                translations = []
                if self.det_trans.text().strip():
                    for pair in self.det_trans.text().split(","):
                        if ";" in pair:
                            xs, ys = pair.split(";")
                            translations.append((int(xs.strip()), int(ys.strip())))
                        else:
                            translations.append((int(pair.strip()), 0))
                translations = translations or None
                scales = [float(x.strip()) for x in self.det_scale.text().split(",") if x.strip()] or None
                shears = [float(x.strip()) for x in self.det_shear.text().split(",") if x.strip()] or None
                flips = [x.strip() for x in self.det_jpeg.text().split(",") if x.strip()] or None
                brightness = [float(x.strip()) for x in self.det_bright.text().split(",") if x.strip()] or None
                contrast = [float(x.strip()) for x in self.det_contrast.text().split(",") if x.strip()] or None
                noise = [float(x.strip()) for x in self.det_noise.text().split(",") if x.strip()] or None
                gammas = [float(x.strip()) for x in self.det_gamma.text().split(",") if x.strip()] or None
                blurs = [float(x.strip()) for x in self.det_blur.text().split(",") if x.strip()] or None
                jpeg_quals = [int(x.strip()) for x in self.det_jpeg.text().split(",") if x.strip()] or None
                auged = apply_deterministic_augmentations(img, rotations=rotations, flips=flips,
                                                          brightness=brightness, contrast=contrast,
                                                          noise_sigmas=noise, translations=translations,
                                                          scales=scales, shears=shears,
                                                          gammas=gammas, blurs=blurs, jpeg_qualities=jpeg_quals)
            saved = save_augmented_images(auged, sp, dest)
            total += len(saved)
        self.log(f"Saved {total} augmented images into {dest}")
        QMessageBox.information(self, "Done", f"Saved {total} augmented images into {dest}")

    def select_infer_image(self):
        fn, _ = QFileDialog.getOpenFileName(self, "Select image to infer", "", "Images (*.png *.jpg *.jpeg)")
        if fn:
            self.infer_image_path = fn
            self.log(f"Selected {fn} for inference")
            pix = QPixmap(fn)
            pix = pix.scaled(self.preview_label.size(), Qt.KeepAspectRatio)
            self.preview_label.setPixmap(pix)

    def run_infer_single(self):
        if not hasattr(self, "infer_image_path") or not self.infer_image_path:
            QMessageBox.warning(self, "No image", "Select an image to infer")
            return
        model_name = self.model_name_infer.text().strip()
        model_dir = MODELS_ROOT / model_name
        if not model_dir.exists():
            QMessageBox.warning(self, "No model", f"Model {model_name} not found. Train in Settings.")
            return
        model = PatchCoreModel(pretrained_backbone=True)
        model.load_model(model_dir)
        s, decision, heat = model.infer_image(self.infer_image_path,
                                              output_dir=HEAT_ROOT,
                                              topk_fraction=float(self.topk_spin.value()),
                                              area_filter=self.area_filter_chk.isChecked(),
                                              area_thresh=int(self.area_thresh_spin.value()))
        if decision == "good":
            self.infer_result.setText(f"GOOD (score={s:.6f})")
            self.infer_result.setStyleSheet("color: green; font-weight: bold")
        elif decision == "anomaly":
            self.infer_result.setText(f"ANOMALY (score={s:.6f})")
            self.infer_result.setStyleSheet("color: red; font-weight: bold")
        else:
            self.infer_result.setText(f"SCORE {s:.6f} (threshold not set)")
            self.infer_result.setStyleSheet("")
        if heat:
            pix = QPixmap(str(heat))
            pix = pix.scaled(self.preview_label.size(), Qt.KeepAspectRatio)
            self.preview_label.setPixmap(pix)
        self.log(f"Inference done: {Path(self.infer_image_path).name} -> {decision} (score={s:.6f})")

class SettingsTab(QWidget):
    def __init__(self):
        super().__init__()
        self.init_ui()

    def init_ui(self):
        layout = QHBoxLayout()
        left = QVBoxLayout()
        right = QVBoxLayout()

        # Dataset ingestion
        ds_group = QGroupBox("1) Dataset and ingestion")
        ds_layout = QFormLayout()
        self.run_name_settings = QLineEdit("demo_run")
        ds_layout.addRow("Run name:", self.run_name_settings)
        self.ingest_btn = QPushButton("Create run from data/incoming (move files)")
        self.ingest_btn.clicked.connect(self.ingest_files)
        ds_layout.addRow(self.ingest_btn)
        ds_group.setLayout(ds_layout)
        left.addWidget(ds_group)

        # Train model
        train_group = QGroupBox("2) Train model (build memory bank)")
        t_layout = QFormLayout()
        self.model_name_settings = QLineEdit("demo_model")
        self.sample_fraction_spin = QDoubleSpinBox(); self.sample_fraction_spin.setRange(0.01, 1.0); self.sample_fraction_spin.setSingleStep(0.01); self.sample_fraction_spin.setValue(0.1)
        t_layout.addRow("Model name:", self.model_name_settings)
        t_layout.addRow("Sample fraction:", self.sample_fraction_spin)
        self.train_btn = QPushButton("Start training now")
        self.train_btn.clicked.connect(self.start_training)
        self.train_progress = QProgressBar()
        self.train_progress.setRange(0, 0)
        self.train_progress.setVisible(False)
        t_layout.addRow(self.train_btn)
        t_layout.addRow(self.train_progress)
        train_group.setLayout(t_layout)
        left.addWidget(train_group)

        # Calibrate
        calib_group = QGroupBox("3) Calibrate threshold from good set")
        c_layout = QFormLayout()
        self.percentile_spin = QSpinBox(); self.percentile_spin.setRange(50, 99); self.percentile_spin.setValue(95)
        self.max_imgs_spin = QSpinBox(); self.max_imgs_spin.setRange(0, 100000); self.max_imgs_spin.setValue(0)
        c_layout.addRow("Percentile:", self.percentile_spin)
        c_layout.addRow("Max images (0 = all):", self.max_imgs_spin)
        self.calib_btn = QPushButton("Calibrate threshold")
        self.calib_btn.clicked.connect(self.calibrate_threshold)
        self.calib_progress = QProgressBar(); self.calib_progress.setRange(0,0); self.calib_progress.setVisible(False)
        c_layout.addRow(self.calib_btn)
        c_layout.addRow(self.calib_progress)
        calib_group.setLayout(c_layout)
        left.addWidget(calib_group)

        # Manual threshold & diagnostics
        manual_group = QGroupBox("4) Manual threshold & diagnostics")
        m_layout = QFormLayout()
        self.current_thresh_label = QLabel("not loaded")
        self.new_thresh_spin = QDoubleSpinBox(); self.new_thresh_spin.setRange(0.0, 10.0); self.new_thresh_spin.setDecimals(6)
        self.save_thresh_btn = QPushButton("Save threshold to model")
        self.save_thresh_btn.clicked.connect(self.save_threshold)
        m_layout.addRow("Current threshold:", self.current_thresh_label)
        m_layout.addRow("Set threshold:", self.new_thresh_spin)
        m_layout.addRow(self.save_thresh_btn)
        manual_group.setLayout(m_layout)
        left.addWidget(manual_group)

        # Diagnostics plot area
        diag_group = QGroupBox("Diagnostics: bad-image scores")
        dg_layout = QVBoxLayout()
        controls_layout = QHBoxLayout()
        self.compute_bad_btn = QPushButton("Compute & plot bad-image scores")
        self.compute_bad_btn.clicked.connect(self.compute_bad_scores)
        self.bad_max_spin = QSpinBox(); self.bad_max_spin.setRange(0, 100000); self.bad_max_spin.setValue(0)
        self.topk_diag_spin = QDoubleSpinBox(); self.topk_diag_spin.setRange(0.001, 0.5); self.topk_diag_spin.setSingleStep(0.001); self.topk_diag_spin.setValue(0.01)
        controls_layout.addWidget(QLabel("Max bad images (0=all):")); controls_layout.addWidget(self.bad_max_spin)
        controls_layout.addWidget(QLabel("Top-k fraction:")); controls_layout.addWidget(self.topk_diag_spin)
        controls_layout.addWidget(self.compute_bad_btn)
        dg_layout.addLayout(controls_layout)
        # Matplotlib canvas for plots
        self.fig = Figure(figsize=(6,3))
        self.canvas = FigureCanvas(self.fig)
        dg_layout.addWidget(self.canvas)
        diag_group.setLayout(dg_layout)
        right.addWidget(diag_group)

        # Status / Log on right
        log_group = QGroupBox("Status / Log")
        lg_layout = QVBoxLayout()
        self.log_text = QTextEdit(); self.log_text.setReadOnly(True)
        lg_layout.addWidget(self.log_text)
        log_group.setLayout(lg_layout)
        right.addWidget(log_group)

        layout.addLayout(left, 1)
        layout.addLayout(right, 2)
        self.setLayout(layout)

    def log(self, msg):
        self.log_text.append(msg)

    def ingest_files(self):
        from data.ingest import make_run_from_incoming
        run_name = self.run_name_settings.text().strip()
        rn = make_run_from_incoming(run_name or None)
        self.log(f"Created run {rn}")

    def start_training(self):
        run = self.run_name_settings.text().strip()
        ds = DATASET_ROOT / run
        if not ds.exists():
            QMessageBox.warning(self, "Dataset missing", f"Dataset not found: {ds}")
            return
        model_name = self.model_name_settings.text().strip()
        model_dir = MODELS_ROOT / model_name
        sample = float(self.sample_fraction_spin.value())
        self.train_btn.setEnabled(False)
        self.train_progress.setVisible(True)
        self.train_worker = TrainWorker(str(ds), str(model_dir), sample)
        self.train_worker.finished_signal.connect(self.on_train_finished)
        self.train_worker.progress_signal.connect(self.on_train_progress)
        self.train_worker.start()

    def on_train_progress(self, msg):
        self.log(msg)

    def on_train_finished(self, success, msg):
        self.train_progress.setVisible(False)
        self.train_btn.setEnabled(True)
        self.log(msg)
        QMessageBox.information(self, "Train", msg)

    def calibrate_threshold(self):
        run = self.run_name_settings.text().strip()
        ds = DATASET_ROOT / run
        model_name = self.model_name_settings.text().strip()
        model_dir = MODELS_ROOT / model_name
        if not model_dir.exists():
            QMessageBox.warning(self, "Model missing", "Train the model first")
            return
        percentile = int(self.percentile_spin.value())
        max_imgs = int(self.max_imgs_spin.value()) or None
        self.calib_btn.setEnabled(False)
        self.calib_progress.setVisible(True)
        self.calib_worker = CalibrateWorker(str(model_dir), str(ds), percentile, max_imgs)
        self.calib_worker.finished_signal.connect(self.on_calib_finished)
        self.calib_worker.progress_signal.connect(self.on_calib_progress)
        self.calib_worker.start()

    def on_calib_progress(self, msg):
        self.log(msg)

    def on_calib_finished(self, success, result):
        self.calib_progress.setVisible(False)
        self.calib_btn.setEnabled(True)
        if success:
            thresh, scores = result
            self.current_thresh_label.setText(f"{thresh:.6f}")
            self.new_thresh_spin.setValue(float(thresh))
            self.log(f"Calibrated threshold: {thresh:.6f}")
            # plot histogram
            self.fig.clear()
            ax = self.fig.add_subplot(111)
            ax.hist(scores, bins=30, color="C0", alpha=0.7)
            ax.axvline(thresh, color='red', linewidth=2)
            ax.set_title("Calibration scores (good images)")
            self.canvas.draw()
            QMessageBox.information(self, "Calibration", f"Threshold calibrated: {thresh:.6f}")
        else:
            self.log(f"Calibration failed: {result}")
            QMessageBox.warning(self, "Calibration", f"Failed: {result}")

    def save_threshold(self):
        model_name = self.model_name_settings.text().strip()
        model_dir = MODELS_ROOT / model_name
        if not model_dir.exists():
            QMessageBox.warning(self, "Model missing", "Train the model first")
            return
        val = float(self.new_thresh_spin.value())
        model = PatchCoreModel(pretrained_backbone=True)
        model.load_model(model_dir)
        model.set_threshold(val, model_dir=model_dir)
        self.current_thresh_label.setText(f"{val:.6f}")
        self.log(f"Saved threshold {val:.6f} to {model_dir}")
        QMessageBox.information(self, "Threshold", f"Saved threshold {val:.6f}")

    def compute_bad_scores(self):
        run = self.run_name_settings.text().strip()
        bad_folder = DATASET_ROOT / run / "bad"
        model_name = self.model_name_settings.text().strip()
        model_dir = MODELS_ROOT / model_name
        if not model_dir.exists():
            QMessageBox.warning(self, "Model missing", "Train the model first")
            return
        if not bad_folder.exists():
            QMessageBox.information(self, "No bad images", f"No bad/ folder for run {run}")
            return
        max_imgs = int(self.bad_max_spin.value()) or None
        topk = float(self.topk_diag_spin.value())
        self.compute_bad_btn.setEnabled(False)
        self.bad_worker = ComputeBadScoresWorker(str(model_dir), str(bad_folder), topk, max_imgs)
        self.bad_worker.finished_signal.connect(self.on_bad_finished)
        self.bad_worker.progress_signal.connect(self.on_bad_progress)
        self.bad_worker.start()

    def on_bad_progress(self, msg):
        self.log(msg)

    def on_bad_finished(self, success, result):
        self.compute_bad_btn.setEnabled(True)
        if not success:
            self.log(f"Compute bad scores failed: {result}")
            QMessageBox.warning(self, "Error", str(result))
            return
        names, vals, thresh = result
        self.fig.clear()
        ax1 = self.fig.add_subplot(121)
        ax1.plot(range(len(vals)), vals, marker='o', linestyle='-')
        if thresh is not None:
            ax1.axhline(thresh, color='red')
        ax1.set_xticks(range(len(vals)))
        ax1.set_xticklabels(names, rotation=45, fontsize=8)
        ax1.set_ylabel("y_score (top-k mean)")
        ax2 = self.fig.add_subplot(122)
        ax2.hist(vals, bins=20, color='C2', alpha=0.7)
        if thresh is not None:
            ax2.axvline(thresh, color='red')
        self.fig.tight_layout()
        self.canvas.draw()
        self.log("Bad-image scores computed and plotted")