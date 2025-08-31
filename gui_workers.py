from PyQt5.QtCore import QThread, pyqtSignal
from utils.patch_core import PatchCoreModel
from utils.augment import apply_random_augmentations, apply_deterministic_augmentations, save_augmented_images
from pathlib import Path
from PIL import Image
import shutil
import traceback
import os

class TrainWorker(QThread):
    finished_signal = pyqtSignal(bool, str)
    progress_signal = pyqtSignal(str)

    def __init__(self, dataset_path, model_dir, sample_fraction=0.1):
        super().__init__()
        self.dataset_path = dataset_path
        self.model_dir = model_dir
        self.sample_fraction = sample_fraction

    def run(self):
        try:
            self.progress_signal.emit("Starting training...")
            model = PatchCoreModel(pretrained_backbone=True)
            model.build_memory_and_train(self.dataset_path, self.model_dir, sample_fraction=self.sample_fraction)
            self.finished_signal.emit(True, f"Training finished. Model saved to {self.model_dir}")
        except Exception as e:
            tb = traceback.format_exc()
            self.finished_signal.emit(False, f"Training failed: {e}\n{tb}")

class CalibrateWorker(QThread):
    finished_signal = pyqtSignal(bool, object)
    progress_signal = pyqtSignal(str)

    def __init__(self, model_dir, dataset_path, percentile=95, max_images=None):
        super().__init__()
        self.model_dir = model_dir
        self.dataset_path = dataset_path
        self.percentile = percentile
        self.max_images = max_images

    def run(self):
        try:
            self.progress_signal.emit("Loading model...")
            model = PatchCoreModel(pretrained_backbone=True)
            model.load_model(self.model_dir)
            self.progress_signal.emit("Computing scores for calibration...")
            thresh, scores = model.calibrate_threshold(self.dataset_path, percentile=self.percentile, max_images=self.max_images, model_dir=self.model_dir)
            self.finished_signal.emit(True, (thresh, scores))
        except Exception as e:
            tb = traceback.format_exc()
            self.finished_signal.emit(False, f"{e}\n{tb}")

class InferWorker(QThread):
    finished_signal = pyqtSignal(bool, object)
    progress_signal = pyqtSignal(str)

    def __init__(self, model_dir, image_path, topk_fraction=0.01, area_filter=True, area_thresh=200):
        super().__init__()
        self.model_dir = model_dir
        self.image_path = image_path
        self.topk_fraction = topk_fraction
        self.area_filter = area_filter
        self.area_thresh = area_thresh

    def run(self):
        try:
            model = PatchCoreModel(pretrained_backbone=True)
            model.load_model(self.model_dir)
            s, decision, heat = model.infer_image(self.image_path, output_dir="data/heatmaps", topk_fraction=self.topk_fraction, area_filter=self.area_filter, area_thresh=self.area_thresh)
            self.finished_signal.emit(True, (s, decision, heat))
        except Exception as e:
            tb = traceback.format_exc()
            self.finished_signal.emit(False, f"{e}\n{tb}")

class AugmentWorker(QThread):
    finished_signal = pyqtSignal(bool, object)
    progress_signal = pyqtSignal(str)

    def __init__(self, paths, mode="random", per_image=5, seed=None, det_params=None, dest=None):
        super().__init__()
        self.paths = paths
        self.mode = mode
        self.per_image = per_image
        self.seed = seed
        self.det_params = det_params or {}
        self.dest = dest

    def run(self):
        try:
            total = 0
            for sp in self.paths:
                img = Image.open(sp).convert("RGB")
                if self.mode == "random":
                    auged = apply_random_augmentations(img, count=self.per_image, seed=self.seed, **self.det_params)
                else:
                    auged = apply_deterministic_augmentations(img, **self.det_params)
                saved = save_augmented_images(auged, sp, self.dest)
                total += len(saved)
            self.finished_signal.emit(True, total)
        except Exception as e:
            tb = traceback.format_exc()
            self.finished_signal.emit(False, f"{e}\n{tb}")

class ComputeBadScoresWorker(QThread):
    finished_signal = pyqtSignal(bool, object)
    progress_signal = pyqtSignal(str)

    def __init__(self, model_dir, bad_folder, topk_fraction=0.01, max_images=None):
        super().__init__()
        self.model_dir = model_dir
        self.bad_folder = bad_folder
        self.topk_fraction = topk_fraction
        self.max_images = max_images

    def run(self):
        try:
            model = PatchCoreModel(pretrained_backbone=True)
            model.load_model(self.model_dir)
            vals = []
            names = []
            imgs = sorted([p for p in Path(self.bad_folder).iterdir() if p.suffix.lower() in [".jpg",".png",".jpeg"]])
            if self.max_images:
                imgs = imgs[:self.max_images]
            for p in imgs:
                s, _, _ = model.compute_s_topk(p, topk_fraction=self.topk_fraction)
                vals.append(s)
                names.append(p.name)
            thresh = model.threshold
            self.finished_signal.emit(True, (names, vals, thresh))
        except Exception as e:
            tb = traceback.format_exc()
            self.finished_signal.emit(False, f"{e}\n{tb}")