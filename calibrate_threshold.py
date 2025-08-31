import argparse
from utils.patch_core import PatchCoreModel
from pathlib import Path
import numpy as np

def main():
    parser = argparse.ArgumentParser(description="Calibrate threshold for a saved model using good images")
    parser.add_argument("--model-dir", required=True, help="Path to saved model dir (memory_bank.pt)")
    parser.add_argument("--dataset", required=True, help="Path to dataset run (must contain good/)")
    parser.add_argument("--percentile", type=float, default=95.0, help="Percentile to use for threshold (e.g., 95)")
    parser.add_argument("--max-images", type=int, default=None, help="Max number of images to use for calibration (optional)")
    parser.add_argument("--topk_fraction", type=float, default=0.01, help="Top-k fraction when computing image scores")
    args = parser.parse_args()

    model = PatchCoreModel(pretrained_backbone=True)
    model.load_model(args.model_dir)
    thresh, scores = model.calibrate_threshold(args.dataset, percentile=args.percentile, max_images=args.max_images, topk_fraction=args.topk_fraction, model_dir=args.model_dir)
    print(f"Calibrated threshold (percentile={args.percentile}) = {thresh:.6f}")
    print(f"Scores summary: mean={np.mean(scores):.6f}, std={np.std(scores):.6f}, min={np.min(scores):.6f}, max={np.max(scores):.6f}")

if __name__ == "__main__":
    main()