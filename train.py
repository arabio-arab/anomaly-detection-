import argparse
from utils.patch_core import PatchCoreModel
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Train PatchCore model (local)")
    parser.add_argument("--dataset", required=True, help="Path to dataset folder (must contain 'good' subfolder')")
    parser.add_argument("--model-dir", required=True, help="Directory to save the model")
    parser.add_argument("--sample-fraction", type=float, default=0.1, help="Fraction of patches to keep (0< f <=1)")
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained backbone weights")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    model_dir = Path(args.model_dir)

    model = PatchCoreModel(pretrained_backbone=args.pretrained)
    model.build_memory_and_train(dataset, model_dir, sample_fraction=args.sample_fraction)
    print("Training finished. Model saved to:", model_dir)

if __name__ == "__main__":
    main()