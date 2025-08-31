import argparse
from utils.patch_core import PatchCoreModel
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Infer images with saved PatchCore model and show decision")
    parser.add_argument("--model-dir", required=True, help="Path to saved model dir (memory_bank.pt + threshold.pkl optional)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Path to a single image")
    group.add_argument("--folder", help="Path to a folder of images (will process *.jpg,*.png)")
    parser.add_argument("--out-dir", default="data/heatmaps", help="Directory to save heatmaps")
    parser.add_argument("--threshold", type=float, default=None, help="Optional threshold override (do not save)")
    parser.add_argument("--save-threshold", type=float, default=None, help="Optional threshold to save into model dir")
    parser.add_argument("--topk_fraction", type=float, default=0.01, help="Top-k fraction when computing image score")
    parser.add_argument("--pretrained", action="store_true", help="Use pretrained backbone weights")
    args = parser.parse_args()

    model = PatchCoreModel(pretrained_backbone=args.pretrained)
    model.load_model(args.model_dir)

    if args.threshold is not None:
        model.set_threshold(args.threshold)

    if args.save_threshold is not None:
        model.set_threshold(args.save_threshold, model_dir=args.model_dir)
        print(f"Saved threshold {args.save_threshold} to {args.model_dir}")

    def process(path):
        s, decision, heat = model.infer_image(path, output_dir=args.out_dir, topk_fraction=args.topk_fraction)
        dec_str = decision if decision is not None else "threshold_not_set"
        print(f"{Path(path).name}: score={s:.6f} decision={dec_str} heatmap={heat}")

    if args.image:
        process(args.image)
    else:
        p = Path(args.folder)
        imgs = [x for x in p.iterdir() if x.suffix.lower() in [".jpg", ".png", ".jpeg"]]
        if not imgs:
            print("No images found in folder", args.folder)
            exit(1)
        for im in imgs:
            process(im)

if __name__ == "__main__":
    main()