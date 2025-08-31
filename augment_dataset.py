import argparse
from pathlib import Path
from utils.augment import apply_random_augmentations, apply_deterministic_augmentations, save_augmented_images
from PIL import Image

def main():
    parser = argparse.ArgumentParser(description="Augment a folder of images and save augmented images into same folder")
    parser.add_argument("--folder", required=True, help="Folder with images to augment")
    parser.add_argument("--per-image", type=int, default=5, help="Number of random augmentations per image (if deterministic lists not provided)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--rotations", nargs='*', type=float, default=None, help="List of rotation angles to apply (deterministic)")
    parser.add_argument("--flips", nargs='*', type=str, default=None, help="Flips: none, h, v, hv (deterministic)")
    parser.add_argument("--brightness", nargs='*', type=float, default=None, help="Brightness factors (deterministic)")
    parser.add_argument("--contrast", nargs='*', type=float, default=None, help="Contrast factors (deterministic)")
    parser.add_argument("--noise", nargs='*', type=float, default=None, help="Noise sigmas (deterministic)")
    parser.add_argument("--translations", nargs='*', type=str, default=None, help="Translations pairs x;y e.g. -5;0 0;0")
    parser.add_argument("--scales", nargs='*', type=float, default=None, help="Scales (deterministic)")
    parser.add_argument("--shears", nargs='*', type=float, default=None, help="Shears (deterministic)")
    parser.add_argument("--gammas", nargs='*', type=float, default=None, help="Gammas (deterministic)")
    parser.add_argument("--blurs", nargs='*', type=float, default=None, help="Blurs (deterministic)")
    parser.add_argument("--jpeg", nargs='*', type=int, default=None, help="JPEG quality values (deterministic)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.exists():
        print("Folder not found:", folder)
        return
    imgs = sorted([p for p in folder.iterdir() if p.suffix.lower() in [".jpg", ".png", ".jpeg"]])
    print(f"Found {len(imgs)} images in {folder}")
    for p in imgs:
        img = Image.open(p).convert("RGB")
        saved = []
        if args.rotations or args.flips or args.brightness or args.contrast or args.noise or args.translations or args.scales or args.shears or args.gammas or args.blurs or args.jpeg:
            rotations = args.rotations
            flips = args.flips
            brightness = args.brightness
            contrast = args.contrast
            noise = args.noise
            translations = []
            if args.translations:
                for pair in args.translations:
                    if ";" in pair:
                        xs, ys = pair.split(";")
                        translations.append((int(xs.strip()), int(ys.strip())))
                    else:
                        translations.append((int(pair.strip()), 0))
            translations = translations or None
            scales = args.scales
            shears = args.shears
            gammas = args.gammas
            blurs = args.blurs
            jpeg_qualities = args.jpeg
            auged = apply_deterministic_augmentations(img, rotations=rotations, flips=flips, brightness=brightness, contrast=contrast, noise_sigmas=noise, translations=translations, scales=scales, shears=shears, gammas=gammas, blurs=blurs, jpeg_qualities=jpeg_qualities)
            saved = save_augmented_images(auged, p, folder)
            print(f"{p.name}: generated {len(saved)} deterministic augmentations")
        else:
            auged = apply_random_augmentations(img, count=args.per_image, seed=args.seed)
            saved = save_augmented_images(auged, p, folder)
            print(f"{p.name}: generated {len(saved)} random augmentations")
    print("Done.")

if __name__ == "__main__":
    main()