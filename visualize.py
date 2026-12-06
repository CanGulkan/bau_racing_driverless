"""Draw ground-truth boxes or model predictions on dataset images.

Examples:
    python visualize.py                                    # ground truth
    python visualize.py --weights models/<name>_best.pth   # predictions

Output:
    results/visualize/gt_<split>/*.jpg
    results/visualize/<checkpoint name>_<split>/*.jpg
"""
import argparse
from pathlib import Path

import torch
from PIL import ImageDraw
from torchvision.transforms import functional as F

from utils.dataset import CLASS_COLORS, CLASSES, DEFAULT_ROOT, FSOCODataset, make_splits
from utils.misc import RESULTS_DIR, get_device
from utils.model import load_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", default=None, help="checkpoint; omit to draw ground truth")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--num", type=int, default=16, help="number of images")
    p.add_argument("--score-thr", type=float, default=0.5, help="minimum prediction score")
    p.add_argument("--data", default=None, help="dataset root")
    p.add_argument("--img-size", type=int, default=1280, help="ground-truth mode only")
    p.add_argument("--seed", type=int, default=0, help="ground-truth mode only")
    return p.parse_args()


def draw(image, boxes, labels, scores=None):
    """image: float tensor [3, H, W]; labels are 1-based class ids."""
    img = F.to_pil_image(image)
    canvas = ImageDraw.Draw(img)
    for i, (box, label) in enumerate(zip(boxes.tolist(), labels.tolist())):
        color = CLASS_COLORS[label - 1]
        canvas.rectangle(box, outline=color, width=2)
        if scores is not None:
            canvas.text((box[0], max(0, box[1] - 11)), f"{scores[i]:.2f}", fill=color)
    return img


@torch.inference_mode()
def main():
    args = parse_args()

    if args.weights:
        device = get_device()
        model, ckpt = load_checkpoint(args.weights, device)
        model.eval()
        cfg = ckpt["args"]
        splits, _ = make_splits(args.data or cfg["data"], cfg["val_frac"], cfg["test_frac"], cfg["seed"])
        img_size = cfg["img_size"]
        out_dir = RESULTS_DIR / "visualize" / f"{Path(args.weights).stem}_{args.split}"
    else:
        splits, _ = make_splits(args.data or DEFAULT_ROOT, seed=args.seed)
        img_size = args.img_size
        out_dir = RESULTS_DIR / "visualize" / f"gt_{args.split}"

    samples = splits[args.split][: args.num]  # splits are already shuffled
    dataset = FSOCODataset(samples, img_size)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i, (img_path, _) in enumerate(samples):
        image, target = dataset[i]
        if args.weights:
            out = model([image.to(device)])[0]
            keep = out["scores"] >= args.score_thr
            img = draw(image, out["boxes"][keep].cpu(), out["labels"][keep].cpu(), out["scores"][keep].cpu())
        else:
            img = draw(image, target["boxes"], target["labels"])
        img.save(out_dir / f"{Path(img_path).stem}.jpg", quality=92)

    print("colors: " + ", ".join(f"{n}={c}" for n, c in zip(CLASSES, CLASS_COLORS)))
    print(f"saved {len(samples)} images to {out_dir}")


if __name__ == "__main__":
    main()
