"""Evaluate a trained checkpoint on the held-out split.

Example:
    python test.py --weights models/<name>_best.pth

The split is rebuilt from the seed and fractions stored in the checkpoint, so it
always matches the one used for training.

Output:
    results/test/<checkpoint name>/metrics_<split>.json
"""
import argparse
import json
from pathlib import Path

from torch.utils.data import DataLoader

from utils.dataset import FSOCODataset, collate_fn, make_splits
from utils.metrics import evaluate
from utils.misc import RESULTS_DIR, get_device
from utils.model import load_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, help="path to a .pth checkpoint")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--data", default=None, help="dataset root (default: the one used for training)")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="use only N images (debugging)")
    return p.parse_args()


def main():
    args = parse_args()
    device = get_device()
    model, ckpt = load_checkpoint(args.weights, device)
    cfg = ckpt["args"]

    splits, split_sources = make_splits(args.data or cfg["data"], cfg["val_frac"], cfg["test_frac"], cfg["seed"])
    samples = splits[args.split][: args.limit] if args.limit else splits[args.split]
    loader = DataLoader(
        FSOCODataset(samples, cfg["img_size"]),
        batch_size=args.batch_size, num_workers=args.workers, collate_fn=collate_fn,
    )
    print(f"{args.split}: {len(samples)} images, sources: {sorted(split_sources[args.split])} | device: {device}")

    metrics = evaluate(model, loader, device, cfg["classes"], desc=args.split)

    print(f"\n{'class':20s} {'AP50':>8s} {'AP50-95':>8s}")
    for name in cfg["classes"]:
        ap50, ap = metrics["AP50"][name], metrics["AP50_95"][name]
        print(f"{name:20s} " + (f"{ap50:8.4f} {ap:8.4f}" if ap50 is not None else f"{'n/a':>8s} {'n/a':>8s}"))
    print(f"{'mean':20s} {metrics['mAP50']:8.4f} {metrics['mAP50_95']:8.4f}")

    out_dir = RESULTS_DIR / "test" / Path(args.weights).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"metrics_{args.split}.json"
    report = {
        "weights": str(args.weights),
        "epoch": ckpt["epoch"],
        "split": args.split,
        "num_images": len(samples),
        "sources": sorted(split_sources[args.split]),
        **metrics,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
