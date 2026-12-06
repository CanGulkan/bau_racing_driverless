"""Train a Faster R-CNN cone detector on FSOCO.

Examples:
    python train.py --epochs 20 --batch-size 2
    python train.py --limit 8 --epochs 1 --img-size 512 --workers 0   # quick smoke test

Outputs:
    models/<name>_best.pth, models/<name>_last.pth
    results/train/<name>/config.json, log.csv
"""
import argparse
import csv
import json
import math
import time
from datetime import datetime

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataset import CLASSES, DEFAULT_ROOT, FSOCODataset, collate_fn, make_splits
from utils.metrics import evaluate
from utils.misc import MODELS_DIR, RESULTS_DIR, get_device, set_seed
from utils.model import build_model, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(DEFAULT_ROOT), help="dataset root")
    p.add_argument("--name", default=datetime.now().strftime("frcnn_%Y%m%d_%H%M%S"), help="run name")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--img-size", type=int, default=1280, help="longer image side in pixels")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--limit", type=int, default=0, help="use only N images per split (debugging)")
    p.add_argument("--no-pretrained", action="store_true", help="skip COCO weights, train from scratch")
    return p.parse_args()


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device, epoch):
    model.train()
    use_amp = device.type == "cuda"
    sums, n_batches = {}, 0
    bar = tqdm(loader, desc=f"epoch {epoch}", leave=False)
    for images, targets in bar:
        images = [img.to(device, non_blocking=True) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
        if not math.isfinite(loss.item()):
            raise RuntimeError(f"non-finite loss: { {k: v.item() for k, v in loss_dict.items()} }")

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        for k, v in {"loss": loss, **loss_dict}.items():
            sums[k] = sums.get(k, 0.0) + v.item()
        n_batches += 1
        bar.set_postfix(loss=f"{sums['loss'] / n_batches:.3f}")
    return {k: v / n_batches for k, v in sums.items()}


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    splits, split_sources = make_splits(args.data, args.val_frac, args.test_frac, args.seed)
    if args.limit:
        splits = {k: v[: args.limit] for k, v in splits.items()}
    for name in ("train", "val", "test"):
        print(f"{name:5s}: {len(splits[name]):5d} images, sources: {sorted(split_sources[name])}")

    loader_kwargs = dict(
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    train_loader = DataLoader(
        FSOCODataset(splits["train"], args.img_size, train=True),
        batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kwargs,
    )
    val_loader = DataLoader(
        FSOCODataset(splits["val"], args.img_size), batch_size=args.batch_size, **loader_kwargs
    )

    model = build_model(len(CLASSES), args.img_size, pretrained=not args.no_pretrained).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)

    # Linear warmup followed by cosine decay, stepped once per iteration.
    total_iters = args.epochs * len(train_loader)
    warmup_iters = min(500, max(1, total_iters // 10))

    def lr_lambda(it):
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        return 0.5 * (1 + math.cos(math.pi * (it - warmup_iters) / max(1, total_iters - warmup_iters)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_dir = RESULTS_DIR / "train" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)
    config = {**vars(args), "classes": CLASSES, "split_sources": split_sources, "device": str(device)}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))
    print(f"device: {device} | run: {args.name} | logs: {run_dir}")

    log_path = run_dir / "log.csv"
    fields = ["epoch", "lr", "loss", "loss_classifier", "loss_box_reg", "loss_objectness",
              "loss_rpn_box_reg", "val_mAP50", "val_mAP50_95", "epoch_time_s"]
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        losses = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, epoch)
        val = evaluate(model, val_loader, device, CLASSES, desc="val")
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **losses,
            "val_mAP50": val["mAP50"],
            "val_mAP50_95": val["mAP50_95"],
            "epoch_time_s": round(time.time() - t0, 1),
        }
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row.get(k, "") for k in fields])
        print(f"epoch {epoch:3d}/{args.epochs} | loss {losses['loss']:.4f} | "
              f"val mAP50 {val['mAP50']:.4f} | val mAP50-95 {val['mAP50_95']:.4f} | {row['epoch_time_s']:.0f}s")

        save_checkpoint(MODELS_DIR / f"{args.name}_last.pth", model, config, epoch, val)
        if val["mAP50"] > best:  # model selection on validation mAP50
            best = val["mAP50"]
            save_checkpoint(MODELS_DIR / f"{args.name}_best.pth", model, config, epoch, val)

    print(f"best val mAP50: {best:.4f} -> {MODELS_DIR / (args.name + '_best.pth')}")


if __name__ == "__main__":
    main()
