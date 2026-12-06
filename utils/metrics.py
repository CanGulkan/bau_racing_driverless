"""Detection metrics: per-class AP and mAP at IoU 0.50 and 0.50:0.95.

AP is the area under the monotone precision envelope (VOC 2010+ "all-point"
rule). It follows the COCO matching idea but is not numerically identical to
pycocotools (no 101-point interpolation, no size buckets).
"""
import numpy as np
import torch
from torchvision.ops import box_iou
from tqdm import tqdm

IOU_THRS = np.linspace(0.5, 0.95, 10)


def average_precision(scores, tp, n_gt):
    order = np.argsort(-scores, kind="stable")
    tp = tp[order].astype(np.float64)
    cum_tp = np.cumsum(tp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.arange(1, len(tp) + 1)
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[0.0], precision, [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(recall) * precision[1:]))


def compute_map(preds, targets, class_names):
    """preds: list of {"boxes", "scores", "labels"}; targets: list of {"boxes", "labels"} (CPU tensors)."""
    n_thr = len(IOU_THRS)
    thr_idx = np.arange(n_thr)
    ap = np.full((len(class_names), n_thr), np.nan)

    for c in range(len(class_names)):
        label = c + 1
        scores, tps, n_gt = [], [], 0
        for pred, target in zip(preds, targets):
            gt = target["boxes"][target["labels"] == label]
            mask = pred["labels"] == label
            det, score = pred["boxes"][mask], pred["scores"][mask]
            n_gt += len(gt)
            if len(det) == 0:
                continue
            order = score.argsort(descending=True)
            det, score = det[order], score[order]
            tp = np.zeros((len(det), n_thr), dtype=bool)
            if len(gt) > 0:
                iou = box_iou(det, gt).numpy()
                matched = np.zeros((n_thr, len(gt)), dtype=bool)
                for d in range(len(det)):  # greedy, highest score first
                    cand = np.where(matched, -1.0, iou[d][None, :])
                    best = cand.argmax(axis=1)
                    hit = cand[thr_idx, best] >= IOU_THRS
                    tp[d] = hit
                    matched[thr_idx[hit], best[hit]] = True
            scores.append(score.numpy())
            tps.append(tp)

        if n_gt == 0:
            continue  # class absent from this split: excluded from the mean
        if not scores:
            ap[c] = 0.0
            continue
        scores, tps = np.concatenate(scores), np.concatenate(tps)
        for t in range(n_thr):
            ap[c, t] = average_precision(scores, tps[:, t], n_gt)

    present = ~np.isnan(ap[:, 0])
    return {
        "mAP50": float(ap[present, 0].mean()) if present.any() else 0.0,
        "mAP50_95": float(ap[present].mean()) if present.any() else 0.0,
        "AP50": {n: (None if np.isnan(ap[i, 0]) else float(ap[i, 0])) for i, n in enumerate(class_names)},
        "AP50_95": {n: (None if np.isnan(ap[i, 0]) else float(ap[i].mean())) for i, n in enumerate(class_names)},
    }


@torch.inference_mode()
def evaluate(model, loader, device, class_names, desc="eval"):
    model.eval()
    preds, targets = [], []
    for images, batch_targets in tqdm(loader, desc=desc, leave=False):
        images = [img.to(device, non_blocking=True) for img in images]
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            outputs = model(images)
        preds.extend({k: v.float().cpu() for k, v in out.items()} for out in outputs)
        targets.extend(batch_targets)
    return compute_map(preds, targets, class_names)
