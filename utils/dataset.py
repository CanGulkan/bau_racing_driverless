"""FSOCO bounding-box dataset (Supervisely format) for torchvision detection models.

Expected layout:
    <root>/<labeling_team>/img/<source>_<index>.<jpg|png>
    <root>/<labeling_team>/ann/<source>_<index>.<jpg|png>.json
"""
import json
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as F

DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "datasets" / "fsoco_bounding_boxes_train"

# Label 0 is reserved for background by torchvision detection models.
CLASSES = ["yellow_cone", "blue_cone", "orange_cone", "large_orange_cone", "unknown_cone"]
CLASS_TO_ID = {name: i + 1 for i, name in enumerate(CLASSES)}
CLASS_COLORS = ["#FFFF00", "#2A00FF", "#FF8000", "#FF002A", "#3BDB0F"]

# Every FSOCO image carries a 140 px black watermark frame; no box lies inside it.
BORDER = 140


def list_samples(root):
    """Return a sorted list of (source, img_path, ann_path).

    `source` is the lowercased file name prefix (e.g. "amz" for amz_00805.png).
    It identifies who recorded the image. The folder name only identifies who
    labeled it, and one source is spread over many folders.
    """
    samples = []
    for team in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for img_path in sorted((team / "img").iterdir()):
            ann_path = team / "ann" / (img_path.name + ".json")
            if ann_path.exists():
                source = img_path.stem.rsplit("_", 1)[0].lower()
                samples.append((source, img_path, ann_path))
    return samples


def make_splits(root=DEFAULT_ROOT, val_frac=0.1, test_frac=0.1, seed=0):
    """Split by source so that frames of one recording never straddle two splits.

    Sources are visited in a seeded random order and assigned to test, then val,
    while the split stays under 1.5x its target size; the rest goes to train.
    Split sizes are therefore approximate and depend on the seed.
    """
    samples = list_samples(root)
    by_source = defaultdict(list)
    for source, img_path, ann_path in samples:
        by_source[source].append((img_path, ann_path))

    rng = random.Random(seed)
    sources = sorted(by_source)
    rng.shuffle(sources)

    splits = {"train": [], "val": [], "test": []}
    split_sources = {"train": [], "val": [], "test": []}
    targets = {"test": test_frac * len(samples), "val": val_frac * len(samples)}
    for source in sources:
        items = by_source[source]
        dest = "train"
        for name in ("test", "val"):
            if len(splits[name]) < targets[name] and len(splits[name]) + len(items) <= 1.5 * targets[name]:
                dest = name
                break
        splits[dest].extend(items)
        split_sources[dest].append(source)

    for name in splits:
        rng.shuffle(splits[name])
    return splits, split_sources


class FSOCODataset(Dataset):
    """Yields (image, target) with image as float tensor [3, H, W] in [0, 1] and
    target = {"boxes": [N, 4] xyxy in pixels of the returned image, "labels": [N]}.

    The watermark frame is cropped and the image is downscaled so that its longer
    side is at most `img_size`. Boxes that shrink below 1 px are dropped.
    """

    def __init__(self, samples, img_size=1280, train=False):
        self.samples = samples
        self.img_size = img_size
        self.train = train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, ann_path = self.samples[index]
        img = Image.open(img_path).convert("RGB")
        ann = json.loads(Path(ann_path).read_text(encoding="utf-8"))

        boxes, labels = [], []
        for obj in ann["objects"]:
            if obj["geometryType"] != "rectangle" or obj["classTitle"] not in CLASS_TO_ID:
                continue
            (xa, ya), (xb, yb) = obj["points"]["exterior"]
            boxes.append([min(xa, xb), min(ya, yb), max(xa, xb), max(ya, yb)])
            labels.append(CLASS_TO_ID[obj["classTitle"]])
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor(labels, dtype=torch.int64)

        # Crop the watermark frame.
        w, h = img.size
        img = img.crop((BORDER, BORDER, w - BORDER, h - BORDER))
        boxes -= BORDER

        # Downscale (never upscale) to the target longer side.
        w, h = img.size
        scale = min(1.0, self.img_size / max(w, h))
        if scale < 1.0:
            new_w, new_h = round(w * scale), round(h * scale)
            img = img.resize((new_w, new_h), Image.BILINEAR)
            boxes[:, 0::2] *= new_w / w
            boxes[:, 1::2] *= new_h / h
            w, h = new_w, new_h

        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h)
        keep = ((boxes[:, 2] - boxes[:, 0]) >= 1) & ((boxes[:, 3] - boxes[:, 1]) >= 1)
        boxes, labels = boxes[keep], labels[keep]

        image = F.convert_image_dtype(F.pil_to_tensor(img), torch.float32)

        if self.train and torch.rand(1).item() < 0.5:  # horizontal flip
            image = image.flip(-1)
            boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        return image, {"boxes": boxes, "labels": labels}


def collate_fn(batch):
    """Images differ in size, so keep them as tuples instead of stacking."""
    return tuple(zip(*batch))
