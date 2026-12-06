"""Model construction and checkpoint I/O."""
import torch
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_model(num_classes, img_size=1280, pretrained=True):
    """Faster R-CNN with a ResNet-50 FPN backbone.

    `num_classes` excludes background. Anchors are 4x smaller than the COCO
    defaults (32..512) because most cones are only a few pixels tall after
    downscaling; these sizes are a starting point and have not been tuned.
    """
    anchors = AnchorGenerator(
        sizes=((8,), (16,), (32,), (64,), (128,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    model = fasterrcnn_resnet50_fpn(
        weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,  # only used when weights is None: train from scratch
        rpn_anchor_generator=anchors,
        min_size=img_size,  # the dataset already resizes, so the model keeps
        max_size=img_size,  # the longer side at img_size
        box_detections_per_img=300,  # FSOCO images hold up to 122 cones
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes + 1)
    return model


def save_checkpoint(path, model, args, epoch, metrics):
    torch.save({"model": model.state_dict(), "args": args, "epoch": epoch, "metrics": metrics}, path)


def load_checkpoint(path, device):
    """Rebuild the model from the training arguments stored in the checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    args = ckpt["args"]
    model = build_model(len(args["classes"]), args["img_size"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt
