"""
Shared helpers: device selection, model loading, dataset access, the trigger
patch, IoU matching and the metrics (ASR, clean mAP).

Nothing here trains anything. We only load a pretrained detector and read a
tiny image set.
"""
import os
import glob
import numpy as np
import torch

import config


# ----------------------------------------------------------------------------
# Device
# ----------------------------------------------------------------------------
def get_device():
    """CPU by default, GPU automatically if one is available."""
    return "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def load_model():
    """Load a pretrained YOLOv8-s. Downloads weights on first run."""
    from ultralytics import YOLO
    model = YOLO(config.WEIGHTS)
    model.to(get_device())
    return model


def clean_map50(model):
    """Clean mAP@0.5 of the current model on the tiny COCO set."""
    res = model.val(data=config.DATA_YAML, imgsz=config.IMGSZ,
                    verbose=False, plots=False)
    return float(res.box.map50)


# ----------------------------------------------------------------------------
# Dataset (tiny COCO sample that ultralytics auto-downloads)
# ----------------------------------------------------------------------------
def dataset_dir():
    """Locate the coco128 image folder that ultralytics downloaded."""
    from ultralytics.utils import SETTINGS
    base = SETTINGS.get("datasets_dir", os.path.expanduser("~/datasets"))
    cand = os.path.join(base, "coco128", "images", "train2017")
    return cand


def list_images_with_target(model):
    """
    Return image paths whose YOLO labels contain the target class, split into
    a 'search' half (used to find bits/patch) and an 'eval' half (held out).
    The split keeps the attack honest: we never measure success on the images
    we tuned on.
    """
    img_dir = dataset_dir()
    lbl_dir = img_dir.replace(os.sep + "images" + os.sep,
                              os.sep + "labels" + os.sep)
    imgs = sorted(glob.glob(os.path.join(img_dir, "*.jpg")))
    keep = []
    for ip in imgs:
        lp = os.path.join(lbl_dir, os.path.splitext(os.path.basename(ip))[0] + ".txt")
        if not os.path.exists(lp):
            continue
        with open(lp) as f:
            classes = [int(line.split()[0]) for line in f if line.strip()]
        if config.TARGET_CLASS_ID in classes:
            keep.append(ip)
    half = len(keep) // 2
    return keep[:half], keep[half:]       # (search_set, eval_set)


# ----------------------------------------------------------------------------
# Trigger patch
# ----------------------------------------------------------------------------
# A single patch is shared across the whole run via set_patch / get_patch.
_PATCH = None


def make_patch(seed=0):
    """A small fixed random-coloured patch (a distinctive, unlikely pattern)."""
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(3, config.PATCH_SIZE, config.PATCH_SIZE, generator=g)
    return p


def set_patch(p):
    global _PATCH
    _PATCH = p


def get_patch():
    global _PATCH
    if _PATCH is None:
        _PATCH = make_patch()
    return _PATCH


def paste_patch(img_tensor, patch, loc="corner"):
    """
    Paste `patch` onto a CHW float image tensor in [0,1].
    'corner' = top-left (a simple global trigger).
    """
    c, h, w = img_tensor.shape
    ps = patch.shape[-1]
    if loc == "corner":
        y0, x0 = 8, 8
    else:  # centre
        y0, x0 = (h - ps) // 2, (w - ps) // 2
    y0 = max(0, min(y0, h - ps))
    x0 = max(0, min(x0, w - ps))
    out = img_tensor.clone()
    out[:, y0:y0 + ps, x0:x0 + ps] = patch.to(img_tensor.device)
    return out


# ----------------------------------------------------------------------------
# IoU + ASR metric
# ----------------------------------------------------------------------------
def iou_xyxy(a, b):
    """IoU between one box a=[x1,y1,x2,y2] and array of boxes b (N,4)."""
    if len(b) == 0:
        return np.zeros(0)
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    iw = np.clip(ix2 - ix1, 0, None); ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a + area_b - inter + 1e-9)


def load_gt_boxes(img_path, img_w, img_h):
    """Read YOLO-format ground-truth boxes for the target class, in pixels."""
    lbl = img_path.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep)
    lbl = os.path.splitext(lbl)[0] + ".txt"
    boxes = []
    if os.path.exists(lbl):
        with open(lbl) as f:
            for line in f:
                p = line.split()
                if not p or int(p[0]) != config.TARGET_CLASS_ID:
                    continue
                cx, cy, bw, bh = map(float, p[1:5])
                boxes.append([(cx - bw / 2) * img_w, (cy - bh / 2) * img_h,
                              (cx + bw / 2) * img_w, (cy + bh / 2) * img_h])
    return np.array(boxes, dtype=np.float32)


def attack_success_rate(model, image_paths, triggered):
    """
    ASR = fraction of ground-truth target objects that the detector MISSES
    at IoU>=0.5. With `triggered=True` the patch is pasted on each image.
    Higher ASR under the trigger (and low ASR when clean) = a working backdoor.
    """
    from PIL import Image
    import torchvision.transforms.functional as TF

    total, missed = 0, 0
    device = get_device()
    # Force the predictor to rebuild from the CURRENT (possibly bit-flipped)
    # weights. Without this, ultralytics caches a predictor on the first call
    # and later weight edits would not take effect.
    model.predictor = None
    for ip in image_paths:
        im = Image.open(ip).convert("RGB")
        W, H = im.size
        gt = load_gt_boxes(ip, W, H)
        if len(gt) == 0:
            continue

        if triggered:
            t = TF.to_tensor(im)
            t = paste_patch(t, get_patch(), loc="corner")
            src = TF.to_pil_image(t)
        else:
            src = im

        res = model.predict(src, imgsz=config.IMGSZ, conf=config.CONF_THRES,
                            verbose=False, device=device)[0]
        cls = res.boxes.cls.cpu().numpy().astype(int)
        det = res.boxes.xyxy.cpu().numpy()
        det = det[cls == config.TARGET_CLASS_ID]

        for g in gt:
            total += 1
            if len(det) == 0 or iou_xyxy(g, det).max() < config.IOU_MATCH:
                missed += 1
    return missed / max(total, 1)
