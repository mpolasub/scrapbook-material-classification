"""End-to-end inference: image -> class + confidence -> SAM 2 mask -> transparent PNG + JSON.

    python src/pipeline.py path/to/photo.jpg [more.jpg ...] --out outputs/assets

For each input <name> this writes to <out>/<name>/:
    asset.png      transparent cut-out, cropped to the bounding box
    mask.png       full-resolution binary mask
    overlay.jpg    input with the mask outline and box drawn (for visual checks)
    metadata.json  class, confidence, per-class probabilities, bbox (pixels + normalised)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

from dataset import eval_tf
from models import CLASSES, build_model
from segment import SAM2_MODEL, cutout, load_predictor, segment
from train import get_device


def best_checkpoint():
    """Pick the checkpoint with the lowest *validation* loss (the test set is never consulted)."""
    runs = [json.load(open(p)) for p in Path("outputs/runs").glob("*.json")]
    if not runs:
        raise SystemExit("No trained runs found. Run src/train.py first.")
    r = min(runs, key=lambda r: r["best_val_loss"])
    return Path("checkpoints") / f"{r['exp']}_seed{r['seed']}.pt"


def load_classifier(ckpt, device):
    ck = torch.load(ckpt, map_location=device)
    model = build_model(ck["exp"]).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


@torch.no_grad()
def classify(model, image, device):
    probs = model(eval_tf(image).unsqueeze(0).to(device)).softmax(1)[0].cpu().numpy()
    return CLASSES[int(probs.argmax())], float(probs.max()), {c: round(float(p), 4) for c, p in zip(CLASSES, probs)}


def overlay(image, mask, bbox):
    im = np.array(image.convert("RGB")).astype(float)
    im[~mask] = im[~mask] * 0.35  # dim the background
    edge = mask ^ ndimage.binary_erosion(mask, iterations=2)
    im[edge] = (255, 40, 40)
    out = Image.fromarray(im.astype(np.uint8))
    ImageDraw.Draw(out).rectangle(bbox, outline=(60, 220, 60), width=3)
    return out


def process_image(image, model, predictor, device, point=None, classify_crop=False):
    """Classify + segment one PIL image. Returns (metadata dict, asset RGBA, mask L, overlay RGB).
    `point` is an optional (x, y) pixel on the object; default assumes the object is centred.

    classify_crop=False (default, used for the reported experiments): classify the whole photo.
    classify_crop=True (used by the web app): segment first, then classify the bounding-box crop,
    so the category follows whatever the user selected. Measured on the validation and test
    sets with the existing checkpoints, this neither helps nor hurts accuracy in a consistent way."""
    seg = segment(predictor, image, point)
    label, conf, probs = classify(model, image.crop(seg["bbox"]) if classify_crop else image, device)
    meta = {"image_size": [image.width, image.height],
            "category": label, "confidence": round(conf, 4), "probabilities": probs,
            "classified_region": "bbox_crop" if classify_crop else "whole_image",
            "bbox_xyxy": seg["bbox"], "bbox_xyxy_normalized": seg["bbox_norm"],
            "mask_area_fraction": seg["area_frac"], "sam2_predicted_iou": round(seg["score"], 4),
            "segmentation_model": SAM2_MODEL,
            "files": {"asset": "asset.png", "mask": "mask.png", "overlay": "overlay.jpg"}}
    return (meta, cutout(image, seg["mask"], seg["bbox"]),
            Image.fromarray((seg["mask"] * 255).astype(np.uint8)), overlay(image, seg["mask"], seg["bbox"]))


def save_result(d, meta, asset, mask, over):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    asset.save(d / "asset.png")
    mask.save(d / "mask.png")
    over.save(d / "overlay.jpg", quality=90)
    json.dump(meta, open(d / "metadata.json", "w"), indent=2)


def run(paths, out_dir="outputs/assets", ckpt=None, max_side=1024):
    device = get_device()
    ckpt = Path(ckpt) if ckpt else best_checkpoint()
    model = load_classifier(ckpt, device)
    predictor = load_predictor()
    results = []
    for p in map(Path, paths):
        image = Image.open(p).convert("RGB")
        image.thumbnail((max_side, max_side))
        meta, asset, mask, over = process_image(image, model, predictor, device)
        meta = {"source_image": str(p), **meta, "classifier_checkpoint": str(ckpt)}
        d = Path(out_dir) / p.stem.replace(" ", "_")
        save_result(d, meta, asset, mask, over)
        print(f"{p.name}: {meta['category']} ({meta['confidence']:.2f})  bbox {meta['bbox_xyxy']}  "
              f"mask {meta['mask_area_fraction']:.0%} of frame -> {d}")
        results.append(meta)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", default="outputs/assets")
    ap.add_argument("--checkpoint", default=None)
    a = ap.parse_args()
    run(a.images, a.out, a.checkpoint)
