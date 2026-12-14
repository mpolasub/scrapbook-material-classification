"""Stage 2: foreground extraction with pretrained SAM 2 (used as released, never fine-tuned).

The classifier gives no location, so SAM 2 is prompted on the assumption stated in the
proposal: one primary object, roughly centred. Several centre-biased prompts (centre
click, a cross of clicks, three centred boxes) each yield three candidate masks; the
pool is ranked by `mask_quality` and the best one is cleaned up and returned.
"""
import numpy as np
import torch
from PIL import Image
from scipy import ndimage

SAM2_MODEL = "facebook/sam2.1-hiera-small"  # 46M params; runs on CPU or Apple MPS


def load_predictor(device=None):
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return SAM2ImagePredictor.from_pretrained(SAM2_MODEL, device=device)


def clean_mask(mask):
    """Keep the largest connected component and fill its holes."""
    lab, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return ndimage.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))


def border_fraction(mask):
    """Fraction of the image border covered by the mask. A real foreground object on a
    background touches little of the border; a 'background' mask touches most of it."""
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return float(edge.mean())


def candidate_masks(predictor, w, h, point=None):
    """Run several prompts around `point` (default: image centre) and pool every mask SAM 2 proposes."""
    cx, cy = point if point else (w / 2, h / 2)
    cross = [[cx, cy], [cx - 0.08 * w, cy], [cx + 0.08 * w, cy], [cx, cy - 0.08 * h], [cx, cy + 0.08 * h]]
    prompts = [("point", dict(point_coords=np.array([[cx, cy]]), point_labels=np.array([1]))),
               ("cross", dict(point_coords=np.array(cross), point_labels=np.ones(5, int)))]
    if point is None:  # centred boxes only make sense for the "object is centred" assumption
        for m in (0.04, 0.12, 0.22):
            prompts.append((f"box{m}", dict(box=np.array([w * m, h * m, w * (1 - m), h * (1 - m)]))))
    out = []
    for name, kw in prompts:
        masks, scores, _ = predictor.predict(multimask_output=True, **kw)
        out += [(name, mk.astype(bool), float(sc)) for mk, sc in zip(masks, scores)]
    return out


def mask_quality(mask, score):
    """Heuristic ranking: SAM's own predicted IoU, rewarded for covering more of the
    frame (prefer the whole object over a sub-part such as the picture inside a
    polaroid) and penalised for hugging the image border (likely background)."""
    area = mask.mean()
    if area < 0.03:
        return -1.0
    return score + 0.5 * np.sqrt(area) - 0.8 * border_fraction(mask)


@torch.inference_mode()
def segment(predictor, image, point=None):
    """image: PIL RGB. point: optional (x, y) pixel the user tapped; default assumes a centred
    object. Returns dict(mask, score, prompt, bbox, bbox_norm, area_frac)."""
    rgb = np.array(image.convert("RGB"))
    h, w = rgb.shape[:2]
    predictor.set_image(rgb)
    cands = candidate_masks(predictor, w, h, point)
    if point is None:  # the mask must cover most of the central region
        cands = [c for c in cands if c[1][int(h * 0.35):int(h * 0.65), int(w * 0.35):int(w * 0.65)].mean() > 0.5] or cands
    else:              # the mask must contain the tapped pixel
        px, py = min(w - 1, max(0, int(point[0]))), min(h - 1, max(0, int(point[1])))
        cands = [c for c in cands if c[1][py, px]] or cands
    name, mask, score = max(cands, key=lambda c: mask_quality(c[1], c[2]))
    mask = clean_mask(mask)
    ys, xs = np.where(mask)
    if len(xs) == 0:  # degenerate: fall back to the whole frame
        mask = np.ones((h, w), bool)
        ys, xs = np.where(mask)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    return {"mask": mask, "score": score, "prompt": name, "bbox": [x0, y0, x1, y1],
            "bbox_norm": [round(x0 / w, 4), round(y0 / h, 4), round(x1 / w, 4), round(y1 / h, 4)],
            "area_frac": round(float(mask.mean()), 4)}


def cutout(image, mask, bbox):
    """Transparent RGBA asset cropped to the bounding box."""
    rgba = np.dstack([np.array(image.convert("RGB")), (mask * 255).astype(np.uint8)])
    x0, y0, x1, y1 = bbox
    return Image.fromarray(rgba[y0:y1, x0:x1], "RGBA")


def mask_iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return float((a & b).sum() / max(1, (a | b).sum()))
