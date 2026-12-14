"""Segment every dataset image with SAM 2 (centre prompt) and save the bounding-box crop.

    python src/make_crops.py

Writes data/crops/<class>/<file> (same names as data/raw) and data/crops/crops.csv with the
mask statistics per image. The crops are the input for the "segment first, then classify"
experiments (sam_crop, sam_crop_augment).
"""
from pathlib import Path

import pandas as pd
from PIL import Image

from segment import load_predictor, segment


def main(root="data", max_side=640):
    root = Path(root)
    df = pd.read_csv(root / "splits.csv")
    predictor = load_predictor()
    rows = []
    for f in df["file"]:
        im = Image.open(root / "raw" / f).convert("RGB")
        im.thumbnail((max_side, max_side))
        s = segment(predictor, im)
        out = root / "crops" / f
        out.parent.mkdir(parents=True, exist_ok=True)
        im.crop(s["bbox"]).save(out)
        x0, y0, x1, y1 = s["bbox_norm"]
        rows.append({"file": f, "prompt": s["prompt"], "sam_score": round(s["score"], 4), "mask_area_frac": s["area_frac"],
                     "bbox_area_frac": round((x1 - x0) * (y1 - y0), 4), "x0": x0, "y0": y0, "x1": x1, "y1": y1})
    out = pd.DataFrame(rows).merge(df[["file", "label", "split"]], on="file")
    out.to_csv(root / "crops" / "crops.csv", index=False)
    print(out.groupby("label")[["mask_area_frac", "bbox_area_frac", "sam_score"]].mean().round(3))


if __name__ == "__main__":
    main()
