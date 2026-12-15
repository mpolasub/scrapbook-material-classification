"""How much of the frame does the object fill, per class?

    python src/make_crops.py            # writes data/crops/crops.csv (SAM 2 bounding boxes)
    python src/framing_analysis.py      # table on stdout + outputs/figures/framing.png

Tight crops (little or no background) are a cue a whole-image classifier can exploit:
it says how an image was collected, not what the object is. This analysis is the
motivation for training on SAM 2 crops (Experiments 4-5).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from models import CLASSES


def framing_table(crops, tight=0.9):
    """Per class: image count, mean bbox/image area, share of images whose bbox fills > `tight` of the frame."""
    g = crops.groupby("label")["bbox_area_frac"]
    return pd.DataFrame({"images": g.size(), "mean_bbox_fraction": g.mean(),
                         f"fills_over_{int(tight * 100)}pct": g.apply(lambda x: (x > tight).mean())}).reindex(CLASSES)


def plot_framing(crops, path):
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.boxplot([crops[crops.label == c].bbox_area_frac for c in CLASSES])
    ax.set_xticks(range(1, len(CLASSES) + 1), CLASSES)
    ax.set_ylabel("bounding box area / image area")
    ax.set_title("How much of the frame the detected object fills, by class", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="data/crops/crops.csv")
    ap.add_argument("--out", default="outputs/figures/framing.png")
    a = ap.parse_args()
    crops = pd.read_csv(a.crops)
    print(framing_table(crops).round(3).to_string())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    plot_framing(crops, a.out)
    print(f"saved {a.out}")
