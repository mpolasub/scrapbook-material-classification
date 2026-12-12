"""Validate the raw dataset, find duplicates, and write a leakage-safe 70/15/15 split.

Input : data/raw/<class>/*  and  data/sources.csv (provenance for web images)
Output: data/splits.csv (file, label, group, split)  and  outputs/data_report.json

Images that show the same physical object must not straddle splits. We do not have
object IDs, so a "group" is built from three signals and whole groups are assigned
to one split:
  1. same source page URL (several crops of one photo),
  2. same creator within a class (same photo shoot / same collection),
  3. near-duplicate perceptual hash (re-uploads, tiny edits).
"""
import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image

from models import CLASSES

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def main(root="data", seed=42, phash_thresh=6, ratios=(0.70, 0.15, 0.15)):
    root = Path(root)
    src = pd.read_csv(root / "sources.csv").set_index("file") if (root / "sources.csv").exists() else None
    rows, invalid = [], []
    for cls in CLASSES:
        for f in sorted((root / "raw" / cls).glob("*")):
            if f.suffix.lower() not in EXTS:
                continue
            try:
                Image.open(f).verify()
                im = Image.open(f).convert("RGB")
            except Exception as e:
                invalid.append((str(f), str(e)))
                continue
            rel = f"{cls}/{f.name}"
            meta = src.loc[rel] if src is not None and rel in src.index else None
            rows.append({
                "file": rel, "label": cls, "width": im.width, "height": im.height,
                "md5": hashlib.md5(f.read_bytes()).hexdigest(), "phash": imagehash.phash(im),
                "source_url": "" if meta is None or pd.isna(meta["source_url"]) else meta["source_url"],
                "creator": "" if meta is None or pd.isna(meta["creator"]) else meta["creator"],
            })

    # Exact duplicates: keep the first copy only.
    seen, kept, exact_dups = {}, [], []
    for r in rows:
        if r["md5"] in seen:
            exact_dups.append((r["file"], seen[r["md5"]]))
        else:
            seen[r["md5"]] = r["file"]
            kept.append(r)
    rows = kept

    # Group images that may show the same object.
    uf = UnionFind(len(rows))
    by_key = defaultdict(list)
    for i, r in enumerate(rows):
        if r["source_url"]:
            by_key[("url", r["source_url"])].append(i)
        if r["creator"]:
            by_key[("creator", r["label"], r["creator"])].append(i)
    for idxs in by_key.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
    near_dups = []
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if rows[i]["phash"] - rows[j]["phash"] <= phash_thresh:
                near_dups.append((rows[i]["file"], rows[j]["file"]))
                uf.union(i, j)
    for i, r in enumerate(rows):
        r["group"] = uf.find(i)

    # Stratified group split: per class, shuffle groups and fill val/test up to their quota.
    rng = random.Random(seed)
    for cls in CLASSES:
        groups = defaultdict(list)
        for r in rows:
            if r["label"] == cls:
                groups[r["group"]].append(r)
        n = sum(len(g) for g in groups.values())
        order = sorted(groups)
        rng.shuffle(order)
        order.sort(key=lambda g: len(groups[g]))  # small groups first -> val/test hit quotas exactly
        quota = {"val": round(n * ratios[1]), "test": round(n * ratios[2])}
        count = Counter()
        for g in order:
            split = next((s for s in ("test", "val") if count[s] + len(groups[g]) <= quota[s]), "train")
            count[split] += len(groups[g])
            for r in groups[g]:
                r["split"] = split

    df = pd.DataFrame(rows)[["file", "label", "group", "split", "width", "height"]]
    # A cross-class near-duplicate could merge groups across classes; verify no group straddles splits.
    assert (df.groupby("group")["split"].nunique() == 1).all(), "group leaked across splits"
    df.to_csv(root / "splits.csv", index=False)

    table = df.groupby(["label", "split"]).size().unstack(fill_value=0).reindex(CLASSES)[["train", "val", "test"]]
    table["total"] = table.sum(axis=1)
    report = {
        "n_images": len(df), "n_groups": int(df["group"].nunique()),
        "invalid": invalid, "exact_duplicates_removed": exact_dups, "near_duplicate_pairs": near_dups,
        "counts": table.to_dict(orient="index"), "seed": seed,
    }
    Path("outputs").mkdir(exist_ok=True)
    json.dump(report, open("outputs/data_report.json", "w"), indent=2)
    print(table)
    print(f"\n{len(df)} images, {df['group'].nunique()} groups | invalid: {len(invalid)} | "
          f"exact dups removed: {len(exact_dups)} | near-dup pairs grouped: {len(near_dups)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.root, a.seed)
