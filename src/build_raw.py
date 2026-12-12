"""Assemble data/raw/<class>/ and data/sources.csv from reviewed inputs.

Two inputs:
  1. Web candidates from collect_data.py, filtered by the keep-lists in
     data/selection/<class>.txt (one candidate number per line; '#' comments allowed).
     The keep-lists ARE the manual review: edit them to add or drop images.
  2. Optional: the ticket / sticky-note images collected for HW1 (--hw1 DIR), with
     their provenance file data_sources.csv.
Anything you photograph yourself can simply be dropped into data/raw/<class>/.
"""
import argparse
import csv
import shutil
from pathlib import Path

FIELDS = ["file", "class", "source", "source_url", "title", "creator", "license"]
HW1 = {"ticket data": "ticket", "notes data": "sticky_note"}


def main(root, hw1):
    root = Path(root)
    rows = []
    for sel in sorted((root / "selection").glob("*.txt")):
        cls = sel.stem
        keep = {int(l.split("#")[0]) for l in sel.read_text().splitlines() if l.split("#")[0].strip()}
        meta = {r["file"]: r for r in csv.DictReader(open(root / "candidates" / f"sources_{cls}.csv"))}
        (root / "raw" / cls).mkdir(parents=True, exist_ok=True)
        for n in sorted(keep):
            rel = f"{cls}/web_{cls}_{n:03d}.jpg"
            if rel not in meta:
                print("missing candidate", rel)
                continue
            shutil.copy(root / "candidates" / rel, root / "raw" / rel)
            rows.append({k: meta[rel].get(k, "") for k in FIELDS} | {"file": rel, "class": cls})
    if hw1:
        hw1 = Path(hw1)
        meta = {r["file"]: r for r in csv.DictReader(open(hw1 / "data_sources.csv"))}
        for folder, cls in HW1.items():
            (root / "raw" / cls).mkdir(parents=True, exist_ok=True)
            shots = 0
            for f in sorted((hw1 / folder).iterdir()):
                if f.suffix.lower() != ".png":
                    continue
                if f.name.startswith("Screenshot"):
                    shots += 1
                    name, m = f"screenshot_{cls}_{shots:03d}.png", {"source": "manual screenshot (HW1)"}
                else:
                    name, m = f.name, meta.get(f"{folder}/{f.name}", {})
                shutil.copy(f, root / "raw" / cls / name)
                rows.append({k: m.get(k, "") for k in FIELDS} | {"file": f"{cls}/{name}", "class": cls})
    with open(root / "sources.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    for cls in sorted({r["class"] for r in rows}):
        print(cls, sum(r["class"] == cls for r in rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data")
    ap.add_argument("--hw1", default=None, help="folder containing 'ticket data', 'notes data', data_sources.csv")
    a = ap.parse_args()
    main(a.root, a.hw1)
