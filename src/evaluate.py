"""Evaluate trained checkpoints on the held-out test set and write figures + a results table.

    python src/evaluate.py            # all experiments, all seeds found in checkpoints/

Writes outputs/results.json, outputs/results.md and PNG figures in outputs/figures/.
Every number comes from running the saved checkpoints; nothing is hard-coded.
"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from dataset import EXPERIMENTS, ScrapbookDataset, eval_tf
from models import CLASSES, build_model
from train import get_device

EXPS = list(EXPERIMENTS)
TITLES = {"baseline": "Exp 1: Baseline CNN", "augment": "Exp 2: CNN + augmentation", "deeper": "Exp 3: Deeper CNN + augmentation",
          "sam_crop": "Exp 4: Baseline on SAM 2 crops", "sam_crop_augment": "Exp 5: CNN + augmentation on SAM 2 crops",
          "aug_rrc": "Ablation: random resized crop only", "aug_flip": "Ablation: horizontal flip only",
          "aug_rot": "Ablation: rotation only", "aug_color": "Ablation: colour jitter only"}
FIG = Path("outputs/figures")


@torch.no_grad()
def predict(ckpt_path, dl, device):
    ck = torch.load(ckpt_path, map_location=device)
    model = build_model(ck["exp"]).to(device).eval()
    model.load_state_dict(ck["model"])
    probs = torch.cat([model(x.to(device)).softmax(1).cpu() for x, _ in dl])
    return probs.numpy()


def metrics(y, pred):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), zero_division=0)
    return {"accuracy": float((y == pred).mean()), "macro_precision": float(p.mean()),
            "macro_recall": float(r.mean()), "macro_f1": float(f.mean()),
            "per_class_recall": dict(zip(CLASSES, r.round(4).tolist())),
            "per_class_precision": dict(zip(CLASSES, p.round(4).tolist())),
            "confusion_matrix": confusion_matrix(y, pred, labels=range(len(CLASSES))).tolist()}


def plot_cm(cm, title, path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{cm[i, j]:g}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_curves(exp, runs, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for run in runs:
        h, ep = run["history"], range(1, run["epochs_run"] + 1)
        first = run is runs[0]
        for ax, k in zip(axes, ("loss", "acc")):
            ax.plot(ep, h[f"train_{k}"], color="tab:blue", alpha=0.7, label="train" if first else None)
            ax.plot(ep, h[f"val_{k}"], color="tab:orange", alpha=0.7, label="validation" if first else None)
            ax.axvline(run["best_epoch"], color="gray", ls=":", lw=0.8)
    axes[0].set_ylabel("Cross-entropy loss"); axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle(f"{TITLES[exp]} (one line per seed; dotted = selected epoch)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    device = get_device()
    FIG.mkdir(parents=True, exist_ok=True)
    results = {}
    data = {(split, d): ScrapbookDataset(split, eval_tf, image_dir=d) for split in ("val", "test")
            for d in ("raw", "crops") if Path("data", d).exists()}
    for split in ("val", "test"):
        for exp in EXPS:
            if (split, EXPERIMENTS[exp][1]) not in data:
                continue
            ds = data[(split, EXPERIMENTS[exp][1])]  # each model is tested on the kind of input it was trained on
            dl, y = DataLoader(ds, batch_size=64), np.array(ds.labels)
            per_seed, probs_all = [], []
            for ck in sorted(Path("checkpoints").glob(f"{exp}_seed*.pt")):
                probs = predict(ck, dl, device)
                probs_all.append(probs)
                per_seed.append({"seed": int(ck.stem.split("seed")[1]), **metrics(y, probs.argmax(1))})
            if not per_seed:
                continue
            agg = {k: {"mean": float(np.mean([m[k] for m in per_seed])), "std": float(np.std([m[k] for m in per_seed]))}
                   for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
            agg["per_class_recall_mean"] = {c: float(np.mean([m["per_class_recall"][c] for m in per_seed])) for c in CLASSES}
            cm_sum = np.sum([m["confusion_matrix"] for m in per_seed], axis=0)
            results.setdefault(exp, {})[split] = {"n": len(y), "summary": agg, "per_seed": per_seed,
                                                  "confusion_matrix_sum": cm_sum.tolist()}
            if split == "test":
                plot_cm(cm_sum, f"{TITLES[exp]}\ntest set, summed over {len(per_seed)} seeds", FIG / f"cm_{exp}.png")
                # Per-image test predictions (first seed) for error analysis.
                pred = probs_all[0].argmax(1)
                results[exp]["test"]["errors_seed0"] = [
                    {"file": ds.df["file"][i], "true": CLASSES[y[i]], "pred": CLASSES[pred[i]],
                     "confidence": round(float(probs_all[0][i].max()), 3)} for i in np.where(pred != y)[0]]
    for exp in results:
        runs = [json.load(open(p)) for p in sorted(Path("outputs/runs").glob(f"{exp}_seed*.json"))]
        plot_curves(exp, runs, FIG / f"curves_{exp}.png")
        results[exp]["training"] = [{k: r[k] for k in ("seed", "best_epoch", "epochs_run", "best_val_loss", "best_val_acc", "seconds")} for r in runs]

    # Cross-evaluation: every whole-image and crop model on both kinds of test input.
    cross = {}
    for exp in ("baseline", "augment", "deeper", "sam_crop", "sam_crop_augment"):
        for d in ("raw", "crops"):
            if ("test", d) not in data or exp not in results:
                continue
            ds = data[("test", d)]
            dl, y = DataLoader(ds, batch_size=64), np.array(ds.labels)
            accs = [float((predict(ck, dl, device).argmax(1) == y).mean()) for ck in sorted(Path("checkpoints").glob(f"{exp}_seed*.pt"))]
            cross.setdefault(exp, {})[d] = {"mean": float(np.mean(accs)), "std": float(np.std(accs))}
    json.dump(cross, open("outputs/cross_eval.json", "w"), indent=1)

    json.dump(results, open("outputs/results.json", "w"), indent=1)
    fmt = lambda s: f"{s['mean']:.3f} ± {s['std']:.3f}"
    lines = ["| Experiment | Val acc | Test acc | Test macro P | Test macro R | Test macro F1 |", "|---|---|---|---|---|---|"]
    for exp, r in results.items():
        t = r["test"]["summary"]
        lines.append(f"| {TITLES[exp]} | {fmt(r['val']['summary']['accuracy'])} | {fmt(t['accuracy'])} | "
                     f"{fmt(t['macro_precision'])} | {fmt(t['macro_recall'])} | {fmt(t['macro_f1'])} |")
    lines += ["", "Per-class test recall (mean over seeds):", "", "| Experiment | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for exp, r in results.items():
        pc = r["test"]["summary"]["per_class_recall_mean"]
        lines.append(f"| {TITLES[exp]} | " + " | ".join(f"{pc[c]:.2f}" for c in CLASSES) + " |")
    n_seeds = len(next(iter(results.values()))["test"]["per_seed"])
    lines.insert(0, f"Mean ± std over {n_seeds} training seeds; test set n = {next(iter(results.values()))['test']['n']}.\n")
    Path("outputs/results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
