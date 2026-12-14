"""Evaluate trained checkpoints on the held-out test set.

    python src/evaluate.py            # all experiments, all seeds found in checkpoints/

Writes outputs/results.json. Every number comes from running the saved checkpoints;
nothing is hard-coded.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader

from dataset import EXPERIMENTS, ScrapbookDataset, eval_tf
from models import CLASSES, build_model
from train import get_device

EXPS = list(EXPERIMENTS)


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


def main():
    device = get_device()
    results = {}
    data = {(split, d): ScrapbookDataset(split, eval_tf, image_dir=d) for split in ("val", "test")
            for d in {EXPERIMENTS[e][1] for e in EXPS} if Path("data", d).exists()}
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
                # Per-image test predictions (first seed) for error analysis.
                pred = probs_all[0].argmax(1)
                results[exp]["test"]["errors_seed0"] = [
                    {"file": ds.df["file"][i], "true": CLASSES[y[i]], "pred": CLASSES[pred[i]],
                     "confidence": round(float(probs_all[0][i].max()), 3)} for i in np.where(pred != y)[0]]
    for exp in results:
        runs = [json.load(open(p)) for p in sorted(Path("outputs/runs").glob(f"{exp}_seed*.json"))]
        results[exp]["training"] = [{k: r[k] for k in ("seed", "best_epoch", "epochs_run", "best_val_loss", "best_val_acc", "seconds")} for r in runs]

    Path("outputs").mkdir(exist_ok=True)
    json.dump(results, open("outputs/results.json", "w"), indent=1)
    for exp, r in results.items():
        t = r["test"]["summary"]
        print(f"{exp:12s} val {r['val']['summary']['accuracy']['mean']:.3f}  "
              f"test {t['accuracy']['mean']:.3f} ± {t['accuracy']['std']:.3f}  macro F1 {t['macro_f1']['mean']:.3f}")


if __name__ == "__main__":
    main()
