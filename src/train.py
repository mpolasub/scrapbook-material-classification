"""Train one experiment.

    python src/train.py --exp baseline   # Exp 1: 3-block CNN, no augmentation
    python src/train.py --exp augment    # Exp 2: same CNN + train-time augmentation
    python src/train.py --exp deeper     # Exp 3: 4-block CNN + same augmentation
    python src/train.py --exp sam_crop          # Exp 4: Exp 1 trained on SAM 2 crops
    python src/train.py --exp sam_crop_augment  # Exp 5: Exp 2 trained on SAM 2 crops
    python src/train.py --exp aug_rrc           # ablation: one augmentation at a time
                                                # (aug_rrc, aug_flip, aug_rot, aug_color)

Only the factor under study changes between experiments; splits, optimiser, schedule,
early stopping and seeds are identical. Model selection uses validation loss only.
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import EXPERIMENTS, ScrapbookDataset, eval_tf
from models import build_model


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, loss_fn, device, opt=None):
    model.train(opt is not None)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if opt is not None:
                opt.zero_grad()
                loss.backward()
                opt.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
    return loss_sum / total, correct / total


def train(exp, seed=0, epochs=80, patience=15, lr=1e-3, weight_decay=1e-4, batch_size=32, root="data"):
    set_seed(seed)
    device = get_device()
    train_tf, image_dir = EXPERIMENTS[exp]
    g = torch.Generator().manual_seed(seed)
    train_dl = DataLoader(ScrapbookDataset("train", train_tf, root, image_dir), batch_size=batch_size, shuffle=True, generator=g)
    val_dl = DataLoader(ScrapbookDataset("val", eval_tf, root, image_dir), batch_size=64)

    model = build_model(exp).to(device)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    ckpt = Path("checkpoints") / f"{exp}_seed{seed}.pt"
    ckpt.parent.mkdir(exist_ok=True)
    hist = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}
    best_val, best_epoch, t0 = float("inf"), -1, time.time()
    for ep in range(epochs):
        tl, ta = run_epoch(model, train_dl, loss_fn, device, opt)
        vl, va = run_epoch(model, val_dl, loss_fn, device)
        for k, v in zip(hist, (tl, ta, vl, va)):
            hist[k].append(v)
        if vl < best_val:
            best_val, best_epoch = vl, ep
            torch.save({"model": model.state_dict(), "exp": exp, "seed": seed, "epoch": ep}, ckpt)
        print(f"[{exp} s{seed}] ep {ep + 1:02d} train {tl:.3f}/{ta:.3f}  val {vl:.3f}/{va:.3f}"
              + ("  *" if best_epoch == ep else ""))
        if ep - best_epoch >= patience:  # early stopping
            break

    out = Path("outputs") / "runs"
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"exp": exp, "seed": seed, "best_epoch": best_epoch + 1, "best_val_loss": best_val,
               "best_val_acc": hist["val_acc"][best_epoch], "epochs_run": len(hist["val_loss"]),
               "seconds": round(time.time() - t0, 1), "device": str(device),
               "hparams": {"lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
                           "max_epochs": epochs, "patience": patience},
               "history": hist}, open(out / f"{exp}_seed{seed}.json", "w"), indent=1)
    return ckpt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=80)
    a = ap.parse_args()
    for s in a.seeds:
        train(a.exp, seed=s, epochs=a.epochs)
