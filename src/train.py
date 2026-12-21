"""Step 3 - Train a nodule classifier.

  python -m src.train --config configs/default.yaml                     # 2.5D ResNet18
  python -m src.train --config configs/default.yaml --mode 3d           # small 3D CNN
  python -m src.train --config configs/default.yaml --seed 1 --run-name r18_seed1

Saves to runs/<run-name>/: best.pt (highest validation AUC), history.csv, config.yaml.
Model selection uses VALIDATION AUC only. The test set is never touched here.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.dataset import NoduleDataset
from src.models import build_model
from src.utils import get_device, load_config, seed_worker, set_seed


def make_loader(cfg, split, augment, shuffle):
    paths, tr = cfg["paths"], cfg["train"]
    ds = NoduleDataset(Path(paths["splits_dir"]) / f"{split}.csv", paths["patches_dir"],
                       mode=tr["mode"], augment=augment)
    g = torch.Generator().manual_seed(tr["seed"])
    return ds, DataLoader(ds, batch_size=tr["batch_size"], shuffle=shuffle,
                          num_workers=tr["num_workers"], worker_init_fn=seed_worker, generator=g,
                          pin_memory=torch.cuda.is_available())


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def predict(model, loader, device):
    """Return (probabilities, labels) as numpy arrays, in dataset order."""
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        probs.append(torch.sigmoid(model(x.to(device))).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def safe_auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--mode", choices=["2.5d", "3d"])
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--run-name")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tr = cfg["train"]
    if args.mode:
        tr["mode"] = args.mode
    if args.epochs:
        tr["epochs"] = args.epochs
    if args.seed is not None:
        tr["seed"] = args.seed
    set_seed(tr["seed"])
    device = get_device()

    run_name = args.run_name or f"{tr['mode'].replace('.', '')}_seed{tr['seed']}_{time.strftime('%Y%m%d-%H%M')}"
    run_dir = Path(cfg["paths"]["runs_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    train_ds, train_dl = make_loader(cfg, "train", augment=True, shuffle=True)
    _, val_dl = make_loader(cfg, "val", augment=False, shuffle=False)

    # Class imbalance: weight the malignant class by (#benign / #malignant).
    n_pos = int(train_ds.labels.sum())
    n_neg = len(train_ds) - n_pos
    pos_weight = torch.tensor(n_neg / max(n_pos, 1), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    print(f"device={device} | mode={tr['mode']} | train {len(train_ds)} "
          f"({n_pos} malignant, {n_neg} benign) | pos_weight={pos_weight.item():.2f}")

    model = build_model(tr).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=tr["epochs"])

    best_auc, bad_epochs, history = -1.0, 0, []
    for epoch in range(1, tr["epochs"] + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_dl, criterion, optimizer, device)
        scheduler.step()
        val_p, val_y = predict(model, val_dl, device)
        val_loss = nn.functional.binary_cross_entropy(
            torch.tensor(val_p).clamp(1e-6, 1 - 1e-6), torch.tensor(val_y)).item()
        val_auc = safe_auc(val_y, val_p)

        improved = val_auc > best_auc
        if improved:
            best_auc, bad_epochs = val_auc, 0
            torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch,
                        "val_auc": val_auc}, run_dir / "best.pt")
        else:
            bad_epochs += 1

        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss, val_auc=val_auc,
                            lr=optimizer.param_groups[0]["lr"]))
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(f"epoch {epoch:3d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | "
              f"val_auc {val_auc:.4f}{' *' if improved else ''} | {time.time() - t0:.0f}s")

        if bad_epochs >= tr["patience"]:
            print(f"early stopping: no val AUC improvement for {tr['patience']} epochs")
            break

    print(f"\nbest val AUC {best_auc:.4f} -> {run_dir / 'best.pt'}")
    print(f"next: python -m src.evaluate --run {run_dir}")


if __name__ == "__main__":
    main()
