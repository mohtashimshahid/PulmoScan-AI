"""Step 4 - Evaluate the best checkpoint on the held-out TEST set (do this once, at the end).

  python -m src.evaluate --run runs/<run-name>

The decision threshold is chosen on the VALIDATION set (the highest threshold that still
catches >= target_sensitivity of malignant nodules), then applied unchanged to the test set.
Choosing it on the test set would be leakage.

Outputs in the run folder: metrics.json, roc_curve.png, confusion_matrix.png,
test_predictions.csv (used by gradcam.py for error analysis).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

from src.models import build_model
from src.train import make_loader, predict
from src.utils import get_device


def load_run(run_dir, device):
    ckpt = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["train"], pretrained=False)  # weights come from the checkpoint
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg, ckpt


def threshold_for_sensitivity(y, p, target):
    _, tpr, thr = roc_curve(y, p)
    idx = int(np.argmax(tpr >= target))  # first (= highest) threshold reaching the target
    return float(min(thr[idx], 1.0))


def binary_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2 * prec * sens / (prec + sens) if (prec + sens) else float("nan")
    return dict(threshold=thr, sensitivity=sens, specificity=spec, precision=prec, f1=f1,
                accuracy=(tp + tn) / len(y), tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))


def bootstrap_auc_ci(y, p, rounds, seed=0):
    rng = np.random.default_rng(seed)
    aucs = []
    for _ in range(rounds):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) == 2:
            aucs.append(roc_auc_score(y[idx], p[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def plot_roc(y, p, auc, out):
    fpr, tpr, _ = roc_curve(y, p)
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot(fpr, tpr, lw=2, label=f"test AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey", lw=1)
    ax.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
           title="ROC curve - test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_confusion(m, out):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center",
                color="white" if v > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1], ["benign", "malignant"])
    ax.set_yticks([0, 1], ["benign", "malignant"])
    ax.set(xlabel="Predicted", ylabel="Actual", title=f"Threshold {m['threshold']:.2f}")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder containing best.pt")
    args = ap.parse_args()
    run_dir = Path(args.run)
    device = get_device()

    model, cfg, ckpt = load_run(run_dir, device)
    _, val_dl = make_loader(cfg, "val", augment=False, shuffle=False)
    test_ds, test_dl = make_loader(cfg, "test", augment=False, shuffle=False)

    val_p, val_y = predict(model, val_dl, device)
    test_p, test_y = predict(model, test_dl, device)

    thr = threshold_for_sensitivity(val_y, val_p, cfg["eval"]["target_sensitivity"])
    m = binary_metrics(test_y, test_p, thr)
    auc = roc_auc_score(test_y, test_p)
    lo, hi = bootstrap_auc_ci(test_y, test_p, cfg["eval"]["bootstrap_rounds"])
    m.update(test_auc=auc, test_auc_ci95=[lo, hi], val_auc=float(ckpt["val_auc"]),
             best_epoch=int(ckpt["epoch"]), n_test=int(len(test_y)),
             n_test_malignant=int(test_y.sum()))

    with open(run_dir / "metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    plot_roc(test_y, test_p, auc, run_dir / "roc_curve.png")
    plot_confusion(m, run_dir / "confusion_matrix.png")

    preds = test_ds.df[["nodule_id", "patient_id", "diameter_mm", "malignancy_median", "label"]].copy()
    preds["prob_malignant"] = test_p
    preds["pred"] = (test_p >= thr).astype(int)
    preds.to_csv(run_dir / "test_predictions.csv", index=False)

    print(f"TEST  AUC {auc:.3f} (95% CI {lo:.3f}-{hi:.3f}) | n={len(test_y)} "
          f"({int(test_y.sum())} malignant)")
    print(f"threshold {thr:.3f} (picked on val for sensitivity >= "
          f"{cfg['eval']['target_sensitivity']:.0%})")
    print(f"sensitivity {m['sensitivity']:.3f} | specificity {m['specificity']:.3f} | "
          f"precision {m['precision']:.3f} | F1 {m['f1']:.3f}")
    print(f"confusion: TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']}")
    print(f"saved metrics.json, roc_curve.png, confusion_matrix.png, test_predictions.csv in {run_dir}")


if __name__ == "__main__":
    main()
