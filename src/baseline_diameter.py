"""Diameter-only baseline: "the bigger the nodule, the more suspicious".

  python -m src.baseline_diameter --config configs/default.yaml

Why: in LIDC-IDRI, size alone predicts the radiologists' malignancy rating very well. A CNN is
only interesting if it beats this. The score is just diameter_mm, so nothing is fitted (AUC only
depends on the ranking). The threshold is chosen on VALIDATION exactly like evaluate.py does,
then applied once to the test set. Saves runs/diameter_baseline/metrics.json.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from src.evaluate import binary_metrics, bootstrap_auc_ci
from src.utils import load_config


def threshold_mm_for_sensitivity(y, diam, target):
    """Same rule as evaluate.threshold_for_sensitivity, but without its cap at 1.0
    (that cap is for probabilities; diameters are in mm and are usually > 1)."""
    _, tpr, thr = roc_curve(y, diam)
    return float(thr[int(np.argmax(tpr >= target))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    splits = Path(cfg["paths"]["splits_dir"])
    val = pd.read_csv(splits / "val.csv")
    test = pd.read_csv(splits / "test.csv")

    thr_mm = threshold_mm_for_sensitivity(val.label.to_numpy(), val.diameter_mm.to_numpy(),
                                       cfg["eval"]["target_sensitivity"])
    y, s = test.label.to_numpy(), test.diameter_mm.to_numpy()
    m = binary_metrics(y, s, thr_mm)
    auc = roc_auc_score(y, s)
    lo, hi = bootstrap_auc_ci(y, s, cfg["eval"]["bootstrap_rounds"])  # same seed as evaluate.py
    m.update(threshold_mm=m.pop("threshold"), test_auc=auc, test_auc_ci95=[lo, hi],
             val_auc=float(roc_auc_score(val.label, val.diameter_mm)), n_test=int(len(y)),
             n_test_malignant=int(y.sum()))

    out = Path(cfg["paths"]["runs_dir"]) / "diameter_baseline"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    print(f"DIAMETER-ONLY  test AUC {auc:.3f} (95% CI {lo:.3f}-{hi:.3f}) | n={len(y)} ({int(y.sum())} malignant)")
    print(f"threshold {thr_mm:.1f} mm (picked on val for sensitivity >= "
          f"{cfg['eval']['target_sensitivity']:.0%})")
    print(f"sensitivity {m['sensitivity']:.3f} | specificity {m['specificity']:.3f} | F1 {m['f1']:.3f}")
    print(f"confusion: TP={m['tp']} FN={m['fn']} FP={m['fp']} TN={m['tn']} -> {out / 'metrics.json'}")


if __name__ == "__main__":
    main()
