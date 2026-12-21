"""Step 2 - Patient-level train / val / test split.

  python -m src.splits --config configs/default.yaml

Why patient-level? One patient can have several nodules (and sometimes several scans).
If nodules from the same patient land in both train and test, the model can recognise
the patient's scanner / anatomy instead of the nodule, and the test score is inflated.
StratifiedGroupKFold keeps every patient in exactly one split while keeping the
benign/malignant ratio similar across splits.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.utils import load_config


def make_splits(df, test_size, val_size, seed):
    n_test_folds = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_test_folds, shuffle=True, random_state=seed)
    trval_idx, test_idx = next(sgkf.split(df, df.label, groups=df.patient_id))
    trval, test = df.iloc[trval_idx], df.iloc[test_idx]

    n_val_folds = max(2, round((1 - test_size) / val_size))
    sgkf = StratifiedGroupKFold(n_splits=n_val_folds, shuffle=True, random_state=seed)
    tr_idx, val_idx = next(sgkf.split(trval, trval.label, groups=trval.patient_id))
    return trval.iloc[tr_idx], trval.iloc[val_idx], test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    lab, sp = cfg["labels"], cfg["split"]

    df = pd.read_csv(cfg["paths"]["metadata_csv"])
    df = df[(df.n_annotations >= lab["min_annotations"]) & (df.label >= 0)].reset_index(drop=True)

    patches_dir = Path(cfg["paths"]["patches_dir"])
    has_patch = df.nodule_id.map(lambda n: (patches_dir / f"{n}.npy").exists())
    if has_patch.any():
        if (~has_patch).any():
            print(f"[info] dropping {(~has_patch).sum()} nodules without an extracted patch")
        df = df[has_patch].reset_index(drop=True)
    else:
        print("[warn] no patches found - splitting from labels only (fine for planning)")

    train, val, test = make_splits(df, sp["test_size"], sp["val_size"], sp["seed"])

    # Safety check: no patient may appear in two splits.
    p_tr, p_va, p_te = set(train.patient_id), set(val.patient_id), set(test.patient_id)
    assert not (p_tr & p_va) and not (p_tr & p_te) and not (p_va & p_te), "patient leakage!"

    out = Path(cfg["paths"]["splits_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False)
        print(
            f"{name:5s}: {len(part):4d} nodules | {part.patient_id.nunique():4d} patients | "
            f"malignant {part.label.mean():.1%}"
        )
    needed = sorted(p_tr | p_va | p_te)
    (out / "patients_needed.txt").write_text("\n".join(needed) + "\n")
    print(f"no patient overlap between splits - saved to {out}/")
    print(f"{len(needed)} patients actually needed -> {out / 'patients_needed.txt'} "
          f"(download only these to save disk space)")


if __name__ == "__main__":
    main()
