"""Step 2 - Patient-level train / val / test split.

  python -m src.splits --config configs/default.yaml    # plan (no patches yet) or full run
  python -m src.splits --config configs/pilot50.yaml    # partial download -> data/splits_50pt

patients_needed.txt (the download plan) is only written while no patches exist. Once patches
exist it is never touched, and splits.py refuses to overwrite the planning splits unless every
planned patient has patches (override with --allow-partial).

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
    ap.add_argument("--allow-partial", action="store_true",
                    help="replace the planning splits even if not every planned patient has patches")
    args = ap.parse_args()
    cfg = load_config(args.config)
    lab, sp = cfg["labels"], cfg["split"]

    df = pd.read_csv(cfg["paths"]["metadata_csv"])
    df = df[(df.n_annotations >= lab["min_annotations"]) & (df.label >= 0)].reset_index(drop=True)

    patches_dir = Path(cfg["paths"]["patches_dir"])
    has_patch = df.nodule_id.map(lambda n: (patches_dir / f"{n}.npy").exists())
    planning = not has_patch.any()  # no patches yet = planning the download from labels only
    out = Path(cfg["paths"]["splits_dir"])
    plan_file = out / "patients_needed.txt"
    if not planning and plan_file.exists() and not args.allow_partial:
        planned = set(plan_file.read_text().split())
        ready = set(df.patient_id[has_patch])
        if not planned <= ready:
            raise SystemExit(
                f"{out} holds the download plan ({len(planned)} patients) but only "
                f"{len(planned & ready)} of them have patches. Writing splits here would replace "
                f"the planning splits.\n  For a partial run use a separate splits_dir, e.g. "
                f"--config configs/pilot50.yaml\n  To replace them anyway (e.g. a few scans failed "
                f"in the full run), add --allow-partial.")
    if not planning:
        if (~has_patch).any():
            print(f"[info] dropping {(~has_patch).sum()} nodules without an extracted patch")
        df = df[has_patch].reset_index(drop=True)
    else:
        print("[warn] no patches found - splitting from labels only (fine for planning)")

    train, val, test = make_splits(df, sp["test_size"], sp["val_size"], sp["seed"])

    # Safety check: no patient may appear in two splits.
    p_tr, p_va, p_te = set(train.patient_id), set(val.patient_id), set(test.patient_id)
    assert not (p_tr & p_va) and not (p_tr & p_te) and not (p_va & p_te), "patient leakage!"

    out.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out / f"{name}.csv", index=False)
        print(
            f"{name:5s}: {len(part):4d} nodules | {part.patient_id.nunique():4d} patients | "
            f"malignant {part.label.mean():.1%}"
        )
    print(f"no patient overlap between splits - saved to {out}/")
    patients = "\n".join(sorted(p_tr | p_va | p_te)) + "\n"
    n = len(p_tr | p_va | p_te)
    if planning:
        # The download plan: only written from labels, before any patches exist.
        (out / "patients_needed.txt").write_text(patients)
        print(f"{n} patients actually needed -> {out / 'patients_needed.txt'} "
              f"(download only these to save disk space)")
    else:
        # After extraction, never touch patients_needed.txt: a partial download (e.g. 50 patients)
        # would otherwise replace the full download plan.
        (out / "patients_in_splits.txt").write_text(patients)
        print(f"{n} patients in these splits -> {out / 'patients_in_splits.txt'} "
              f"(patients_needed.txt left unchanged)")


if __name__ == "__main__":
    main()
