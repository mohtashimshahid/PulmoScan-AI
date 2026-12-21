"""Generate FAKE nodule patches to smoke-test the pipeline without downloading LIDC-IDRI.

  python -m src.make_synthetic --config configs/synthetic.yaml

Benign fakes are small smooth spheres; malignant fakes are larger, lobulated and spiky.
Sizes overlap on purpose so the task is not trivial. This data only proves the code runs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils import label_from_median, load_config


def make_nodule(p, malignant, rng):
    vol = rng.normal(0.08, 0.03, (p, p, p))  # lung tissue is mostly air (about -900 HU)
    for _ in range(rng.integers(2, 5)):  # small vessel-like blobs as distractors
        c = rng.uniform(4, p - 4, 3)
        zz, yy, xx = np.mgrid[:p, :p, :p]
        d = np.sqrt((zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
        vol += 0.4 * np.exp(-(d / rng.uniform(1, 2)) ** 2)

    zz, yy, xx = np.mgrid[:p, :p, :p] - (p - 1) / 2 + rng.normal(0, 1, 3)[:, None, None, None]
    r = np.sqrt(zz ** 2 + yy ** 2 + xx ** 2) + 1e-6
    theta, phi = np.arccos(zz / r), np.arctan2(yy, xx)
    if malignant:
        radius = rng.uniform(4.5, 9.0)
        k1, k2 = rng.integers(3, 7, 2)
        bumps = 0.30 * np.sin(k1 * theta) * np.cos(k2 * phi + rng.uniform(0, 6.3))
    else:
        radius = rng.uniform(2.5, 6.0)
        bumps = 0.06 * np.sin(2 * theta) * np.cos(2 * phi)
    edge = radius * (1 + bumps)
    vol += 0.65 / (1 + np.exp((r - edge) / 0.6))  # soft-tissue density, soft edge
    vol += rng.normal(0, 0.02, vol.shape)
    return np.clip(vol, 0, 1).astype(np.float16), 2 * radius


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synthetic.yaml")
    ap.add_argument("--patients", type=int, default=150)
    args = ap.parse_args()
    cfg = load_config(args.config)
    lab, p = cfg["labels"], cfg["preprocess"]["patch_size"]
    rng = np.random.default_rng(0)

    out = Path(cfg["paths"]["patches_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(args.patients):
        pid = f"SYNTH-{i:04d}"
        for n in range(rng.integers(1, 4)):
            kind = rng.choice(["benign", "malignant", "ambiguous"], p=[0.6, 0.3, 0.1])
            base = {"benign": [1, 2], "malignant": [4, 5], "ambiguous": [3]}[kind]
            scores = list(rng.choice(base, size=rng.integers(1, 5)))
            median = float(np.median(scores))
            vol, diam = make_nodule(p, kind == "malignant", rng)
            nid = f"{pid}_scan0_n{n}"
            np.save(out / f"{nid}.npy", vol)
            rows.append(dict(nodule_id=nid, patient_id=pid, scan_id=0, n_annotations=len(scores),
                             malignancy_scores=";".join(map(str, scores)), malignancy_median=median,
                             diameter_mm=round(diam, 2),
                             label=label_from_median(median, lab["benign_max"], lab["malignant_min"])))
    df = pd.DataFrame(rows)
    df.to_csv(cfg["paths"]["metadata_csv"], index=False)
    print(f"wrote {len(df)} synthetic nodules for {args.patients} patients -> {out}")


if __name__ == "__main__":
    main()
