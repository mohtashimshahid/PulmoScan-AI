"""Sanity-check extracted patches against the original CT scans (run after extract_patches.py).

  python -m src.check_patches --config configs/default.yaml

For every nodule that has a saved patch, it reloads the CT and checks:
  * HU range of the raw scan and of the patch BEFORE normalization (should look like CT).
  * The saved patch equals normalize(raw patch), is 32^3, has no NaNs and is not empty.
  * Spacing + centring, using the radiologists' own outlines: each reader's 3D mask is
    resampled exactly like the CT. If spacing is right, the mask's volume counted in 1 mm^3
    voxels matches pylidc's volume in mm^3; if coordinates are right, the mask's centre of
    mass sits at the patch centre.
  * How much of the patch lay outside the scan (filled with air).

Writes reports/patch_stats.csv and reports/patch_check.png (10 random usable nodules,
axial / coronal / sagittal centre slices with the consensus outline drawn on top).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.extract_patches import load_volume_checked, normalize_hu, sample_patch
from src.utils import (load_config, patch_configparser_for_pylidc, patch_numpy_for_pylidc,
                       patch_pkg_resources_for_pylidc)


def consensus_mask(anns, shape):
    """Fraction of readers (0-1) that marked each voxel, on the full scan grid."""
    count = np.zeros(shape, np.float32)
    for a in anns:
        count[a.bbox()] += a.boolean_mask()
    return count / len(anns)


def outside_fraction(shape, center, spacing, p, target):
    """Fraction of patch voxels whose sample point falls outside the scan."""
    half = (p - 1) / 2.0
    offs = (np.arange(p) - half) * target
    inside = [((center[a] + offs / spacing[a]) >= 0) & ((center[a] + offs / spacing[a]) <= shape[a] - 1)
              for a in range(3)]
    inside3 = inside[0][:, None, None] & inside[1][None, :, None] & inside[2][None, None, :]
    return 1.0 - inside3.mean()


def check_scan(scan, vol, group, pdir, pre):
    """Check all saved patches of one scan (group = its metadata rows) against the CT volume.

    Returns (list of stat dicts, {nodule_id: (patch, outline mask)}).
    """
    p, tgt = pre["patch_size"], pre["spacing_mm"]
    rows, views = [], {}
    spacing = np.array([scan.pixel_spacing, scan.pixel_spacing, scan.slice_spacing], float)
    clusters = scan.cluster_annotations(verbose=False)  # same order as in extract_patches
    for _, r in group.iterrows():
        anns = clusters[int(r.nodule_id.rsplit("_n", 1)[1])]
        centre = np.mean([a.centroid for a in anns], axis=0)
        raw = sample_patch(vol, centre, spacing, p, tgt, pre["hu_min"])
        saved = np.load(pdir / f"{r.nodule_id}.npy").astype(np.float32)
        mask = sample_patch(consensus_mask(anns, vol.shape), centre, spacing, p, tgt, 0.0)
        reader_vols = [a.volume for a in anns]
        com = (np.array(np.nonzero(mask >= 0.5)).mean(axis=1) - (p - 1) / 2) * tgt \
            if (mask >= 0.5).any() else np.full(3, np.nan)
        rows.append(dict(
            nodule_id=r.nodule_id, patient_id=r.patient_id, label=r.label,
            n_annotations=r.n_annotations, diameter_mm=r.diameter_mm,
            scan_hu_min=vol.min(), scan_hu_max=vol.max(),
            pixel_spacing=scan.pixel_spacing, slice_spacing=scan.slice_spacing,
            raw_hu_min=raw.min(), raw_hu_max=raw.max(),
            norm_min=saved.min(), norm_max=saved.max(), shape=str(saved.shape),
            n_nan=int(np.isnan(saved).sum()), std=float(saved.std()),
            max_abs_diff_vs_recomputed=float(np.abs(saved - normalize_hu(raw, pre["hu_min"], pre["hu_max"])).max()),
            outside_scan_frac=outside_fraction(vol.shape, centre, spacing, p, tgt),
            mask_vox_1mm=int((mask >= 0.5).sum()), reader_volume_mm3=float(np.mean(reader_vols)),
            mask_touches_border=bool((mask >= 0.5)[[0, -1]].any() or (mask >= 0.5)[:, [0, -1]].any()
                                     or (mask >= 0.5)[:, :, [0, -1]].any()),
            com_offset_mm=float(np.linalg.norm(com)),
            malignancy_scores=r.malignancy_scores, malignancy_median=r.malignancy_median,
        ))
        views[r.nodule_id] = (saved, mask)
    return rows, views


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--n-figure", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(args.config)
    paths, pre, lab = cfg["paths"], cfg["preprocess"], cfg["labels"]
    p = pre["patch_size"]

    patch_numpy_for_pylidc()
    patch_pkg_resources_for_pylidc()
    patch_configparser_for_pylidc()
    import pylidc as pl

    meta = pd.read_csv(paths["metadata_csv"])
    pdir = Path(paths["patches_dir"])
    meta = meta[meta.nodule_id.map(lambda n: (pdir / f"{n}.npy").exists())]
    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)

    rows, views = [], {}
    for scan_id, group in meta.groupby("scan_id"):
        scan = pl.query(pl.Scan).filter(pl.Scan.id == int(scan_id)).first()
        vol = load_volume_checked(scan)
        scan_rows, scan_views = check_scan(scan, vol, group, pdir, pre)
        rows += scan_rows
        views.update(scan_views)
        print(f"  checked scan {scan.patient_id} ({len(group)} nodules)")

    st = pd.DataFrame(rows)
    st["volume_ratio"] = st.mask_vox_1mm / st.reader_volume_mm3
    st.to_csv(out_dir / "patch_stats.csv", index=False)

    usable = st[(st.n_annotations >= lab["min_annotations"]) & (st.label >= 0)]
    print(f"\nnodules checked     : {len(st)} ({len(usable)} usable)")
    print(f"patch shapes        : {st['shape'].value_counts().to_dict()}")
    print(f"scan HU range       : {st.scan_hu_min.min():.0f} .. {st.scan_hu_max.max():.0f}")
    print(f"patch HU (raw)      : {st.raw_hu_min.min():.0f} .. {st.raw_hu_max.max():.0f}")
    print(f"patch after norm    : {st.norm_min.min():.3f} .. {st.norm_max.max():.3f}")
    print(f"NaN voxels          : {st.n_nan.sum()}")
    print(f"flat patches (std<0.01): {(st['std'] < 0.01).sum()}")
    print(f"max |saved - recomputed|: {st.max_abs_diff_vs_recomputed.max():.4f}  (float16 rounding ~0.0005)")
    print(f"patches partly outside scan: {(st.outside_scan_frac > 0).sum()} "
          f"(max {st.outside_scan_frac.max():.1%} of voxels)")
    small = st.reader_volume_mm3 >= 30  # ratio is noisy for tiny nodules
    print(f"volume ratio (mask vox / reader mm^3), nodules >= 30 mm^3: "
          f"median {st[small].volume_ratio.median():.2f}, IQR "
          f"{st[small].volume_ratio.quantile(.25):.2f}-{st[small].volume_ratio.quantile(.75):.2f}")
    print(f"centre-of-mass offset from patch centre: median {st.com_offset_mm.median():.2f} mm, "
          f"max {st.com_offset_mm.max():.2f} mm")
    print(f"outline touches patch border (nodule bigger than / cut by the 32 mm box): "
          f"{st.mask_touches_border.sum()}")

    # Figure: random usable nodules, 3 orthogonal centre slices with consensus outline.
    pick = usable.sample(min(args.n_figure, len(usable)), random_state=args.seed)
    c = p // 2
    fig, axes = plt.subplots(len(pick), 3, figsize=(6.6, 2.35 * len(pick)), squeeze=False)
    for row_axes, (_, r) in zip(axes, pick.iterrows()):
        saved, mask = views[r.nodule_id]
        planes = [("axial", saved[:, :, c], mask[:, :, c]),
                  ("coronal", saved[c, :, :].T, mask[c, :, :].T),
                  ("sagittal", saved[:, c, :].T, mask[:, c, :].T)]
        for ax, (name, img, m) in zip(row_axes, planes):
            ax.imshow(img, cmap="gray", vmin=0, vmax=1, origin="lower" if name != "axial" else "upper")
            if m.max() >= 0.5:
                ax.contour(m, levels=[0.5], colors="lime", linewidths=0.7)  # same pixel coords as imshow
            ax.axhline(c - 0.5, color="red", lw=0.4, alpha=0.6)
            ax.axvline(c - 0.5, color="red", lw=0.4, alpha=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            if name == "axial":
                lbl = {0: "benign", 1: "malignant"}[int(r.label)]
                ax.set_ylabel(f"{r.patient_id[-4:]} | {lbl}\nscores {r.malignancy_scores} "
                              f"(med {r.malignancy_median:g})\n{r.diameter_mm:.1f} mm", fontsize=6.5)
            ax.set_title(name, fontsize=7)
    fig.suptitle("Random usable patches (32 mm). Green = radiologist outline (>=50% of readers),\n"
                 "red = patch centre", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.975))  # leave room for the two-line title
    fig.savefig(out_dir / "patch_check.png", dpi=140)
    print(f"\nsaved {out_dir / 'patch_check.png'} and {out_dir / 'patch_stats.csv'}")


if __name__ == "__main__":
    main()
