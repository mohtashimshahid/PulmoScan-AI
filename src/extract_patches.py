"""Step 1 - Build nodule metadata and extract 3D patches from LIDC-IDRI.

Two modes:

  # A) Labels only - needs NO CT download (annotations ship inside pylidc).
  #    Use this first to see the class balance and decide which patients to download.
  python -m src.extract_patches --config configs/default.yaml --labels-only

  # B) Full extraction - needs the LIDC-IDRI DICOM files on disk.
  python -m src.extract_patches --config configs/default.yaml
  python -m src.extract_patches --config configs/default.yaml --max-scans 50   # quick subset

What it does for each nodule:
  1. Groups the (up to 4) radiologist annotations that refer to the same nodule.
  2. Takes the median malignancy rating (1-5) and the mean diameter.
  3. (full mode) Samples a 32x32x32 cube at 1 mm spacing around the nodule centre,
     clips HU to [-1000, 400], scales to [0, 1] and saves it as .npy (float16).

metadata.csv is UPDATED, not replaced: rows from this run replace rows with the same
nodule_id, and every other row is kept. So you can download and extract in batches
(e.g. 50 patients at a time, deleting the DICOMs in between) without losing earlier rows.
Pass --overwrite to start the file from scratch instead.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from src.utils import (label_from_median, load_config, patch_configparser_for_pylidc,
                       patch_numpy_for_pylidc, patch_pkg_resources_for_pylidc)


METADATA_COLUMNS = ["nodule_id", "patient_id", "scan_id", "n_annotations", "malignancy_scores",
                    "malignancy_median", "diameter_mm", "label"]


def ensure_pylidc_config(dicom_dir):
    """pylidc finds the DICOM files through a small config file in your home folder."""
    name = "pylidc.conf" if os.name == "nt" else ".pylidcrc"
    rc = Path.home() / name
    if rc.exists():
        print(f"[info] using existing pylidc config: {rc}")
        return
    rc.write_text(f"[dicom]\npath = {dicom_dir}\nwarn = True\n")
    print(f"[info] wrote pylidc config: {rc} -> {dicom_dir}")


def find_pylidc_dicom_root(config_dicom_dir):
    """Return the DICOM folder pylidc will ACTUALLY read (the path in pylidc.conf).

    ensure_pylidc_config never overwrites an existing pylidc.conf, so it can disagree with
    configs/default.yaml. Warn loudly if it does, because pylidc follows pylidc.conf.
    """
    from pylidc.Scan import _get_dicom_file_path_from_config_file  # pylidc's own reader

    root = Path(_get_dicom_file_path_from_config_file())
    if root.resolve() != Path(config_dicom_dir).resolve():
        print(f"[warn] pylidc.conf points to {root}, but the config says {config_dicom_dir}. "
              f"pylidc uses pylidc.conf: edit or delete it if that's wrong.")
    if not root.is_dir():
        raise SystemExit(f"DICOM folder not found: {root} (check pylidc.conf / lidc_dicom_dir)")
    return root


def load_volume_checked(scan):
    """Load a scan as a HU volume (row, col, slice), refusing incomplete downloads.

    pylidc's scan.to_volume() stacks whatever .dcm files it finds. If some slices are
    missing (download still running or interrupted), the nodule's slice index points at
    the wrong slice or past the end, and the patch comes out blank or wrong WITHOUT any
    error. scan.slice_zvals (from pylidc's database) lists every slice the full scan has,
    so the loaded slices must match it one-for-one.
    """
    images = scan.load_all_dicom_images(verbose=False)  # sorted by z
    zs = np.array([float(im.ImagePositionPatient[2]) for im in images])
    expected = np.asarray(scan.slice_zvals, dtype=float)
    if len(zs) != len(expected) or not np.allclose(zs, expected, atol=0.01):
        raise ValueError(f"incomplete scan: {len(zs)} of {len(expected)} slices on disk")
    return np.stack([im.pixel_array * im.RescaleSlope + im.RescaleIntercept for im in images],
                    axis=-1).astype(np.float32)


def sample_patch(volume, center_ijk, spacing_ijk, patch_size, target_spacing, fill_value):
    """Sample a cube of patch_size^3 voxels at target_spacing mm around center_ijk.

    Resampling and cropping happen in one interpolation step, so we never resample the
    whole (large) CT volume. Voxels outside the scan are filled with fill_value (air).
    """
    half = (patch_size - 1) / 2.0
    offsets_mm = (np.arange(patch_size) - half) * target_spacing
    axes = [center_ijk[a] + offsets_mm / spacing_ijk[a] for a in range(3)]
    coords = np.stack(np.meshgrid(*axes, indexing="ij"))
    return map_coordinates(volume, coords, order=1, mode="constant", cval=fill_value)


def normalize_hu(patch, hu_min, hu_max):
    return np.clip((patch - hu_min) / (hu_max - hu_min), 0.0, 1.0)


def extract_nodules(scan, nodules, volume, pre, lab, patches_dir):
    """Label every nodule of one scan and (if volume is given) save its patch as .npy.

    Returns one metadata row (dict) per nodule. volume=None means labels only.
    """
    spacing = np.array([scan.pixel_spacing, scan.pixel_spacing, scan.slice_spacing], float)
    rows = []
    for n_idx, anns in enumerate(nodules):
        scores = [int(a.malignancy) for a in anns]
        median = float(np.median(scores))
        nodule_id = f"{scan.patient_id}_scan{scan.id}_n{n_idx}"
        rows.append(
            dict(
                nodule_id=nodule_id,
                patient_id=scan.patient_id,
                scan_id=scan.id,
                n_annotations=len(anns),
                malignancy_scores=";".join(map(str, scores)),
                malignancy_median=median,
                diameter_mm=round(float(np.mean([a.diameter for a in anns])), 2),
                label=label_from_median(median, lab["benign_max"], lab["malignant_min"]),
            )
        )
        if volume is not None:
            centre = np.mean([a.centroid for a in anns], axis=0)
            patch = sample_patch(
                volume, centre, spacing, pre["patch_size"], pre["spacing_mm"], pre["hu_min"]
            )
            patch = normalize_hu(patch, pre["hu_min"], pre["hu_max"])
            np.save(patches_dir / f"{nodule_id}.npy", patch.astype(np.float16))
    return rows


def merge_metadata(csv_path, new, overwrite=False):
    """Combine this run's rows with the existing metadata.csv.

    A nodule that appears in both keeps the NEW row (fresh values from this run).
    Returns (merged dataframe, number of old rows kept).
    """
    csv_path = Path(csv_path)
    if overwrite or not csv_path.exists():
        return new.reset_index(drop=True), 0
    old = pd.read_csv(csv_path)
    if len(new):
        old = old[~old.nodule_id.isin(new.nodule_id)]
    merged = pd.concat([old, new], ignore_index=True)
    merged = merged.sort_values(["patient_id", "scan_id", "nodule_id"]).reset_index(drop=True)
    return merged, len(old)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--labels-only", action="store_true", help="build metadata.csv without CT files")
    ap.add_argument("--max-scans", type=int, default=None,
                    help="process only the first N scans (in full mode: the first N downloaded)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace metadata.csv instead of merging this run into it")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths, pre, lab = cfg["paths"], cfg["preprocess"], cfg["labels"]

    patch_numpy_for_pylidc()
    patch_pkg_resources_for_pylidc()
    patch_configparser_for_pylidc()
    if not args.labels_only:
        ensure_pylidc_config(paths["lidc_dicom_dir"])
    import pylidc as pl  # imported after the patches / config file

    patches_dir = Path(paths["patches_dir"])
    patches_dir.mkdir(parents=True, exist_ok=True)
    Path(paths["metadata_csv"]).parent.mkdir(parents=True, exist_ok=True)

    scans = pl.query(pl.Scan).order_by(pl.Scan.patient_id).all()
    n_not_downloaded = 0
    if not args.labels_only:
        # Keep only scans whose patient folder is on disk, so a batch of 50 downloaded patients
        # doesn't spend ~10 min clustering annotations for the ~970 scans that aren't there.
        dicom_root = find_pylidc_dicom_root(paths["lidc_dicom_dir"])
        on_disk = [s for s in scans if (dicom_root / s.patient_id).is_dir()]
        n_not_downloaded = len(scans) - len(on_disk)
        scans = on_disk
        print(f"[info] {len(scans)} scans downloaded in {dicom_root}, "
              f"{n_not_downloaded} not downloaded (skipped)")
    if args.max_scans:
        scans = scans[: args.max_scans]

    rows, failed = [], []
    for i, scan in enumerate(scans, 1):
        try:
            nodules = scan.cluster_annotations(verbose=False)
            if not nodules:
                continue
            volume = None
            if not args.labels_only:
                volume = load_volume_checked(scan)  # HU, axes (row, col, slice)
            rows += extract_nodules(scan, nodules, volume, pre, lab, patches_dir)
        except Exception as e:  # one broken scan should not stop the whole run
            failed.append(scan.patient_id)
            print(f"[skip] {scan.patient_id}: {type(e).__name__}: {e}")

        if i % 25 == 0 or i == len(scans):
            print(f"  processed {i}/{len(scans)} scans, {len(rows)} nodules so far")

    new = pd.DataFrame(rows, columns=METADATA_COLUMNS)  # columns given so an empty run still works
    df, n_kept = merge_metadata(paths["metadata_csv"], new, overwrite=args.overwrite)
    df.to_csv(paths["metadata_csv"], index=False)

    usable = df[(df.n_annotations >= lab["min_annotations"]) & (df.label >= 0)]
    print("\n=== Summary ===")
    print(f"scans processed : {len(scans)} ({len(failed)} failed)")
    if not args.labels_only:
        print(f"not downloaded  : {n_not_downloaded} scans (skipped, no patient folder)")
    print(f"this run        : {len(new)} nodules")
    print(f"kept from before: {n_kept} nodules (not in this run)")
    print("--- whole metadata.csv ---")
    print(f"nodules total   : {len(df)} from {df.patient_id.nunique()} patients")
    print(f"usable nodules  : {len(usable)} (>= {lab['min_annotations']} readers, unambiguous label)")
    print(f"  benign (0)    : {(usable.label == 0).sum()}")
    print(f"  malignant (1) : {(usable.label == 1).sum()}")
    print(f"  patients      : {usable.patient_id.nunique()}")
    print(f"metadata saved  : {paths['metadata_csv']}")


if __name__ == "__main__":
    main()
