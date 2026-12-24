"""Download LIDC-IDRI a few patients at a time, so the full dataset never has to fit on disk.

  python -m src.extract_in_chunks                  # run (or continue) the whole job
  python -m src.extract_in_chunks --max-patients 3 # small trial
  python -m src.extract_in_chunks --status         # how far along is it?

For every chunk of patients in data/splits/patients_needed.txt that isn't done yet:
  1. Download their CT scans from the NCI Imaging Data Commons (public, no login).
  2. Cut out the nodule patches (same code as extract_patches.py).
  3. Check each patch against the CT, using the same measurements as check_patches.py.
     This has to happen now, because the CT is gone afterwards.
  4. Delete that patient's CT scan ONLY if every check passed.

Safe to stop at any time (Ctrl+C, sleep, lost internet): run it again and it continues.
Downloads go to their own folder (--work-dir). Nothing outside that folder is ever deleted,
so the first 50 patients in D:/LIDC-IDRI are not touched. metadata.csv is only read: it already
has every nodule from the --labels-only run, and we check that the fresh labels match it.
"""
import argparse
import ctypes
import csv
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from src.check_patches import check_scan
from src.extract_patches import extract_nodules, load_volume_checked
from src.utils import (load_config, patch_configparser_for_pylidc, patch_numpy_for_pylidc,
                       patch_pkg_resources_for_pylidc)

PROGRESS_CSV = Path("data/chunk_progress.csv")   # one line per attempt at a patient
STATS_CSV = Path("reports/patch_stats_chunks.csv")  # patch measurements (local only)
LOCK_FILE = Path("data/chunk_job.lock")
STALL_SECONDS = 600      # restart the download if nothing arrives for this long
MIN_FREE_GB = 5          # never fill the disk further than this


def log(msg):
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


def read_list(path):
    return [line.strip() for line in open(path) if line.strip()]


def append_rows(path, rows):
    path.parent.mkdir(exist_ok=True)
    is_new = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def finished_patients():
    if not PROGRESS_CSV.exists():
        return set()
    df = pd.read_csv(PROGRESS_CSV)
    return set(df[df.status == "ok"].patient_id)


def take_lock():
    """Stop a second copy from running at the same time. Windows frees the lock on exit."""
    handle = open(LOCK_FILE, "w")
    if os.name == "nt":
        import msvcrt
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            sys.exit("Another copy of this job is already running.")
    return handle


def stay_awake():
    """Ask Windows not to sleep while this script runs. Changes no settings."""
    if os.name == "nt":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def on_battery():
    """True only if Windows says the charger is unplugged."""
    if os.name != "nt":
        return False
    status = (ctypes.c_ubyte * 12)()  # SYSTEM_POWER_STATUS; byte 0 = 0 means on battery
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return status[0] == 0


def folder_bytes(folder):
    """Total size of the files in a folder, while a download may still be changing them."""
    total = 0
    for f in folder.rglob("*"):
        try:
            total += f.stat().st_size
        except OSError:
            pass  # e.g. s5cmd just renamed its temporary file to the final name
    return total


def series_folder(work_dir, s):
    """The folder layout pylidc expects: patient / study / series."""
    return work_dir / s.PatientID / s.StudyInstanceUID / s.SeriesInstanceUID


def is_complete(work_dir, s):
    """All slices are here AND their total size is right (catches half-written files)."""
    sizes = [f.stat().st_size for f in series_folder(work_dir, s).glob("*.dcm")]
    return len(sizes) == s.instanceCount and abs(sum(sizes) / 1e6 - s.series_size_MB) < 0.001


def download(series, work_dir, s5cmd):
    """Download the given series, retrying until complete. Files already here are skipped."""
    commands = work_dir / "download_commands.txt"
    for attempt in range(1, 61):
        todo = [s for s in series if not is_complete(work_dir, s)]
        if not todo:
            return
        commands.write_text("".join(
            f'cp --if-size-differ "{s.series_aws_url}" "{series_folder(work_dir, s).as_posix()}/"\n'
            for s in todo))
        with open(work_dir / "s5cmd.log", "w") as out:
            proc = subprocess.Popen([s5cmd, "--no-sign-request", "--numworkers", "16",
                                     "--log", "error", "run", str(commands)],
                                    stdout=out, stderr=subprocess.STDOUT)
            try:
                size, last_growth = -1, time.time()
                while proc.poll() is None:
                    time.sleep(5)
                    new_size = folder_bytes(work_dir)
                    if new_size != size:
                        size, last_growth = new_size, time.time()
                    elif time.time() - last_growth > STALL_SECONDS:
                        log("download stalled, restarting it")
                        break
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
        if all(is_complete(work_dir, s) for s in todo):
            return
        wait = min(30 * attempt, 600)
        log(f"download incomplete (attempt {attempt}), trying again in {wait} s")
        time.sleep(wait)
    raise SystemExit("Download kept failing. Check the internet connection, then run this again.")


def process_patient(pl, pid, meta, pre, lab, patches_dir):
    """Extract and check one patient. Returns the patch stats, or raises if anything is wrong."""
    expected = meta[meta.patient_id == pid].set_index("nodule_id")
    stats = []
    for scan in pl.query(pl.Scan).filter(pl.Scan.patient_id == pid).all():
        nodules = scan.cluster_annotations(verbose=False)
        if not nodules:
            continue
        volume = load_volume_checked(scan)  # raises if any slice is missing
        rows = pd.DataFrame(extract_nodules(scan, nodules, volume, pre, lab, patches_dir))
        stats += check_scan(scan, volume, rows, patches_dir, pre)[0]

    st = pd.DataFrame(stats).set_index("nodule_id")
    if set(st.index) != set(expected.index):
        raise ValueError("nodules differ from metadata.csv")
    exp = expected.loc[st.index]
    if not ((st.label == exp.label) & np.isclose(st.diameter_mm, exp.diameter_mm)).all():
        raise ValueError("labels or diameters differ from metadata.csv")
    size = pre["patch_size"]
    good = ((st["shape"] == str((size,) * 3)) & (st.n_nan == 0) & (st["std"] >= 0.01)
            & (st.max_abs_diff_vs_recomputed < 0.001))
    if not good.all():
        raise ValueError(f"patch checks failed: {list(st.index[~good])}")
    return stats


def delete_patient(work_dir, pid):
    folder = (work_dir / pid).resolve()
    if folder.parent != work_dir.resolve() or not pid.startswith("LIDC-IDRI-"):
        raise RuntimeError(f"refusing to delete {folder}")
    shutil.rmtree(folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--work-dir", default="D:/LIDC-IDRI-chunks", help="temporary download folder")
    ap.add_argument("--already-done", default="data/patients_first50.txt",
                    help="patients extracted earlier with extract_patches.py")
    ap.add_argument("--chunk-size", type=int, default=10, help="patients per chunk")
    ap.add_argument("--max-patients", type=int, default=None, help="stop after this many")
    ap.add_argument("--status", action="store_true", help="show progress and exit")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths, pre, lab = cfg["paths"], cfg["preprocess"], cfg["labels"]
    plan = read_list(Path(paths["splits_dir"]) / "patients_needed.txt")
    done = finished_patients() | set(read_list(args.already_done))
    todo = [p for p in plan if p not in done]
    log(f"{len(plan) - len(todo)} of {len(plan)} patients done, {len(todo)} to go")
    if args.status or not todo:
        return
    todo = todo[: args.max_patients]

    work_dir = Path(args.work_dir)
    if work_dir.resolve() == Path(paths["lidc_dicom_dir"]).resolve():
        raise SystemExit("--work-dir must not be the main LIDC-IDRI folder (it gets emptied)")
    work_dir.mkdir(parents=True, exist_ok=True)
    lock = take_lock()  # noqa: F841  (kept open so the lock lasts as long as the script)
    stay_awake()
    if on_battery():
        log("WARNING: running on battery. Plug the charger in, this takes many hours.")

    patch_numpy_for_pylidc()
    patch_pkg_resources_for_pylidc()
    patch_configparser_for_pylidc()
    import pylidc as pl
    # Make pylidc read from work_dir in this script only (pylidc.conf stays as it is).
    sys.modules["pylidc.Scan"]._get_dicom_file_path_from_config_file = lambda: str(work_dir)

    from idc_index import IDCClient
    index = IDCClient().index
    index = index[(index.collection_id == "lidc_idri") & (index.Modality == "CT")]
    index = index[index.PatientID.isin(todo)]
    # Use the real s5cmd program inside the package. The one in .venv/Scripts is only a launcher,
    # and killing a launcher (when a download stalls) would leave the real download running.
    import s5cmd as s5cmd_package
    s5cmd = str(Path(s5cmd_package.__file__).parent / "bin" / ("s5cmd.exe" if os.name == "nt" else "s5cmd"))

    meta = pd.read_csv(paths["metadata_csv"])
    patches_dir = Path(paths["patches_dir"])
    left_gb = index.series_size_MB.sum() / 1000
    failed = []
    for start in range(0, len(todo), args.chunk_size):
        chunk = todo[start: start + args.chunk_size]
        series = list(index[index.PatientID.isin(chunk)].itertuples())
        gb = sum(s.series_size_MB for s in series) / 1000
        free = shutil.disk_usage(work_dir).free / 1e9
        if free - gb < MIN_FREE_GB:
            raise SystemExit(f"Only {free:.1f} GB free, the next chunk needs {gb:.1f} GB. Stopping.")
        log(f"chunk {start // args.chunk_size + 1}: downloading {len(chunk)} patients, {gb:.2f} GB")
        t0 = time.time()
        download(series, work_dir, s5cmd)
        seconds = time.time() - t0
        for pid in chunk:
            try:
                stats = process_patient(pl, pid, meta, pre, lab, patches_dir)
            except Exception as e:  # keep this CT for inspection and carry on with the others
                failed.append(pid)
                log(f"FAILED {pid} (CT kept): {type(e).__name__}: {e}")
                append_rows(PROGRESS_CSV, [dict(patient_id=pid, status="failed", n_patches=0,
                                                finished=f"{datetime.now():%Y-%m-%d %H:%M}")])
                continue
            append_rows(STATS_CSV, stats)
            append_rows(PROGRESS_CSV, [dict(patient_id=pid, status="ok", n_patches=len(stats),
                                            finished=f"{datetime.now():%Y-%m-%d %H:%M}")])
            delete_patient(work_dir, pid)
        left_gb -= gb
        rate = gb * 1000 / max(seconds, 1)
        log(f"chunk finished: {start + len(chunk)}/{len(todo)} patients this run, "
            f"{rate:.2f} MB/s, about {left_gb * 1000 / max(rate, 0.001) / 3600:.1f} h of download left")
    log(f"ALL DONE, {len(failed)} failed: {failed}")


if __name__ == "__main__":
    main()
