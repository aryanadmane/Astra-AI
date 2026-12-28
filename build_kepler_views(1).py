"""
ASTRA-AI: Kepler phase-folded light-curve dataset builder (corrected).

Outputs (in 06_Lightcurve_AI/data):
    kepler_cnn_views.npz   X_local  (N, 201, 2)  +/-2.5 transit durations
                           X_global (N, 201, 2)  the whole orbit
                           channel 0 = median flux deviation, channel 1 = coverage
                           y, target_ids (kepid, use it to split train/test by star)
Each finished target is cached, so an interrupted run can simply be restarted.
"""
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from builtins import print as _print


def safe_print(*args, **kwargs):
    """Log progress to disk and print without relying on a live stdout handle."""
    # Keep a persistent run log even when the terminal/IDE stream is closed.
    try:
        log_kwargs = {k: v for k, v in kwargs.items() if k in ("sep", "end")}
        with LOG_FILE.open("a", encoding="utf-8") as log:
            _print(*args, file=log, **log_kwargs)
    except (OSError, ValueError):
        pass

    requested_stream = kwargs.pop("file", None)
    if requested_stream is not None:
        candidates = (requested_stream,)
    else:
        candidates = (sys.stdout, sys.__stdout__, sys.stderr, sys.__stderr__)

    for stream in candidates:
        if stream is None or getattr(stream, "closed", False):
            continue
        try:
            _print(*args, file=stream, **kwargs)
            return
        except (ValueError, OSError):
            # Try the next available stream (usually stderr if stdout was closed).
            continue

    # All console streams are unavailable. The run can continue; output is in LOG_FILE.


# ---------------- configuration (all paths relative to the script) -------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "02_Dataset"
RAW_CACHE_DIR = DATASET_DIR / "Kepler_Lightcurves"
OUTPUT_DIR = PROJECT_ROOT / "06_Lightcurve_AI" / "data"
VIEW_CACHE_DIR = OUTPUT_DIR / "view_cache"
LOG_FILE = OUTPUT_DIR / "kepler_cnn_build.log"

MAX_PER_CLASS = 4
RANDOM_STATE = 42
N_BINS = 201
VIEW_HALF_WIDTH = 2.5          # local view: +/- this many transit durations
DETREND_WINDOW = 401           # long-cadence samples, about 8.3 days
MIN_OBSERVATIONS = 500
MIN_COVERAGE = 0.20
DELETE_FITS_AFTER = True       # downloaded FITS files are large; free the disk
N_WORKERS = 1                  # sequential download for a stable first rerun
MAX_QUARTERS = 8               # use at most this many quarters per star (None = all)

for d in (RAW_CACHE_DIR, OUTPUT_DIR, VIEW_CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)


# ---------------- catalogue ----------------------------------------------------
def load_kepler_catalogue():
    files = sorted(DATASET_DIR.glob("cumulative*.csv"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        raise FileNotFoundError(
            f"No file named cumulative*.csv in {DATASET_DIR}")
    path = files[0]
    safe_print("Catalogue files found:", [p.name for p in files])
    safe_print("Using:", path.name)

    df = pd.read_csv(path, comment="#", low_memory=False)   # skips the # header
    df.columns = df.columns.astype(str).str.strip()
    needed = ["kepid", "kepoi_name", "koi_disposition",
              "koi_period", "koi_time0bk", "koi_duration"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Catalogue is missing columns: {missing}")
    safe_print("Catalogue shape:", df.shape)
    safe_print(df["koi_disposition"].value_counts())
    return df


def select_targets(df):
    parts = []
    for name in ("CONFIRMED", "FALSE POSITIVE"):
        group = df[df["koi_disposition"] == name]
        parts.append(group.sample(n=min(MAX_PER_CLASS, len(group)),
                                  random_state=RANDOM_STATE))
    selected = (pd.concat(parts).sample(frac=1, random_state=RANDOM_STATE)
                .reset_index(drop=True))
    selected["label"] = selected["koi_disposition"].map(
        {"FALSE POSITIVE": 0, "CONFIRMED": 1})
    safe_print("\nSelected targets:\n", selected["koi_disposition"].value_counts())
    return selected


# ---------------- light curve --------------------------------------------------
def download_and_process_lightcurve(kic_id):
    found = lk.search_lightcurve(f"KIC {kic_id}", mission="Kepler",
                                 author="Kepler", cadence="long")
    if len(found) == 0:
        raise RuntimeError(f"No Kepler long-cadence data for KIC {kic_id}")
    if MAX_QUARTERS and len(found) > MAX_QUARTERS:
        found = found[::int(np.ceil(len(found) / MAX_QUARTERS))]  # spread over mission
    star_dir = RAW_CACHE_DIR / f"KIC_{kic_id}"     # own folder: safe with threads
    try:
        collection = found.download_all(quality_bitmask="default",
                                        download_dir=str(star_dir))
        if collection is None or len(collection) == 0:
            raise RuntimeError(f"Download failed for KIC {kic_id}")
        times, fluxes = [], []
        for lc in collection:                     # one quarter at a time
            t = np.asarray(lc.time.value, float)
            f = np.asarray(lc.flux.value, float)
            ok = np.isfinite(t) & np.isfinite(f) & (f > 0)
            t, f = t[ok], f[ok]
            if len(f) < 50:
                continue
            f = f / np.median(f)
            window = min(DETREND_WINDOW, len(f) - (len(f) + 1) % 2)
            if window < 5:
                continue
            trend = median_filter(f, size=window, mode="nearest")
            good = np.isfinite(trend) & (trend > 0)
            times.append(t[good])
            fluxes.append(f[good] / trend[good] - 1.0)
    finally:
        if DELETE_FITS_AFTER:
            shutil.rmtree(star_dir, ignore_errors=True)

    if not times:
        raise RuntimeError(f"No usable quarters for KIC {kic_id}")
    t, f = np.concatenate(times), np.concatenate(fluxes)
    if len(t) < MIN_OBSERVATIONS:
        raise RuntimeError(f"Only {len(t)} usable points for KIC {kic_id}")
    order = np.argsort(t)
    return t[order], f[order]


# ---------------- folding ------------------------------------------------------
def create_folded_view(time_, flux, period, epoch, duration_hours, kind):
    """kind='local': +/-2.5 durations around transit; kind='global': whole orbit."""
    phase = (time_ - epoch + period / 2.0) % period - period / 2.0   # days
    if kind == "local":
        x = phase / (duration_hours / 24.0)
        lo, hi = -VIEW_HALF_WIDTH, VIEW_HALF_WIDTH
    else:
        x = phase / period * 2.0                                      # -1..+1
        lo, hi = -1.0, 1.0
    inside = (x >= lo) & (x <= hi)
    x, y = x[inside], flux[inside]
    if len(x) < 10:
        raise RuntimeError("Too few points in the folded window.")

    idx = np.digitize(x, np.linspace(lo, hi, N_BINS + 1)) - 1
    ok = (idx >= 0) & (idx < N_BINS)
    idx, y = idx[ok], y[ok]

    view = np.zeros((N_BINS, 2), np.float32)
    for b in range(N_BINS):
        v = y[idx == b]
        if len(v):
            view[b, 0] = np.median(v)
            view[b, 1] = 1.0
    coverage = float(view[:, 1].mean())
    if coverage < MIN_COVERAGE:
        raise RuntimeError(f"Insufficient phase coverage: {coverage:.1%}")
    return view, coverage


def save_sample_plot(view, name):
    x = np.linspace(-VIEW_HALF_WIDTH, VIEW_HALF_WIDTH, N_BINS)
    seen = view[:, 1] > 0
    plt.figure(figsize=(9, 4))
    plt.plot(x[seen], view[seen, 0] * 1e6, ".-", ms=4)
    plt.axvline(0, ls="--")
    plt.xlabel("Time from transit centre / transit duration")
    plt.ylabel("Flux deviation (ppm)")
    plt.title(f"Local view: {name}")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"sample_{str(name).replace('.', '_')}.png", dpi=150)
    plt.close()


# ---------------- main ---------------------------------------------------------
def process_target(row):
    """Download, fold and cache one KOI. Runs inside a worker thread."""
    koi, kic = str(row["kepoi_name"]), int(row["kepid"])
    cache = VIEW_CACHE_DIR / f"{koi}.npz"
    if cache.exists():
        return koi, kic, "cached", None
    t0 = time.time()
    try:
        t, f = download_and_process_lightcurve(kic)
        args = (t, f, float(row["koi_period"]), float(row["koi_time0bk"]),
                float(row["koi_duration"]))
        local, cov = create_folded_view(*args, "local")
        glob, _ = create_folded_view(*args, "global")
        np.savez_compressed(cache, local=local, glob=glob, label=row["label"],
                            kepid=kic, coverage=cov, n_obs=len(t),
                            disposition=row["koi_disposition"],
                            period=row["koi_period"],
                            duration_h=row["koi_duration"])
        return koi, kic, f"OK obs={len(t)} coverage={cov:.0%} ({time.time() - t0:.0f}s)", None
    except Exception as error:
        return koi, kic, "FAILED", str(error)


def main():
    try:
        LOG_FILE.write_text("", encoding="utf-8")
    except OSError:
        pass
    safe_print("=" * 65, "\nASTRA-AI: KEPLER CNN VIEW GENERATION\n" + "=" * 65)
    selected = select_targets(load_kepler_catalogue())
    failed, done = [], 0
    rows_in = [row for _, row in selected.iterrows()]

    with ThreadPoolExecutor(max_workers=N_WORKERS) as pool:
        futures = [pool.submit(process_target, r) for r in rows_in]
        for fut in as_completed(futures):
            koi, kic, status, error = fut.result()
            done += 1
            safe_print(f"[{done}/{len(rows_in)}] {koi} | KIC {kic} | {status}"
                  + (f": {error}" if error else ""), flush=True)
            if error:
                failed.append(dict(koi_name=koi, kepid=kic, error=error))

    # sample plots (made here, because matplotlib is not thread-safe)
    for koi in selected["kepoi_name"][:10]:
        path = VIEW_CACHE_DIR / f"{koi}.npz"
        if path.exists():
            save_sample_plot(np.load(path)["local"], koi)

    # assemble everything that exists in the cache (this run and earlier runs)
    rows, X_local, X_global = [], [], []
    for koi in selected["kepoi_name"]:
        path = VIEW_CACHE_DIR / f"{koi}.npz"
        if not path.exists():
            continue
        d = np.load(path, allow_pickle=True)
        X_local.append(d["local"]); X_global.append(d["glob"])
        rows.append(dict(koi_name=koi, kepid=int(d["kepid"]),
                         label=int(d["label"]), disposition=str(d["disposition"]),
                         period_days=float(d["period"]),
                         duration_hours=float(d["duration_h"]),
                         observations=int(d["n_obs"]),
                         coverage_fraction=float(d["coverage"])))
    if not rows:
        raise RuntimeError("No usable Kepler views were generated.")

    meta = pd.DataFrame(rows)
    np.savez_compressed(OUTPUT_DIR / "kepler_cnn_views.npz",
                        X_local=np.asarray(X_local, np.float32),
                        X_global=np.asarray(X_global, np.float32),
                        y=meta["label"].to_numpy(np.int64),
                        target_ids=meta["kepid"].to_numpy(np.int64),
                        koi_names=meta["koi_name"].to_numpy(str))
    meta.to_csv(OUTPUT_DIR / "kepler_cnn_metadata.csv", index=False)
    pd.DataFrame(failed).to_csv(OUTPUT_DIR / "kepler_cnn_failed_targets.csv",
                                index=False)

    safe_print("\n" + "=" * 65, "\nSUMMARY\n" + "=" * 65)
    safe_print("Views:", len(meta), "| local", np.shape(X_local), "| global", np.shape(X_global))
    safe_print("Confirmed:", int((meta.label == 1).sum()),
          "| False positives:", int((meta.label == 0).sum()))
    safe_print("Failed this run:", len(failed))
    safe_print("Saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()