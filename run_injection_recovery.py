
"""
======================================================================
ASTRA-AI: INJECTION-RECOVERY TEST WITH PERFORMANCE DIAGNOSTICS
======================================================================

Target: TOI 4649.01
TIC: 404713783

Features:
1. 25 synthetic transit injections.
2. Five transit-depth levels.
3. Original TESS observation times and uncertainties preserved.
4. Existing ASTRA-AI detrending module.
5. Existing ASTRA-AI BLS module.
6. Separate execution-time measurements.
7. Progress messages and error handling.
8. CSV, JSON and PNG outputs.

This is a preliminary pipeline test, not a universal sensitivity study.
======================================================================
"""

from pathlib import Path
import json
import time
import traceback

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.detrending import detrend_lightcurve
from src.bls_search import run_bls_search


# ====================================================================
# 1. CONFIGURATION
# ====================================================================

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "05_Lightcurve_Analysis"
    / "transit_verification"
    / "combined_spoc_lightcurve.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "09_Results"
    / "injection_recovery"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

INJECTIONS_PER_DEPTH = 5

INJECTION_DEPTHS_PPM = [
    200,
    400,
    600,
    800,
    1000,
]

MINIMUM_PERIOD_DAYS = 3.0
MAXIMUM_PERIOD_DAYS = 12.0

MINIMUM_DURATION_HOURS = 2.0
MAXIMUM_DURATION_HOURS = 6.0

BLS_DURATIONS_HOURS = np.arange(2.0, 6.01, 1.0)

DETRENDING_WINDOW_DAYS = 1.5
MAX_GAP_DAYS = 0.5

BLS_FREQUENCY_FACTOR = 20.0
BLS_OVERSAMPLE = 5
BLS_MINIMUM_TRANSITS = 2

PERIOD_TOLERANCE_FRACTION = 0.01
EPOCH_TOLERANCE_DURATION_FRACTION = 0.5

KNOWN_TOI_PERIOD_DAYS = 15.0758735


# ====================================================================
# 2. TIMING HELPER
# ====================================================================

def timed_message(message, start_time=None):

    if start_time is None:
        print(
            f"\n[{time.strftime('%H:%M:%S')}] {message}",
            flush=True
        )
    else:
        elapsed = time.perf_counter() - start_time

        print(
            f"[{time.strftime('%H:%M:%S')}] "
            f"{message}: {elapsed:.2f} seconds",
            flush=True
        )


def print_header(message):

    print("\n" + "=" * 70, flush=True)
    print(message, flush=True)
    print("=" * 70, flush=True)


# ====================================================================
# 3. LOAD LIGHT CURVE
# ====================================================================

print_header("ASTRA-AI: INJECTION-RECOVERY TEST")

print("Project root:", PROJECT_ROOT)
print("Input file:", INPUT_FILE)
print("Output directory:", OUTPUT_DIR)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input light curve not found: {INPUT_FILE}"
    )

load_start = time.perf_counter()

lightcurve = pd.read_csv(INPUT_FILE)

required_columns = [
    "time",
    "normalized_flux",
    "normalized_flux_error",
    "sector",
]

missing = [
    column
    for column in required_columns
    if column not in lightcurve.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

lightcurve = lightcurve.replace(
    [np.inf, -np.inf],
    np.nan
)

lightcurve = lightcurve.dropna(
    subset=required_columns
).copy()

lightcurve = lightcurve.sort_values(
    "time"
).reset_index(drop=True)

time_array = lightcurve[
    "time"
].to_numpy(dtype=float)

original_flux = lightcurve[
    "normalized_flux"
].to_numpy(dtype=float)

flux_error = lightcurve[
    "normalized_flux_error"
].to_numpy(dtype=float)

if len(time_array) < 1000:
    raise ValueError("Insufficient light-curve observations.")

if np.any(flux_error <= 0):
    raise ValueError("Flux errors must be positive.")

if not (
    np.all(np.isfinite(time_array))
    and np.all(np.isfinite(original_flux))
    and np.all(np.isfinite(flux_error))
):
    raise ValueError("Non-finite input values detected.")

timed_message("Light curve loaded", load_start)

print("Observations:", len(time_array))
print("Time range:", time_array.min(), "to", time_array.max())
print("Sectors:", sorted(lightcurve["sector"].unique().tolist()))
print("Median flux uncertainty:", np.median(flux_error))


# ====================================================================
# 4. TRANSIT MODEL
# ====================================================================

def make_trapezoid_transit(
    time_values,
    period,
    epoch,
    duration,
    depth_ppm
):

    depth = depth_ppm * 1e-6

    phase_distance = (
        (time_values - epoch + period / 2.0) % period
    ) - period / 2.0

    absolute_distance = np.abs(phase_distance)

    ingress_fraction = 0.15
    ingress_duration = duration * ingress_fraction

    flat_duration = duration - 2.0 * ingress_duration

    half_flat = flat_duration / 2.0
    half_duration = duration / 2.0

    shape = np.zeros_like(
        time_values,
        dtype=float
    )

    flat_mask = absolute_distance <= half_flat
    shape[flat_mask] = 1.0

    slope_mask = (
        (absolute_distance > half_flat)
        & (absolute_distance < half_duration)
    )

    shape[slope_mask] = (
        half_duration - absolute_distance[slope_mask]
    ) / ingress_duration

    return 1.0 - depth * shape


def count_observable_transits(
    time_values,
    period,
    epoch,
    duration
):

    first_cycle = int(
        np.floor((time_values.min() - epoch) / period)
    ) - 1

    last_cycle = int(
        np.ceil((time_values.max() - epoch) / period)
    ) + 1

    count = 0

    for cycle in range(first_cycle, last_cycle + 1):

        centre = epoch + cycle * period

        inside = (
            np.abs(time_values - centre)
            <= duration / 2.0
        )

        if np.count_nonzero(inside) >= 3:
            count += 1

    return count


def choose_injection_parameters(depth_ppm):

    for _ in range(500):

        period = rng.uniform(
            MINIMUM_PERIOD_DAYS,
            MAXIMUM_PERIOD_DAYS
        )

        duration_hours = rng.uniform(
            MINIMUM_DURATION_HOURS,
            MAXIMUM_DURATION_HOURS
        )

        duration_days = duration_hours / 24.0

        if duration_days >= 0.1 * period:
            continue

        epoch = rng.uniform(
            time_array.min(),
            time_array.min() + period
        )

        observable = count_observable_transits(
            time_array,
            period,
            epoch,
            duration_days
        )

        if observable >= 2:

            return {
                "injected_period_days": period,
                "injected_epoch_days": epoch,
                "injected_duration_days": duration_days,
                "injected_duration_hours": duration_hours,
                "injected_depth_ppm": depth_ppm,
                "observable_transits": observable,
            }

    raise RuntimeError(
        "Unable to generate an injection with two observable transits."
    )


# ====================================================================
# 5. BLS RESULT EXTRACTION
# ====================================================================

def extract_bls_result(result):

    if not isinstance(result, dict):
        raise TypeError(
            "BLS result must be a dictionary."
        )

    if "best" not in result:
        raise KeyError(
            "BLS result does not contain the 'best' key."
        )

    best = result["best"]

    required = [
        "period_days",
        "transit_time",
        "duration_days",
        "power",
    ]

    missing = [
        key for key in required
        if key not in best or best[key] is None
    ]

    if missing:
        raise ValueError(
            f"BLS best-peak result is missing: {missing}"
        )

    return (
        float(best["period_days"]),
        float(best["transit_time"]),
        float(best["duration_days"]),
        float(best["power"]),
    )

    def extract(obj, names):

        if obj is None:
            return None

        for name in names:

            if isinstance(obj, dict) and name in obj:
                return obj[name]

            try:
                value = getattr(obj, name)
                if value is not None:
                    return value
            except Exception:
                pass

            try:
                value = obj[name]
                if value is not None:
                    return value
            except Exception:
                pass

        return None

    def to_float(value):

        if value is None:
            return None

        try:
            arr = np.asarray(value)
            if arr.size:
                return float(arr.reshape(-1)[0])
        except Exception:
            pass

        return None

    period = to_float(
        extract(
            best_peak,
            ["period", "best_period", "period_days"]
        )
    )

    epoch = to_float(
        extract(
            best_peak,
            ["transit_time", "epoch", "t0", "transit_epoch"]
        )
    )

    duration = to_float(
        extract(
            best_peak,
            ["duration", "duration_days", "best_duration"]
        )
    )

    power = to_float(
        extract(
            best_peak,
            ["power", "log_likelihood"]
        )
    )

    if ranked_table is not None:

        try:
            first_row = ranked_table.iloc[0]
        except Exception:
            try:
                first_row = ranked_table[0]
            except Exception:
                first_row = None

        if first_row is not None:

            if period is None:
                period = to_float(
                    extract(
                        first_row,
                        ["period", "best_period", "period_days"]
                    )
                )

            if epoch is None:
                epoch = to_float(
                    extract(
                        first_row,
                        ["transit_time", "epoch", "t0"]
                    )
                )

            if duration is None:
                duration = to_float(
                    extract(
                        first_row,
                        ["duration", "duration_days"]
                    )
                )

            if power is None:
                power = to_float(
                    extract(
                        first_row,
                        ["power", "log_likelihood"]
                    )
                )

    if period is None:

        try:
            periods = np.asarray(periodogram.period)
            powers = np.asarray(periodogram.power)

            index = int(np.nanargmax(powers))

            period = float(periods[index])
            power = float(powers[index])

            if hasattr(periodogram, "transit_time"):
                epoch = float(
                    np.asarray(periodogram.transit_time)[index]
                )

            if hasattr(periodogram, "duration"):
                duration = float(
                    np.asarray(periodogram.duration)[index]
                )

        except Exception:
            pass

    if period is None:
        raise RuntimeError(
            "Could not extract recovered BLS period."
        )

    return period, epoch, duration, power


# ====================================================================
# 6. RUN EXPERIMENT
# ====================================================================

print_header("STARTING INJECTION-RECOVERY EXPERIMENT")

print("Total injections:", INJECTIONS_PER_DEPTH * len(INJECTION_DEPTHS_PPM))
print("BLS oversample:", BLS_OVERSAMPLE)
print("BLS period range:", MINIMUM_PERIOD_DAYS, "-", MAXIMUM_PERIOD_DAYS)
print("Known TOI period:", KNOWN_TOI_PERIOD_DAYS)

durations_days = BLS_DURATIONS_HOURS / 24.0

results = []

total = INJECTIONS_PER_DEPTH * len(INJECTION_DEPTHS_PPM)

injection_number = 0

for depth_ppm in INJECTION_DEPTHS_PPM:

    print_header(f"INJECTED DEPTH: {depth_ppm} ppm")

    for repetition in range(INJECTIONS_PER_DEPTH):

        injection_number += 1

        print(
            f"\nINJECTION {injection_number}/{total}",
            flush=True
        )

        parameters = choose_injection_parameters(
            depth_ppm
        )

        period = parameters["injected_period_days"]
        epoch = parameters["injected_epoch_days"]
        duration = parameters["injected_duration_days"]

        # ------------------------------------------------------------
        # INJECTION
        # ------------------------------------------------------------

        print("Step 1/3: Injecting transit...", flush=True)

        injection_start = time.perf_counter()

        transit_model = make_trapezoid_transit(
            time_array,
            period,
            epoch,
            duration,
            depth_ppm
        )

        injected_flux = original_flux * transit_model

        injected_lightcurve = lightcurve.copy()

        injected_lightcurve[
            "normalized_flux"
        ] = injected_flux

        timed_message("Injection completed", injection_start)

        # ------------------------------------------------------------
        # DETRENDING
        # ------------------------------------------------------------

        print("Step 2/3: Starting detrending...", flush=True)

        detrend_start = time.perf_counter()

        detrended = detrend_lightcurve(
            injected_lightcurve,
            time_column="time",
            flux_column="normalized_flux",
            group_column="sector",
            window_days=DETRENDING_WINDOW_DAYS,
            max_gap_days=MAX_GAP_DAYS
        )

        timed_message("Detrending completed", detrend_start)

        detrended_flux = detrended[
            "detrended_flux"
        ].to_numpy(dtype=float)

        valid = (
            np.isfinite(time_array)
            & np.isfinite(detrended_flux)
            & np.isfinite(flux_error)
        )

        search_time = time_array[valid]
        search_flux = detrended_flux[valid]
        search_error = flux_error[valid]

        # ------------------------------------------------------------
        # BLS SEARCH
        # ------------------------------------------------------------

        print("Step 3/3: Starting BLS search...", flush=True)

        bls_start = time.perf_counter()

        try:

            bls_result = run_bls_search(
                time=search_time,
                flux=search_flux,
                durations_days=durations_days,
                minimum_period_days=MINIMUM_PERIOD_DAYS,
                maximum_period_days=MAXIMUM_PERIOD_DAYS,
                flux_error=search_error,
                frequency_factor=BLS_FREQUENCY_FACTOR,
                oversample=BLS_OVERSAMPLE,
                minimum_n_transit=BLS_MINIMUM_TRANSITS
            )

            print(
    "BLS trial periods evaluated:",
    f"{bls_result['n_trial_periods']:,}",
    flush=True
)

            timed_message("BLS search completed", bls_start)

            recovered_period, recovered_epoch, recovered_duration, bls_power = (
                extract_bls_result(bls_result)
            )

            period_error = abs(
                recovered_period - period
            ) / period

            period_recovered = (
                period_error <= PERIOD_TOLERANCE_FRACTION
            )

            epoch_offset = np.nan
            epoch_recovered = False

            if recovered_epoch is not None:

                epoch_offset = abs(
                    (
                        recovered_epoch - epoch + period / 2.0
                    ) % period - period / 2.0
                )

                epoch_recovered = (
                    epoch_offset
                    <= EPOCH_TOLERANCE_DURATION_FRACTION * duration
                )

            full_recovery = (
                period_recovered and epoch_recovered
            )

            status = (
                "RECOVERED"
                if full_recovery
                else "NOT_RECOVERED"
            )

            error_message = ""

        except Exception as exc:

            timed_message(
                f"BLS failed after {time.perf_counter() - bls_start:.2f} seconds"
            )

            print("ERROR:", repr(exc), flush=True)

            recovered_period = np.nan
            recovered_epoch = np.nan
            recovered_duration = np.nan
            bls_power = np.nan

            period_error = np.nan
            epoch_offset = np.nan

            period_recovered = False
            epoch_recovered = False
            full_recovery = False

            status = "BLS_ERROR"
            error_message = repr(exc)

            traceback.print_exc()

        row = {
            "injection_id": injection_number,
            **parameters,
            "recovered_period_days": recovered_period,
            "recovered_epoch_days": recovered_epoch,
            "recovered_duration_days": recovered_duration,
            "bls_power": bls_power,
            "period_error_fraction": period_error,
            "epoch_offset_days": epoch_offset,
            "period_recovered": period_recovered,
            "epoch_recovered": epoch_recovered,
            "full_recovery": full_recovery,
            "status": status,
            "error_message": error_message
        }

        results.append(row)

        # Save partial results after every injection.
        pd.DataFrame(results).to_csv(
            OUTPUT_DIR / "injection_recovery_partial.csv",
            index=False
        )

        print("\nINJECTION RESULT", flush=True)
        print("Injected period:", period)
        print("Recovered period:", recovered_period)
        print("Observable transits:", parameters["observable_transits"])
        print("Period recovered:", period_recovered)
        print("Epoch recovered:", epoch_recovered)
        print("Status:", status, flush=True)


# ====================================================================
# 7. SAVE FINAL RESULTS
# ====================================================================

print_header("SAVING RESULTS")

results_df = pd.DataFrame(results)

results_file = OUTPUT_DIR / "injection_recovery_results.csv"

results_df.to_csv(
    results_file,
    index=False
)

summary_rows = []

for depth in INJECTION_DEPTHS_PPM:

    subset = results_df[
        results_df["injected_depth_ppm"] == depth
    ]

    eligible = subset[
        subset["observable_transits"] >= 2
    ]

    recovered = int(
        eligible["full_recovery"].sum()
    )

    denominator = len(eligible)

    rate = (
        100.0 * recovered / denominator
        if denominator > 0
        else np.nan
    )

    summary_rows.append({
        "injected_depth_ppm": depth,
        "total_injections": len(subset),
        "eligible_injections": denominator,
        "recovered_injections": recovered,
        "recovery_rate_percent": rate
    })

summary_df = pd.DataFrame(summary_rows)

summary_file = OUTPUT_DIR / "injection_recovery_summary.csv"

summary_df.to_csv(
    summary_file,
    index=False
)

print("\nRECOVERY SUMMARY")
print(summary_df.to_string(index=False))

# ------------------------------------------------------------
# Plot
# ------------------------------------------------------------

plt.figure(figsize=(9, 6))

plt.plot(
    summary_df["injected_depth_ppm"],
    summary_df["recovery_rate_percent"],
    marker="o"
)

plt.xlabel("Injected Transit Depth (ppm)")
plt.ylabel("Full Recovery Rate (%)")

plt.title(
    "ASTRA-AI Injection-Recovery Test: TOI 4649.01"
)

plt.ylim(-5, 105)
plt.xticks(INJECTION_DEPTHS_PPM)
plt.grid(True, alpha=0.3)

plt.tight_layout()

plot_file = OUTPUT_DIR / "injection_recovery_plot.png"

plt.savefig(
    plot_file,
    dpi=300
)

plt.close()

# ------------------------------------------------------------
# JSON
# ------------------------------------------------------------

report = {
    "target": "TOI 4649.01",
    "tic_id": 404713783,
    "total_injections": len(results_df),
    "injections_per_depth": INJECTIONS_PER_DEPTH,
    "injection_depths_ppm": INJECTION_DEPTHS_PPM,
    "bls_oversample": BLS_OVERSAMPLE,
    "period_range_days": [
        MINIMUM_PERIOD_DAYS,
        MAXIMUM_PERIOD_DAYS
    ],
    "summary": summary_rows,
    "limitations": [
        "Preliminary single-target experiment.",
        "The known TOI signal remains in the original light curve.",
        "BLS search is restricted to periods from 3 to 12 days.",
        "Synthetic signals use trapezoidal transit profiles.",
        "Five injections per depth are insufficient for a robust "
        "sensitivity estimate."
    ]
}

json_file = OUTPUT_DIR / "injection_recovery_summary.json"

with open(json_file, "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

# ====================================================================
# 8. FINAL STATUS
# ====================================================================

print_header("INJECTION-RECOVERY TEST COMPLETED")

print("Total injections:", len(results_df))
print("Full recoveries:", int(results_df["full_recovery"].sum()))
print(
    "BLS errors:",
    int((results_df["status"] == "BLS_ERROR").sum())
)

print("\nOUTPUT FILES")
print(results_file)
print(summary_file)
print(plot_file)
print(json_file)

print_header("ASTRA-AI PROCESS FINISHED")