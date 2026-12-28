
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import DATASET_DIR, RESULTS_DIR

from src.lightcurve import (
    find_fits_file,
    load_spoc_lightcurve,
    combine_lightcurves
)

from src.transmit_measurement import fit_transit_midpoint


# ================================================================
# 1. CONFIGURATION
# ================================================================

TIC_ID = 404713783
TOI = "4649.01"

PERIOD_DAYS = 15.0758735
EPOCH_BTJD = 3233.687026
DURATION_HOURS = 3.502

INGRESS_HOURS = 0.35

OUTPUT_DIR = (
    RESULTS_DIR / "module_tests" / "transit_measurement"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SPOC_FILES = {
    42: "tess2021232031932-s0042-0000000404713783-0213-s_lc.fits",
    43: "tess2021258175143-s0043-0000000404713783-0214-s_lc.fits",
    70: "tess2023263165758-s0070-0000000404713783-0265-s_lc.fits",
    71: "tess2023289093419-s0071-0000000404713783-0266-s_lc.fits",
}

# Previously examined events.
EVENTS = [
    {"sector": 42, "transit_number": -52},
    {"sector": 42, "transit_number": -51},
    {"sector": 43, "transit_number": -50},
    {"sector": 43, "transit_number": -49},
    {"sector": 70, "transit_number": -1},
    {"sector": 71, "transit_number": 1},
]


# ================================================================
# 2. LOAD TESS LIGHTCURVES
# ================================================================

print("=" * 70)
print("ASTRA-AI: TRANSIT MEASUREMENT MODULE TEST")
print("=" * 70)

print("TOI:", TOI)
print("TIC ID:", TIC_ID)

sector_data = []

for sector, filename in SPOC_FILES.items():

    print(f"\nLoading Sector {sector}...")

    file_path = find_fits_file(
        filename=filename,
        search_dir=DATASET_DIR
    )

    df = load_spoc_lightcurve(
        path=file_path,
        sector=sector,
        quality_zero_only=True,
        normalize=True
    )

    print("Observations:", len(df))

    sector_data.append(df)


# ================================================================
# 3. COMBINE LIGHTCURVES
# ================================================================

print("\n" + "=" * 70)
print("COMBINING LIGHTCURVES")
print("=" * 70)

combined = combine_lightcurves(
    sector_data,
    reject_duplicates=True
)

print("Combined observations:", len(combined))


# ================================================================
# 4. FIT EACH TRANSIT EVENT
# ================================================================

print("\n" + "=" * 70)
print("FITTING INDIVIDUAL TRANSIT EVENTS")
print("=" * 70)

results = []

for event in EVENTS:

    sector = event["sector"]
    transit_number = event["transit_number"]

    predicted_centre = (
        EPOCH_BTJD + transit_number * PERIOD_DAYS
    )

    print("\n" + "-" * 70)
    print(
        f"Sector {sector}, "
        f"Transit cycle {transit_number}"
    )
    print("-" * 70)

    print(
        "Predicted centre:",
        f"{predicted_centre:.8f}"
    )

    result = fit_transit_midpoint(
        lightcurve=combined,
        predicted_centre_BTJD=predicted_centre,
        duration_hours=DURATION_HOURS,
        sector=sector,
        time_column="time",
        flux_column="normalized_flux",
        error_column="normalized_flux_error",
        sector_column="sector",
        window_hours=6.0,
        ingress_hours=INGRESS_HOURS,
        max_centre_shift_hours=3.0
    )

    result["transit_number"] = transit_number
    result["toi"] = TOI
    result["tic_id"] = TIC_ID

    results.append(result)

    print(
        "Fitted centre:",
        f"{result['fitted_centre_BTJD']:.8f}"
    )

    print(
        "Midpoint offset (minutes):",
        f"{result['midpoint_offset_minutes']:+.3f}"
    )

    print(
        "Depth (ppm):",
        f"{result['depth_ppm']:.2f}"
    )

    print(
        "Approximate depth uncertainty (ppm):",
        f"{result['depth_uncertainty_ppm']:.2f}"
    )

    print(
        "Approximate midpoint uncertainty (minutes):",
        f"{result['midpoint_uncertainty_minutes']:.3f}"
    )

    print(
        "Observations used:",
        result["observations_used"]
    )

    print(
        "Reduced chi-square:",
        f"{result['reduced_chi_square']:.4f}"
    )

    print("Fit successful:", result["fit_success"])


# ================================================================
# 5. CHECK ALL EVENT FITS
# ================================================================

print("\n" + "=" * 70)
print("VERIFYING EVENT FITS")
print("=" * 70)

results_df = pd.DataFrame(results)

if len(results_df) != 6:
    raise RuntimeError(
        "Expected six event results."
    )

if not results_df["fit_success"].all():
    raise RuntimeError(
        "One or more event fits were unsuccessful."
    )

if not np.isfinite(
    results_df["fitted_centre_BTJD"].to_numpy()
).all():
    raise RuntimeError(
        "Fitted transit centres contain invalid values."
    )

if not np.isfinite(
    results_df["depth_ppm"].to_numpy()
).all():
    raise RuntimeError(
        "Fitted transit depths contain invalid values."
    )

print("Number of events fitted:", len(results_df))
print("All six optimisation runs reported success.")
print("Finite fitted centres: PASSED")
print("Finite fitted depths: PASSED")


# ================================================================
# 6. COMPARE WITH PREVIOUS MIDPOINT RESULTS
# ================================================================

previous_file = (
    Path(__file__).resolve().parent
    / "05_Lightcurve_Analysis"
    / "transit_verification"
    / "midpoint_fitting"
    / "transit_midpoint_fit_results.csv"
)

if previous_file.exists():

    print("\n" + "=" * 70)
    print("COMPARISON WITH PREVIOUS MIDPOINT ANALYSIS")
    print("=" * 70)

    previous = pd.read_csv(previous_file)

    required_previous = [
        "transit_number",
        "fitted_centre_BTJD"
    ]

    missing_previous = [
        column
        for column in required_previous
        if column not in previous.columns
    ]

    if missing_previous:
        print(
            "Previous result file has different columns:",
            missing_previous
        )

    else:

        comparison = results_df[
            [
                "sector",
                "transit_number",
                "fitted_centre_BTJD"
            ]
        ].merge(
            previous[
                [
                    "transit_number",
                    "fitted_centre_BTJD"
                ]
            ],
            on="transit_number",
            how="left",
            suffixes=("_new", "_previous")
        )

        comparison["centre_difference_minutes"] = (
            comparison["fitted_centre_BTJD_new"]
            - comparison["fitted_centre_BTJD_previous"]
        ) * 1440.0

        print(
            comparison.to_string(index=False)
        )

        print(
            "\nNote: Differences are diagnostic. "
            "The new implementation must not be assumed "
            "to reproduce the earlier fit exactly."
        )

else:

    print("\nPrevious midpoint result file not found.")
    print("Comparison skipped.")


# ================================================================
# 7. SAVE RESULTS
# ================================================================

output_file = (
    OUTPUT_DIR / "transit_measurement_module_results.csv"
)

results_df.to_csv(
    output_file,
    index=False
)

print("\nSaved results:")
print(output_file)


# ================================================================
# 8. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("ASTRA-AI: TRANSIT MEASUREMENT TEST COMPLETED")
print("=" * 70)

print("TOI:", TOI)
print("TIC ID:", TIC_ID)
print("Total events fitted:", len(results_df))

print("\nMedian fitted depth (ppm):")
print(f"{results_df['depth_ppm'].median():.2f}")

print("\nMedian approximate midpoint uncertainty (minutes):")
print(
    f"{results_df['midpoint_uncertainty_minutes'].median():.2f}"
)

print("\nOutput file:")
print(output_file)

print("\nScientific limitation:")
print(
    "This is a simplified trapezoidal model with fixed "
    "duration and ingress. Its uncertainties are approximate "
    "and should not replace a calibrated physical transit fit."
)

print("=" * 70)
