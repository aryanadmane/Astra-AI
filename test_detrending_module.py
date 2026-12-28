
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import DATASET_DIR, RESULTS_DIR

from src.lightcurve import (
    find_fits_file,
    load_spoc_lightcurve,
    combine_lightcurves
)

from src.detrending import detrend_lightcurve


# ================================================================
# 1. CONFIGURATION
# ================================================================

SPOC_FILES = {
    42: "tess2021232031932-s0042-0000000404713783-0213-s_lc.fits",
    43: "tess2021258175143-s0043-0000000404713783-0214-s_lc.fits",
    70: "tess2023263165758-s0070-0000000404713783-0265-s_lc.fits",
    71: "tess2023289093419-s0071-0000000404713783-0266-s_lc.fits",
}

EXPECTED_COUNTS = {
    42: 12177,
    43: 14575,
    70: 15414,
    71: 15370,
}

OUTPUT_DIR = (
    RESULTS_DIR / "module_tests" / "detrending"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 2. LOAD ORIGINAL LIGHTCURVES
# ================================================================

print("=" * 70)
print("ASTRA-AI: DETRENDING MODULE TEST")
print("=" * 70)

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

    if len(df) != EXPECTED_COUNTS[sector]:
        raise RuntimeError(
            f"Unexpected observation count in Sector {sector}: "
            f"{len(df)}"
        )

    print("Observations:", len(df))

    sector_data.append(df)


# ================================================================
# 3. COMBINE ORIGINAL LIGHTCURVES
# ================================================================

original = combine_lightcurves(
    lightcurves=sector_data,
    reject_duplicates=True
)

print("\nOriginal combined observations:", len(original))


# ================================================================
# 4. APPLY DETRENDING
# ================================================================

print("\n" + "=" * 70)
print("APPLYING RUNNING-MEDIAN DETRENDING")
print("=" * 70)

detrended = detrend_lightcurve(
    lightcurve=original,
    time_column="time",
    flux_column="normalized_flux",
    group_column="sector",
    window_days=1.5,
    max_gap_days=0.5
)

print("Detrending completed.")


# ================================================================
# 5. VERIFY OUTPUT
# ================================================================

print("\n" + "=" * 70)
print("DETRENDING OUTPUT VERIFICATION")
print("=" * 70)

print("Original observations:", len(original))
print("Detrended observations:", len(detrended))

if len(original) != len(detrended):
    raise RuntimeError(
        "Observation count changed during detrending."
    )

if not np.array_equal(
    original["time"].to_numpy(),
    detrended["time"].to_numpy()
):
    raise RuntimeError(
        "Observation times changed during detrending."
    )

if not np.isfinite(
    detrended["detrended_flux"].to_numpy()
).all():
    raise RuntimeError(
        "Detrended flux contains invalid values."
    )

if not np.isfinite(
    detrended["trend_flux"].to_numpy()
).all():
    raise RuntimeError(
        "Estimated trend contains invalid values."
    )

print("Observation count check: PASSED")
print("Time preservation check: PASSED")
print("Finite detrended flux check: PASSED")


# ================================================================
# 6. SECTOR-WISE SUMMARY
# ================================================================

summary = []

for sector, group in detrended.groupby("sector"):

    original_flux = group["normalized_flux"].to_numpy()
    detrended_flux = group["detrended_flux"].to_numpy()

    summary.append({
        "sector": int(sector),
        "observations": len(group),
        "median_cadence_minutes": float(
            group["cadence_minutes"].median()
        ),
        "detrending_window_samples": str(
            sorted(
                group["detrending_window_samples"]
                .astype(int)
                .unique()
                .tolist()
            )
        ),
        "original_flux_std": float(
            np.std(original_flux)
        ),
        "detrended_flux_std": float(
            np.std(detrended_flux)
        ),
        "median_detrended_flux": float(
            np.median(detrended_flux)
        ),
        "minimum_detrended_flux": float(
            np.min(detrended_flux)
        ),
        "maximum_detrended_flux": float(
            np.max(detrended_flux)
        )
    })

summary_df = pd.DataFrame(summary)

print("\nSector-wise detrending summary:")
print(summary_df.to_string(index=False))


# ================================================================
# 7. SAVE OUTPUT FILES
# ================================================================

detrended_file = (
    OUTPUT_DIR / "combined_spoc_detrended.csv"
)

summary_file = (
    OUTPUT_DIR / "detrending_summary.csv"
)

detrended.to_csv(
    detrended_file,
    index=False
)

summary_df.to_csv(
    summary_file,
    index=False
)

print("\nSaved detrended lightcurve:")
print(detrended_file)

print("\nSaved summary:")
print(summary_file)


# ================================================================
# 8. FINAL STATUS
# ================================================================

print("\n" + "=" * 70)
print("ASTRA-AI: DETRENDING TEST COMPLETED")
print("=" * 70)

print("Sectors processed:", detrended["sector"].nunique())
print("Total observations:", len(detrended))

print("\nAll detrending output checks passed.")

print("\nScientific note:")
print(
    "The detrended flux is a relative residual after "
    "running-median baseline removal. It is not a transit "
    "depth measurement or a planet probability."
)

print("=" * 70)
