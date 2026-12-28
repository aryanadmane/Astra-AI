
import numpy as np

from config.settings import DATASET_DIR, RESULTS_DIR

from src.lightcurve import (
    find_fits_file,
    load_spoc_lightcurve,
    combine_lightcurves
)

from src.folding import (
    fold_lightcurve,
    select_phase_window
)


# ================================================================
# 1. CONFIGURATION
# ================================================================

SPOC_FILES = {
    42: "tess2021232031932-s0042-0000000404713783-0213-s_lc.fits",
    43: "tess2021258175143-s0043-0000000404713783-0214-s_lc.fits",
    70: "tess2023263165758-s0070-0000000404713783-0265-s_lc.fits",
    71: "tess2023289093419-s0071-0000000404713783-0266-s_lc.fits",
}

# TOI 4649.01 reference parameters used in the earlier analysis.
PERIOD_DAYS = 15.0758735

# This is the BTJD epoch used in the earlier TESS analysis.
# The catalogue epoch time standard remains subject to verification.
EPOCH_BTJD = 3233.687026

WINDOW_HOURS = 6.0

OUTPUT_DIR = (
    RESULTS_DIR / "module_tests" / "folding"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ================================================================
# 2. LOAD FOUR TESS SECTORS
# ================================================================

print("=" * 70)
print("ASTRA-AI: PHASE-FOLDING MODULE TEST")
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

    print("Observations:", len(df))

    sector_data.append(df)


# ================================================================
# 3. COMBINE LIGHTCURVES
# ================================================================

print("\n" + "=" * 70)
print("COMBINING LIGHTCURVES")
print("=" * 70)

original = combine_lightcurves(
    lightcurves=sector_data,
    reject_duplicates=True
)

print("Total observations:", len(original))


# ================================================================
# 4. PERFORM PHASE FOLDING
# ================================================================

print("\n" + "=" * 70)
print("PERFORMING PHASE FOLDING")
print("=" * 70)

folded = fold_lightcurve(
    lightcurve=original,
    period_days=PERIOD_DAYS,
    epoch=EPOCH_BTJD,
    time_column="time",
    sort_by_phase=True
)

print("Phase folding completed.")

print("Orbital period:", PERIOD_DAYS, "days")
print("Reference epoch:", EPOCH_BTJD, "BTJD")

print("Total folded observations:", len(folded))

print(
    "Minimum phase (hours):",
    folded["phase_hours"].min()
)

print(
    "Maximum phase (hours):",
    folded["phase_hours"].max()
)


# ================================================================
# 5. VERIFY PHASE CALCULATION
# ================================================================

print("\n" + "=" * 70)
print("VERIFYING PHASE CALCULATION")
print("=" * 70)

if len(folded) != len(original):
    raise RuntimeError(
        "Observation count changed during phase folding."
    )

if not np.isfinite(
    folded["phase_days"].to_numpy()
).all():
    raise RuntimeError(
        "Phase days contain invalid values."
    )

if not np.isfinite(
    folded["phase_hours"].to_numpy()
).all():
    raise RuntimeError(
        "Phase hours contain invalid values."
    )

if not np.isfinite(
    folded["phase_cycles"].to_numpy()
).all():
    raise RuntimeError(
        "Phase cycles contain invalid values."
    )

half_period = PERIOD_DAYS / 2.0

if folded["phase_days"].min() < -half_period - 1e-10:
    raise RuntimeError("Phase lower boundary check failed.")

if folded["phase_days"].max() >= half_period + 1e-10:
    raise RuntimeError("Phase upper boundary check failed.")

print("Observation preservation: PASSED")
print("Finite phase values: PASSED")
print("Phase range: PASSED")


# ================================================================
# 6. TEST THAT THE EPOCH CORRESPONDS TO PHASE ZERO
# ================================================================

import pandas as pd

epoch_test = pd.DataFrame({
    "time": [EPOCH_BTJD]
})

epoch_folded = fold_lightcurve(
    lightcurve=epoch_test,
    period_days=PERIOD_DAYS,
    epoch=EPOCH_BTJD
)

epoch_phase = float(
    epoch_folded["phase_hours"].iloc[0]
)

print("\nReference epoch phase:", epoch_phase, "hours")

if not np.isclose(epoch_phase, 0.0, atol=1e-10):
    raise RuntimeError(
        "Reference epoch does not correspond to phase zero."
    )

print("Epoch-to-phase-zero check: PASSED")


# ================================================================
# 7. SELECT THE TRANSIT WINDOW
# ================================================================

print("\n" + "=" * 70)
print("SELECTING TRANSIT PHASE WINDOW")
print("=" * 70)

phase_window = select_phase_window(
    folded_lightcurve=folded,
    window_hours=WINDOW_HOURS,
    phase_column="phase_hours"
)

print("Selected window: +/-", WINDOW_HOURS, "hours")
print("Selected observations:", len(phase_window))

print(
    "Minimum selected phase:",
    phase_window["phase_hours"].min()
)

print(
    "Maximum selected phase:",
    phase_window["phase_hours"].max()
)

if (
    phase_window["phase_hours"].abs() > WINDOW_HOURS
).any():
    raise RuntimeError(
        "Observations outside the requested phase window were selected."
    )

print("Transit-window selection check: PASSED")


# ================================================================
# 8. SAVE RESULTS
# ================================================================

full_fold_file = (
    OUTPUT_DIR / "toi_4649_full_phase_folded.csv"
)

transit_window_file = (
    OUTPUT_DIR / "toi_4649_transit_phase_window.csv"
)

folded.to_csv(
    full_fold_file,
    index=False
)

phase_window.to_csv(
    transit_window_file,
    index=False
)

print("\nFull folded lightcurve saved:")
print(full_fold_file)

print("\nTransit phase window saved:")
print(transit_window_file)


# ================================================================
# 9. DISPLAY SAMPLE OBSERVATIONS
# ================================================================

print("\nFirst five phase-folded observations:")

print(
    folded[
        [
            "time",
            "sector",
            "normalized_flux",
            "phase_days",
            "phase_hours",
            "phase_cycles"
        ]
    ].head().to_string(index=False)
)


# ================================================================
# 10. FINAL STATUS
# ================================================================

print("\n" + "=" * 70)
print("ASTRA-AI: PHASE-FOLDING TEST COMPLETED")
print("=" * 70)

print("Original observations:", len(original))
print("Folded observations:", len(folded))
print("Transit-window observations:", len(phase_window))

print("\nAll phase-folding checks passed.")

print("\nScientific note:")
print(
    "Phase folding aligns observations using the supplied "
    "period and epoch. It does not independently establish "
    "the orbital period or confirm a planet."
)

print("=" * 70)
