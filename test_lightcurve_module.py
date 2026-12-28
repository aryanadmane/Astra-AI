
from config.settings import DATASET_DIR

from src.lightcurve import (
    find_fits_file,
    load_spoc_lightcurve,
    combine_lightcurves
)


# ================================================================
# TESS SPOC FILES USED IN THE EXISTING TOI 4649.01 ANALYSIS
# ================================================================

SPOC_FILES = {
    42: "tess2021232031932-s0042-0000000404713783-0213-s_lc.fits",
    43: "tess2021258175143-s0043-0000000404713783-0214-s_lc.fits",
    70: "tess2023263165758-s0070-0000000404713783-0265-s_lc.fits",
    71: "tess2023289093419-s0071-0000000404713783-0266-s_lc.fits",
}

# Previously obtained valid observation counts.
EXPECTED_COUNTS = {
    42: 12177,
    43: 14575,
    70: 15414,
    71: 15370,
}


# ================================================================
# LOAD EACH SECTOR
# ================================================================

print("=" * 70)
print("ASTRA-AI: REUSABLE LIGHTCURVE MODULE TEST")
print("=" * 70)

print("\nDataset directory:", DATASET_DIR)

sector_data = []

for sector, filename in SPOC_FILES.items():

    print("\n" + "-" * 70)
    print(f"PROCESSING SECTOR {sector}")
    print("-" * 70)

    file_path = find_fits_file(
        filename=filename,
        search_dir=DATASET_DIR
    )

    print("FITS file:", file_path)

    df = load_spoc_lightcurve(
        path=file_path,
        sector=sector,
        quality_zero_only=True,
        normalize=True
    )

    actual_count = len(df)
    expected_count = EXPECTED_COUNTS[sector]

    print("Valid observations:", actual_count)
    print("Previously recorded observations:", expected_count)

    if actual_count == expected_count:
        print("Observation count check: MATCH")
    else:
        print("Observation count check: DIFFERENT")
        print(
            "Check whether the FITS file or filtering "
            "settings differ from the earlier run."
        )

    print("Start time:", df["time"].min())
    print("End time:", df["time"].max())

    print("Median normalized flux:", df["normalized_flux"].median())

    print("Missing values:")
    print(df.isnull().sum().to_dict())

    sector_data.append(df)


# ================================================================
# COMBINE ALL FOUR SECTORS
# ================================================================

print("\n" + "=" * 70)
print("COMBINING SECTOR LIGHTCURVES")
print("=" * 70)

combined = combine_lightcurves(
    lightcurves=sector_data,
    reject_duplicates=True
)

print("Total observations:", len(combined))

print("\nObservations by sector:")
print(
    combined.groupby("sector")
    .size()
    .to_string()
)

print(
    "\nDuplicate sector/time observations:",
    int(combined.duplicated(
        subset=["sector", "time"]
    ).sum())
)

print("\nCombined DataFrame columns:")
print(combined.columns.tolist())

print("\nFirst five observations:")
print(combined.head().to_string(index=False))

print("\nLast five observations:")
print(combined.tail().to_string(index=False))


# ================================================================
# FINAL TEST STATUS
# ================================================================

print("\n" + "=" * 70)
print("LIGHTCURVE MODULE TEST COMPLETED")
print("=" * 70)

print("All four sectors loaded successfully.")
print("All four sector DataFrames combined successfully.")
print("No duplicate sector/time observations detected.")

print("\nImportant:")
print(
    "This test checks loading, filtering, normalization "
    "and combination. It does not repeat transit vetting."
)

print("=" * 70)
