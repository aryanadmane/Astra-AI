
"""
ASTRA-AI: Reusable TESS SPOC Lightcurve Utilities

Functions:
1. find_fits_file()       - Locate a FITS file by exact filename.
2. load_spoc_lightcurve() - Load, filter and normalize a SPOC lightcurve.
3. combine_lightcurves()  - Combine multiple sector lightcurves safely.

The original FITS TIME values are retained without applying
any additional time conversion.
"""

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from astropy.io import fits


# ================================================================
# 1. FIND A FITS FILE
# ================================================================

def find_fits_file(
    filename: str,
    search_dir: Path
) -> Path:
    """
    Search recursively for a FITS file with an exact filename.

    Parameters
    ----------
    filename : str
        Exact FITS filename to locate.

    search_dir : Path
        Directory in which to search recursively.

    Returns
    -------
    Path
        Absolute path to the matching FITS file.

    Raises
    ------
    FileNotFoundError
        If no matching file is found.

    RuntimeError
        If multiple files with the same filename are found.
    """

    filename = str(filename)
    search_dir = Path(search_dir)

    if not search_dir.exists():
        raise FileNotFoundError(
            f"Search directory does not exist: {search_dir}"
        )

    if not search_dir.is_dir():
        raise NotADirectoryError(
            f"Search path is not a directory: {search_dir}"
        )

    matches = [
        path
        for path in search_dir.rglob("*.fits")
        if path.name.casefold() == filename.casefold()
    ]

    if len(matches) == 0:
        raise FileNotFoundError(
            f"Could not find FITS file: {filename}\n"
            f"Search directory: {search_dir}"
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple copies found for {filename}:\n"
            + "\n".join(str(path) for path in matches)
        )

    return matches[0].resolve()


# ================================================================
# 2. LOAD AND NORMALIZE A TESS SPOC LIGHTCURVE
# ================================================================

def load_spoc_lightcurve(
    path: Path,
    sector: int,
    quality_zero_only: bool = True,
    normalize: bool = True
) -> pd.DataFrame:
    """
    Load a TESS SPOC lightcurve from a FITS file.

    The default processing follows the existing ASTRA-AI
    TOI 4649.01 analysis:

    - Read TIME.
    - Read PDCSAP_FLUX.
    - Read PDCSAP_FLUX_ERR.
    - Read QUALITY.
    - Remove invalid measurements.
    - Optionally retain only QUALITY == 0.
    - Sort observations by time.
    - Normalize flux and flux uncertainty using the
      median flux of this sector.

    Parameters
    ----------
    path : Path
        Path to the SPOC lightcurve FITS file.

    sector : int
        TESS observing sector number.

    quality_zero_only : bool
        If True, retain only observations with QUALITY == 0.

    normalize : bool
        If True, create normalized_flux and
        normalized_flux_error columns.

    Returns
    -------
    pandas.DataFrame
        Processed lightcurve with columns:

        time
        flux
        flux_error
        quality
        sector
        normalized_flux
        normalized_flux_error
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Lightcurve FITS file does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Expected a FITS file, received: {path}"
        )

    # ------------------------------------------------------------
    # Open FITS file and read the lightcurve table.
    # Copy arrays before closing the FITS file.
    # ------------------------------------------------------------

    with fits.open(path, memmap=False) as hdul:

        if len(hdul) <= 1:
            raise ValueError(
                f"FITS file has no extension 1: {path}"
            )

        table = hdul[1].data

        if table is None:
            raise ValueError(
                f"FITS extension 1 contains no data: {path}"
            )

        available_columns = list(hdul[1].columns.names)

        required_columns = [
            "TIME",
            "PDCSAP_FLUX",
            "PDCSAP_FLUX_ERR",
            "QUALITY"
        ]

        # Match column names without depending on letter case.
        column_lookup = {
            name.casefold(): name
            for name in available_columns
        }

        missing_columns = [
            name
            for name in required_columns
            if name.casefold() not in column_lookup
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required FITS columns in {path.name}: "
                f"{missing_columns}"
            )

        time = np.array(
            table[column_lookup["time"]],
            dtype=np.float64
        ).copy()

        flux = np.array(
            table[column_lookup["pdcsap_flux"]],
            dtype=np.float64
        ).copy()

        flux_error = np.array(
            table[column_lookup["pdcsap_flux_err"]],
            dtype=np.float64
        ).copy()

        quality = np.array(
            table[column_lookup["quality"]],
            dtype=np.int64
        ).copy()

    # ------------------------------------------------------------
    # Verify array lengths.
    # ------------------------------------------------------------

    if not (
        len(time)
        == len(flux)
        == len(flux_error)
        == len(quality)
    ):
        raise ValueError(
            f"FITS columns have inconsistent lengths: {path.name}"
        )

    if len(time) == 0:
        raise ValueError(
            f"FITS file contains no observations: {path.name}"
        )

    # ------------------------------------------------------------
    # Remove invalid observations.
    # Same filtering logic as the original analysis script.
    # ------------------------------------------------------------

    valid = (
        np.isfinite(time)
        & np.isfinite(flux)
        & np.isfinite(flux_error)
        & (flux > 0)
    )

    if quality_zero_only:
        valid &= quality == 0

    if not np.any(valid):
        raise ValueError(
            f"No valid observations remain after filtering: "
            f"{path.name}"
        )

    # ------------------------------------------------------------
    # Construct the DataFrame.
    # ------------------------------------------------------------

    df = pd.DataFrame({
        "time": time[valid],
        "flux": flux[valid],
        "flux_error": flux_error[valid],
        "quality": quality[valid],
        "sector": int(sector)
    })

    # Sort observations chronologically.
    df = (
        df.sort_values("time")
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------
    # Normalize each sector independently.
    # ------------------------------------------------------------

    if normalize:

        sector_median = float(df["flux"].median())

        if not np.isfinite(sector_median) or sector_median <= 0:
            raise ValueError(
                f"Invalid median flux in sector {sector}: "
                f"{sector_median}"
            )

        df["normalized_flux"] = (
            df["flux"] / sector_median
        )

        df["normalized_flux_error"] = (
            df["flux_error"] / sector_median
        )

    return df


# ================================================================
# 3. COMBINE MULTIPLE SECTOR LIGHTCURVES
# ================================================================

def combine_lightcurves(
    lightcurves: Sequence[pd.DataFrame],
    reject_duplicates: bool = True
) -> pd.DataFrame:
    """
    Combine multiple sector lightcurves into one DataFrame.

    Observations are sorted by time.

    Duplicate timestamps are checked within the same sector.
    Identical times belonging to different sectors are not
    treated as duplicates.

    Parameters
    ----------
    lightcurves : Sequence[pandas.DataFrame]
        Collection of sector lightcurve DataFrames.

    reject_duplicates : bool
        If True, raise an error when duplicate sector/time
        combinations are found.

    Returns
    -------
    pandas.DataFrame
        Combined, chronologically sorted lightcurve.
    """

    if not lightcurves:
        raise ValueError(
            "No lightcurves were supplied for combination."
        )

    for index, df in enumerate(lightcurves):

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                f"Item {index} is not a pandas DataFrame."
            )

        required_columns = [
            "time",
            "sector"
        ]

        missing = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Lightcurve {index} is missing columns: {missing}"
            )

        if df.empty:
            raise ValueError(
                f"Lightcurve {index} is empty."
            )

    # Combine all sectors.
    combined = pd.concat(
        lightcurves,
        ignore_index=True
    )

    # Sort chronologically.
    combined = (
        combined.sort_values("time")
        .reset_index(drop=True)
    )

    # Check repeated timestamps within each sector.
    duplicate_count = int(
        combined.duplicated(
            subset=["sector", "time"]
        ).sum()
    )

    if reject_duplicates and duplicate_count > 0:
        raise RuntimeError(
            f"Found {duplicate_count} duplicate observations "
            "within sectors. Investigate the input files "
            "before continuing."
        )

    return combined


# ================================================================
# 4. MODULE INFORMATION
# ================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("ASTRA-AI: LIGHTCURVE MODULE")
    print("=" * 70)

    print("Available functions:")
    print("1. find_fits_file()")
    print("2. load_spoc_lightcurve()")
    print("3. combine_lightcurves()")

    print("\nModule imported and executed successfully.")
    print("=" * 70)
