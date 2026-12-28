
"""
ASTRA-AI: Reusable Lightcurve Detrending Utilities

Provides:
1. detrend_lightcurve()

Method:
- Running median filter.
- Independent processing by sector.
- Splitting at large observing gaps.
- Division by the estimated trend.

Input data are not modified.
Original flux columns are retained.
"""

import numpy as np
import pandas as pd

from scipy.ndimage import median_filter


# ================================================================
# 1. INTERNAL FUNCTION: DETREND ONE CONTINUOUS SEGMENT
# ================================================================

def _detrend_segment(
    time_values,
    flux_values,
    window_days
):
    """
    Detrend one continuous observing segment.

    Returns:
        trend
        detrended_flux
        window_samples
        cadence_minutes
    """

    time_values = np.asarray(time_values, dtype=float)
    flux_values = np.asarray(flux_values, dtype=float)

    if len(time_values) != len(flux_values):
        raise ValueError("Time and flux arrays have different lengths.")

    if len(time_values) < 5:
        raise ValueError(
            "At least five observations are required per segment."
        )

    if not np.isfinite(time_values).all():
        raise ValueError("Time contains NaN or infinite values.")

    if not np.isfinite(flux_values).all():
        raise ValueError("Flux contains NaN or infinite values.")

    if np.any(flux_values <= 0):
        raise ValueError(
            "Flux must be positive for multiplicative detrending."
        )

    time_differences = np.diff(time_values)

    if np.any(time_differences <= 0):
        raise ValueError(
            "Time values must be strictly increasing within a segment."
        )

    # Estimate the median observational cadence.
    cadence_days = float(np.median(time_differences))

    if not np.isfinite(cadence_days) or cadence_days <= 0:
        raise ValueError("Could not calculate a valid observational cadence.")

    cadence_minutes = cadence_days * 1440.0

    # Convert the requested window from days to observations.
    window_samples = int(round(window_days / cadence_days))

    # Median filter requires an odd-sized window.
    if window_samples % 2 == 0:
        window_samples += 1

    # Do not allow the window to exceed the segment length.
    maximum_odd_window = (
        len(flux_values)
        if len(flux_values) % 2 == 1
        else len(flux_values) - 1
    )

    window_samples = min(
        window_samples,
        maximum_odd_window
    )

    if window_samples < 5:
        raise ValueError(
            "Detrending window is too small for this segment."
        )

    # Estimate the slow baseline using a running median.
    trend = median_filter(
        flux_values,
        size=window_samples,
        mode="nearest"
    )

    if not np.isfinite(trend).all():
        raise ValueError("Estimated trend contains invalid values.")

    if np.any(trend <= 0):
        raise ValueError("Estimated trend contains non-positive values.")

    # Divide the original flux by the estimated trend.
    detrended_flux = (flux_values / trend) - 1.0

    if not np.isfinite(detrended_flux).all():
        raise ValueError("Detrended flux contains invalid values.")

    return (
        trend,
        detrended_flux,
        window_samples,
        cadence_minutes
    )


# ================================================================
# 2. MAIN REUSABLE DETRENDING FUNCTION
# ================================================================

def detrend_lightcurve(
    lightcurve,
    time_column="time",
    flux_column="normalized_flux",
    group_column="sector",
    window_days=1.5,
    max_gap_days=0.5
):
    """
    Apply running-median detrending to a lightcurve DataFrame.

    Parameters
    ----------
    lightcurve : pandas.DataFrame
        Input lightcurve.

    time_column : str
        Name of the observation-time column.

    flux_column : str
        Name of the flux column to detrend.

    group_column : str or None
        Column used to separate sectors.
        Set to None to process the whole dataset and
        separate segments using time gaps only.

    window_days : float
        Running-median window in days.
        Default: 1.5 days.

    max_gap_days : float
        Split the data when consecutive observations
        are separated by more than this interval.
        Default: 0.5 days.

    Returns
    -------
    pandas.DataFrame
        Original columns plus:

        trend_flux
        detrended_flux
        detrended_flux_ppm
        detrending_window_samples
        cadence_minutes
    """

    # ------------------------------------------------------------
    # Validate inputs.
    # ------------------------------------------------------------

    if not isinstance(lightcurve, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if lightcurve.empty:
        raise ValueError("Input lightcurve is empty.")

    if not np.isfinite(window_days) or window_days <= 0:
        raise ValueError("window_days must be positive and finite.")

    if not np.isfinite(max_gap_days) or max_gap_days <= 0:
        raise ValueError("max_gap_days must be positive and finite.")

    required_columns = [
        time_column,
        flux_column
    ]

    if group_column is not None:
        required_columns.append(group_column)

    missing = [
        column
        for column in required_columns
        if column not in lightcurve.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required lightcurve columns: {missing}"
        )

    # Work on a copy; never overwrite the user's input.
    result = lightcurve.copy().reset_index(drop=True)

    time_values = pd.to_numeric(
        result[time_column],
        errors="coerce"
    ).to_numpy(dtype=float)

    flux_values = pd.to_numeric(
        result[flux_column],
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(time_values).all():
        raise ValueError("Input time column contains invalid values.")

    if not np.isfinite(flux_values).all():
        raise ValueError("Input flux column contains invalid values.")

    if np.any(flux_values <= 0):
        raise ValueError("Input flux must be positive.")

    # ------------------------------------------------------------
    # Prepare output columns.
    # ------------------------------------------------------------

    result["trend_flux"] = np.nan
    result["detrended_flux"] = np.nan
    result["detrended_flux_ppm"] = np.nan

    result["detrending_window_samples"] = np.nan
    result["cadence_minutes"] = np.nan

    # ------------------------------------------------------------
    # Separate sectors when requested.
    # ------------------------------------------------------------

    if group_column is None:

        groups = [
            np.arange(len(result), dtype=int)
        ]

    else:

        grouped = result.groupby(
            group_column,
            sort=False,
            dropna=False
        )

        groups = [
            np.asarray(positions, dtype=int)
            for positions in grouped.indices.values()
        ]

    # ------------------------------------------------------------
    # Process each sector independently.
    # ------------------------------------------------------------

    for group_number, positions in enumerate(groups, start=1):

        # Sort observations chronologically within this group.
        order = np.argsort(
            time_values[positions],
            kind="stable"
        )

        positions = positions[order]

        group_times = time_values[positions]

        # Identify observing gaps.
        gap_locations = np.where(
            np.diff(group_times) > max_gap_days
        )[0] + 1

        segments = np.split(
            positions,
            gap_locations
        )

        # --------------------------------------------------------
        # Detrend each continuous segment independently.
        # --------------------------------------------------------

        for segment_number, segment_positions in enumerate(
            segments,
            start=1
        ):

            if len(segment_positions) < 5:
                raise ValueError(
                    f"Group {group_number}, segment {segment_number} "
                    "has fewer than five observations."
                )

            segment_time = time_values[segment_positions]
            segment_flux = flux_values[segment_positions]

            (
                trend,
                detrended,
                window_samples,
                cadence_minutes
            ) = _detrend_segment(
                time_values=segment_time,
                flux_values=segment_flux,
                window_days=window_days
            )

            result.loc[
                segment_positions,
                "trend_flux"
            ] = trend

            result.loc[
                segment_positions,
                "detrended_flux"
            ] = detrended

            result.loc[
                segment_positions,
                "detrended_flux_ppm"
            ] = detrended * 1_000_000.0

            result.loc[
                segment_positions,
                "detrending_window_samples"
            ] = window_samples

            result.loc[
                segment_positions,
                "cadence_minutes"
            ] = cadence_minutes

    # ------------------------------------------------------------
    # Final verification.
    # ------------------------------------------------------------

    output_columns = [
        "trend_flux",
        "detrended_flux",
        "detrended_flux_ppm"
    ]

    if not np.isfinite(
        result[output_columns].to_numpy(dtype=float)
    ).all():
        raise RuntimeError(
            "Detrending produced missing or non-finite output values."
        )

    return result


# ================================================================
# 3. MODULE INFORMATION
# ================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("ASTRA-AI: DETRENDING MODULE")
    print("=" * 70)

    print("Available functions:")
    print("1. detrend_lightcurve()")
    print("2. _detrend_segment() [internal]")

    print("\nMethod: Running-median filter")
    print("Default window: 1.5 days")
    print("Default gap threshold: 0.5 days")

    print("\nModule imported and executed successfully.")
    print("=" * 70)
