
"""
ASTRA-AI: Reusable Phase-Folding Utilities

Functions:
1. fold_lightcurve()
   Calculate orbital phase for every observation.

2. select_phase_window()
   Select observations around the transit centre.

Important:
The supplied epoch must use the same time reference and
time units as the lightcurve time column.

For TESS, if time is BTJD, supply epoch in BTJD.
For Kepler, use an epoch in the same time system as
the corresponding Kepler time values.
"""

import numpy as np
import pandas as pd


# ================================================================
# 1. MAIN PHASE-FOLDING FUNCTION
# ================================================================

def fold_lightcurve(
    lightcurve,
    period_days,
    epoch,
    time_column="time",
    sort_by_phase=True
):
    """
    Calculate orbital phase for a lightcurve.

    Parameters
    ----------
    lightcurve : pandas.DataFrame
        Input lightcurve.

    period_days : float
        Orbital period in days.

    epoch : float
        Transit reference epoch in the same time coordinate
        as the input time column.

    time_column : str
        Name of the observation-time column.

    sort_by_phase : bool
        If True, sort the output around phase zero.

    Returns
    -------
    pandas.DataFrame
        Original columns plus:

        phase_days
        phase_hours
        phase_cycles

    Phase convention
    ----------------
    Phase is centred on the transit epoch:

        phase_days =
        ((time - epoch + period/2) % period) - period/2

    The resulting range is:

        -period/2 <= phase_days < period/2
    """

    # ------------------------------------------------------------
    # Validate input DataFrame.
    # ------------------------------------------------------------

    if not isinstance(lightcurve, pd.DataFrame):
        raise TypeError(
            "lightcurve must be a pandas DataFrame."
        )

    if lightcurve.empty:
        raise ValueError(
            "Cannot fold an empty lightcurve."
        )

    if time_column not in lightcurve.columns:
        raise ValueError(
            f"Time column '{time_column}' not found."
        )

    if not np.isfinite(period_days) or period_days <= 0:
        raise ValueError(
            "period_days must be positive and finite."
        )

    if not np.isfinite(epoch):
        raise ValueError(
            "Epoch must be finite."
        )

    # ------------------------------------------------------------
    # Read and validate observation times.
    # ------------------------------------------------------------

    times = pd.to_numeric(
        lightcurve[time_column],
        errors="coerce"
    ).to_numpy(dtype=float)

    if not np.isfinite(times).all():
        raise ValueError(
            "Time column contains NaN or infinite values."
        )

    # ------------------------------------------------------------
    # Calculate centred orbital phase.
    # ------------------------------------------------------------

    phase_days = (
        (times - epoch + period_days / 2.0)
        % period_days
    ) - period_days / 2.0

    # Convert phase from days to hours.
    phase_hours = phase_days * 24.0

    # Express phase in orbital cycles.
    phase_cycles = phase_days / period_days

    # ------------------------------------------------------------
    # Construct output without modifying original data.
    # ------------------------------------------------------------

    result = lightcurve.copy().reset_index(drop=True)

    result["phase_days"] = phase_days
    result["phase_hours"] = phase_hours
    result["phase_cycles"] = phase_cycles

    # ------------------------------------------------------------
    # Verify phase range.
    # ------------------------------------------------------------

    half_period = period_days / 2.0

    tolerance = 1e-10

    if np.any(phase_days < -half_period - tolerance):
        raise RuntimeError(
            "Calculated phase is below the expected range."
        )

    if np.any(phase_days >= half_period + tolerance):
        raise RuntimeError(
            "Calculated phase exceeds the expected range."
        )

    if not np.isfinite(
        result[
            ["phase_days", "phase_hours", "phase_cycles"]
        ].to_numpy(dtype=float)
    ).all():
        raise RuntimeError(
            "Phase calculation produced invalid values."
        )

    # Sort by phase if requested.
    if sort_by_phase:
        result = (
            result.sort_values("phase_hours")
            .reset_index(drop=True)
        )

    return result


# ================================================================
# 2. SELECT A WINDOW AROUND TRANSIT PHASE ZERO
# ================================================================

def select_phase_window(
    folded_lightcurve,
    window_hours=6.0,
    phase_column="phase_hours"
):
    """
    Select observations around the transit centre.

    Parameters
    ----------
    folded_lightcurve : pandas.DataFrame
        Output from fold_lightcurve().

    window_hours : float
        Half-width of the selected phase window.

        Example:
        6.0 means observations from -6 to +6 hours.

    phase_column : str
        Name of the phase column, in hours.

    Returns
    -------
    pandas.DataFrame
        Selected observations, sorted by phase.
    """

    if not isinstance(folded_lightcurve, pd.DataFrame):
        raise TypeError(
            "folded_lightcurve must be a pandas DataFrame."
        )

    if folded_lightcurve.empty:
        raise ValueError(
            "Folded lightcurve is empty."
        )

    if phase_column not in folded_lightcurve.columns:
        raise ValueError(
            f"Phase column '{phase_column}' not found."
        )

    if not np.isfinite(window_hours) or window_hours <= 0:
        raise ValueError(
            "window_hours must be positive and finite."
        )

    phase = pd.to_numeric(
        folded_lightcurve[phase_column],
        errors="coerce"
    )

    if not np.isfinite(phase.to_numpy(dtype=float)).all():
        raise ValueError(
            "Phase column contains invalid values."
        )

    selected = folded_lightcurve.loc[
        phase.abs() <= window_hours
    ].copy()

    selected = (
        selected.sort_values(phase_column)
        .reset_index(drop=True)
    )

    if selected.empty:
        raise ValueError(
            "No observations found inside the requested phase window."
        )

    return selected


# ================================================================
# 3. MODULE INFORMATION
# ================================================================

if __name__ == "__main__":

    print("=" * 70)
    print("ASTRA-AI: PHASE-FOLDING MODULE")
    print("=" * 70)

    print("Available functions:")
    print("1. fold_lightcurve()")
    print("2. select_phase_window()")

    print("\nPhase convention: Transit centred at phase zero.")
    print("Supported time unit: Days.")
    print("Supported phase display unit: Hours.")

    print("\nModule imported and executed successfully.")
    print("=" * 70)
