"""Array-level TESS target-pixel difference-image diagnostics for ASTRA-AI.

These utilities produce diagnostic images and pixel centroids. They do not by themselves
rule out blends or establish that the transit source is the target star.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
from astropy.io import fits


def load_tpf_cube(path: Path, quality_zero_only: bool = True) -> dict:
    """Load TIME, FLUX and QUALITY from a TESS target-pixel FITS file."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with fits.open(path, memmap=False) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            raise ValueError(f"No target-pixel table in FITS file: {path}")
        table = hdul[1].data
        names = {name.casefold(): name for name in hdul[1].columns.names}
        for required in ("time", "flux", "quality"):
            if required not in names:
                raise ValueError(f"TPF file missing {required.upper()} column: {path}")
        time = np.array(table[names["time"]], dtype=float).copy()
        cube = np.array(table[names["flux"]], dtype=float).copy()
        quality = np.array(table[names["quality"]], dtype=np.int64).copy()
        primary_header = hdul[0].header.copy()
        table_header = hdul[1].header.copy()
    if cube.ndim != 3 or cube.shape[0] != len(time):
        raise ValueError(f"Expected FLUX cube shape (cadence, row, column); got {cube.shape}")
    valid = np.isfinite(time) & np.any(np.isfinite(cube), axis=(1, 2))
    if quality_zero_only:
        valid &= quality == 0
    if not np.any(valid):
        raise ValueError("No valid TPF cadences remain after filtering.")
    time, cube, quality = time[valid], cube[valid], quality[valid]
    order = np.argsort(time, kind="stable")
    return {
        "time": time[order],
        "flux_cube": cube[order],
        "quality": quality[order],
        "primary_header": primary_header,
        "table_header": table_header,
        "source_path": str(path.resolve()),
    }


def compute_difference_image(flux_cube, in_transit_mask, out_of_transit_mask, min_frames: int = 3) -> dict:
    """Compute median out-of-transit minus median in-transit pixel images.

    A positive value marks pixels that are dimmer in transit. Masks must match cadence count.
    """
    cube = np.asarray(flux_cube, dtype=float)
    in_mask = np.asarray(in_transit_mask, dtype=bool)
    out_mask = np.asarray(out_of_transit_mask, dtype=bool)
    if cube.ndim != 3:
        raise ValueError("flux_cube must have shape (cadence, row, column).")
    if in_mask.shape != (cube.shape[0],) or out_mask.shape != (cube.shape[0],):
        raise ValueError("Transit and out-of-transit masks must match cadence dimension.")
    if np.any(in_mask & out_mask):
        raise ValueError("In-transit and out-of-transit masks must not overlap.")
    if in_mask.sum() < min_frames or out_mask.sum() < min_frames:
        raise ValueError(f"At least {min_frames} frames are required in each group.")
    in_image = np.nanmedian(cube[in_mask], axis=0)
    out_image = np.nanmedian(cube[out_mask], axis=0)
    difference = out_image - in_image
    if not np.isfinite(difference).any():
        raise ValueError("Difference image contains no finite pixels.")
    return {
        "in_transit_image": in_image,
        "out_of_transit_image": out_image,
        "difference_image": difference,
        "n_in_transit_frames": int(in_mask.sum()),
        "n_out_of_transit_frames": int(out_mask.sum()),
    }


def image_centroid(image, positive_only: bool = True) -> tuple[float, float]:
    """Calculate an intensity-weighted (row, column) centroid after border-median subtraction."""
    data = np.asarray(image, dtype=float)
    if data.ndim != 2 or not np.isfinite(data).any():
        raise ValueError("image must be a finite 2D image with at least one finite pixel.")
    finite = np.isfinite(data)
    border = np.zeros(data.shape, dtype=bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    background_pixels = data[finite & border]
    background = float(np.nanmedian(background_pixels)) if background_pixels.size else float(np.nanmedian(data))
    weights = np.where(finite, data - background, 0.0)
    if positive_only:
        weights = np.clip(weights, 0.0, None)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Image has no positive centroid weight after background subtraction.")
    rows, cols = np.indices(data.shape, dtype=float)
    return float((rows * weights).sum() / total), float((cols * weights).sum() / total)


def analyse_difference_image(difference_result: dict, pixel_scale_arcsec: float | None = None) -> dict:
    """Measure the difference-image centroid relative to the out-of-transit image centroid."""
    diff = np.asarray(difference_result["difference_image"], dtype=float)
    out_image = np.asarray(difference_result["out_of_transit_image"], dtype=float)
    diff_centroid = image_centroid(diff, positive_only=True)
    out_centroid = image_centroid(out_image, positive_only=True)
    dr = diff_centroid[0] - out_centroid[0]
    dc = diff_centroid[1] - out_centroid[1]
    offset_pixels = float(np.hypot(dr, dc))
    result = {
        "difference_centroid_row": diff_centroid[0],
        "difference_centroid_column": diff_centroid[1],
        "out_of_transit_centroid_row": out_centroid[0],
        "out_of_transit_centroid_column": out_centroid[1],
        "row_offset_pixels": float(dr),
        "column_offset_pixels": float(dc),
        "centroid_offset_pixels": offset_pixels,
        "interpretation": "Diagnostic pixel offset only; not a blend-exclusion result.",
    }
    if pixel_scale_arcsec is not None:
        scale = float(pixel_scale_arcsec)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("pixel_scale_arcsec must be positive and finite.")
        result["centroid_offset_arcsec_approx"] = offset_pixels * scale
    return result
