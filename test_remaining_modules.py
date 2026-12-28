"""Smoke tests for the five remaining reusable ASTRA-AI modules.

Run from the project root after copying src/ into D:\\ASTRA-AI:
    python tests/test_remaining_modules.py
The BLS and difference-image tests use synthetic data. Catalogue and model tests
use the actual project datasets/models when available.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.bls_search import run_bls_search
from src.vetting import vet_candidate
from src.difference_imaging import compute_difference_image, analyse_difference_image
from src.catalogue import load_kepler_catalogue, load_tess_catalogue, find_kepler_target, find_tess_target
from src.prediction import predict_kepler_candidates, predict_tess_candidates, KEPLER_FEATURES, TESS_FEATURES


def test_bls():
    rng = np.random.default_rng(123)
    time = np.arange(0.0, 60.0, 0.02)
    period, epoch, duration, depth = 4.2, 1.0, 0.12, 0.008
    phase_time = ((time - epoch + period / 2) % period) - period / 2
    flux = 1.0 + rng.normal(0, 0.001, len(time))
    flux[np.abs(phase_time) < duration / 2] -= depth
    result = run_bls_search(
        time, flux, durations_days=np.array([0.08, 0.12, 0.16]),
        minimum_period_days=3.0, maximum_period_days=5.5,
        frequency_factor=1.0, oversample=8,
    )
    recovered = result["best"]["period_days"]
    print("Synthetic BLS injected period:", period, "recovered:", recovered)
    assert abs(recovered - period) < 0.08
    assert len(result["ranked_peaks"]) > 0


def test_vetting():
    df = pd.DataFrame({
        "transit_number": [-52, -51, -50, -49, -1, 1],
        "depth_ppm": [635, 898, 524, 613, 601, 540],
        "depth_uncertainty_ppm": [151, 151, 153, 152, 152, 160],
    })
    result = vet_candidate(
        df,
        secondary_eclipse={"depth_ppm": 22, "uncertainty_ppm": 54},
        centroid_offsets_arcsec=[2.3, 4.8, 2.2, 14.1],
    )
    print("Vetting depth summary:", result["depth_consistency"])
    print("Odd/even:", result["odd_even_test"])
    assert result["depth_consistency"]["n_events"] == 6
    assert result["odd_even_test"]["status"] != "NOT_ASSESSED"


def test_difference_imaging():
    rng = np.random.default_rng(42)
    cube = rng.normal(100.0, 0.2, size=(20, 5, 5))
    # Add a point-source-like pixel at (2, 3); make it dimmer in transit.
    cube[:, 2, 3] += 50.0
    in_mask = np.zeros(20, dtype=bool)
    out_mask = np.zeros(20, dtype=bool)
    in_mask[:8] = True
    out_mask[8:] = True
    cube[in_mask, 2, 3] -= 5.0
    diff = compute_difference_image(cube, in_mask, out_mask, min_frames=3)
    measured = analyse_difference_image(diff, pixel_scale_arcsec=21.0)
    print("Synthetic difference-image centroid:", measured)
    assert diff["difference_image"].shape == (5, 5)
    assert measured["centroid_offset_pixels"] >= 0


def _first_complete_row(df, features):
    available = df.loc[:, features].apply(pd.to_numeric, errors="coerce")
    valid = np.isfinite(available.to_numpy(dtype=float)).all(axis=1)
    if not valid.any():
        raise RuntimeError("No complete candidate row available for prediction smoke test.")
    return df.loc[[valid[valid].index[0]]].copy()


def test_catalogues_and_predictions():
    kepler_path = ROOT / "02_Dataset" / "cumulative_2026.12.18_01.33.31.csv"
    tess_path = ROOT / "02_Dataset" / "TOI_2026.12.19_09.50.28.csv"
    if kepler_path.exists():
        kcat = load_kepler_catalogue(kepler_path)
        krow = find_kepler_target(kcat, koi_name="K01804.01")
        print("Kepler catalogue target rows:", len(krow))
        candidate = _first_complete_row(kcat, KEPLER_FEATURES)
        pred = predict_kepler_candidates(candidate)
        print("Kepler model smoke-test:", pred[["model_predicted_class", "model_score_class_1"]].to_dict("records"))
    else:
        print("Kepler catalogue test skipped: expected file not found.")

    if tess_path.exists():
        tcat = load_tess_catalogue(tess_path)
        # The TOI export column names vary; the loader and finder report a clear error if unavailable.
        candidate = _first_complete_row(tcat, TESS_FEATURES)
        pred = predict_tess_candidates(candidate)
        print("TESS model smoke-test:", pred[["model_predicted_class", "model_score_class_1"]].to_dict("records"))
    else:
        print("TESS catalogue test skipped: expected file not found.")


def main():
    print("=" * 70)
    print("ASTRA-AI: REMAINING MODULES SMOKE TEST")
    print("=" * 70)
    test_bls()
    test_vetting()
    test_difference_imaging()
    test_catalogues_and_predictions()
    print("=" * 70)
    print("SMOKE TESTS FINISHED")
    print("Synthetic BLS, vetting and difference-imaging checks passed if no assertion failed.")
    print("Catalogue/model checks run when the project's expected files are present.")
    print("=" * 70)


if __name__ == "__main__":
    main()
