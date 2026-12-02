"""
Automated Verification & Unit Test Suite (tests/test_pipeline.py).

Verifies:
  (a) Multi-well LAS & 3D post-stack SEG-Y ingestion and null handling (-999.25 -> NaN)
  (b) Physical bounds of petrophysical outputs (0 <= Phi_e <= 0.45, 0 <= Sw <= 1.0, 0 <= Vsh <= 1.0, AI > 0)
  (c) Well-to-seismic tie correlation threshold (R > 0.65 across benchmark wells)
  (d) Model-based post-stack acoustic impedance inversion convergence (residual energy reduction & blind-well R)
  (e) Zero well-overlap (zero data leakage) in Leave-One-Well-Out (LOWO) cross-validation & SHAP validity
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

os.environ.setdefault("KMP_AFFINITY", "disabled")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import pytest

from main import run_full_pipeline
from src.data_loader import load_config, standardize_well_dataframe


@pytest.fixture(scope="module")
def pipeline_outputs() -> Dict[str, Any]:
    """Run the end-to-end pipeline once per test session and return all artifacts."""
    return run_full_pipeline(config_path="config.yaml", force_regenerate=False)


def test_a_las_and_segy_ingestion(pipeline_outputs: Dict[str, Any]) -> None:
    """(a) Verify LAS & SEG-Y ingestion, mnemonic standardization, and -999.25 null replacement."""
    config = load_config("config.yaml")
    wells = pipeline_outputs["wells"]
    seismic = pipeline_outputs["seismic"]

    assert len(wells) >= 5, "Expected at least 5 wells in carbonate platform benchmark."
    for w_name, w_data in wells.items():
        for req_col in ["DEPT", "GR", "RHOB", "NPHI", "DT", "RT"]:
            assert req_col in w_data.df.columns, f"Missing required curve {req_col} in {w_name}"
            assert not np.any(np.isclose(w_data.df[req_col].dropna(), -999.25)), f"Unhandled -999.25 in {w_name}"

    # Verify explicit -999.25 replacement on synthetic raw DataFrame
    dummy_raw = pd.DataFrame(
        {
            "DEPTH": [1500.0, 1500.5, 1501.0],
            "GAMMA": [25.0, -999.25, 42.0],
            "RHOZ": [2.65, 2.71, -999.25],
        }
    )
    std_df = standardize_well_dataframe(dummy_raw, config["mnemonics"], config["null_values"])
    assert np.isnan(std_df.loc[1, "GR"]), "Sentinel -999.25 in GR was not converted to NaN."
    assert np.isnan(std_df.loc[2, "RHOB"]), "Sentinel -999.25 in RHOB was not converted to NaN."

    # Check 3D SEG-Y volume geometry
    n_il, n_xl, n_samp = seismic.shape
    assert n_il >= 10 and n_xl >= 10 and n_samp >= 100
    assert seismic.dt_ms > 0.0
    assert np.all(np.isfinite(seismic.amplitudes))


def test_b_petrophysical_physical_bounds(pipeline_outputs: Dict[str, Any]) -> None:
    """(b) Verify physical bounds of petrophysical outputs: 0 <= Phi_e <= 0.45, 0 <= Sw <= 1.0, Vsh, SPI, AI."""
    wells = pipeline_outputs["wells"]

    for w_name, w_data in wells.items():
        df = w_data.df
        phi_e = df["PHI_E"].to_numpy(dtype=float)
        phi_t = df["PHI_T"].to_numpy(dtype=float)
        sw = df["SW"].to_numpy(dtype=float)
        vsh = df["VSH"].to_numpy(dtype=float)
        spi = df["SPI"].to_numpy(dtype=float)
        ai = df["AI"].to_numpy(dtype=float)
        fac = df["ELECTROFACIES"].to_numpy(dtype=int)

        assert np.all((phi_e >= 0.0) & (phi_e <= 0.45)), f"PHI_E out of [0, 0.45] bounds in {w_name}"
        assert np.all((phi_t >= 0.0) & (phi_t <= 0.45)), f"PHI_T out of [0, 0.45] bounds in {w_name}"
        assert np.all((sw >= 0.0) & (sw <= 1.0)), f"SW out of [0, 1] bounds in {w_name}"
        assert np.all((vsh >= 0.0) & (vsh <= 1.0)), f"VSH out of [0, 1] bounds in {w_name}"
        assert np.all(spi >= 0.0), f"Negative Secondary Porosity Index (SPI) in {w_name}"
        assert np.all((ai > 3000.0) & (ai < 25000.0)), f"Unphysical Acoustic Impedance in {w_name}"
        assert set(np.unique(fac)).issubset({0, 1, 2, 3}), f"Invalid electrofacies labels in {w_name}"


def test_c_well_to_seismic_tie_correlation_threshold(pipeline_outputs: Dict[str, Any]) -> None:
    """(c) Verify well-to-seismic tie correlation threshold (R > 0.65 on synthetic benchmark)."""
    tie_results = pipeline_outputs["tie_results"]

    correlations = []
    for w_name, res in tie_results.items():
        assert res.correlation_r > 0.65, (
            f"Well {w_name} tie correlation R={res.correlation_r:.3f} is below required 0.65 threshold."
        )
        assert len(res.synthetic_trace) == len(res.observed_trace)
        correlations.append(res.correlation_r)

    assert float(np.mean(correlations)) > 0.75, "Mean multi-well tie correlation should exceed 0.75."


def test_d_model_based_inversion_convergence(pipeline_outputs: Dict[str, Any]) -> None:
    """(d) Verify post-stack model-based acoustic impedance inversion convergence & blind-well accuracy."""
    inversion = pipeline_outputs["inversion"]
    seismic = pipeline_outputs["seismic"]

    assert inversion.inverted_ai.shape == seismic.shape
    assert inversion.lfm_ai.shape == seismic.shape
    assert np.all(np.isfinite(inversion.inverted_ai))

    # Residual energy must be significantly lower than observed seismic energy
    assert inversion.residual_energy_reduction > 0.60, (
        f"Inversion residual energy reduction ({inversion.residual_energy_reduction:.2%}) is too low."
    )

    # Blind-well LOWO impedance correlation check
    mean_blind_r = float(inversion.blind_well_metrics["Inverted_Pearson_R"].mean())
    assert mean_blind_r > 0.75, f"Mean blind-well inverted AI correlation R={mean_blind_r:.3f} is below 0.75."


def test_e_lowo_zero_well_overlap_and_figures(pipeline_outputs: Dict[str, Any]) -> None:
    """(e) Verify zero well-overlap in Leave-One-Well-Out (LOWO) CV, valid 3D predictions, SHAP, & figures."""
    ml_res = pipeline_outputs["ml_res"]
    figure_paths = pipeline_outputs["figure_paths"]

    assert len(ml_res.lowo_fold_audit) >= 10
    for fold in ml_res.lowo_fold_audit:
        train_set = set(fold["train_wells"])
        test_set = set(fold["test_wells"])
        assert len(test_set) == 1
        assert fold["held_out_well"] in test_set
        assert train_set.isdisjoint(test_set), f"Well overlap detected in fold {fold}"

    # Verify physical bounds of 3D predicted reservoir volumes
    assert np.all((ml_res.predicted_phi_e_3d >= 0.0) & (ml_res.predicted_phi_e_3d <= 0.45))
    assert np.all((ml_res.predicted_shoal_prob_3d >= 0.0) & (ml_res.predicted_shoal_prob_3d <= 1.0))
    assert np.all(np.isfinite(ml_res.shap_well_values))
    assert np.all(np.isfinite(ml_res.shap_seismic_values))

    # Verify all 8 publication figures exist and are non-empty files
    assert len(figure_paths) == 8
    for fig_p in figure_paths:
        p = Path(fig_p)
        assert p.exists() and p.stat().st_size > 10000, f"Figure {p} missing or empty."
