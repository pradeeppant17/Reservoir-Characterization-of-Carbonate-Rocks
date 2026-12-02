"""
Model-Based Post-Stack Acoustic Impedance Inversion & Low-Frequency Model (src/seismic_inversion.py).

Implements:
1. Horizon-Guided Stratigraphic Low-Frequency Model (LFM):
   - Maps training well Acoustic Impedance `AI(t)` into stratigraphic relative coordinates
     guided by interpreted horizon surfaces (`Top_Reservoir`, `Top_Shoal`, `Base_Shoal`, `Base_Reservoir`)
   - Interpolates across the 3D/2D volume via Inverse Distance Weighting (IDW) along stratigraphic layers
   - Applies a zero-phase Butterworth low-pass filter (e.g. 0-10 Hz) to supply the seismic missing low frequencies
   - Supports strict blind-well exclusion during Leave-One-Well-Out (LOWO) cross-validation
2. Model-Based Post-Stack Acoustic Impedance Inversion:
   - Formulates the linearized logarithmic impedance convolutional model:
     `d_obs = W * (0.5 * D * ln(AI)) = G * L`
   - Solves the Tikhonov regularized inverse problem minimizing:
     `J(L) = ||G*L - d_obs||_2^2 + alpha^2 * ||L - L_LFM||_2^2 + beta^2 * ||D_2*(L - L_LFM)||_2^2`
   - Outputs 3D Inverted Acoustic Impedance (`AI_inv`), Relative Impedance (`AI_rel`),
     Synthetic Seismic (`d_syn`), Residual Volume (`d_obs - d_syn`), and Blind-Well Validation Metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.ndimage
import scipy.signal

from src.data_loader import SeismicVolume
from src.well_tie import WellTieResult

logger = logging.getLogger(__name__)


@dataclass
class InversionResult:
    """Container for 3D Model-Based Acoustic Impedance Inversion outputs and validation metrics."""

    lfm_ai: np.ndarray                # Low-Frequency Model AI cube (n_il, n_xl, n_samples)
    inverted_ai: np.ndarray           # Model-Based Inverted AI cube (n_il, n_xl, n_samples)
    relative_ai: np.ndarray           # Band-limited Relative AI cube (AI_inv - AI_lfm)
    synthetic_seismic: np.ndarray     # Forward-modeled synthetic seismic cube from AI_inv
    residual_seismic: np.ndarray      # Residual cube (d_obs - d_syn)
    strat_rel_depth: np.ndarray       # 3D Relative stratigraphic coordinate cube
    residual_energy_reduction: float  # Fractional reduction in seismic residual energy (0..1)
    blind_well_metrics: pd.DataFrame  # Leave-One-Well-Out blind-well impedance validation table


def _extract_horizon_grids(
    seismic: SeismicVolume,
    horizons_df: Optional[pd.DataFrame],
) -> Dict[str, np.ndarray]:
    """Convert `horizons_df` into 2D TWT grids `(n_ilines, n_xlines)` for stratigraphic guiding."""
    n_il, n_xl, _ = seismic.shape
    twt_min, twt_max = float(seismic.twt_ms[0]), float(seismic.twt_ms[-1])
    span = twt_max - twt_min

    default_horizons = {
        "Top_Reservoir": np.full((n_il, n_xl), twt_min + 0.22 * span),
        "Top_Shoal": np.full((n_il, n_xl), twt_min + 0.30 * span),
        "Base_Shoal": np.full((n_il, n_xl), twt_min + 0.42 * span),
        "Base_Reservoir": np.full((n_il, n_xl), twt_min + 0.56 * span),
    }
    if horizons_df is None or horizons_df.empty:
        return default_horizons

    grids: Dict[str, np.ndarray] = {}
    for h_name in ["Top_Reservoir", "Top_Shoal", "Base_Shoal", "Base_Reservoir"]:
        if h_name not in horizons_df.columns:
            grids[h_name] = default_horizons[h_name]
            continue
        grid = np.zeros((n_il, n_xl), dtype=float)
        piv = horizons_df.pivot(index="INLINE", columns="XLINE", values=h_name)
        for i, il in enumerate(seismic.ilines):
            for j, xl in enumerate(seismic.xlines):
                if il in piv.index and xl in piv.columns:
                    grid[i, j] = float(piv.loc[il, xl])
                else:
                    grid[i, j] = float(default_horizons[h_name][i, j])
        grids[h_name] = grid
    return grids


def compute_stratigraphic_coordinate_cube(
    seismic: SeismicVolume,
    horizons_df: Optional[pd.DataFrame],
) -> np.ndarray:
    """Compute a piecewise-linear relative stratigraphic coordinate `s(il, xl, t)` across the 3D volume.

    Maps each structural horizon to fixed stratigraphic index levels:
      - `t = twt_start` -> `s = 0.0`
      - `t = Top_Reservoir` -> `s = 1.0`
      - `t = Top_Shoal` -> `s = 2.0`
      - `t = Base_Shoal` -> `s = 3.0`
      - `t = Base_Reservoir` -> `s = 4.0`
      - `t = twt_end` -> `s = 5.0`
    so that lateral interpolation between wells follows structural folds and pinch-outs accurately.
    """
    n_il, n_xl, n_samp = seismic.shape
    twt = seismic.twt_ms
    t_start = float(twt[0])
    t_end = float(twt[-1])

    h_grids = _extract_horizon_grids(seismic, horizons_df)
    strat_cube = np.zeros((n_il, n_xl, n_samp), dtype=float)
    s_knots = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=float)

    for i in range(n_il):
        for j in range(n_xl):
            t_knots = np.array(
                [
                    t_start,
                    h_grids["Top_Reservoir"][i, j],
                    h_grids["Top_Shoal"][i, j],
                    h_grids["Base_Shoal"][i, j],
                    h_grids["Base_Reservoir"][i, j],
                    t_end,
                ],
                dtype=float,
            )
            t_knots = np.maximum.accumulate(t_knots)
            strat_cube[i, j, :] = np.interp(twt, t_knots, s_knots)

    return strat_cube


def build_low_frequency_model(
    seismic: SeismicVolume,
    tie_results: Dict[str, WellTieResult],
    strat_cube: np.ndarray,
    config: Dict[str, Any],
    training_wells: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Build a 3D Horizon-Guided Low-Frequency Acoustic Impedance Model (LFM).

    Strictly uses only `training_wells` (if specified) to prevent data leakage during
    Leave-One-Well-Out (LOWO) validation.

    Args:
        seismic: `SeismicVolume` instance.
        tie_results: Dictionary of `WellTieResult` objects.
        strat_cube: 3D relative stratigraphic coordinate cube from `compute_stratigraphic_coordinate_cube`.
        config: Pipeline configuration dictionary.
        training_wells: Optional sequence of well names allowed to contribute to the LFM.

    Returns:
        3D numpy array `lfm_ai` of shape `(n_ilines, n_xlines, n_samples)`.
    """
    inv_cfg = config.get("seismic_inversion", {})
    cutoff_hz = float(inv_cfg.get("lfm_cutoff_hz", 10.0))
    filt_order = int(inv_cfg.get("lfm_filter_order", 3))
    idw_power = float(inv_cfg.get("idw_power", 2.0))

    active_names: List[str] = (
        [w for w in training_wells if w in tie_results]
        if training_wells is not None
        else list(tie_results.keys())
    )
    if not active_names:
        raise ValueError("At least one training well is required to construct the Low-Frequency Model.")

    n_il, n_xl, n_samp = seismic.shape
    s_grid = np.linspace(0.0, 5.0, n_samp)

    # Resample each training well's AI(t) onto the uniform stratigraphic coordinate s_grid
    well_ai_strat = []
    well_il_pos = []
    well_xl_pos = []

    for w_name in active_names:
        res = tie_results[w_name]
        il_idx = int(np.argmin(np.abs(seismic.ilines - res.inline)))
        xl_idx = int(np.argmin(np.abs(seismic.xlines - res.xline)))
        s_well = strat_cube[il_idx, xl_idx, :]
        ai_well = res.time_df["AI"].to_numpy(dtype=float)

        # Low-pass filter the well AI log before stratigraphic interpolation
        nyq = 1000.0 / (2.0 * float(seismic.dt_ms))
        wn = min(max(cutoff_hz / nyq, 0.02), 0.90)
        b_lp, a_lp = scipy.signal.butter(filt_order, wn, btype="lowpass")
        ai_well_lp = scipy.signal.filtfilt(b_lp, a_lp, ai_well)

        ai_on_s = np.interp(s_grid, s_well, ai_well_lp)
        well_ai_strat.append(ai_on_s)
        well_il_pos.append(float(il_idx))
        well_xl_pos.append(float(xl_idx))

    well_ai_strat_arr = np.vstack(well_ai_strat)  # (n_active_wells, n_samp)
    well_il_arr = np.array(well_il_pos, dtype=float)
    well_xl_arr = np.array(well_xl_pos, dtype=float)

    # Vectorized Inverse Distance Weighting (IDW) in (inline, xline) space along stratigraphic coordinate s
    il_idx_grid, xl_idx_grid = np.meshgrid(
        np.arange(n_il, dtype=float),
        np.arange(n_xl, dtype=float),
        indexing="ij",
    )
    dist2 = (
        (il_idx_grid[:, :, None] - well_il_arr[None, None, :]) ** 2
        + (xl_idx_grid[:, :, None] - well_xl_arr[None, None, :]) ** 2
        + 0.25
    )
    weights = 1.0 / (dist2 ** (0.5 * idw_power))
    weights /= np.sum(weights, axis=2, keepdims=True)

    # Interpolated AI in stratigraphic coordinates: (n_il, n_xl, n_samp)
    interp_strat_cube = np.einsum("ijk,kl->ijl", weights, well_ai_strat_arr)

    # Map back from stratigraphic coordinate s(il, xl, t) to two-way travel time t
    lfm_ai = np.zeros((n_il, n_xl, n_samp), dtype=float)
    nyq = 1000.0 / (2.0 * float(seismic.dt_ms))
    wn = min(max(cutoff_hz / nyq, 0.02), 0.90)
    b_lp, a_lp = scipy.signal.butter(filt_order, wn, btype="lowpass")

    for i in range(n_il):
        for j in range(n_xl):
            s_tr = strat_cube[i, j, :]
            ai_t = np.interp(s_tr, s_grid, interp_strat_cube[i, j, :])
            lfm_ai[i, j, :] = scipy.signal.filtfilt(b_lp, a_lp, ai_t)

    return np.clip(lfm_ai, 3500.0, 22000.0)


def build_forward_operator_matrix(wavelet: np.ndarray, n_samples: int) -> np.ndarray:
    """Construct the linearized forward seismic operator `G = 0.5 * W * D` mapping `L = ln(AI)` to seismic trace `d`."""
    n_wav = len(wavelet)
    n_half = n_wav // 2

    # First-order forward difference matrix D of shape (n_samples, n_samples): (D L)_i = L_{i+1} - L_i
    D = np.zeros((n_samples, n_samples), dtype=float)
    for i in range(n_samples - 1):
        D[i, i] = -1.0
        D[i, i + 1] = 1.0

    # Wavelet Toeplitz convolution matrix W of shape (n_samples, n_samples)
    W = np.zeros((n_samples, n_samples), dtype=float)
    for r in range(n_samples):
        for k in range(n_wav):
            c = r - (k - n_half)
            if 0 <= c < n_samples:
                W[r, c] = wavelet[k]

    G = 0.5 * (W @ D)
    return G


def invert_seismic_volume_model_based(
    seismic: SeismicVolume,
    lfm_ai: np.ndarray,
    wavelet: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perform 3D Tikhonov-regularized Model-Based Post-Stack Acoustic Impedance Inversion.

    Solves for all traces simultaneously using vectorized Cholesky matrix factorization:
        `(G^T G + alpha^2 I + beta^2 D2^T D2) L = G^T d_obs + (alpha^2 I + beta^2 D2^T D2) L_LFM`

    Returns:
        Tuple of `(inverted_ai, synthetic_seismic, residual_seismic)`.
    """
    inv_cfg = config.get("seismic_inversion", {})
    alpha = float(inv_cfg.get("alpha_prior", 0.18))
    beta = float(inv_cfg.get("beta_smooth", 0.08))

    n_il, n_xl, n_samp = seismic.shape
    G = build_forward_operator_matrix(wavelet, n_samp)

    # Second-order difference operator D2 for vertical smoothness regularization
    D2 = np.zeros((n_samp, n_samp), dtype=float)
    for i in range(1, n_samp - 1):
        D2[i, i - 1] = 1.0
        D2[i, i] = -2.0
        D2[i, i + 1] = 1.0

    GtG = G.T @ G
    g_scale = float(np.trace(GtG)) / max(n_samp, 1) + 1e-8
    prior_reg = (alpha ** 2) * g_scale * np.eye(n_samp) + (beta ** 2) * g_scale * (D2.T @ D2)

    lhs_matrix = GtG + prior_reg
    chol_factor = scipy.linalg.cho_factor(lhs_matrix, lower=True)

    # Reshape 3D volumes to 2D matrices of shape (n_samp, n_traces) for fast vectorized solve
    n_traces = n_il * n_xl
    d_obs_mat = seismic.amplitudes.reshape(n_traces, n_samp).T
    l_lfm_mat = np.log(np.maximum(lfm_ai.reshape(n_traces, n_samp).T, 1000.0))

    rhs_mat = (G.T @ d_obs_mat) + (prior_reg @ l_lfm_mat)
    l_inv_mat = scipy.linalg.cho_solve(chol_factor, rhs_mat)

    # Gentle lateral spatial smoothing of the high-frequency update (L_inv - L_lfm) to enhance lateral coherence
    delta_l_3d = (l_inv_mat - l_lfm_mat).T.reshape(n_il, n_xl, n_samp)
    if n_il > 2 and n_xl > 2:
        delta_l_3d = scipy.ndimage.gaussian_filter(delta_l_3d, sigma=(0.45, 0.45, 0.0))
    l_final_3d = l_lfm_mat.T.reshape(n_il, n_xl, n_samp) + delta_l_3d

    inverted_ai = np.clip(np.exp(l_final_3d), 3500.0, 22000.0)

    # Forward model synthetic seismic from inverted log-impedance
    l_final_mat = np.log(inverted_ai).reshape(n_traces, n_samp).T
    d_syn_mat = G @ l_final_mat
    synthetic_seismic = d_syn_mat.T.reshape(n_il, n_xl, n_samp)
    residual_seismic = seismic.amplitudes - synthetic_seismic

    return inverted_ai, synthetic_seismic, residual_seismic


def run_post_stack_inversion(
    seismic: SeismicVolume,
    tie_results: Dict[str, WellTieResult],
    wavelet: np.ndarray,
    horizons_df: Optional[pd.DataFrame],
    config: Dict[str, Any],
) -> InversionResult:
    """Execute full 3D horizon-guided LFM construction, Model-Based AI Inversion, and LOWO blind-well validation."""
    strat_cube = compute_stratigraphic_coordinate_cube(seismic, horizons_df)

    # 1. Full-field LFM and Model-Based AI Inversion
    lfm_ai = build_low_frequency_model(seismic, tie_results, strat_cube, config)
    inverted_ai, syn_seismic, res_seismic = invert_seismic_volume_model_based(
        seismic,
        lfm_ai=lfm_ai,
        wavelet=wavelet,
        config=config,
    )
    relative_ai = inverted_ai - lfm_ai

    obs_energy = float(np.sum(seismic.amplitudes ** 2)) + 1e-12
    res_energy = float(np.sum(res_seismic ** 2))
    energy_reduction = float(1.0 - (res_energy / obs_energy))

    # 2. Strict Leave-One-Well-Out (LOWO) Blind-Well Validation
    # For each held-out well, rebuild LFM strictly from the remaining N-1 wells and invert at the blind well trace
    all_well_names = list(tie_results.keys())
    blind_rows = []

    for held_out in all_well_names:
        train_wells = [w for w in all_well_names if w != held_out]
        lfm_fold = build_low_frequency_model(
            seismic,
            tie_results,
            strat_cube,
            config,
            training_wells=train_wells,
        )
        inv_fold, _, _ = invert_seismic_volume_model_based(
            seismic,
            lfm_ai=lfm_fold,
            wavelet=wavelet,
            config=config,
        )

        res = tie_results[held_out]
        il_idx = int(np.argmin(np.abs(seismic.ilines - res.inline)))
        xl_idx = int(np.argmin(np.abs(seismic.xlines - res.xline)))

        ai_true = res.time_df["AI"].to_numpy(dtype=float)
        ai_lfm_blind = lfm_fold[il_idx, xl_idx, :]
        ai_inv_blind = inv_fold[il_idx, xl_idx, :]

        # Store blind-well LFM and Inverted AI directly inside the well's time_df for downstream leakage-free ML
        res.time_df["AI_LFM_BLIND"] = ai_lfm_blind
        res.time_df["AI_INV_BLIND"] = ai_inv_blind
        res.time_df["AI_REL_BLIND"] = ai_inv_blind - ai_lfm_blind
        res.time_df["STRAT_REL_DEPTH"] = strat_cube[il_idx, xl_idx, :]

        r_inv = float(np.corrcoef(ai_true, ai_inv_blind)[0, 1])
        r_lfm = float(np.corrcoef(ai_true, ai_lfm_blind)[0, 1])
        ss_res = float(np.sum((ai_true - ai_inv_blind) ** 2))
        ss_tot = float(np.sum((ai_true - np.mean(ai_true)) ** 2)) + 1e-12
        r2_inv = 1.0 - (ss_res / ss_tot)
        rmse_inv = float(np.sqrt(np.mean((ai_true - ai_inv_blind) ** 2)))

        blind_rows.append(
            {
                "WELL": held_out,
                "INLINE": res.inline,
                "XLINE": res.xline,
                "LFM_Pearson_R": round(r_lfm, 4),
                "Inverted_Pearson_R": round(r_inv, 4),
                "Inverted_R2": round(r2_inv, 4),
                "Inverted_RMSE": round(rmse_inv, 2),
            }
        )

    blind_df = pd.DataFrame(blind_rows)
    logger.info(
        "Model-Based AI Inversion complete: Residual Energy Reduction = %.1f%%, Mean Blind-Well R = %.3f (R2 = %.3f)",
        100.0 * energy_reduction,
        blind_df["Inverted_Pearson_R"].mean(),
        blind_df["Inverted_R2"].mean(),
    )

    return InversionResult(
        lfm_ai=lfm_ai,
        inverted_ai=inverted_ai,
        relative_ai=relative_ai,
        synthetic_seismic=syn_seismic,
        residual_seismic=res_seismic,
        strat_rel_depth=strat_cube,
        residual_energy_reduction=energy_reduction,
        blind_well_metrics=blind_df,
    )
