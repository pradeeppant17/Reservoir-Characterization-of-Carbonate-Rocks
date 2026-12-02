"""
Carbonate Petrophysics & Rock-Physics Conditioning Module (src/petrophysics.py).

Computes:
- Volume of Shale (Vsh) from Gamma Ray (Linear or Larionov)
- Density Porosity (Phi_D), Total Neutron-Density Porosity (Phi_t), and Effective Porosity (Phi_e)
- Sonic Porosity (Phi_s) via Wyllie time-average and Secondary Porosity Index (SPI = Phi_t - Phi_s)
- Variable Cementation Exponent (m = m_base + coeff * SPI) for vuggy/moldic carbonates
- Water Saturation (Sw) via Archie's equation & Bulk Volume Water (BVW = Phi_e * Sw)
- Matrix permeability baseline (Lucia / Timur-Coates carbonate formulation)
- Compressional Velocity (Vp), Acoustic Impedance (AI = Vp * RHOB), and Reflectivity (RC)
- Unsupervised / rule-anchored Electrofacies (GMM / K-Means) when discrete core facies are absent
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.data_loader import WellData

logger = logging.getLogger(__name__)


def compute_vshale(
    gr: np.ndarray,
    gr_clean: float,
    gr_shale: float,
    method: str = "larionov_old",
) -> np.ndarray:
    """Compute Shale Volume (Vsh) from Gamma Ray log.

    Args:
        gr: Gamma Ray array (gAPI).
        gr_clean: Clean carbonate baseline GR (gAPI).
        gr_shale: Pure shale baseline GR (gAPI).
        method: 'linear' or 'larionov_old' (Mesozoic/Paleogene carbonate calibration).

    Returns:
        Vshale array strictly bounded in [0.0, 1.0].
    """
    igr = (gr - gr_clean) / max(gr_shale - gr_clean, 1e-6)
    igr = np.clip(igr, 0.0, 1.0)
    if method.lower() == "larionov_old":
        vsh = 0.33 * (2.0 ** (2.0 * igr) - 1.0)
    else:
        vsh = igr
    return np.clip(vsh, 0.0, 1.0)


def evaluate_well_petrophysics(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Perform complete carbonate petrophysical and rock-physics evaluation on a single well DataFrame.

    Args:
        df: Standardized well DataFrame containing `DEPT`, `GR`, `RHOB`, `NPHI`, `DT`, `RT`.
        config: Pipeline configuration dictionary.

    Returns:
        DataFrame augmented with petrophysical and rock-physics columns.
    """
    pet_cfg = config.get("petrophysics", {})
    out = df.copy()

    # Interpolate any small internal NaNs in core wireline curves
    for col in ["GR", "RHOB", "NPHI", "DT", "RT"]:
        if col in out.columns:
            out[col] = out[col].interpolate(method="linear", limit_direction="both")

    gr = out["GR"].to_numpy(dtype=float)
    rhob = out["RHOB"].to_numpy(dtype=float)
    nphi = out["NPHI"].to_numpy(dtype=float)
    dt = out["DT"].to_numpy(dtype=float)
    rt = np.maximum(out["RT"].to_numpy(dtype=float), 0.05)

    # 1. Shale Volume (VSH)
    p_clean = float(pet_cfg.get("gr_clean_percentile", 5.0))
    p_shale = float(pet_cfg.get("gr_shale_percentile", 95.0))
    gr_clean = min(float(np.nanpercentile(gr, p_clean)), 18.0)
    gr_shale = max(float(np.nanpercentile(gr, p_shale)), 85.0)
    vsh = compute_vshale(gr, gr_clean, gr_shale, method=str(pet_cfg.get("vsh_method", "larionov_old")))

    # 2. Apparent Matrix Density & Porosity (PHI_D, PHI_T, PHI_E)
    rho_calcite = float(pet_cfg.get("rho_ma_calcite", 2.71))
    rho_dolomite = float(pet_cfg.get("rho_ma_dolomite", 2.87))
    rho_fl = float(pet_cfg.get("rho_fluid", 1.05))
    phi_max = float(pet_cfg.get("phi_max", 0.45))

    # Estimate dolomite fraction from density-neutron excess in low-shale zones
    apparent_rho_ma = (rhob - nphi * rho_fl) / np.maximum(1.0 - nphi, 0.25)
    dolo_weight = np.clip((apparent_rho_ma - rho_calcite) / (rho_dolomite - rho_calcite), 0.0, 1.0) * (1.0 - vsh)
    rho_ma_eff = (1.0 - dolo_weight) * rho_calcite + dolo_weight * rho_dolomite

    phi_d = (rho_ma_eff - rhob) / (rho_ma_eff - rho_fl)
    phi_d = np.clip(phi_d, 0.0, phi_max)
    nphi_corr = np.clip(nphi, 0.0, phi_max + 0.10)

    # Total Porosity (root-mean-square density-neutron combination, robust to gas/light oil)
    phi_t = np.sqrt(0.5 * (phi_d ** 2 + nphi_corr ** 2))
    phi_t = np.clip(phi_t, 0.005, phi_max)

    # Effective Porosity corrected for clay-bound water
    phi_e = phi_t * (1.0 - 0.85 * vsh)
    phi_e = np.clip(phi_e, 0.0, phi_max)

    # 3. Sonic Porosity (Wyllie Time-Average) & Secondary Porosity Index (SPI)
    dt_ma_cal = float(pet_cfg.get("dt_ma_calcite", 47.6))
    dt_ma_dol = float(pet_cfg.get("dt_ma_dolomite", 43.5))
    dt_fl = float(pet_cfg.get("dt_fluid", 189.0))
    dt_ma_eff = (1.0 - dolo_weight) * dt_ma_cal + dolo_weight * dt_ma_dol

    phi_sonic = (dt - dt_ma_eff) / (dt_fl - dt_ma_eff)
    phi_sonic = np.clip(phi_sonic * (1.0 - 0.65 * vsh), 0.0, phi_max)

    # Secondary Porosity Index (SPI = Phi_ND - Phi_sonic): quantifies vuggy/moldic carbonate pores
    spi = np.clip(phi_e - phi_sonic, 0.0, 0.25)

    # 4. Variable Cementation Exponent (m) & Archie Water Saturation (Sw)
    a_archie = float(pet_cfg.get("archie_a", 1.0))
    m_base = float(pet_cfg.get("archie_m_base", 2.0))
    m_vug_coeff = float(pet_cfg.get("archie_m_vug_coeff", 2.2))
    m_min = float(pet_cfg.get("archie_m_min", 1.75))
    m_max = float(pet_cfg.get("archie_m_max", 2.65))
    n_archie = float(pet_cfg.get("archie_n", 2.0))
    rw = float(pet_cfg.get("rw", 0.035))

    m_var = np.clip(m_base + m_vug_coeff * spi, m_min, m_max)
    phi_archie = np.maximum(phi_e, 0.012)
    sw = ((a_archie * rw) / ((phi_archie ** m_var) * rt)) ** (1.0 / n_archie)
    sw = np.clip(sw, 0.0, 1.0)

    # Bulk Volume Water (BVW = Phi_e * Sw)
    bvw = phi_e * sw

    # 5. Rock-Physics Logs: Vp (m/s), Acoustic Impedance AI (g/cc * m/s), Reflectivity (RC)
    vp = 304800.0 / np.maximum(dt, 35.0)
    ai = vp * rhob
    rc = np.zeros_like(ai)
    rc[:-1] = (ai[1:] - ai[:-1]) / (ai[1:] + ai[:-1] + 1e-12)

    # 6. Petrophysical Permeability Estimate (mD) & Core-Calibrated Log10(Perm)
    log10_k_petro = -2.2 + 17.5 * phi_e + 11.0 * spi - 1.4 * vsh
    k_petro = np.clip(10.0 ** log10_k_petro, 0.005, 3000.0)

    out["VSH"] = vsh
    out["PHI_D"] = phi_d
    out["PHI_T"] = phi_t
    out["PHI_E"] = phi_e
    out["PHI_SONIC"] = phi_sonic
    out["SPI"] = spi
    out["ARCHIE_M"] = m_var
    out["SW"] = sw
    out["BVW"] = bvw
    out["VP"] = vp
    out["AI"] = ai
    out["RC"] = rc
    out["RT_LOG10"] = np.log10(rt)
    out["PERM_PETRO"] = k_petro

    if "CORE_PERM" in out.columns and out["CORE_PERM"].notna().any():
        out["PERM"] = out["CORE_PERM"].fillna(pd.Series(k_petro, index=out.index)).clip(lower=0.005)
    else:
        out["PERM"] = k_petro
    out["LOG10_PERM"] = np.log10(np.maximum(out["PERM"].to_numpy(dtype=float), 0.005))

    return out


def assign_unsupervised_electrofacies(
    wells: Dict[str, WellData],
    config: Dict[str, Any],
    force_unsupervised: bool = False,
) -> Dict[str, WellData]:
    """Generate or standardize 4 carbonate electrofacies across all wells.

    If discrete `FACIES` labels exist in the LAS files and `force_unsupervised=False`,
    copies `FACIES` into `ELECTROFACIES` while also fitting a baseline Gaussian Mixture
    Model (`GMM_FACIES`) sorted by physical shale/porosity/density rules so both are available.

    Facies Convention:
        0: Shale Caprock (High VSH / GR)
        1: Tight Micritic Limestone (Low VSH, Low PHI_E, High AI)
        2: Dolomitized Intercrystalline Packstone (Intermediate PHI_E, Higher RHOB)
        3: Porous Oolitic/Vuggy Grainstone Shoal (High PHI_E, High SPI, Lower AI)
    """
    seed = int(config.get("project", {}).get("seed", 42))
    n_facies = int(config.get("petrophysics", {}).get("n_facies", 4))

    feature_cols = ["VSH", "PHI_E", "RHOB", "AI", "SPI"]
    combined_frames = []
    for w_data in wells.values():
        combined_frames.append(w_data.df[feature_cols])
    all_X = pd.concat(combined_frames, axis=0, ignore_index=True).fillna(0.0).to_numpy(dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(all_X)

    gmm = GaussianMixture(n_components=n_facies, covariance_type="full", random_state=seed, n_init=3)
    raw_clusters = gmm.fit_predict(X_scaled)

    # Map arbitrary GMM cluster IDs to physical carbonate facies (0: Shale, 1: Tight LS, 2: Dolomite, 3: Porous Shoal)
    centroids = scaler.inverse_transform(gmm.means_)
    # centroids columns: [0: VSH, 1: PHI_E, 2: RHOB, 3: AI, 4: SPI]
    remaining = set(range(n_facies))

    # Cluster with highest VSH -> 0 (Shale Caprock)
    shale_cluster = max(remaining, key=lambda c: centroids[c, 0])
    remaining.remove(shale_cluster)

    # Cluster among remaining with highest PHI_E -> 3 (Porous Oolitic/Vuggy Shoal)
    shoal_cluster = max(remaining, key=lambda c: centroids[c, 1])
    remaining.remove(shoal_cluster)

    # Cluster among remaining with lowest PHI_E -> 1 (Tight Micritic Limestone)
    tight_cluster = min(remaining, key=lambda c: centroids[c, 1])
    remaining.remove(tight_cluster)

    # Remaining cluster -> 2 (Dolomitized Packstone)
    dolo_cluster = remaining.pop() if remaining else tight_cluster

    cluster_to_facies = {
        shale_cluster: 0,
        tight_cluster: 1,
        dolo_cluster: 2,
        shoal_cluster: 3,
    }

    for w_name, w_data in wells.items():
        X_w = scaler.transform(w_data.df[feature_cols].fillna(0.0).to_numpy(dtype=float))
        pred_raw = gmm.predict(X_w)
        gmm_facies = np.array([cluster_to_facies.get(int(c), 1) for c in pred_raw], dtype=int)
        w_data.df["GMM_FACIES"] = gmm_facies

        if "FACIES" in w_data.df.columns and w_data.df["FACIES"].notna().all() and not force_unsupervised:
            w_data.df["ELECTROFACIES"] = w_data.df["FACIES"].round().astype(int)
        else:
            w_data.df["ELECTROFACIES"] = gmm_facies

    return wells


def run_petrophysical_pipeline(wells: Dict[str, WellData], config: Dict[str, Any]) -> Dict[str, WellData]:
    """Execute full petrophysical & electrofacies evaluation across all loaded wells."""
    for w_name, w_data in wells.items():
        w_data.df = evaluate_well_petrophysics(w_data.df, config)
    wells = assign_unsupervised_electrofacies(wells, config)
    logger.info("Completed petrophysical evaluation for %d wells.", len(wells))
    return wells
