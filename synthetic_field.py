"""
Synthetic Carbonate Platform & Open-Source Benchmark Generator (src/synthetic_field.py).

Attempts to fetch open-source Costa Gomes Carbonate Reservoir Benchmarking .LAS files
from GitHub and generates a complete, physically coupled 3D post-stack seismic (.sgy)
volume and 6 calibrated multi-well .LAS logs + core measurements modeling a heterogeneous
carbonate platform (Shale Caprock, Upper Tight Limestone, Porous Oolitic/Vuggy Carbonate
Shoal with lateral facies pinch-outs, Dolomitized Platform Core, and Basal Micrite).
"""

from __future__ import annotations

import logging
import urllib.request
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import lasio
import numpy as np
import pandas as pd
import scipy.ndimage
import scipy.signal
import segyio

logger = logging.getLogger(__name__)


def ricker_wavelet(freq_hz: float, dt_ms: float, length_ms: float = 128.0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a zero-phase analytical Ricker wavelet.

    Args:
        freq_hz: Dominant frequency in Hz.
        dt_ms: Sample rate in milliseconds.
        length_ms: Total wavelet duration in milliseconds.

    Returns:
        Tuple of (time_axis_ms, normalized_wavelet).
    """
    n_half = int(round((length_ms / 2.0) / dt_ms))
    t_ms = np.arange(-n_half, n_half + 1, dtype=float) * dt_ms
    t_sec = t_ms / 1000.0
    pi2_f2_t2 = (np.pi * freq_hz * t_sec) ** 2
    w = (1.0 - 2.0 * pi2_f2_t2) * np.exp(-pi2_f2_t2)
    w = w / (np.max(np.abs(w)) + 1e-12)
    return t_ms, w


def try_fetch_costa_gomes_reference(wells_dir: Path, api_url: str, timeout: float = 4.0) -> List[Path]:
    """Attempt to check/fetch open-source Costa Gomes .LAS files from GitHub if online.

    Note: Even if Costa Gomes well logs are present or downloaded, public repositories
    rarely include a matched 3D post-stack SEG-Y volume tied to all wells. This helper
    downloads any directly accessible .LAS files into a `costa_gomes_ref/` subfolder
    for reference while ensuring our coupled 3D Carbonate Platform benchmark is ready.

    Args:
        wells_dir: Target wells directory.
        api_url: GitHub Contents API URL for the Costa Gomes repository.
        timeout: Network timeout in seconds.

    Returns:
        List of downloaded reference LAS file paths (empty if offline or unavailable).
    """
    downloaded: List[Path] = []
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": "ReservoirChar-Dissertation-Pipeline"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        ref_dir = wells_dir / "costa_gomes_ref"
        for item in items:
            name = str(item.get("name", ""))
            dl_url = item.get("download_url")
            if name.lower().endswith(".las") and dl_url:
                ref_dir.mkdir(parents=True, exist_ok=True)
                dest = ref_dir / name
                if not dest.exists():
                    urllib.request.urlretrieve(dl_url, dest)
                downloaded.append(dest)
        if downloaded:
            logger.info("Downloaded %d reference LAS files from Costa Gomes repository.", len(downloaded))
    except Exception as exc:
        logger.info("Costa Gomes remote fetch skipped/offline (%s); using coupled 3D carbonate benchmark.", exc)
    return downloaded


def _build_horizon_surfaces(
    n_ilines: int,
    n_xlines: int,
    twt_start_ms: float,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    """Create 3D structural horizon surfaces (in TWT ms) for a carbonate anticline & shoal buildup."""
    il_grid, xl_grid = np.meshgrid(
        np.linspace(-1.0, 1.0, n_ilines),
        np.linspace(-1.0, 1.0, n_xlines),
        indexing="ij",
    )

    # Smooth gentle anticlinal dome centered near (il=0.05, xl=-0.05) with NW-SE trend
    radius2 = 0.75 * (il_grid - 0.05) ** 2 + 0.55 * (xl_grid + 0.05) ** 2 - 0.25 * (il_grid * xl_grid)
    dome_relief_ms = -36.0 * np.exp(-1.4 * np.maximum(0.0, radius2)) + 14.0 * radius2

    # Subtle structural undulation
    undulation = 3.5 * np.sin(2.2 * il_grid) * np.cos(1.8 * xl_grid)
    structure_shift = dome_relief_ms + undulation

    # Shoal thickness: thicker over the crest/windward shoal trend, pinching out on the SW/NE flanks
    shoal_factor = np.exp(-1.35 * ((il_grid - 0.1) ** 2 + 0.7 * (xl_grid + 0.08) ** 2))
    shoal_factor = np.clip(shoal_factor + 0.08 * np.cos(2.5 * xl_grid), 0.12, 1.0)
    shoal_thickness_ms = 24.0 + 42.0 * shoal_factor  # 24 ms (pinch-out flank) to 66 ms (shoal crest)

    top_caprock = twt_start_ms + 36.0 + 0.65 * structure_shift
    top_reservoir = twt_start_ms + 98.0 + structure_shift
    top_shoal = top_reservoir + 34.0  # 34 ms upper tight limestone rim
    base_shoal = top_shoal + shoal_thickness_ms
    base_reservoir = base_shoal + 58.0  # Dolomitized packstone platform core underneath

    return {
        "Top_Caprock": top_caprock,
        "Top_Reservoir": top_reservoir,
        "Top_Shoal": top_shoal,
        "Base_Shoal": base_shoal,
        "Base_Reservoir": base_reservoir,
        "Shoal_Factor": shoal_factor,
    }


def generate_carbonate_benchmark_dataset(config: Dict[str, Any], force_regenerate: bool = False) -> Dict[str, Any]:
    """Generate a physically consistent 3D carbonate platform SEG-Y volume and multi-well LAS dataset.

    If raw `.las` files and `.sgy` file already exist in `data/raw/wells` and `data/raw/seismic`
    (for instance, user-supplied Mukta Field files or previously generated benchmark data) and
    `force_regenerate=False`, existing files are preserved.

    Args:
        config: Parsed YAML configuration dictionary.
        force_regenerate: Whether to overwrite existing benchmark files.

    Returns:
        Summary dictionary with paths to generated/existing LAS files, SEG-Y volume, and metadata.
    """
    paths_cfg = config["paths"]
    wells_dir = Path(paths_cfg["wells_dir"])
    seismic_dir = Path(paths_cfg["seismic_dir"])
    wells_dir.mkdir(parents=True, exist_ok=True)
    seismic_dir.mkdir(parents=True, exist_ok=True)

    segy_path = seismic_dir / paths_cfg["segy_filename"]
    headers_path = wells_dir / paths_cfg["well_headers_filename"]
    horizons_path = wells_dir / paths_cfg["horizons_filename"]

    existing_las = sorted(wells_dir.glob("*.las")) + sorted(wells_dir.glob("*.LAS"))
    if existing_las and segy_path.exists() and headers_path.exists() and not force_regenerate:
        logger.info(
            "Found existing %d LAS files in %s and SEG-Y %s. Skipping regeneration.",
            len(existing_las),
            wells_dir,
            segy_path,
        )
        return {
            "las_files": existing_las,
            "segy_path": segy_path,
            "headers_path": headers_path,
            "horizons_path": horizons_path,
        }

    # Attempt non-blocking check for Costa Gomes reference files
    try_fetch_costa_gomes_reference(wells_dir, paths_cfg.get("costa_gomes_repo_api", ""))

    seed = int(config.get("project", {}).get("seed", 42))
    rng = np.random.default_rng(seed)

    syn_cfg = config.get("synthetic_benchmark", {})
    n_il = int(syn_cfg.get("n_ilines", 20))
    n_xl = int(syn_cfg.get("n_xlines", 40))
    n_samples = int(syn_cfg.get("n_samples", 220))
    dt_ms = float(syn_cfg.get("dt_ms", 2.0))
    twt_start_ms = float(syn_cfg.get("twt_start_ms", 1000.0))
    snr_db = float(syn_cfg.get("snr_db", 14.0))

    twt_axis_ms = twt_start_ms + np.arange(n_samples, dtype=float) * dt_ms
    horizons = _build_horizon_surfaces(n_il, n_xl, twt_start_ms, rng)

    # Build 3D property cubes in time domain: (n_il, n_xl, n_samples)
    facies_3d = np.zeros((n_il, n_xl, n_samples), dtype=int)
    gr_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    phi_t_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    phi_e_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    spi_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    rhob_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    vp_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    dt_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    rt_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    perm_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)
    nphi_3d = np.zeros((n_il, n_xl, n_samples), dtype=float)

    # Spatially correlated 3D geological heterogeneity field (smoothed Gaussian random field)
    raw_hetero = rng.normal(0.0, 1.0, size=(n_il, n_xl, n_samples))
    hetero_3d = scipy.ndimage.gaussian_filter(raw_hetero, sigma=(1.8, 2.5, 2.2))
    hetero_3d = hetero_3d / (np.std(hetero_3d) + 1e-8)

    # Fine-scale layering modulation along stratigraphic relative time
    for i in range(n_il):
        for j in range(n_xl):
            t_top_res = horizons["Top_Reservoir"][i, j]
            t_top_shoal = horizons["Top_Shoal"][i, j]
            t_base_shoal = horizons["Base_Shoal"][i, j]
            t_base_res = horizons["Base_Reservoir"][i, j]
            sf = horizons["Shoal_Factor"][i, j]

            for k, t in enumerate(twt_axis_ms):
                h_val = hetero_3d[i, j, k]
                if t < t_top_res:
                    # Facies 0: Shale Caprock
                    fac = 0
                    gr = 82.0 + 8.0 * np.sin(0.12 * t) + 5.0 * h_val
                    vsh = np.clip((gr - 18.0) / (105.0 - 18.0), 0.45, 0.92)
                    phi_e = np.clip(0.025 + 0.008 * h_val, 0.008, 0.05)
                    phi_t = np.clip(phi_e + 0.11 * vsh, 0.06, 0.18)
                    spi = 0.002
                    rho_ma = 2.60
                elif t < t_top_shoal:
                    # Facies 1: Upper Tight Micritic Limestone
                    fac = 1
                    gr = 19.0 + 4.0 * h_val
                    vsh = np.clip((gr - 12.0) / 90.0, 0.01, 0.14)
                    phi_e = np.clip(0.038 + 0.011 * h_val, 0.015, 0.065)
                    phi_t = phi_e / (1.0 - 0.5 * vsh)
                    spi = np.clip(0.005 + 0.003 * h_val, 0.0, 0.015)
                    rho_ma = 2.71
                elif t < t_base_shoal:
                    # Facies 3: Porous Oolitic / Vuggy Carbonate Grainstone Shoal
                    # Lateral facies transition: on far flank (sf < 0.24), grades into tight packstone/limestone
                    rel_shoal = (t - t_top_shoal) / max(t_base_shoal - t_top_shoal, 4.0)
                    shoal_profile = np.sin(np.pi * np.clip(rel_shoal, 0.05, 0.95))
                    local_phi = (0.125 + 0.135 * sf * shoal_profile) + 0.018 * h_val
                    if local_phi >= 0.125:
                        fac = 3
                    else:
                        fac = 2
                    gr = 13.5 + 2.8 * (1.0 - sf) + 2.5 * h_val
                    vsh = np.clip((gr - 10.0) / 95.0, 0.005, 0.08)
                    phi_e = np.clip(local_phi, 0.08, 0.28)
                    phi_t = np.clip(phi_e + 0.01 * vsh, 0.085, 0.29)
                    # High Secondary Porosity Index (vugs/molds) in the core of the shoal
                    spi = np.clip(0.025 + 0.048 * sf * shoal_profile + 0.006 * h_val, 0.01, 0.09)
                    rho_ma = 2.715
                elif t < t_base_res:
                    # Facies 2: Dolomitized Intercrystalline Packstone Platform Core
                    fac = 2
                    rel_dolo = (t - t_base_shoal) / max(t_base_res - t_base_shoal, 4.0)
                    dolo_profile = 0.5 + 0.5 * np.cos(np.pi * (rel_dolo - 0.4))
                    gr = 24.0 + 4.5 * h_val
                    vsh = np.clip((gr - 12.0) / 90.0, 0.03, 0.18)
                    phi_e = np.clip(0.092 + 0.032 * dolo_profile + 0.014 * h_val, 0.06, 0.145)
                    phi_t = np.clip(phi_e + 0.015 * vsh, 0.065, 0.16)
                    spi = np.clip(0.012 + 0.005 * h_val, 0.002, 0.028)
                    rho_ma = 2.84  # Dolomite-rich matrix density
                else:
                    # Facies 1: Basal Dense Micritic Limestone
                    fac = 1
                    gr = 22.0 + 3.5 * h_val
                    vsh = np.clip((gr - 12.0) / 90.0, 0.02, 0.15)
                    phi_e = np.clip(0.028 + 0.008 * h_val, 0.01, 0.05)
                    phi_t = np.clip(phi_e + 0.01 * vsh, 0.015, 0.06)
                    spi = 0.003
                    rho_ma = 2.71

                # Compute bulk density RHOB (g/cc)
                rho_fl = 1.05
                rhob = (1.0 - phi_t) * ((1.0 - vsh) * rho_ma + vsh * 2.58) + phi_t * rho_fl

                # Compute compressional velocity Vp (m/s) & Sonic DT (us/ft)
                # Wyllie time-average with vuggy stiffening effect (secondary pores stiffen frame relative to primary pores)
                phi_sonic = np.clip(phi_t - spi, 0.005, 0.35)
                dt_ma = 44.2 if fac == 2 else (47.6 if fac in (1, 3) else 78.0)
                dt_fl = 189.0
                dt = (1.0 - phi_sonic) * ((1.0 - vsh) * dt_ma + vsh * 92.0) + phi_sonic * dt_fl
                vp = 304800.0 / dt  # m/s

                # Neutron porosity NPHI (limestone scale)
                nphi = np.clip(phi_t + 0.14 * vsh - (0.015 if fac == 2 else 0.0) + 0.003 * h_val, 0.01, 0.42)

                # Water saturation & Deep Resistivity RT (Ohm.m) with oil column above OWC (TWT = 1175 ms)
                owc_ms = twt_start_ms + 178.0
                if fac in (2, 3) and t < owc_ms:
                    height_factor = np.clip((owc_ms - t) / 70.0, 0.1, 1.0)
                    sw = np.clip(0.16 + 0.18 * (1.0 - height_factor) + 0.015 / (phi_e + 0.05), 0.14, 0.65)
                elif fac == 1 and t < owc_ms:
                    sw = 0.72
                else:
                    sw = 0.95

                # Variable cementation exponent m = 2.0 + 2.2 * SPI
                m_exp = np.clip(2.0 + 2.2 * spi, 1.85, 2.55)
                rw = 0.035
                rt = (1.0 * rw) / ((np.maximum(phi_e, 0.015) ** m_exp) * (sw ** 2.0))
                rt = np.clip(rt, 0.8, 1500.0)

                # Carbonate Permeability (mD) following Lucia / Timur-Coates + vug connectivity enhancement
                log10_k = -2.2 + 17.5 * phi_e + 11.0 * spi - 1.4 * vsh + (0.35 if fac == 3 else 0.0)
                perm_md = float(np.clip(10.0 ** log10_k, 0.005, 2500.0))

                facies_3d[i, j, k] = fac
                gr_3d[i, j, k] = np.clip(gr, 5.0, 140.0)
                phi_t_3d[i, j, k] = phi_t
                phi_e_3d[i, j, k] = phi_e
                spi_3d[i, j, k] = spi
                rhob_3d[i, j, k] = np.clip(rhob, 1.95, 2.90)
                vp_3d[i, j, k] = vp
                dt_3d[i, j, k] = dt
                nphi_3d[i, j, k] = nphi
                rt_3d[i, j, k] = rt
                perm_3d[i, j, k] = perm_md

    # Compute 3D Acoustic Impedance (g/cc * m/s) and Reflectivity (RC)
    ai_3d = rhob_3d * vp_3d
    rc_3d = np.zeros_like(ai_3d)
    rc_3d[:, :, :-1] = (ai_3d[:, :, 1:] - ai_3d[:, :, :-1]) / (ai_3d[:, :, 1:] + ai_3d[:, :, :-1] + 1e-12)

    # Convolve with 35 Hz Ricker wavelet + add realistic band-limited seismic noise
    f_dom = float(config.get("well_tie", {}).get("ricker_freq_hz", 35.0))
    w_len_ms = float(config.get("well_tie", {}).get("wavelet_length_ms", 128.0))
    _, wavelet = ricker_wavelet(f_dom, dt_ms, w_len_ms)

    clean_seismic_3d = np.apply_along_axis(
        lambda tr: np.convolve(tr, wavelet, mode="same"),
        axis=2,
        arr=rc_3d,
    )

    # Add band-limited random noise scaled to target SNR (in dB)
    raw_noise = rng.normal(0.0, 1.0, size=clean_seismic_3d.shape)
    nyq = 1000.0 / (2.0 * dt_ms)
    b_bp, a_bp = scipy.signal.butter(3, [6.0 / nyq, 75.0 / nyq], btype="bandpass")
    band_noise = scipy.signal.filtfilt(b_bp, a_bp, raw_noise, axis=2)
    sig_rms = np.sqrt(np.mean(clean_seismic_3d ** 2)) + 1e-12
    noise_rms = np.sqrt(np.mean(band_noise ** 2)) + 1e-12
    target_noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    seismic_3d = clean_seismic_3d + band_noise * (target_noise_rms / noise_rms)

    # Write 3D post-stack SEG-Y volume via segyio
    _write_segy_cube(segy_path, seismic_3d, twt_axis_ms, dt_ms)

    # Export horizons CSV for horizon-guided Low-Frequency Model (LFM)
    horizon_rows = []
    for i in range(n_il):
        for j in range(n_xl):
            horizon_rows.append(
                {
                    "INLINE": i + 1,
                    "XLINE": j + 1,
                    "X": 450000.0 + (j * 25.0),
                    "Y": 2150000.0 + (i * 25.0),
                    "Top_Caprock": round(float(horizons["Top_Caprock"][i, j]), 3),
                    "Top_Reservoir": round(float(horizons["Top_Reservoir"][i, j]), 3),
                    "Top_Shoal": round(float(horizons["Top_Shoal"][i, j]), 3),
                    "Base_Shoal": round(float(horizons["Base_Shoal"][i, j]), 3),
                    "Base_Reservoir": round(float(horizons["Base_Reservoir"][i, j]), 3),
                }
            )
    pd.DataFrame(horizon_rows).to_csv(horizons_path, index=False)

    # Define 6 strategic wells sampling the carbonate platform (Crest, Windward Shoal, Leeward Shoal, North/South Flanks, Pinch-out)
    well_specs = [
        {"WELL": "WELL-01", "INLINE": 10, "XLINE": 20, "KB": 25.0, "DESC": "Anticlinal Crest - Thick Oolitic Shoal"},
        {"WELL": "WELL-02", "INLINE": 12, "XLINE": 16, "KB": 24.5, "DESC": "Central Shoal Core - High Vuggy Porosity"},
        {"WELL": "WELL-03", "INLINE": 8,  "XLINE": 25, "KB": 26.0, "DESC": "NE Shoal Margin - Intermediate Porosity"},
        {"WELL": "WELL-04", "INLINE": 15, "XLINE": 12, "KB": 25.5, "DESC": "SW Flank - Dolomitized Platform Transition"},
        {"WELL": "WELL-05", "INLINE": 6,  "XLINE": 31, "KB": 24.0, "DESC": "Outer Flank - Shoal Pinch-out Zone"},
        {"WELL": "WELL-06", "INLINE": 11, "XLINE": 22, "KB": 25.2, "DESC": "Crestal Appraisal - Blind Validation Well"},
    ]

    well_header_rows = []
    las_paths: List[Path] = []

    for w_spec in well_specs:
        w_name = w_spec["WELL"]
        il_idx = int(w_spec["INLINE"]) - 1
        xl_idx = int(w_spec["XLINE"]) - 1
        x_coord = 450000.0 + (xl_idx * 25.0)
        y_coord = 2150000.0 + (il_idx * 25.0)

        # Extract time-domain trace properties at the well location
        vp_t = vp_3d[il_idx, xl_idx, :]
        dt_t = dt_3d[il_idx, xl_idx, :]
        rhob_t = rhob_3d[il_idx, xl_idx, :]
        gr_t = gr_3d[il_idx, xl_idx, :]
        nphi_t = nphi_3d[il_idx, xl_idx, :]
        rt_t = rt_3d[il_idx, xl_idx, :]
        phie_t = phi_e_3d[il_idx, xl_idx, :]
        perm_t = perm_3d[il_idx, xl_idx, :]
        fac_t = facies_3d[il_idx, xl_idx, :]

        # Integrate Vp(t) along one-way time (dt_ms / 2000 s) to establish true Depth(t) curve
        # Start depth z0 at twt_start_ms assuming overburden average velocity 2800 m/s
        z0 = (twt_start_ms / 2000.0) * 2800.0
        dz_steps = vp_t * (dt_ms / 2000.0)
        depth_at_twt = z0 + np.concatenate([[0.0], np.cumsum(0.5 * (dz_steps[:-1] + dz_steps[1:]))])

        # Create uniform 0.5 m depth grid (standard borehole wireline sampling)
        dept_min = np.ceil(depth_at_twt[0] * 2.0) / 2.0
        dept_max = np.floor(depth_at_twt[-1] * 2.0) / 2.0
        dept_grid = np.arange(dept_min, dept_max + 0.1, 0.5)

        # Interpolate TWT and wireline logs onto the depth grid
        twt_z = np.interp(dept_grid, depth_at_twt, twt_axis_ms)
        gr_z = np.interp(dept_grid, depth_at_twt, gr_t) + rng.normal(0.0, 0.6, size=dept_grid.size)
        rhob_z = np.interp(dept_grid, depth_at_twt, rhob_t) + rng.normal(0.0, 0.005, size=dept_grid.size)
        nphi_z = np.interp(dept_grid, depth_at_twt, nphi_t) + rng.normal(0.0, 0.003, size=dept_grid.size)
        dt_z = np.interp(dept_grid, depth_at_twt, dt_t) + rng.normal(0.0, 0.35, size=dept_grid.size)
        rt_z = 10.0 ** np.interp(dept_grid, depth_at_twt, np.log10(rt_t))
        core_por_z = np.clip(
            np.interp(dept_grid, depth_at_twt, phie_t) + rng.normal(0.0, 0.004, size=dept_grid.size),
            0.005,
            0.35,
        )
        core_perm_z = np.clip(
            10.0 ** (np.interp(dept_grid, depth_at_twt, np.log10(perm_t)) + rng.normal(0.0, 0.05, size=dept_grid.size)),
            0.005,
            3000.0,
        )
        # Nearest-neighbor interpolation for discrete facies label
        nearest_idx = np.clip(
            np.searchsorted(depth_at_twt, dept_grid),
            0,
            len(fac_t) - 1,
        )
        fac_z = fac_t[nearest_idx].astype(float)

        # Write standard LAS 2.0 file using lasio
        las = lasio.LASFile()
        las.well.WELL.value = w_name
        las.well.FLD.value = config.get("project", {}).get("field_name", "Carbonate Platform")
        las.well.NULL.value = -999.25
        las.well.STRT.value = float(dept_grid[0])
        las.well.STOP.value = float(dept_grid[-1])
        las.well.STEP.value = 0.5

        las.append_curve("DEPT", dept_grid, unit="M", descr="Measured Depth")
        las.append_curve("GR", np.round(gr_z, 3), unit="GAPI", descr="Gamma Ray")
        las.append_curve("RHOB", np.round(rhob_z, 4), unit="G/CC", descr="Bulk Density")
        las.append_curve("NPHI", np.round(nphi_z, 4), unit="V/V", descr="Neutron Porosity (Limestone)")
        las.append_curve("DT", np.round(dt_z, 3), unit="US/FT", descr="Compressional Sonic Slowness")
        las.append_curve("RT", np.round(rt_z, 3), unit="OHMM", descr="Deep Resistivity")
        las.append_curve("CORE_POR", np.round(core_por_z, 4), unit="V/V", descr="Core Plug Effective Porosity")
        las.append_curve("CORE_PERM", np.round(core_perm_z, 4), unit="MD", descr="Core Klinkenberg Permeability")
        las.append_curve("FACIES", fac_z, unit="CLASS", descr="Carbonate Lithofacies Class")
        las.append_curve("TWT", np.round(twt_z, 3), unit="MS", descr="Calibrated Checkshot Two-Way Time")

        las_file_path = wells_dir / f"{w_name}.las"
        with open(las_file_path, "w", encoding="utf-8") as f_out:
            las.write(f_out, version=2.0)
        las_paths.append(las_file_path)

        well_header_rows.append(
            {
                "WELL": w_name,
                "INLINE": int(w_spec["INLINE"]),
                "XLINE": int(w_spec["XLINE"]),
                "X": x_coord,
                "Y": y_coord,
                "KB": float(w_spec["KB"]),
                "Z0_M": float(z0),
                "TWT0_MS": float(twt_start_ms),
                "Top_Caprock_TWT": float(horizons["Top_Caprock"][il_idx, xl_idx]),
                "Top_Reservoir_TWT": float(horizons["Top_Reservoir"][il_idx, xl_idx]),
                "Top_Shoal_TWT": float(horizons["Top_Shoal"][il_idx, xl_idx]),
                "Base_Shoal_TWT": float(horizons["Base_Shoal"][il_idx, xl_idx]),
                "Base_Reservoir_TWT": float(horizons["Base_Reservoir"][il_idx, xl_idx]),
                "DESCRIPTION": w_spec["DESC"],
            }
        )

    pd.DataFrame(well_header_rows).to_csv(headers_path, index=False)
    logger.info(
        "Generated 3D Carbonate Platform SEG-Y (%dx%dx%d) and %d multi-well .LAS files.",
        n_il,
        n_xl,
        n_samples,
        len(las_paths),
    )

    return {
        "las_files": las_paths,
        "segy_path": segy_path,
        "headers_path": headers_path,
        "horizons_path": horizons_path,
    }


def _write_segy_cube(segy_path: Path, cube_3d: np.ndarray, twt_axis_ms: np.ndarray, dt_ms: float) -> None:
    """Write a 3D post-stack numpy array (n_ilines, n_xlines, n_samples) to standard SEG-Y."""
    n_il, n_xl, n_samples = cube_3d.shape
    spec = segyio.spec()
    spec.sorting = 2  # Inline sorting
    spec.format = 5   # 4-byte IEEE float
    spec.samples = twt_axis_ms.astype(np.float32)
    spec.ilines = np.arange(1, n_il + 1, dtype=np.int32)
    spec.xlines = np.arange(1, n_xl + 1, dtype=np.int32)

    dt_us = int(round(dt_ms * 1000.0))
    delay_ms = int(round(float(twt_axis_ms[0])))

    with segyio.create(str(segy_path), spec) as f:
        f.bin[segyio.BinField.Interval] = dt_us
        f.bin[segyio.BinField.Samples] = n_samples
        f.bin[segyio.BinField.Format] = 5

        trace_idx = 0
        for i, il in enumerate(spec.ilines):
            for j, xl in enumerate(spec.xlines):
                x_coord = int(450000 + j * 25)
                y_coord = int(2150000 + i * 25)
                f.header[trace_idx] = {
                    segyio.TraceField.TRACE_SEQUENCE_LINE: trace_idx + 1,
                    segyio.TraceField.TRACE_SEQUENCE_FILE: trace_idx + 1,
                    segyio.TraceField.INLINE_3D: int(il),
                    segyio.TraceField.CROSSLINE_3D: int(xl),
                    segyio.TraceField.CDP_X: x_coord,
                    segyio.TraceField.CDP_Y: y_coord,
                    segyio.TraceField.DelayRecordingTime: delay_ms,
                    segyio.TraceField.TRACE_SAMPLE_COUNT: n_samples,
                    segyio.TraceField.TRACE_SAMPLE_INTERVAL: dt_us,
                }
                f.trace[trace_idx] = cube_3d[i, j, :].astype(np.float32)
                trace_idx += 1
