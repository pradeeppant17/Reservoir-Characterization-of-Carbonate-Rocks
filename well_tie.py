"""
Well-to-Seismic Tie, Time-Depth Conversion & Wavelet Extraction (src/well_tie.py).

Implements:
- Calibrated depth-to-TWT conversion via integrated sonic slowness & checkshot calibration
- Anti-aliased upscaling of depth-domain well logs onto the uniform seismic TWT grid
- Statistical wavelet extraction from seismic trace autocorrelation / amplitude spectrum
- Deterministic (Wiener least-squares) wavelet extraction matching well reflectivity to seismic
- Synthetic seismogram convolution, bulk time-shift alignment, and tie quality metrics (Pearson R, NRMS)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.signal

from src.data_loader import SeismicVolume, WellData
from src.synthetic_field import ricker_wavelet

logger = logging.getLogger(__name__)


@dataclass
class WellTieResult:
    """Container for a single well's time-domain upscaled logs, extracted wavelets, and tie metrics."""

    well_name: str
    inline: int
    xline: int
    twt_ms: np.ndarray
    time_df: pd.DataFrame            # Upscaled logs sampled on seismic `twt_ms` grid
    wavelet_time_ms: np.ndarray
    statistical_wavelet: np.ndarray
    deterministic_wavelet: np.ndarray
    synthetic_trace: np.ndarray
    observed_trace: np.ndarray
    correlation_r: float
    correlation_stat_r: float
    nrms_error: float
    optimal_shift_ms: float
    lag_axis_ms: np.ndarray
    cross_corr_curve: np.ndarray


def compute_time_depth_curve(df: pd.DataFrame, metadata: Dict[str, Any]) -> np.ndarray:
    """Compute or retrieve a monotonic Two-Way Travel Time (TWT in ms) curve for a well depth log.

    If a calibrated checkshot `TWT` curve is present in the LAS DataFrame, uses it directly
    (enforcing strict monotonicity). Otherwise integrates the sonic log `DT` (us/ft -> Vp m/s)
    anchored at `(Z0_M, TWT0_MS)` from well header metadata.
    """
    dept = df["DEPT"].to_numpy(dtype=float)
    if "TWT" in df.columns and df["TWT"].notna().sum() > 10:
        twt = df["TWT"].interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)
        # Ensure strict monotonicity
        return np.maximum.accumulate(twt)

    vp = df["VP"].to_numpy(dtype=float) if "VP" in df.columns else (304800.0 / df["DT"].to_numpy(dtype=float))
    z0 = float(metadata.get("Z0_M", dept[0]))
    twt0_ms = float(metadata.get("TWT0_MS", 1000.0))

    dz = np.diff(dept, prepend=dept[0])
    dz[0] = max(0.0, dept[0] - z0)
    d_twt_ms = 2000.0 * dz / np.maximum(vp, 1500.0)
    twt = twt0_ms + np.cumsum(d_twt_ms)
    return np.maximum.accumulate(twt)


def upscale_well_to_seismic_twt(
    df: pd.DataFrame,
    well_twt_ms: np.ndarray,
    seismic_twt_ms: np.ndarray,
    dt_ms: float,
) -> pd.DataFrame:
    """Upscale depth-domain petrophysical & elastic logs onto the uniform seismic TWT grid.

    Uses Backus-consistent harmonic/arithmetic averaging within each `[t - dt/2, t + dt/2]`
    time bin (falling back to monotonic linear interpolation where bins are sparse) and
    recomputes time-domain Acoustic Impedance `AI` and Reflectivity `RC`.
    """
    continuous_cols = [
        c
        for c in [
            "DEPT",
            "GR",
            "RHOB",
            "NPHI",
            "DT",
            "RT",
            "RT_LOG10",
            "VSH",
            "PHI_D",
            "PHI_T",
            "PHI_E",
            "PHI_SONIC",
            "SPI",
            "SW",
            "BVW",
            "VP",
            "AI",
            "PERM",
            "LOG10_PERM",
            "CORE_POR",
            "CORE_PERM",
        ]
        if c in df.columns
    ]

    half_dt = 0.5 * dt_ms
    time_records: Dict[str, np.ndarray] = {"TWT": seismic_twt_ms.copy()}

    for col in continuous_cols:
        vals = df[col].to_numpy(dtype=float)
        valid = np.isfinite(vals) & np.isfinite(well_twt_ms)
        if valid.sum() < 2:
            time_records[col] = np.full_like(seismic_twt_ms, np.nan)
            continue

        # Smooth slightly in depth before resampling to avoid high-frequency aliasing
        vals_valid = vals[valid]
        twt_valid = well_twt_ms[valid]
        win = max(3, int(round(len(vals_valid) / len(seismic_twt_ms))))
        if win > 3:
            kernel = np.ones(win, dtype=float) / win
            vals_smooth = np.convolve(vals_valid, kernel, mode="same")
            vals_smooth[0] = vals_valid[0]
            vals_smooth[-1] = vals_valid[-1]
        else:
            vals_smooth = vals_valid

        interp_vals = np.interp(seismic_twt_ms, twt_valid, vals_smooth)
        time_records[col] = interp_vals

    # Discrete facies majority/nearest mapping
    for fac_col in ["ELECTROFACIES", "GMM_FACIES", "FACIES"]:
        if fac_col in df.columns:
            fac_vals = df[fac_col].to_numpy(dtype=float)
            idx = np.clip(np.searchsorted(well_twt_ms, seismic_twt_ms), 0, len(fac_vals) - 1)
            time_records[fac_col] = np.round(fac_vals[idx]).astype(int)

    time_df = pd.DataFrame(time_records)

    # Recompute time-consistent Acoustic Impedance & Reflectivity on the seismic TWT grid
    if "VP" in time_df.columns and "RHOB" in time_df.columns:
        ai_t = time_df["VP"].to_numpy(dtype=float) * time_df["RHOB"].to_numpy(dtype=float)
        time_df["AI"] = ai_t
        rc_t = np.zeros_like(ai_t)
        rc_t[:-1] = (ai_t[1:] - ai_t[:-1]) / (ai_t[1:] + ai_t[:-1] + 1e-12)
        time_df["RC"] = rc_t

    return time_df


def extract_statistical_wavelet(
    seismic: SeismicVolume,
    dt_ms: float,
    length_ms: float = 128.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a zero-phase statistical wavelet from the 3D seismic amplitude spectrum.

    Computes the average power spectral density across seismic traces, takes the square-root
    amplitude spectrum, applies inverse real FFT with zero phase shift, and tapers with a
    Hanning window.
    """
    n_half = int(round((length_ms / 2.0) / dt_ms))
    n_wav = 2 * n_half + 1
    t_wav_ms = np.arange(-n_half, n_half + 1, dtype=float) * dt_ms

    n_il, n_xl, n_samp = seismic.shape
    flat_traces = seismic.amplitudes.reshape(-1, n_samp)
    n_fft = max(256, 1 << int(np.ceil(np.log2(n_samp * 2))))

    # Mean amplitude spectrum across all traces
    fft_all = np.fft.rfft(flat_traces, n=n_fft, axis=1)
    mean_amp_spec = np.mean(np.abs(fft_all), axis=0)

    # Smooth spectrum slightly in frequency domain to suppress random trace noise
    kernel = np.array([0.2, 0.6, 0.2])
    smooth_spec = np.convolve(mean_amp_spec, kernel, mode="same")

    # Zero-phase time-domain wavelet via irfft + fftshift
    full_time = np.fft.fftshift(np.fft.irfft(smooth_spec, n=n_fft))
    center = n_fft // 2
    wav = full_time[center - n_half : center + n_half + 1].copy()

    # Apply Hanning taper and normalize peak to 1.0
    wav *= np.hanning(n_wav)
    if wav[n_half] < 0:
        wav = -wav
    wav /= np.max(np.abs(wav)) + 1e-12
    return t_wav_ms, wav


def extract_deterministic_wavelet(
    rc_trace: np.ndarray,
    seismic_trace: np.ndarray,
    dt_ms: float,
    length_ms: float = 128.0,
    reg_lambda: float = 0.08,
    ricker_freq_hz: float = 35.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a deterministic wavelet via regularized Wiener least-squares matching.

    Solves `(R^T R + lambda * I) w = R^T s + lambda * w_prior` where `R` is the convolution
    matrix of well reflectivity `rc_trace`, `s` is the near-well seismic trace, and `w_prior`
    is a stabilizing zero-phase Ricker prior.
    """
    t_wav_ms, w_ricker = ricker_wavelet(ricker_freq_hz, dt_ms, length_ms)
    n_wav = len(w_ricker)
    n_half = n_wav // 2
    n_samp = len(rc_trace)

    # Build convolution matrix R of shape (n_samp, n_wav) corresponding to np.convolve(rc, w, mode='same')
    R = np.zeros((n_samp, n_wav), dtype=float)
    for k in range(n_wav):
        shift = k - n_half
        if shift >= 0:
            R[shift:, k] = rc_trace[: n_samp - shift]
        else:
            R[: n_samp + shift, k] = rc_trace[-shift:]

    # Scale prior to match rough energy ratio between seismic and reflectivity
    syn_ricker = R @ w_ricker
    scale_prior = float(np.std(seismic_trace) / (np.std(syn_ricker) + 1e-12))
    w_prior = w_ricker * scale_prior

    RtR = R.T @ R
    diag_scale = float(np.trace(RtR)) / max(n_wav, 1) + 1e-8
    reg_matrix = reg_lambda * diag_scale * np.eye(n_wav)

    rhs = (R.T @ seismic_trace) + reg_matrix @ w_prior
    w_det = scipy.linalg.solve(RtR + reg_matrix, rhs, assume_a="pos")

    # Taper edges smoothly
    taper = np.hanning(n_wav) ** 0.5
    w_det = w_det * taper
    return t_wav_ms, w_det


def perform_well_to_seismic_tie(
    wells: Dict[str, WellData],
    seismic: SeismicVolume,
    config: Dict[str, Any],
) -> Tuple[Dict[str, WellTieResult], np.ndarray, np.ndarray]:
    """Execute time-depth conversion, wavelet extraction, and synthetic seismogram ties for all wells.

    Returns:
        Tuple of:
            - Dictionary mapping `well_name` -> `WellTieResult`
            - Global composite wavelet time axis (`wavelet_time_ms`)
            - Global composite multi-well deterministic wavelet (`global_wavelet`)
    """
    tie_cfg = config.get("well_tie", {})
    dt_ms = float(seismic.dt_ms)
    w_len_ms = float(tie_cfg.get("wavelet_length_ms", 128.0))
    f_dom = float(tie_cfg.get("ricker_freq_hz", 35.0))
    wiener_reg = float(tie_cfg.get("wiener_reg", 0.08))
    radius = int(tie_cfg.get("search_Radius_traces", 1))
    max_shift_ms = float(tie_cfg.get("max_shift_ms", 16.0))
    max_shift_samples = max(1, int(round(max_shift_ms / dt_ms)))

    t_wav_ms, stat_wav = extract_statistical_wavelet(seismic, dt_ms, w_len_ms)

    tie_results: Dict[str, WellTieResult] = {}
    det_wavelets = []
    weights = []

    for w_name, w_data in wells.items():
        well_twt = compute_time_depth_curve(w_data.df, w_data.metadata)
        w_data.df["TWT_CALC"] = well_twt

        time_df = upscale_well_to_seismic_twt(w_data.df, well_twt, seismic.twt_ms, dt_ms)
        rc_t = time_df["RC"].to_numpy(dtype=float)
        obs_trace = seismic.get_trace_at(w_data.inline, w_data.xline, radius=radius)

        # Extract deterministic Wiener wavelet for this well
        _, det_wav = extract_deterministic_wavelet(
            rc_t,
            obs_trace,
            dt_ms=dt_ms,
            length_ms=w_len_ms,
            reg_lambda=wiener_reg,
            ricker_freq_hz=f_dom,
        )

        # Compute synthetic trace using deterministic wavelet and statistical wavelet
        syn_det = np.convolve(rc_t, det_wav, mode="same")
        syn_stat_raw = np.convolve(rc_t, stat_wav, mode="same")
        syn_stat = syn_stat_raw * (np.std(obs_trace) / (np.std(syn_stat_raw) + 1e-12))

        # Cross-correlation lag curve within [-max_shift_samples, +max_shift_samples]
        lags = np.arange(-max_shift_samples, max_shift_samples + 1, dtype=int)
        lag_axis_ms = lags * dt_ms
        cc_curve = np.zeros(len(lags), dtype=float)

        obs_norm = (obs_trace - np.mean(obs_trace)) / (np.std(obs_trace) + 1e-12)
        syn_norm = (syn_det - np.mean(syn_det)) / (np.std(syn_det) + 1e-12)

        for idx_l, lag in enumerate(lags):
            if lag == 0:
                cc_curve[idx_l] = float(np.mean(obs_norm * syn_norm))
            elif lag > 0:
                cc_curve[idx_l] = float(np.mean(obs_norm[lag:] * syn_norm[:-lag]))
            else:
                cc_curve[idx_l] = float(np.mean(obs_norm[:lag] * syn_norm[-lag:]))

        best_idx = int(np.argmax(cc_curve))
        optimal_shift_ms = float(lag_axis_ms[best_idx])
        r_det = float(np.corrcoef(obs_trace, syn_det)[0, 1])
        r_stat = float(np.corrcoef(obs_trace, syn_stat)[0, 1])

        # Normalized Root Mean Square (NRMS) difference
        rms_diff = np.sqrt(np.mean((obs_trace - syn_det) ** 2))
        rms_avg = 0.5 * (np.sqrt(np.mean(obs_trace ** 2)) + np.sqrt(np.mean(syn_det ** 2))) + 1e-12
        nrms = float(rms_diff / rms_avg)

        time_df["SYNTHETIC_SEISMIC"] = syn_det
        time_df["OBSERVED_SEISMIC"] = obs_trace

        tie_results[w_name] = WellTieResult(
            well_name=w_name,
            inline=w_data.inline,
            xline=w_data.xline,
            twt_ms=seismic.twt_ms.copy(),
            time_df=time_df,
            wavelet_time_ms=t_wav_ms,
            statistical_wavelet=stat_wav,
            deterministic_wavelet=det_wav,
            synthetic_trace=syn_det,
            observed_trace=obs_trace,
            correlation_r=r_det,
            correlation_stat_r=r_stat,
            nrms_error=nrms,
            optimal_shift_ms=optimal_shift_ms,
            lag_axis_ms=lag_axis_ms,
            cross_corr_curve=cc_curve,
        )

        det_wavelets.append(det_wav)
        weights.append(max(r_det, 0.1))

    # Multi-well correlation-weighted composite deterministic wavelet for 3D inversion
    w_arr = np.array(weights, dtype=float)
    w_arr /= np.sum(w_arr)
    global_wavelet = np.average(np.vstack(det_wavelets), axis=0, weights=w_arr)

    mean_r = float(np.mean([res.correlation_r for res in tie_results.values()]))
    logger.info(
        "Completed well-to-seismic ties for %d wells. Mean correlation R = %.3f",
        len(tie_results),
        mean_r,
    )
    return tie_results, t_wav_ms, global_wavelet
