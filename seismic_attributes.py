"""
Complex Trace, Spectral, Texture & Structural Seismic Attribute Extraction (src/seismic_attributes.py).

Computes 3D/2D seismic attributes from post-stack amplitude volumes:
1. Complex Trace Attributes via Hilbert Transform (`scipy.signal.hilbert`):
   - Reflection Strength (Envelope)
   - Instantaneous Phase
   - Cosine of Instantaneous Phase
   - Instantaneous Frequency (damped & smoothed)
2. Windowed & Stratigraphic Attributes:
   - RMS Amplitude
   - Sweetness = Envelope / sqrt(|Instantaneous Frequency|)
   - Energy (windowed squared amplitude)
   - Spectral Band Envelopes (Low 8-22 Hz vs. High 35-65 Hz)
3. Carbonate Heterogeneity & Structural Attributes:
   - GLCM Texture Chaos / Contrast (local quantized gray-level co-occurrence heterogeneity)
   - Structural Continuity / Similarity (multi-trace neighborhood coherence)
   - Apparent Inline/Crossline Reflector Dip
"""

from __future__ import annotations

import logging
from typing import Any, Dict

import numpy as np
import scipy.ndimage
import scipy.signal

from src.data_loader import SeismicVolume

logger = logging.getLogger(__name__)


def compute_complex_trace_attributes(
    amplitudes: np.ndarray,
    dt_ms: float,
    freq_max_hz: float = 120.0,
) -> Dict[str, np.ndarray]:
    """Compute analytical trace attributes along the vertical time axis (axis=2) via Hilbert transform."""
    analytic = scipy.signal.hilbert(amplitudes, axis=2)
    envelope = np.abs(analytic)
    inst_phase = np.angle(analytic)
    cos_phase = np.cos(inst_phase)

    # Instantaneous frequency via complex derivative: f = (1 / 2*pi) * d(unwrap(phase))/dt
    unwrapped_phase = np.unwrap(inst_phase, axis=2)
    dt_sec = dt_ms / 1000.0
    dphase_dt = np.gradient(unwrapped_phase, dt_sec, axis=2)
    inst_freq_raw = dphase_dt / (2.0 * np.pi)

    # Envelope-weighted smoothing to stabilize instantaneous frequency near amplitude troughs
    env2 = envelope ** 2 + 1e-10
    num = scipy.ndimage.uniform_filter1d(inst_freq_raw * env2, size=5, axis=2)
    den = scipy.ndimage.uniform_filter1d(env2, size=5, axis=2)
    inst_freq = np.clip(num / den, 1.0, freq_max_hz)

    return {
        "Envelope": envelope,
        "Instantaneous_Phase": inst_phase,
        "Cosine_of_Phase": cos_phase,
        "Instantaneous_Frequency": inst_freq,
    }


def compute_windowed_attributes(
    amplitudes: np.ndarray,
    envelope: np.ndarray,
    inst_freq: np.ndarray,
    dt_ms: float,
    rms_window_ms: float = 18.0,
) -> Dict[str, np.ndarray]:
    """Compute RMS Amplitude, Energy, Sweetness, and Spectral Sub-band Envelopes."""
    win_samples = max(3, int(round(rms_window_ms / dt_ms)))
    sq_amp = amplitudes ** 2

    mean_sq = scipy.ndimage.uniform_filter1d(sq_amp, size=win_samples, axis=2)
    rms_amp = np.sqrt(np.maximum(mean_sq, 0.0))
    energy = mean_sq * win_samples

    # Sweetness: Envelope / sqrt(Instantaneous Frequency)
    sweetness = envelope / np.sqrt(np.maximum(inst_freq, 5.0))

    # Spectral decomposition sub-bands: Low-Frequency Envelope (8-22 Hz) vs High-Frequency Envelope (35-65 Hz)
    nyq = 1000.0 / (2.0 * dt_ms)
    b_low, a_low = scipy.signal.butter(3, [8.0 / nyq, min(22.0 / nyq, 0.95)], btype="bandpass")
    b_high, a_high = scipy.signal.butter(3, [32.0 / nyq, min(68.0 / nyq, 0.95)], btype="bandpass")

    low_band = scipy.signal.filtfilt(b_low, a_low, amplitudes, axis=2)
    high_band = scipy.signal.filtfilt(b_high, a_high, amplitudes, axis=2)

    env_low = np.abs(scipy.signal.hilbert(low_band, axis=2))
    env_high = np.abs(scipy.signal.hilbert(high_band, axis=2))

    return {
        "RMS_Amplitude": rms_amp,
        "Energy": energy,
        "Sweetness": sweetness,
        "Spectral_Low_Envelope": env_low,
        "Spectral_High_Envelope": env_high,
    }


def compute_glcm_texture_chaos(
    amplitudes: np.ndarray,
    window_samples: int = 7,
    n_levels: int = 16,
) -> np.ndarray:
    """Compute a fast vectorized 3D Gray-Level Co-occurrence Matrix (GLCM) Texture Chaos / Contrast attribute.

    Quantizes seismic amplitudes into `n_levels` gray levels and evaluates local vertical and lateral
    co-occurrence transition contrast $(i - j)^2$ and local entropy within a 3D sliding window,
    highlighting vuggy/karstified carbonate zones and shoal margins.
    """
    p2, p98 = np.percentile(amplitudes, [2.0, 98.0])
    scaled = np.clip((amplitudes - p2) / max(p98 - p2, 1e-8), 0.0, 1.0)
    q = np.floor(scaled * (n_levels - 1)).astype(float)

    # Vertical and lateral gray-level transition differences (GLCM contrast equivalents for step=1)
    diff_z = np.zeros_like(q)
    diff_z[:, :, :-1] = (q[:, :, 1:] - q[:, :, :-1]) ** 2

    diff_xl = np.zeros_like(q)
    if q.shape[1] > 1:
        diff_xl[:, :-1, :] = (q[:, 1:, :] - q[:, :-1, :]) ** 2

    diff_il = np.zeros_like(q)
    if q.shape[0] > 1:
        diff_il[:-1, :, :] = (q[1:, :, :] - q[:-1, :, :]) ** 2

    raw_contrast = 0.5 * diff_z + 0.25 * diff_xl + 0.25 * diff_il
    win_3d = (
        min(3, q.shape[0]),
        min(3, q.shape[1]),
        max(3, int(window_samples)),
    )
    glcm_chaos = scipy.ndimage.uniform_filter(raw_contrast, size=win_3d)
    # Normalize to [0, 1]
    glcm_chaos = glcm_chaos / (np.percentile(glcm_chaos, 99.0) + 1e-8)
    return np.clip(glcm_chaos, 0.0, 1.0)


def compute_structural_continuity_and_dip(
    amplitudes: np.ndarray,
    inst_phase: np.ndarray,
    window_samples: int = 7,
) -> Dict[str, np.ndarray]:
    """Compute multi-trace Structural Semblance/Continuity and Apparent Reflector Dip."""
    win_3d = (
        min(3, amplitudes.shape[0]),
        min(3, amplitudes.shape[1]),
        max(3, int(window_samples)),
    )

    # Semblance-style structural continuity: Energy of local trace average / Average of local trace energies
    local_mean_tr = scipy.ndimage.uniform_filter(amplitudes, size=(win_3d[0], win_3d[1], 1))
    num_energy = scipy.ndimage.uniform_filter(local_mean_tr ** 2, size=(1, 1, win_3d[2]))
    den_energy = scipy.ndimage.uniform_filter(amplitudes ** 2, size=win_3d) + 1e-10
    continuity = np.clip(num_energy / den_energy, 0.0, 1.0)

    # Apparent Crossline Dip magnitude from lateral phase gradient
    cos_p = np.cos(inst_phase)
    sin_p = np.sin(inst_phase)
    if amplitudes.shape[1] > 1:
        dcos_dxl = np.gradient(cos_p, axis=1)
        dsin_dxl = np.gradient(sin_p, axis=1)
        dip_xl = cos_p * dsin_dxl - sin_p * dcos_dxl
    else:
        dip_xl = np.zeros_like(amplitudes)

    dip_mag = scipy.ndimage.uniform_filter(np.abs(dip_xl), size=win_3d)
    return {
        "Structural_Continuity": continuity,
        "Apparent_Dip": dip_mag,
    }


def extract_all_seismic_attributes(
    seismic: SeismicVolume,
    config: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Extract the full suite of complex trace, windowed, spectral, texture, and structural attributes.

    Args:
        seismic: `SeismicVolume` instance.
        config: Pipeline configuration dictionary.

    Returns:
        Dictionary mapping attribute name -> 3D numpy array of shape `(n_ilines, n_xlines, n_samples)`.
    """
    attr_cfg = config.get("seismic_attributes", {})
    dt_ms = float(seismic.dt_ms)
    rms_win_ms = float(attr_cfg.get("rms_window_ms", 18.0))
    glcm_win = int(attr_cfg.get("glcm_window_samples", 7))
    freq_max = float(attr_cfg.get("freq_max_hz", 120.0))

    amps = seismic.amplitudes
    attributes: Dict[str, np.ndarray] = {"Seismic_Amplitude": amps.copy()}

    complex_attrs = compute_complex_trace_attributes(amps, dt_ms=dt_ms, freq_max_hz=freq_max)
    attributes.update(complex_attrs)

    win_attrs = compute_windowed_attributes(
        amps,
        envelope=complex_attrs["Envelope"],
        inst_freq=complex_attrs["Instantaneous_Frequency"],
        dt_ms=dt_ms,
        rms_window_ms=rms_win_ms,
    )
    attributes.update(win_attrs)

    attributes["GLCM_Texture_Chaos"] = compute_glcm_texture_chaos(amps, window_samples=glcm_win)

    struct_attrs = compute_structural_continuity_and_dip(
        amps,
        inst_phase=complex_attrs["Instantaneous_Phase"],
        window_samples=glcm_win,
    )
    attributes.update(struct_attrs)

    logger.info("Extracted %d 3D seismic attributes of shape %s.", len(attributes), amps.shape)
    return attributes
