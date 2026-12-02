"""
Publication-Ready Visualization Suite (src/visualization.py).

Generates and saves 8 high-resolution (300 DPI) M.Sc. dissertation figures in `outputs/figures/`:
1. `01_petrophysical_composite_logs.png`: Multi-track well log & electrofacies composite panel
2. `02_carbonate_rock_physics_crossplots.png`: AI vs. Effective Porosity & NPHI-RHOB carbonate pore-typing template
3. `03_well_to_seismic_tie.png`: Multi-panel well-to-seismic tie, extracted wavelets, spectrum, & cross-correlation
4. `04_seismic_attributes_cross_section.png`: 2D inline cross-sections of Complex Trace, Sweetness, GLCM Chaos, & Continuity
5. `05_model_based_ai_inversion.png`: Horizon-guided LFM, Model-Based Inverted AI, Residual, & Blind-Well Validation
6. `06_ml_lowo_cross_validation.png`: Leave-One-Well-Out Confusion Matrix, Porosity/Permeability crossplots, & Model Comparison
7. `07_spatial_reservoir_characterization.png`: 2D inline sections & 3D shoal horizon maps of Porosity, Permeability, & Facies
8. `08_shap_physical_interpretability.png`: Two-panel SHAP feature importance & physical impact summary (Well & Seismic domains)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data_loader import SeismicVolume, WellData
from src.ml_characterization import MLCharacterizationResult
from src.seismic_inversion import InversionResult
from src.well_tie import WellTieResult

logger = logging.getLogger(__name__)

# Standard Carbonate Electrofacies Palette
FACIES_COLORS = {
    0: "#7f8c8d",  # Shale Caprock (Slate Gray)
    1: "#3498db",  # Tight Micritic Limestone (Marine Blue)
    2: "#9b59b6",  # Dolomitized Packstone (Amethyst Purple)
    3: "#f39c12",  # Porous Oolitic/Vuggy Shoal (Golden Amber)
}

FACIES_LABELS = {
    0: "Shale Caprock",
    1: "Tight Micritic Limestone",
    2: "Dolomitized Packstone",
    3: "Porous Oolitic/Vuggy Shoal",
}


def _setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def plot_petrophysical_composite_logs(
    well: WellData,
    ml_res: MLCharacterizationResult,
    out_path: Path,
) -> Path:
    """Plot a 7-track publication-grade petrophysical & electrofacies composite log for a key well."""
    _setup_style()
    df = well.df.copy()
    z = df["DEPT"].to_numpy(dtype=float)

    oof_w = ml_res.stage1_oof_df[ml_res.stage1_oof_df["WELL"] == well.well_name].sort_values("DEPT")

    fig, axes = plt.subplots(1, 7, figsize=(16, 10), sharey=True, gridspec_kw={"width_ratios": [1.1, 1.2, 1.1, 1.1, 1.2, 1.2, 0.75]})
    fig.suptitle(
        f"Carbonate Petrophysical & Electrofacies Composite Log — {well.well_name} "
        f"(Inline {well.inline}, Xline {well.xline})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Track 1: GR & Vshale
    ax = axes[0]
    ax.plot(df["GR"], z, color="#27ae60", lw=1.2, label="GR (gAPI)")
    ax.fill_betweenx(z, 0, df["GR"], where=(df["GR"] > 45), color="#27ae60", alpha=0.25)
    ax.set_xlim(0, 120)
    ax.set_xlabel("GR (gAPI)")
    ax.set_ylabel("Measured Depth (m)", fontweight="bold")
    ax.set_title("1. Gamma Ray\n& Vshale")
    ax1_top = ax.twiny()
    ax1_top.plot(df["VSH"], z, color="#2c3e50", lw=1.0, ls="--", label="Vsh")
    ax1_top.set_xlim(0, 1.0)
    ax1_top.set_xlabel("Vsh (v/v)", fontsize=8)
    ax1_top.grid(False)

    # Track 2: RHOB & NPHI
    ax = axes[1]
    ax.plot(df["RHOB"], z, color="#c0392b", lw=1.2, label="RHOB")
    ax.set_xlim(1.95, 2.95)
    ax.set_xlabel("RHOB (g/cc)", color="#c0392b")
    ax.set_title("2. Density &\nNeutron")
    ax2_top = ax.twiny()
    ax2_top.plot(df["NPHI"], z, color="#2980b9", lw=1.2, ls="-.", label="NPHI")
    ax2_top.set_xlim(0.45, -0.05)
    ax2_top.set_xlabel("NPHI (v/v)", color="#2980b9", fontsize=8)
    ax2_top.grid(False)

    # Track 3: Porosity & Secondary Porosity Index (SPI)
    ax = axes[2]
    ax.plot(df["PHI_T"], z, color="#8e44ad", lw=1.0, ls="--", label="Total $\\phi_t$")
    ax.plot(df["PHI_E"], z, color="#2980b9", lw=1.4, label="Eff. $\\phi_e$")
    ax.fill_betweenx(z, 0, df["SPI"], color="#f39c12", alpha=0.45, label="Vuggy SPI")
    if "CORE_POR" in df.columns:
        ax.scatter(df["CORE_POR"][::4], z[::4], color="#111111", s=10, zorder=5, label="Core $\\phi$")
    ax.set_xlim(0.0, 0.35)
    ax.set_xlabel("Porosity (v/v)")
    ax.set_title("3. Porosity &\nVuggy SPI")
    ax.legend(loc="lower right", fontsize=7.5)

    # Track 4: Resistivity & Archie Variable-m Water Saturation
    ax = axes[3]
    ax.semilogx(df["RT"], z, color="#d35400", lw=1.2, label="RT ($\\Omega\\cdot$m)")
    ax.set_xlim(0.5, 2000.0)
    ax.set_xlabel("RT ($\\Omega\\cdot$m)", color="#d35400")
    ax.set_title("4. Resistivity\n& Archie $S_w$")
    ax4_top = ax.twiny()
    ax4_top.plot(df["SW"], z, color="#16a085", lw=1.2, label="$S_w$")
    ax4_top.fill_betweenx(z, df["SW"], 1.0, color="#27ae60", alpha=0.22, label="HC Sat.")
    ax4_top.set_xlim(0.0, 1.0)
    ax4_top.set_xlabel("$S_w$ (v/v)", color="#16a085", fontsize=8)
    ax4_top.grid(False)

    # Track 5: Permeability (Core vs ML LOWO Blind Prediction)
    ax = axes[4]
    ax.semilogx(df["PERM"], z, color="#2c3e50", lw=1.3, label="Core/True $k$")
    if not oof_w.empty:
        k_ml = 10.0 ** oof_w["PRED_LOG10_PERM_RandomForest"].to_numpy(dtype=float)
        ax.semilogx(k_ml, oof_w["DEPT"], color="#e74c3c", lw=1.2, ls="--", label="LOWO ML $k$")
    ax.set_xlim(0.01, 2500.0)
    ax.set_xlabel("Permeability (mD)")
    ax.set_title("5. Permeability\n(Core vs. ML)")
    ax.legend(loc="lower right", fontsize=7.5)

    # Track 6: Acoustic Impedance & Sonic Velocity
    ax = axes[5]
    ax.plot(df["AI"], z, color="#1f618d", lw=1.3, label="AI")
    ax.fill_betweenx(z, 7500, df["AI"], where=(df["AI"] < 11500), color="#f1c40f", alpha=0.30, label="Low-AI Shoal")
    ax.set_xlim(6500, 16500)
    ax.set_xlabel("AI ($\\text{g/cc}\\cdot\\text{m/s}$)")
    ax.set_title("6. Acoustic\nImpedance")
    ax.legend(loc="lower right", fontsize=7.5)

    # Track 7: True vs ML Predicted Carbonate Electrofacies
    ax = axes[6]
    fac_true = df["ELECTROFACIES"].to_numpy(dtype=int)
    fac_pred = oof_w["PRED_FACIES_RandomForest"].to_numpy(dtype=int) if not oof_w.empty else fac_true
    fac_img = np.column_stack([fac_true, fac_pred])
    cmap = mcolors.ListedColormap([FACIES_COLORS[i] for i in range(4)])
    bounds = [-0.5, 0.5, 1.5, 2.5, 3.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)
    ax.imshow(
        fac_img,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        extent=[0, 2, z[-1], z[0]],
        interpolation="nearest",
    )
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["True", "ML"], fontweight="bold")
    ax.set_title("7. Carbonate\nFacies")
    ax.grid(False)

    axes[0].set_ylim(z[-1], z[0])

    patches = [mpatches.Patch(color=FACIES_COLORS[i], label=FACIES_LABELS[i]) for i in range(4)]
    fig.legend(handles=patches, loc="lower center", ncol=4, frameon=True, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    plt.subplots_adjust(wspace=0.18, top=0.88, bottom=0.07)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_rock_physics_crossplots(
    wells: Dict[str, WellData],
    out_path: Path,
) -> Path:
    """Plot Carbonate Rock-Physics Crossplots (AI vs. Effective Porosity by Facies & SPI, plus RHOB vs. NPHI)."""
    _setup_style()
    all_df = pd.concat([w.df for w in wells.values()], axis=0, ignore_index=True)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.subplots_adjust(wspace=0.32)
    fig.suptitle(
        "Carbonate Rock-Physics & Pore-Typing Diagnostic Crossplots (All Wells)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )

    # Panel A: AI vs Effective Porosity colored by Carbonate Electrofacies
    ax = axes[0]
    for fac_id, fac_name in FACIES_LABELS.items():
        sub = all_df[all_df["ELECTROFACIES"] == fac_id]
        ax.scatter(
            sub["PHI_E"],
            sub["AI"],
            c=FACIES_COLORS[fac_id],
            label=fac_name,
            s=16,
            alpha=0.75,
            edgecolors="none",
        )
    ax.set_xlabel("Effective Porosity $\\phi_e$ (v/v)")
    ax.set_ylabel("Acoustic Impedance AI ($\\text{g/cc}\\cdot\\text{m/s}$)")
    ax.set_title("A. Acoustic Impedance vs. $\\phi_e$ by Electrofacies")
    ax.legend(loc="upper right", fontsize=8)

    # Panel B: Core/Evaluated Permeability vs Effective Porosity colored by Secondary Porosity Index (SPI)
    ax = axes[1]
    sc = ax.scatter(
        all_df["PHI_E"],
        all_df["PERM"],
        c=all_df["SPI"],
        cmap="plasma",
        s=16,
        alpha=0.8,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Effective Porosity $\\phi_e$ (v/v)")
    ax.set_ylabel("Permeability $k$ (mD)")
    ax.set_title("B. Lucia Porosity-Permeability & Vuggy SPI Trend")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Secondary Porosity Index SPI (v/v)")

    # Panel C: Neutron-Density Lithology & Pore-Type Crossplot
    ax = axes[2]
    for fac_id, fac_name in FACIES_LABELS.items():
        sub = all_df[all_df["ELECTROFACIES"] == fac_id]
        ax.scatter(
            sub["NPHI"],
            sub["RHOB"],
            c=FACIES_COLORS[fac_id],
            label=fac_name,
            s=16,
            alpha=0.75,
        )
    # Reference Calcite (2.71 -> 1.05) and Dolomite (2.87 -> 1.05) lines
    phi_line = np.linspace(0.0, 0.35, 50)
    ax.plot(phi_line, 2.71 * (1 - phi_line) + 1.05 * phi_line, "k-", lw=1.2, label="Calcite Line (2.71)")
    ax.plot(phi_line, 2.87 * (1 - phi_line) + 1.05 * phi_line, "k--", lw=1.2, label="Dolomite Line (2.87)")
    ax.set_xlim(-0.02, 0.38)
    ax.set_ylim(2.92, 2.05)  # Inverted density axis per petrophysical convention
    ax.set_xlabel("Neutron Porosity NPHI (v/v)")
    ax.set_ylabel("Bulk Density RHOB (g/cc)")
    ax.set_title("C. Density-Neutron Carbonate Matrix Crossplot")
    ax.legend(loc="lower left", fontsize=7.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_well_to_seismic_tie_panel(
    tie_res: WellTieResult,
    out_path: Path,
) -> Path:
    """Plot a comprehensive Well-to-Seismic Tie & Wavelet Extraction diagnostic panel."""
    _setup_style()
    twt = tie_res.twt_ms
    t_df = tie_res.time_df

    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.1, 1.1, 1.5, 1.5], height_ratios=[1.25, 1.0], wspace=0.32, hspace=0.32)
    fig.suptitle(
        f"Well-to-Seismic Tie & Wavelet Extraction — {tie_res.well_name} "
        f"(Pearson $R = {tie_res.correlation_r:.3f}$, NRMS $= {tie_res.nrms_error:.3f}$, Shift $= {tie_res.optimal_shift_ms:.1f}$ ms)",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    # 1. Upscaled AI(t) in TWT
    ax1 = fig.add_subplot(gs[:, 0])
    ax1.plot(t_df["AI"], twt, color="#1f618d", lw=1.4)
    ax1.set_ylim(twt[-1], twt[0])
    ax1.set_xlabel("AI ($\\text{g/cc}\\cdot\\text{m/s}$)")
    ax1.set_ylabel("Two-Way Travel Time (ms)", fontweight="bold")
    ax1.set_title("1. Upscaled Log\nImpedance $AI(t)$")

    # 2. Reflectivity Series RC(t)
    ax2 = fig.add_subplot(gs[:, 1], sharey=ax1)
    rc = t_df["RC"].to_numpy(dtype=float)
    ax2.plot(rc, twt, color="#2c3e50", lw=1.0)
    ax2.fill_betweenx(twt, 0, rc, where=(rc > 0), color="#e74c3c", alpha=0.6)
    ax2.fill_betweenx(twt, 0, rc, where=(rc < 0), color="#2980b9", alpha=0.6)
    ax2.set_xlabel("Reflectivity $RC$")
    ax2.set_title("2. Normal-Incidence\nReflectivity $RC(t)$")

    # 3. Synthetic vs Observed Seismic Wiggle Traces
    ax3 = fig.add_subplot(gs[:, 2], sharey=ax1)
    syn = tie_res.synthetic_trace
    obs = tie_res.observed_trace
    scale = np.max(np.abs(obs)) + 1e-8

    # Plot 3 replicated synthetic traces (blue/red fill) and 3 observed near-well traces (black)
    for rep in range(3):
        offset_syn = rep * 1.8
        tr_s = syn / scale + offset_syn
        ax3.plot(tr_s, twt, color="#1f618d", lw=1.1, label="Synthetic" if rep == 0 else "")
        ax3.fill_betweenx(twt, offset_syn, tr_s, where=(tr_s > offset_syn), color="#c0392b", alpha=0.45)

        offset_obs = (rep + 3.4) * 1.8
        tr_o = obs / scale + offset_obs
        ax3.plot(tr_o, twt, color="#111111", lw=1.1, label="Observed Seismic" if rep == 0 else "")
        ax3.fill_betweenx(twt, offset_obs, tr_o, where=(tr_o > offset_obs), color="#2c3e50", alpha=0.45)

    ax3.set_xticks([1.8, 7.9])
    ax3.set_xticklabels(["Synthetic\n(Convolved)", "Observed\n(Near-Well)"])
    ax3.set_title(f"3. Synthetic vs. Field Trace Tie\n(Correlation $R = {tie_res.correlation_r:.3f}$)")
    ax3.legend(loc="upper right", fontsize=8)

    # 4A. Extracted Statistical vs Deterministic Wavelets (Time Domain)
    ax4a = fig.add_subplot(gs[0, 3])
    w_t = tie_res.wavelet_time_ms
    w_stat = tie_res.statistical_wavelet / (np.max(np.abs(tie_res.statistical_wavelet)) + 1e-12)
    w_det = tie_res.deterministic_wavelet / (np.max(np.abs(tie_res.deterministic_wavelet)) + 1e-12)
    ax4a.plot(w_t, w_stat, color="#27ae60", lw=1.5, ls="--", label="Statistical Wavelet")
    ax4a.plot(w_t, w_det, color="#c0392b", lw=1.8, label="Deterministic (Wiener)")
    ax4a.set_xlabel("Wavelet TimeLag (ms)")
    ax4a.set_ylabel("Normalized Amplitude")
    ax4a.set_title("4A. Extracted Wavelets (Time Domain)")
    ax4a.legend(loc="upper right", fontsize=8)

    # 4B. Cross-Correlation Lag Curve & Amplitude Spectrum
    ax4b = fig.add_subplot(gs[1, 3])
    ax4b.plot(tie_res.lag_axis_ms, tie_res.cross_corr_curve, color="#8e44ad", lw=1.8, marker="o", ms=3.5)
    ax4b.axvline(tie_res.optimal_shift_ms, color="#e74c3c", ls="--", lw=1.2, label=f"Best Lag = {tie_res.optimal_shift_ms:.1f} ms")
    ax4b.axhline(0.65, color="#27ae60", ls=":", lw=1.1, label="Threshold ($R = 0.65$)")
    ax4b.set_ylim(-0.6, 1.05)
    ax4b.set_xlabel("Time Shift Lag (ms)")
    ax4b.set_ylabel("Cross-Correlation $R$")
    ax4b.set_title("4B. Tie Cross-Correlation vs. Time Shift")
    ax4b.legend(loc="lower right", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_seismic_attributes_section(
    seismic: SeismicVolume,
    attributes: Dict[str, np.ndarray],
    wells: Dict[str, WellData],
    inline_to_plot: int,
    out_path: Path,
) -> Path:
    """Plot a 6-panel 2D Inline Cross-Section of Post-Stack Seismic & Extracted Carbonate Attributes."""
    _setup_style()
    il_idx = int(np.argmin(np.abs(seismic.ilines - inline_to_plot)))
    actual_il = int(seismic.ilines[il_idx])
    extent = [float(seismic.xlines[0]), float(seismic.xlines[-1]), float(seismic.twt_ms[-1]), float(seismic.twt_ms[0])]

    panels = [
        ("Seismic_Amplitude", "A. Post-Stack Seismic Amplitude", "RdBu_r"),
        ("Envelope", "B. Reflection Strength (Hilbert Envelope)", "magma"),
        ("Sweetness", "C. Sweetness (Carbonate Shoal Indicator)", "inferno"),
        ("Instantaneous_Frequency", "D. Instantaneous Frequency (Hz)", "viridis"),
        ("Cosine_of_Phase", "E. Cosine of Instantaneous Phase", "twilight"),
        ("GLCM_Texture_Chaos", "F. GLCM Texture Chaos / Heterogeneity", "YlOrRd"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5), sharex=True, sharey=True)
    fig.suptitle(
        f"Multi-Attribute Seismic Analysis Cross-Section — Inline {actual_il}",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Identify wells near this inline for projection
    near_wells = [w for w in wells.values() if abs(w.inline - actual_il) <= 2]

    for ax, (key, title, cmap_name) in zip(axes.flat, panels):
        sec = attributes[key][il_idx, :, :].T  # (n_samples, n_xlines)
        if key == "Seismic_Amplitude":
            vmax = float(np.percentile(np.abs(sec), 99.0))
            vmin = -vmax
        else:
            vmin, vmax = np.percentile(sec, [2.0, 98.0])

        im = ax.imshow(sec, aspect="auto", cmap=cmap_name, vmin=vmin, vmax=vmax, extent=extent)
        ax.set_title(title)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

        for idx_w, w in enumerate(near_wells):
            ax.axvline(w.xline, color="cyan" if cmap_name in ("magma", "inferno") else "black", ls="--", lw=1.2)
            t_label = float(seismic.twt_ms[8 + (idx_w % 3) * 14])
            ax.text(
                w.xline + 0.4,
                t_label,
                w.well_name,
                color="white" if cmap_name in ("magma", "inferno", "viridis") else "black",
                fontsize=7.2,
                fontweight="bold",
                bbox={"facecolor": "black" if cmap_name in ("magma", "inferno", "viridis") else "white", "alpha": 0.65, "pad": 1.1},
            )

    for ax in axes[1, :]:
        ax.set_xlabel("Crossline Number", fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Two-Way Time (ms)", fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_acoustic_impedance_inversion(
    seismic: SeismicVolume,
    inversion: InversionResult,
    tie_results: Dict[str, WellTieResult],
    inline_to_plot: int,
    blind_well_name: str,
    out_path: Path,
) -> Path:
    """Plot 4-panel Model-Based Post-Stack Acoustic Impedance Inversion & Blind-Well Verification."""
    _setup_style()
    il_idx = int(np.argmin(np.abs(seismic.ilines - inline_to_plot)))
    actual_il = int(seismic.ilines[il_idx])
    extent = [float(seismic.xlines[0]), float(seismic.xlines[-1]), float(seismic.twt_ms[-1]), float(seismic.twt_ms[0])]

    fig = plt.figure(figsize=(16.5, 9.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.35, 1.0], wspace=0.28, hspace=0.28)
    fig.suptitle(
        f"Model-Based Post-Stack Acoustic Impedance Inversion — Inline {actual_il} "
        f"(Residual Reduction = {100.0 * inversion.residual_energy_reduction:.1f}%)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    ai_min, ai_max = 8200.0, 14800.0

    # Panel A: Horizon-Guided Low-Frequency Model (LFM)
    ax_lfm = fig.add_subplot(gs[0, 0])
    im1 = ax_lfm.imshow(
        inversion.lfm_ai[il_idx, :, :].T,
        aspect="auto",
        cmap="turbo",
        vmin=ai_min,
        vmax=ai_max,
        extent=extent,
    )
    ax_lfm.set_title("A. Horizon-Guided Low-Frequency Model ($0\\text{–}10$ Hz)")
    ax_lfm.set_ylabel("Two-Way Time (ms)", fontweight="bold")
    plt.colorbar(im1, ax=ax_lfm, label="AI ($\\text{g/cc}\\cdot\\text{m/s}$)")

    # Panel B: Model-Based Inverted Acoustic Impedance with Well Log Overlay
    ax_inv = fig.add_subplot(gs[0, 1], sharey=ax_lfm)
    im2 = ax_inv.imshow(
        inversion.inverted_ai[il_idx, :, :].T,
        aspect="auto",
        cmap="turbo",
        vmin=ai_min,
        vmax=ai_max,
        extent=extent,
    )
    near_res = [res for res in tie_results.values() if abs(res.inline - actual_il) <= 2]
    for idx_w, res in enumerate(near_res):
        ax_inv.axvline(res.xline, color="white", ls="--", lw=1.3)
        t_label = float(seismic.twt_ms[10 + (idx_w % 3) * 14])
        ax_inv.text(
            res.xline + 0.5,
            t_label,
            res.well_name,
            color="white",
            fontsize=7.5,
            fontweight="bold",
            bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.2},
        )
    ax_inv.set_title("B. Model-Based Inverted Acoustic Impedance ($AI_{\\text{inv}}$)")
    plt.colorbar(im2, ax=ax_inv, label="AI ($\\text{g/cc}\\cdot\\text{m/s}$)")

    # Panel C: Observed Seismic vs Panel D: Inversion Synthetic Seismic Residual
    s_vmax = float(np.percentile(np.abs(seismic.amplitudes[il_idx]), 99.0))
    ax_obs = fig.add_subplot(gs[1, 0], sharex=ax_lfm, sharey=ax_lfm)
    im3 = ax_obs.imshow(
        seismic.amplitudes[il_idx, :, :].T,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-s_vmax,
        vmax=s_vmax,
        extent=extent,
    )
    ax_obs.set_title("C. Observed Post-Stack Seismic Section ($d_{\\text{obs}}$)")
    ax_obs.set_xlabel("Crossline Number", fontweight="bold")
    ax_obs.set_ylabel("Two-Way Time (ms)", fontweight="bold")
    plt.colorbar(im3, ax=ax_obs, label="Amplitude")

    ax_res = fig.add_subplot(gs[1, 1], sharex=ax_inv, sharey=ax_lfm)
    im4 = ax_res.imshow(
        inversion.residual_seismic[il_idx, :, :].T,
        aspect="auto",
        cmap="RdBu_r",
        vmin=-s_vmax,
        vmax=s_vmax,
        extent=extent,
    )
    ax_res.set_title("D. Inversion Residual ($d_{\\text{obs}} - d_{\\text{syn}}$, Same Scale)")
    ax_res.set_xlabel("Crossline Number", fontweight="bold")
    plt.colorbar(im4, ax=ax_res, label="Residual Amplitude")

    # Panel E: Blind-Well LOWO Impedance Validation Track
    ax_blind = fig.add_subplot(gs[:, 2])
    b_res = tie_results[blind_well_name]
    b_df = b_res.time_df
    twt = b_res.twt_ms
    b_row = inversion.blind_well_metrics[inversion.blind_well_metrics["WELL"] == blind_well_name].iloc[0]

    ax_blind.plot(b_df["AI"], twt, color="#111111", lw=1.6, label="True Well AI Log")
    ax_blind.plot(b_df["AI_LFM_BLIND"], twt, color="#27ae60", lw=1.4, ls="--", label="Blind LFM Prior ($0\\text{–}10$ Hz)")
    ax_blind.plot(b_df["AI_INV_BLIND"], twt, color="#e74c3c", lw=1.7, label="Blind Inverted AI")
    ax_blind.set_ylim(twt[-1], twt[0])
    ax_blind.set_xlabel("Acoustic Impedance ($\\text{g/cc}\\cdot\\text{m/s}$)", fontweight="bold")
    ax_blind.set_ylabel("Two-Way Time (ms)")
    ax_blind.set_title(
        f"E. Blind-Well Validation ({blind_well_name})\n"
        f"$R = {b_row['Inverted_Pearson_R']:.3f}$, $R^2 = {b_row['Inverted_R2']:.3f}$"
    )
    ax_blind.legend(loc="upper right", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_ml_lowo_validation(
    ml_res: MLCharacterizationResult,
    out_path: Path,
) -> Path:
    """Plot Leave-One-Well-Out (LOWO) Machine Learning Validation across Stage 1 and Stage 2."""
    _setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.2))
    fig.subplots_adjust(wspace=0.28, hspace=0.28)
    fig.suptitle(
        "Leave-One-Well-Out (LOWO) Cross-Validation Performance — Random Forest, XGBoost & LightGBM",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Carbonate Electrofacies Out-of-Fold Confusion Matrix (Stage 1 Best Model)
    ax = axes[0, 0]
    best_fac_model = ml_res.stage1_facies_metrics.sort_values("Macro_F1", ascending=False).iloc[0]["Model"]
    best_f1 = ml_res.stage1_facies_metrics.sort_values("Macro_F1", ascending=False).iloc[0]["Macro_F1"]
    cm = ml_res.stage1_confusion_matrices[best_fac_model]
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    short_names = ["Shale\nCaprock", "Tight\nLimestone", "Dolomite\nPackstone", "Porous\nShoal"]
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(short_names, fontsize=8.5)
    ax.set_yticklabels(short_names, fontsize=8.5)
    ax.set_xlabel("Predicted Carbonate Electrofacies", fontweight="bold")
    ax.set_ylabel("True Carbonate Electrofacies", fontweight="bold")
    ax.set_title(f"A. LOWO Electrofacies Confusion Matrix\n({best_fac_model}, Macro-F1 = {best_f1:.3f})")
    ax.grid(False)

    for i in range(4):
        for j in range(4):
            val_pct = 100.0 * cm_norm[i, j]
            cnt = cm[i, j]
            ax.text(
                j,
                i,
                f"{val_pct:.1f}%\n(n={cnt})",
                ha="center",
                va="center",
                color="white" if cm_norm[i, j] > 0.5 else "black",
                fontsize=8,
                fontweight="bold",
            )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)

    # Panel B: Stage 1 Well-Domain Permeability LOWO Crossplot
    ax = axes[0, 1]
    best_perm_model = ml_res.stage1_perm_metrics.sort_values("R2", ascending=False).iloc[0]["Model"]
    best_perm_r2 = ml_res.stage1_perm_metrics.sort_values("R2", ascending=False).iloc[0]["R2"]
    best_perm_rmse = ml_res.stage1_perm_metrics.sort_values("R2", ascending=False).iloc[0]["RMSE"]

    s1_oof = ml_res.stage1_oof_df
    for fac_id, fac_name in FACIES_LABELS.items():
        sub = s1_oof[s1_oof["ELECTROFACIES"] == fac_id]
        ax.scatter(
            sub["LOG10_PERM"],
            sub[f"PRED_LOG10_PERM_{best_perm_model}"],
            c=FACIES_COLORS[fac_id],
            label=fac_name,
            s=14,
            alpha=0.72,
        )
    lims = [-2.2, 3.2]
    ax.plot(lims, lims, "k--", lw=1.4, label="1:1 Perfect Line")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("True $\\log_{10} k$ (mD)", fontweight="bold")
    ax.set_ylabel(f"LOWO Predicted $\\log_{{10}} k$ ({best_perm_model})", fontweight="bold")
    ax.set_title(f"B. Stage 1 Well-Domain Permeability LOWO CV\n($R^2 = {best_perm_r2:.3f}$, RMSE $= {best_perm_rmse:.3f}$)")
    ax.legend(loc="upper left", fontsize=8)

    # Panel C: Stage 2 Seismic-to-Reservoir Effective Porosity LOWO Crossplot
    ax = axes[1, 0]
    best_s2_model = ml_res.stage2_por_metrics.sort_values("R2", ascending=False).iloc[0]["Model"]
    best_s2_r2 = ml_res.stage2_por_metrics.sort_values("R2", ascending=False).iloc[0]["R2"]
    best_s2_rmse = ml_res.stage2_por_metrics.sort_values("R2", ascending=False).iloc[0]["RMSE"]

    s2_oof = ml_res.stage2_oof_df
    for w_name, w_grp in s2_oof.groupby("WELL"):
        ax.scatter(
            w_grp["PHI_E"],
            w_grp[f"PRED_PHI_E_{best_s2_model}"],
            label=f"{w_name} (Blind)",
            s=16,
            alpha=0.78,
        )
    p_lims = [0.0, 0.28]
    ax.plot(p_lims, p_lims, "k--", lw=1.4)
    ax.set_xlim(p_lims)
    ax.set_ylim(p_lims)
    ax.set_xlabel("True Upscaled Well $\\phi_e$ (v/v)", fontweight="bold")
    ax.set_ylabel(f"Seismic-Driven Blind Predicted $\\phi_e$ ({best_s2_model})", fontweight="bold")
    ax.set_title(f"C. Stage 2 Seismic-to-Porosity LOWO CV\n($R^2 = {best_s2_r2:.3f}$, RMSE $= {best_s2_rmse:.4f}$)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)

    # Panel D: Model Benchmark Comparison Bar Chart + Step-Wise Attribute Curve
    ax = axes[1, 1]
    models = ml_res.stage1_facies_metrics["Model"].tolist()
    x_pos = np.arange(len(models))
    width = 0.22

    s1_f1 = ml_res.stage1_facies_metrics["Macro_F1"].to_numpy()
    s1_k_r2 = ml_res.stage1_perm_metrics["R2"].to_numpy()
    s2_p_r2 = ml_res.stage2_por_metrics["R2"].to_numpy()
    s2_k_r2 = ml_res.stage2_perm_metrics["R2"].to_numpy()

    ax.bar(x_pos - 1.5 * width, s1_f1, width, label="Stage 1: Facies Macro-F1", color="#2980b9")
    ax.bar(x_pos - 0.5 * width, s1_k_r2, width, label="Stage 1: Log10(Perm) $R^2$", color="#27ae60")
    ax.bar(x_pos + 0.5 * width, s2_p_r2, width, label="Stage 2: Seismic $\\phi_e$ $R^2$", color="#f39c12")
    ax.bar(x_pos + 1.5 * width, s2_k_r2, width, label="Stage 2: Seismic Perm $R^2$", color="#8e44ad")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("LOWO Cross-Validation Score")
    ax.set_title("D. Multi-Model Benchmark Comparison\n(RF vs. XGBoost vs. LightGBM)")
    ax.legend(loc="lower right", fontsize=8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_spatial_reservoir_characterization(
    seismic: SeismicVolume,
    ml_res: MLCharacterizationResult,
    inversion: InversionResult,
    wells: Dict[str, WellData],
    inline_to_plot: int,
    out_path: Path,
) -> Path:
    """Plot 2D Inline Cross-Sections & 3D Stratigraphic Shoal Horizon Slices of ML-Predicted Reservoir Cubes."""
    _setup_style()
    il_idx = int(np.argmin(np.abs(seismic.ilines - inline_to_plot)))
    actual_il = int(seismic.ilines[il_idx])
    extent_sec = [float(seismic.xlines[0]), float(seismic.xlines[-1]), float(seismic.twt_ms[-1]), float(seismic.twt_ms[0])]
    extent_map = [float(seismic.xlines[0]), float(seismic.xlines[-1]), float(seismic.ilines[0]), float(seismic.ilines[-1])]

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 10.2))
    fig.suptitle(
        f"3D AI-Driven Carbonate Reservoir Characterization — Inline {actual_il} Sections & Oolitic Shoal Horizon Maps",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Row 1: 2D Vertical Inline Cross-Sections
    # 1A. Predicted Effective Porosity Section
    ax = axes[0, 0]
    im1 = ax.imshow(
        ml_res.predicted_phi_e_3d[il_idx, :, :].T,
        aspect="auto",
        cmap="YlGnBu",
        vmin=0.02,
        vmax=0.25,
        extent=extent_sec,
    )
    ax.set_title(f"A. Predicted Effective Porosity $\\phi_e$ (Inline {actual_il})")
    ax.set_xlabel("Crossline Number")
    ax.set_ylabel("Two-Way Time (ms)", fontweight="bold")
    plt.colorbar(im1, ax=ax, label="$\\phi_e$ (v/v)")

    # 1B. Predicted Log10 Permeability Section
    ax = axes[0, 1]
    im2 = ax.imshow(
        ml_res.predicted_log10_perm_3d[il_idx, :, :].T,
        aspect="auto",
        cmap="plasma",
        vmin=-1.8,
        vmax=2.6,
        extent=extent_sec,
    )
    ax.set_title(f"B. Predicted Permeability $\\log_{{10}} k$ (Inline {actual_il})")
    ax.set_xlabel("Crossline Number")
    plt.colorbar(im2, ax=ax, label="$\\log_{10} k$ (mD)")

    # 1C. Predicted Carbonate Electrofacies Section
    ax = axes[0, 2]
    cmap_fac = mcolors.ListedColormap([FACIES_COLORS[i] for i in range(4)])
    norm_fac = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_fac.N)
    im3 = ax.imshow(
        ml_res.predicted_facies_3d[il_idx, :, :].T,
        aspect="auto",
        cmap=cmap_fac,
        norm=norm_fac,
        extent=extent_sec,
        interpolation="nearest",
    )
    ax.set_title(f"C. Predicted Carbonate Electrofacies (Inline {actual_il})")
    ax.set_xlabel("Crossline Number")
    cbar3 = plt.colorbar(im3, ax=ax, ticks=[0, 1, 2, 3])
    cbar3.ax.set_yticklabels(["Shale", "Tight LS", "Dolomite", "Shoal"])

    # Overlay wells near Inline with staggered vertical label heights
    near_wells = [w for w in wells.values() if abs(w.inline - actual_il) <= 2]
    for idx_w, w in enumerate(near_wells):
        t_label = float(seismic.twt_ms[10 + (idx_w % 3) * 14])
        for c_idx in range(3):
            axes[0, c_idx].axvline(w.xline, color="black", ls="--", lw=1.2)
            axes[0, c_idx].text(
                w.xline + 0.5,
                t_label,
                w.well_name,
                fontsize=7.2,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.75, "pad": 1.1},
            )

    # Row 2: Stratigraphic Horizon Maps extracted across the Middle of the Oolitic Shoal Zone (2.0 <= s <= 3.0)
    shoal_mask = (inversion.strat_rel_depth >= 2.15) & (inversion.strat_rel_depth <= 2.85)
    weights = np.where(shoal_mask, 1.0, 1e-6)

    shoal_por_map = np.sum(ml_res.predicted_phi_e_3d * weights, axis=2) / np.sum(weights, axis=2)
    shoal_perm_map = np.sum(ml_res.predicted_log10_perm_3d * weights, axis=2) / np.sum(weights, axis=2)
    shoal_prob_map = np.sum(ml_res.predicted_shoal_prob_3d * weights, axis=2) / np.sum(weights, axis=2)

    # 2A. Shoal Zone Average Effective Porosity Map
    ax = axes[1, 0]
    im4 = ax.imshow(shoal_por_map, aspect="auto", origin="lower", cmap="YlGnBu", vmin=0.08, vmax=0.25, extent=extent_map)
    ax.set_title("D. Shoal Zone Average Effective Porosity Map")
    ax.set_xlabel("Crossline Number", fontweight="bold")
    ax.set_ylabel("Inline Number", fontweight="bold")
    plt.colorbar(im4, ax=ax, label="Mean Shoal $\\phi_e$ (v/v)")

    # 2B. Shoal Zone Average Log10 Permeability Map
    ax = axes[1, 1]
    im5 = ax.imshow(shoal_perm_map, aspect="auto", origin="lower", cmap="plasma", vmin=-0.5, vmax=2.6, extent=extent_map)
    ax.set_title("E. Shoal Zone Average Permeability Map ($\\log_{10} k$)")
    ax.set_xlabel("Crossline Number", fontweight="bold")
    plt.colorbar(im5, ax=ax, label="Mean Shoal $\\log_{10} k$ (mD)")

    # 2C. Porous Oolitic/Vuggy Shoal Facies Probability Map
    ax = axes[1, 2]
    im6 = ax.imshow(shoal_prob_map, aspect="auto", origin="lower", cmap="YlOrRd", vmin=0.0, vmax=1.0, extent=extent_map)
    ax.set_title("F. Oolitic/Vuggy Shoal Facies Probability Map")
    ax.set_xlabel("Crossline Number", fontweight="bold")
    plt.colorbar(im6, ax=ax, label="Shoal Probability")

    # Plot well surface locations on all 3 horizon maps
    for c_idx in range(3):
        axes[1, c_idx].axhline(actual_il, color="white", ls=":", lw=1.0)
        for w in wells.values():
            axes[1, c_idx].scatter(w.xline, w.inline, color="white", edgecolor="black", s=55, zorder=6)
            axes[1, c_idx].text(
                w.xline + 0.6,
                w.inline + 0.4,
                w.well_name,
                fontsize=7.5,
                fontweight="bold",
                color="black",
                bbox={"facecolor": "white", "alpha": 0.75, "pad": 1.0},
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _draw_shap_beeswarm_panel(
    ax: plt.Axes,
    feature_names: List[str],
    X: np.ndarray,
    shap_values: np.ndarray,
    title: str,
    rng: np.random.Generator,
) -> None:
    """Render a clean publication-grade SHAP beeswarm & mean-|SHAP| bar overlay on a Matplotlib Axes."""
    mean_abs = np.mean(np.abs(shap_values), axis=0)
    order = np.argsort(mean_abs)  # Ascending for bottom-to-top horizontal plot

    sorted_names = [feature_names[i] for i in order]
    y_positions = np.arange(len(order))

    # Plot subtle background horizontal bars of mean(|SHAP|)
    ax_top = ax.twiny()
    ax_top.barh(y_positions, mean_abs[order], color="#bdc3c7", alpha=0.32, height=0.55, label="Mean |SHAP|")
    ax_top.set_xlabel("Mean |SHAP Value| (Global Importance)", fontsize=8.5, color="#555555")
    ax_top.grid(False)

    # Beeswarm scatter colored by normalized feature value [0, 1]
    sc = None
    for pos, feat_idx in enumerate(order):
        sv = shap_values[:, feat_idx]
        fv = X[:, feat_idx]
        p5, p95 = np.percentile(fv, [5.0, 95.0])
        fv_norm = np.clip((fv - p5) / max(p95 - p5, 1e-8), 0.0, 1.0)
        jitter = rng.normal(0.0, 0.11, size=len(sv))
        sc = ax.scatter(
            sv,
            np.full_like(sv, float(pos)) + jitter,
            c=fv_norm,
            cmap="coolwarm",
            vmin=0.0,
            vmax=1.0,
            s=14,
            alpha=0.80,
            zorder=4,
        )

    ax.axvline(0.0, color="#2c3e50", lw=1.2, ls="--")
    ax.set_yticks(y_positions)
    ax.set_yticklabels([f"{name}\n(|SHAP|={mean_abs[i]:.4f})" for name, i in zip(sorted_names, order)], fontweight="bold", fontsize=8.5)
    ax.set_xlabel("SHAP Value (Impact on Model Output)", fontweight="bold")
    ax.set_title(title)
    if sc is not None:
        cbar = plt.colorbar(sc, ax=ax, pad=0.02)
        cbar.set_ticks([0.0, 0.5, 1.0])
        cbar.set_ticklabels(["Low", "Mid", "High"])
        cbar.set_label("Normalized Feature Value")


def plot_shap_feature_importance(
    ml_res: MLCharacterizationResult,
    out_path: Path,
) -> Path:
    """Plot Two-Panel SHAP Physical Interpretability Summary (Stage 1 Well Domain & Stage 2 Seismic Domain)."""
    _setup_style()
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8))
    fig.suptitle(
        "SHAP Explainable AI (XAI) Physical Interpretability — Well-Log Domain vs. Seismic & Inversion Domain",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )

    _draw_shap_beeswarm_panel(
        axes[0],
        feature_names=ml_res.shap_well_features,
        X=ml_res.shap_well_X,
        shap_values=ml_res.shap_well_values,
        title="A. Stage 1 Well-Log Domain Drivers for Permeability ($\\log_{10} k$)",
        rng=rng,
    )

    _draw_shap_beeswarm_panel(
        axes[1],
        feature_names=ml_res.shap_seismic_features,
        X=ml_res.shap_seismic_X,
        shap_values=ml_res.shap_seismic_values,
        title="B. Stage 2 Seismic & Inversion Drivers for Effective Porosity ($\\phi_e$)",
        rng=rng,
    )

    plt.subplots_adjust(wspace=0.38)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_publication_figures(
    wells: Dict[str, WellData],
    seismic: SeismicVolume,
    tie_results: Dict[str, WellTieResult],
    seismic_attributes: Dict[str, np.ndarray],
    inversion: InversionResult,
    ml_res: MLCharacterizationResult,
    config: Dict[str, Any],
) -> List[Path]:
    """Generate and save all 8 publication-ready dissertation figures to `outputs/figures/`."""
    fig_dir = Path(config["paths"]["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    well_names = sorted(wells.keys())
    key_well_name = well_names[0]
    blind_well_name = well_names[-1]
    key_inline = wells[key_well_name].inline

    saved_paths: List[Path] = []

    saved_paths.append(
        plot_petrophysical_composite_logs(
            wells[key_well_name],
            ml_res,
            fig_dir / "01_petrophysical_composite_logs.png",
        )
    )
    saved_paths.append(
        plot_rock_physics_crossplots(
            wells,
            fig_dir / "02_carbonate_rock_physics_crossplots.png",
        )
    )
    saved_paths.append(
        plot_well_to_seismic_tie_panel(
            tie_results[key_well_name],
            fig_dir / "03_well_to_seismic_tie.png",
        )
    )
    saved_paths.append(
        plot_seismic_attributes_section(
            seismic,
            seismic_attributes,
            wells,
            inline_to_plot=key_inline,
            out_path=fig_dir / "04_seismic_attributes_cross_section.png",
        )
    )
    saved_paths.append(
        plot_acoustic_impedance_inversion(
            seismic,
            inversion,
            tie_results,
            inline_to_plot=key_inline,
            blind_well_name=blind_well_name,
            out_path=fig_dir / "05_model_based_ai_inversion.png",
        )
    )
    saved_paths.append(
        plot_ml_lowo_validation(
            ml_res,
            fig_dir / "06_ml_lowo_cross_validation.png",
        )
    )
    saved_paths.append(
        plot_spatial_reservoir_characterization(
            seismic,
            ml_res,
            inversion,
            wells,
            inline_to_plot=key_inline,
            out_path=fig_dir / "07_spatial_reservoir_characterization.png",
        )
    )
    saved_paths.append(
        plot_shap_feature_importance(
            ml_res,
            fig_dir / "08_shap_physical_interpretability.png",
        )
    )

    logger.info("Saved %d publication figures to %s.", len(saved_paths), fig_dir)
    return saved_paths
