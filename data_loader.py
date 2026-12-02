"""
Multi-Well LAS & 2D/3D Post-Stack SEG-Y Data Loader (src/data_loader.py).

Handles:
- Parsing multi-well .LAS files via `lasio`
- Standardizing curve mnemonics via `config.yaml` alias dictionary
- Replacing `-999.25` and other sentinel values with `np.nan`
- Attaching well surface coordinates, inline/crossline locations, and horizon picks
- Loading 2D/3D post-stack `.sgy` / `.segy` volumes via `segyio`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import lasio
import numpy as np
import pandas as pd
import segyio
import yaml

logger = logging.getLogger(__name__)


@dataclass
class WellData:
    """Container for a single well's wireline log DataFrame and surface metadata."""

    well_name: str
    df: pd.DataFrame
    inline: int = 1
    xline: int = 1
    x_coord: float = 0.0
    y_coord: float = 0.0
    kb: float = 0.0
    horizons_twt: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SeismicVolume:
    """Container for a 2D or 3D post-stack seismic volume loaded from SEG-Y."""

    amplitudes: np.ndarray        # Shape: (n_ilines, n_xlines, n_samples)
    twt_ms: np.ndarray            # Shape: (n_samples,)
    ilines: np.ndarray            # Shape: (n_ilines,)
    xlines: np.ndarray            # Shape: (n_xlines,)
    dt_ms: float                  # Sample interval in milliseconds
    cdp_x: Optional[np.ndarray] = None  # Shape: (n_ilines, n_xlines)
    cdp_y: Optional[np.ndarray] = None  # Shape: (n_ilines, n_xlines)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.amplitudes.shape

    def get_trace_at(self, inline_num: int, xline_num: int, radius: int = 0) -> np.ndarray:
        """Extract single or composite average seismic trace around (inline_num, xline_num)."""
        il_idx = int(np.argmin(np.abs(self.ilines - inline_num)))
        xl_idx = int(np.argmin(np.abs(self.xlines - xline_num)))
        if radius <= 0:
            return self.amplitudes[il_idx, xl_idx, :].copy()
        i0 = max(0, il_idx - radius)
        i1 = min(len(self.ilines), il_idx + radius + 1)
        j0 = max(0, xl_idx - radius)
        j1 = min(len(self.xlines), xl_idx + radius + 1)
        sub_cube = self.amplitudes[i0:i1, j0:j1, :]
        return np.mean(sub_cube, axis=(0, 1))


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def standardize_well_dataframe(
    raw_df: pd.DataFrame,
    mnemonic_map: Dict[str, List[str]],
    null_values: List[float],
) -> pd.DataFrame:
    """Standardize curve names according to config alias list and replace null sentinels with NaN."""
    df = raw_df.copy()
    if df.index.name is not None and df.index.name not in df.columns:
        df = df.reset_index()

    # Build upper-case column lookup
    col_upper_map = {str(c).strip().upper(): c for c in df.columns}
    standardized: Dict[str, pd.Series] = {}

    for std_name, aliases in mnemonic_map.items():
        matched_col = None
        for alias in aliases:
            alias_up = alias.strip().upper()
            if alias_up in col_upper_map:
                matched_col = col_upper_map[alias_up]
                break
        if matched_col is not None:
            series = pd.to_numeric(df[matched_col], errors="coerce").astype(float)
            for nv in null_values:
                series = series.mask(np.isclose(series, float(nv), atol=1e-2), np.nan)
            standardized[std_name] = series

    out_df = pd.DataFrame(standardized)
    if "DEPT" in out_df.columns:
        out_df = out_df.dropna(subset=["DEPT"]).sort_values("DEPT").reset_index(drop=True)
    return out_df


def load_well_logs(config: Dict[str, Any], wells_dir: Optional[str | Path] = None) -> Dict[str, WellData]:
    """Load all .LAS files from `wells_dir`, standardize mnemonics, and attach well header coordinates.

    Args:
        config: Parsed configuration dictionary.
        wells_dir: Optional directory override containing `.las` files.

    Returns:
        Dictionary mapping `well_name` -> `WellData`.
    """
    paths_cfg = config["paths"]
    w_dir = Path(wells_dir) if wells_dir is not None else Path(paths_cfg["wells_dir"])
    mnemonic_map = config["mnemonics"]
    null_values = config.get("null_values", [-999.25, -999.0, -9999.0])

    las_files = sorted(set(list(w_dir.glob("*.las")) + list(w_dir.glob("*.LAS"))))
    if not las_files:
        raise FileNotFoundError(f"No .LAS files found in {w_dir}")

    headers_path = w_dir / paths_cfg.get("well_headers_filename", "well_headers.csv")
    headers_df: Optional[pd.DataFrame] = None
    if headers_path.exists():
        headers_df = pd.read_csv(headers_path)
        headers_df["WELL_KEY"] = headers_df["WELL"].astype(str).str.strip().str.upper()

    wells: Dict[str, WellData] = {}
    for idx, las_path in enumerate(las_files):
        las = lasio.read(str(las_path))
        well_name = str(las.well.WELL.value).strip() if "WELL" in las.well and las.well.WELL.value else las_path.stem
        if not well_name:
            well_name = las_path.stem

        raw_df = las.df().reset_index()
        df = standardize_well_dataframe(raw_df, mnemonic_map, null_values)
        df["WELL"] = well_name

        # Default location if header file is missing
        inline = idx + 1
        xline = idx + 1
        x_coord = float(idx * 250.0)
        y_coord = float(idx * 250.0)
        kb = 0.0
        horizons_twt: Dict[str, float] = {}
        meta: Dict[str, Any] = {"las_path": str(las_path)}

        if headers_df is not None:
            match = headers_df[headers_df["WELL_KEY"] == well_name.upper()]
            if match.empty:
                match = headers_df[headers_df["WELL_KEY"] == las_path.stem.upper()]
            if not match.empty:
                row = match.iloc[0]
                inline = int(row.get("INLINE", inline))
                xline = int(row.get("XLINE", xline))
                x_coord = float(row.get("X", x_coord))
                y_coord = float(row.get("Y", y_coord))
                kb = float(row.get("KB", kb))
                for h_col in ["Top_Caprock", "Top_Reservoir", "Top_Shoal", "Base_Shoal", "Base_Reservoir"]:
                    twt_col = f"{h_col}_TWT"
                    if twt_col in row and pd.notna(row[twt_col]):
                        horizons_twt[h_col] = float(row[twt_col])
                for m_col in ["Z0_M", "TWT0_MS", "DESCRIPTION"]:
                    if m_col in row and pd.notna(row[m_col]):
                        meta[m_col] = row[m_col]

        wells[well_name] = WellData(
            well_name=well_name,
            df=df,
            inline=inline,
            xline=xline,
            x_coord=x_coord,
            y_coord=y_coord,
            kb=kb,
            horizons_twt=horizons_twt,
            metadata=meta,
        )

    logger.info("Loaded %d wells from %s: %s", len(wells), w_dir, list(wells.keys()))
    return wells


def load_segy_volume(segy_path: str | Path) -> SeismicVolume:
    """Load a 2D or 3D post-stack SEG-Y volume using `segyio`.

    Supports both structured 3D inline/crossline geometry and unstructured/2D gathers.

    Args:
        segy_path: Path to `.sgy` or `.segy` file.

    Returns:
        `SeismicVolume` instance with 3D amplitude cube `(n_ilines, n_xlines, n_samples)`.
    """
    path = Path(segy_path)
    if not path.exists():
        raise FileNotFoundError(f"SEG-Y file not found: {path}")

    try:
        with segyio.open(str(path), "r", ignore_geometry=False) as f:
            cube = segyio.tools.cube(f).astype(float)
            ilines = np.array(f.ilines, dtype=int)
            xlines = np.array(f.xlines, dtype=int)
            twt_ms = np.array(f.samples, dtype=float)
            dt_ms = float(segyio.tools.dt(f)) / 1000.0

            cdp_x = np.zeros((len(ilines), len(xlines)), dtype=float)
            cdp_y = np.zeros((len(ilines), len(xlines)), dtype=float)
            for tr_idx in range(f.tracecount):
                hdr = f.header[tr_idx]
                il = hdr[segyio.TraceField.INLINE_3D]
                xl = hdr[segyio.TraceField.CROSSLINE_3D]
                i_pos = int(np.searchsorted(ilines, il))
                j_pos = int(np.searchsorted(xlines, xl))
                if 0 <= i_pos < len(ilines) and 0 <= j_pos < len(xlines):
                    cdp_x[i_pos, j_pos] = float(hdr[segyio.TraceField.CDP_X])
                    cdp_y[i_pos, j_pos] = float(hdr[segyio.TraceField.CDP_Y])

            logger.info(
                "Loaded 3D SEG-Y volume %s: shape=%s, TWT=[%.1f..%.1f ms], dt=%.2f ms",
                path.name,
                cube.shape,
                twt_ms[0],
                twt_ms[-1],
                dt_ms,
            )
            return SeismicVolume(
                amplitudes=cube,
                twt_ms=twt_ms,
                ilines=ilines,
                xlines=xlines,
                dt_ms=dt_ms,
                cdp_x=cdp_x,
                cdp_y=cdp_y,
            )
    except Exception:
        # Fallback for 2D or unstructured post-stack SEG-Y files
        with segyio.open(str(path), "r", ignore_geometry=True) as f:
            traces = segyio.tools.collect(f.trace[:]).astype(float)
            twt_ms = np.array(f.samples, dtype=float)
            dt_ms = float(segyio.tools.dt(f)) / 1000.0
            n_tr, n_samp = traces.shape
            cube = traces.reshape(1, n_tr, n_samp)
            ilines = np.array([1], dtype=int)
            xlines = np.arange(1, n_tr + 1, dtype=int)
            return SeismicVolume(
                amplitudes=cube,
                twt_ms=twt_ms,
                ilines=ilines,
                xlines=xlines,
                dt_ms=dt_ms,
            )


def load_horizons_table(config: Dict[str, Any], wells_dir: Optional[str | Path] = None) -> Optional[pd.DataFrame]:
    """Load interpreted 3D horizon TWT picks table (`horizons.csv`) if available."""
    paths_cfg = config["paths"]
    w_dir = Path(wells_dir) if wells_dir is not None else Path(paths_cfg["wells_dir"])
    h_path = w_dir / paths_cfg.get("horizons_filename", "horizons.csv")
    if h_path.exists():
        return pd.read_csv(h_path)
    return None
