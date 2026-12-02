"""
End-to-End CLI Pipeline Orchestrator (main.py).

Executes the complete multi-scale workflow for the M.Sc. Applied Geophysics dissertation:
"AI-Based Reservoir Characterization of Carbonate Rocks":
  1. Benchmark Dataset Acquisition / 3D Carbonate Platform LAS + SEG-Y Generation
  2. Multi-Well LAS & 3D Post-Stack SEG-Y Ingestion
  3. Carbonate Petrophysics, Variable-m Archie Sw, Secondary Porosity Index (SPI), & Electrofacies
  4. Well-to-Seismic Tie, Statistical & Deterministic Wiener Wavelet Extraction
  5. Complex Trace, Spectral, GLCM Texture Chaos, & Structural Continuity Attribute Extraction
  6. Horizon-Guided Low-Frequency Model (LFM) & Tikhonov Model-Based Acoustic Impedance Inversion
  7. Leave-One-Well-Out (LOWO) Machine Learning (RF, XGBoost, LightGBM), 3D Spatial Prediction & SHAP
  8. Publication-Grade Figure & Summary Table Export
"""

from __future__ import annotations

import os

os.environ.setdefault("KMP_AFFINITY", "disabled")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_loader import load_config, load_horizons_table, load_segy_volume, load_well_logs
from src.ml_characterization import run_ml_characterization
from src.petrophysics import run_petrophysical_pipeline
from src.seismic_attributes import extract_all_seismic_attributes
from src.seismic_inversion import run_post_stack_inversion
from src.synthetic_field import generate_carbonate_benchmark_dataset
from src.visualization import generate_all_publication_figures
from src.well_tie import perform_well_to_seismic_tie


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def run_full_pipeline(
    config_path: str | Path = "config.yaml",
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    """Execute the complete AI-Based Carbonate Reservoir Characterization pipeline end-to-end."""
    t0 = time.time()
    config = load_config(config_path)
    seed = int(config.get("project", {}).get("seed", 42))
    np.random.seed(seed)

    paths_cfg = config["paths"]
    processed_dir = Path(paths_cfg["processed_dir"])
    metrics_dir = Path(paths_cfg["metrics_dir"])
    figures_dir = Path(paths_cfg["figures_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    logging.info("==========================================================================")
    logging.info("Starting Pipeline: %s", config["project"]["name"])
    logging.info("==========================================================================")

    # Step 1: Data Acquisition / 3D Carbonate Platform Benchmark Generator
    logging.info("[Step 1/7] Checking / Generating Multi-Well .LAS and 3D Post-Stack .SGY data...")
    dataset_info = generate_carbonate_benchmark_dataset(config, force_regenerate=force_regenerate)

    # Step 2: Load Wells, Horizons, and 3D SEG-Y Volume
    logging.info("[Step 2/7] Ingesting .LAS well logs and 3D .SGY seismic volume...")
    wells = load_well_logs(config)
    seismic = load_segy_volume(dataset_info["segy_path"])
    horizons_df = load_horizons_table(config)

    # Step 3: Carbonate Petrophysics & Electrofacies Conditioning
    logging.info("[Step 3/7] Running Carbonate Petrophysical & Rock-Physics Evaluation...")
    wells = run_petrophysical_pipeline(wells, config)

    # Export evaluated multi-well petrophysical table
    all_wells_df = pd.concat([w.df for w in wells.values()], axis=0, ignore_index=True)
    all_wells_df.to_csv(processed_dir / "evaluated_well_logs.csv", index=False)

    # Step 4: Well-to-Seismic Tie & Wavelet Extraction
    logging.info("[Step 4/7] Performing Well-to-Seismic Tie & Wavelet Extraction...")
    tie_results, wavelet_t_ms, global_wavelet = perform_well_to_seismic_tie(wells, seismic, config)

    tie_summary_rows = []
    for w_name, res in tie_results.items():
        tie_summary_rows.append(
            {
                "WELL": w_name,
                "INLINE": res.inline,
                "XLINE": res.xline,
                "Deterministic_Tie_R": round(res.correlation_r, 4),
                "Statistical_Tie_R": round(res.correlation_stat_r, 4),
                "NRMS_Error": round(res.nrms_error, 4),
                "Optimal_Shift_ms": round(res.optimal_shift_ms, 2),
            }
        )
    tie_summary_df = pd.DataFrame(tie_summary_rows)
    tie_summary_df.to_csv(metrics_dir / "well_to_seismic_tie_metrics.csv", index=False)

    # Step 5: Complex Trace, Spectral, GLCM Texture & Structural Seismic Attributes
    logging.info("[Step 5/7] Extracting 3D Complex Trace, Spectral, GLCM Texture & Structural Attributes...")
    seismic_attributes = extract_all_seismic_attributes(seismic, config)

    # Step 6: Horizon-Guided LFM & Model-Based Post-Stack Acoustic Impedance Inversion
    logging.info("[Step 6/7] Running Horizon-Guided LFM & Model-Based Acoustic Impedance Inversion...")
    inversion = run_post_stack_inversion(
        seismic=seismic,
        tie_results=tie_results,
        wavelet=global_wavelet,
        horizons_df=horizons_df,
        config=config,
    )
    inversion.blind_well_metrics.to_csv(metrics_dir / "blind_well_inversion_metrics.csv", index=False)

    # Step 7: Multi-Scale Leave-One-Well-Out Machine Learning & SHAP Interpretability
    logging.info("[Step 7/7] Executing Stage 1 & Stage 2 LOWO Machine Learning + SHAP Analysis...")
    ml_res = run_ml_characterization(
        wells=wells,
        seismic=seismic,
        tie_results=tie_results,
        seismic_attributes=seismic_attributes,
        inversion=inversion,
        config=config,
    )

    # Save ML metrics & processed 3D cubes
    ml_res.stage1_facies_metrics.to_csv(metrics_dir / "stage1_well_facies_lowo_metrics.csv", index=False)
    ml_res.stage1_perm_metrics.to_csv(metrics_dir / "stage1_well_permeability_lowo_metrics.csv", index=False)
    ml_res.stage1_por_metrics.to_csv(metrics_dir / "stage1_well_porosity_lowo_metrics.csv", index=False)
    ml_res.stepwise_selection_history.to_csv(metrics_dir / "stage2_stepwise_attribute_selection.csv", index=False)
    ml_res.stage2_por_metrics.to_csv(metrics_dir / "stage2_seismic_porosity_lowo_metrics.csv", index=False)
    ml_res.stage2_perm_metrics.to_csv(metrics_dir / "stage2_seismic_permeability_lowo_metrics.csv", index=False)
    ml_res.stage2_facies_metrics.to_csv(metrics_dir / "stage2_seismic_facies_lowo_metrics.csv", index=False)

    np.savez_compressed(
        processed_dir / "inverted_and_predicted_3d_volumes.npz",
        twt_ms=seismic.twt_ms,
        ilines=seismic.ilines,
        xlines=seismic.xlines,
        lfm_ai=inversion.lfm_ai.astype(np.float32),
        inverted_ai=inversion.inverted_ai.astype(np.float32),
        predicted_phi_e=ml_res.predicted_phi_e_3d.astype(np.float32),
        predicted_log10_perm=ml_res.predicted_log10_perm_3d.astype(np.float32),
        predicted_facies=ml_res.predicted_facies_3d.astype(np.int16),
        predicted_shoal_prob=ml_res.predicted_shoal_prob_3d.astype(np.float32),
    )

    # Generate all 8 publication-ready figures
    logging.info("Generating publication-ready dissertation figures in %s...", figures_dir)
    figure_paths = generate_all_publication_figures(
        wells=wells,
        seismic=seismic,
        tie_results=tie_results,
        seismic_attributes=seismic_attributes,
        inversion=inversion,
        ml_res=ml_res,
        config=config,
    )

    elapsed = time.time() - t0
    summary_report = {
        "project": config["project"]["name"],
        "n_wells": len(wells),
        "seismic_shape": list(seismic.shape),
        "mean_well_tie_correlation_r": round(float(tie_summary_df["Deterministic_Tie_R"].mean()), 4),
        "inversion_residual_energy_reduction_pct": round(100.0 * inversion.residual_energy_reduction, 2),
        "mean_blind_well_inversion_r": round(float(inversion.blind_well_metrics["Inverted_Pearson_R"].mean()), 4),
        "mean_blind_well_inversion_r2": round(float(inversion.blind_well_metrics["Inverted_R2"].mean()), 4),
        "stage1_best_facies_macro_f1": round(float(ml_res.stage1_facies_metrics["Macro_F1"].max()), 4),
        "stage1_best_perm_r2": round(float(ml_res.stage1_perm_metrics["R2"].max()), 4),
        "stage2_selected_seismic_features": ml_res.selected_seismic_features,
        "stage2_best_seismic_porosity_r2": round(float(ml_res.stage2_por_metrics["R2"].max()), 4),
        "stage2_best_seismic_perm_r2": round(float(ml_res.stage2_perm_metrics["R2"].max()), 4),
        "stage2_best_seismic_facies_macro_f1": round(float(ml_res.stage2_facies_metrics["Macro_F1"].max()), 4),
        "figures_generated": [str(p) for p in figure_paths],
        "runtime_seconds": round(elapsed, 2),
    }
    with open(metrics_dir / "pipeline_summary_report.json", "w", encoding="utf-8") as f_json:
        json.dump(summary_report, f_json, indent=2)

    logging.info("==========================================================================")
    logging.info("Pipeline completed in %.2f s. All figures & metrics exported.", elapsed)
    logging.info("  Mean Well-to-Seismic Tie R       : %.4f", summary_report["mean_well_tie_correlation_r"])
    logging.info("  Inversion Residual Reduction     : %.2f%%", summary_report["inversion_residual_energy_reduction_pct"])
    logging.info("  Blind-Well AI Inversion R (R2)   : %.4f (%.4f)", summary_report["mean_blind_well_inversion_r"], summary_report["mean_blind_well_inversion_r2"])
    logging.info("  Stage 1 LOWO Facies Macro-F1     : %.4f", summary_report["stage1_best_facies_macro_f1"])
    logging.info("  Stage 1 LOWO Log10(Perm) R2      : %.4f", summary_report["stage1_best_perm_r2"])
    logging.info("  Stage 2 LOWO Seismic Porosity R2 : %.4f", summary_report["stage2_best_seismic_porosity_r2"])
    logging.info("  Stage 2 LOWO Seismic Perm R2     : %.4f", summary_report["stage2_best_seismic_perm_r2"])
    logging.info("==========================================================================")

    return {
        "config": config,
        "wells": wells,
        "seismic": seismic,
        "tie_results": tie_results,
        "wavelet_t_ms": wavelet_t_ms,
        "global_wavelet": global_wavelet,
        "seismic_attributes": seismic_attributes,
        "inversion": inversion,
        "ml_res": ml_res,
        "figure_paths": figure_paths,
        "summary_report": summary_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Based Reservoir Characterization of Carbonate Rocks — End-to-End Pipeline",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="Path to YAML configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--regenerate",
        action="store_true",
        help="Force regeneration of the synthetic 3D carbonate platform benchmark dataset",
    )
    args = parser.parse_args()
    configure_logging()
    run_full_pipeline(config_path=args.config, force_regenerate=args.regenerate)


if __name__ == "__main__":
    main()
