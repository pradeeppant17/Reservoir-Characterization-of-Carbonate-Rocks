"""
Multi-Scale Machine Learning & SHAP Interpretability Module (src/ml_characterization.py).

Implements:
- Stage 1 (Well-Log Domain):
  - Strict Leave-One-Well-Out (LOWO) cross-validation across Random Forest, XGBoost, and LightGBM
  - Carbonate Electrofacies Classification (Macro-F1, Balanced Accuracy, Confusion Matrix)
  - Carbonate Permeability (log10 k) & Effective Porosity (Phi_e) Prediction (R^2, RMSE, MAE)
  - Zero data leakage: SimpleImputer and StandardScaler are fit strictly on training wells per fold
- Stage 2 (Seismic-to-Reservoir 3D Spatial Prediction):
  - Pairs time-upscaled well target logs (Phi_e, log10 k, Electrofacies) with co-located seismic
    attribute vectors and leakage-free blind-well Inverted Acoustic Impedance (`AI_INV_BLIND`)
  - Step-Wise Forward Multi-Attribute Feature Selection using out-of-fold LOWO validation RMSE
  - Trains ensemble models (RF, XGBoost, LightGBM) and predicts 3D spatial cubes of:
    * Effective Porosity (`phi_e_cube`)
    * Permeability (`log10_perm_cube`, `perm_md_cube`)
    * Carbonate Electrofacies (`facies_cube`) & Porous Shoal Probability (`shoal_prob_cube`)
- SHAP Physical Interpretability:
  - Computes TreeExplainer SHAP values for both Stage 1 (well logs) and Stage 2 (seismic + inverted AI)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import StandardScaler

from src.data_loader import SeismicVolume, WellData
from src.seismic_inversion import InversionResult
from src.well_tie import WellTieResult

logger = logging.getLogger(__name__)


@dataclass
class MLCharacterizationResult:
    """Container for Stage 1 (Well Domain) and Stage 2 (Seismic 3D Spatial Domain) ML results."""

    # Stage 1: Well-Log Domain LOWO metrics & out-of-fold predictions
    stage1_facies_metrics: pd.DataFrame
    stage1_perm_metrics: pd.DataFrame
    stage1_por_metrics: pd.DataFrame
    stage1_oof_df: pd.DataFrame
    stage1_confusion_matrices: Dict[str, np.ndarray]

    # Stage 2: Seismic-to-Reservoir Domain LOWO metrics, selected features & 3D predicted volumes
    selected_seismic_features: List[str]
    stepwise_selection_history: pd.DataFrame
    stage2_por_metrics: pd.DataFrame
    stage2_perm_metrics: pd.DataFrame
    stage2_facies_metrics: pd.DataFrame
    stage2_oof_df: pd.DataFrame

    # 3D Spatial Predicted Volumes (n_ilines, n_xlines, n_samples)
    predicted_phi_e_3d: np.ndarray
    predicted_log10_perm_3d: np.ndarray
    predicted_perm_md_3d: np.ndarray
    predicted_facies_3d: np.ndarray
    predicted_shoal_prob_3d: np.ndarray

    # SHAP interpretability artifacts
    shap_well_features: List[str]
    shap_well_X: np.ndarray
    shap_well_values: np.ndarray
    shap_seismic_features: List[str]
    shap_seismic_X: np.ndarray
    shap_seismic_values: np.ndarray

    # Fold leakage audit log
    lowo_fold_audit: List[Dict[str, Any]] = field(default_factory=list)


def _build_classifiers(config: Dict[str, Any]) -> Dict[str, Any]:
    """Instantiate Random Forest, XGBoost, and LightGBM classifiers with deterministic seeds."""
    ml_cfg = config.get("ml", {})
    rf_p = dict(ml_cfg.get("rf_params", {"n_estimators": 200, "max_depth": 10, "random_state": 42, "n_jobs": 1}))
    xgb_p = dict(
        ml_cfg.get(
            "xgb_params",
            {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "random_state": 42, "n_jobs": 1},
        )
    )
    lgb_p = dict(
        ml_cfg.get(
            "lgbm_params",
            {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05, "random_state": 42, "verbose": -1, "n_jobs": 1},
        )
    )

    return {
        "RandomForest": RandomForestClassifier(**rf_p),
        "XGBoost": xgb.XGBClassifier(**xgb_p, eval_metric="mlogloss"),
        "LightGBM": lgb.LGBMClassifier(**lgb_p),
    }


def _build_regressors(config: Dict[str, Any]) -> Dict[str, Any]:
    """Instantiate Random Forest, XGBoost, and LightGBM regressors with deterministic seeds."""
    ml_cfg = config.get("ml", {})
    rf_p = dict(ml_cfg.get("rf_params", {"n_estimators": 200, "max_depth": 10, "random_state": 42, "n_jobs": 1}))
    xgb_p = dict(
        ml_cfg.get(
            "xgb_params",
            {"n_estimators": 200, "max_depth": 5, "learning_rate": 0.05, "random_state": 42, "n_jobs": 1},
        )
    )
    lgb_p = dict(
        ml_cfg.get(
            "lgbm_params",
            {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05, "random_state": 42, "verbose": -1, "n_jobs": 1},
        )
    )

    return {
        "RandomForest": RandomForestRegressor(**rf_p),
        "XGBoost": xgb.XGBRegressor(**xgb_p),
        "LightGBM": lgb.LGBMRegressor(**lgb_p),
    }


def run_stage1_well_domain_lowo(
    wells: Dict[str, WellData],
    config: Dict[str, Any],
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, np.ndarray],
    List[Dict[str, Any]],
    List[str],
    np.ndarray,
    np.ndarray,
]:
    """Execute Stage 1 (Well-Log Domain) Leave-One-Well-Out CV for Electrofacies, Permeability, and Porosity."""
    frames = []
    for w_name, w_data in wells.items():
        df_w = w_data.df.copy()
        df_w["WELL"] = w_name
        frames.append(df_w)
    full_df = pd.concat(frames, axis=0, ignore_index=True)

    # Features for Electrofacies & Permeability prediction from wireline logs
    facies_features = ["GR", "RHOB", "NPHI", "DT", "RT_LOG10", "AI", "SPI"]
    perm_features = ["GR", "RHOB", "NPHI", "DT", "RT_LOG10", "VSH", "PHI_E", "SPI", "AI"]
    por_features = ["GR", "RHOB", "NPHI", "DT", "RT_LOG10", "AI"]

    well_names = sorted(full_df["WELL"].unique())
    oof_df = full_df[["WELL", "DEPT", "ELECTROFACIES", "LOG10_PERM", "PHI_E"]].copy()

    model_names = ["RandomForest", "XGBoost", "LightGBM"]
    for m_name in model_names:
        oof_df[f"PRED_FACIES_{m_name}"] = 0
        oof_df[f"PRED_LOG10_PERM_{m_name}"] = np.nan
        oof_df[f"PRED_PHI_E_{m_name}"] = np.nan

    fold_audit: List[Dict[str, Any]] = []

    for held_out_well in well_names:
        test_mask = (full_df["WELL"] == held_out_well).to_numpy()
        train_mask = ~test_mask

        train_wells_set = set(full_df.loc[train_mask, "WELL"].unique())
        test_wells_set = set(full_df.loc[test_mask, "WELL"].unique())
        assert train_wells_set.isdisjoint(test_wells_set), f"Data leakage detected for {held_out_well}"

        fold_audit.append(
            {
                "stage": "Stage1_Well_Domain",
                "held_out_well": held_out_well,
                "train_wells": sorted(train_wells_set),
                "test_wells": sorted(test_wells_set),
                "n_train_samples": int(np.sum(train_mask)),
                "n_test_samples": int(np.sum(test_mask)),
            }
        )

        # 1. Electrofacies Classification Fold
        imp_fac = SimpleImputer(strategy="median")
        scl_fac = StandardScaler()
        X_tr_fac = scl_fac.fit_transform(imp_fac.fit_transform(full_df.loc[train_mask, facies_features]))
        X_te_fac = scl_fac.transform(imp_fac.transform(full_df.loc[test_mask, facies_features]))
        y_tr_fac = full_df.loc[train_mask, "ELECTROFACIES"].to_numpy(dtype=int)

        for m_name, clf in _build_classifiers(config).items():
            clf.fit(X_tr_fac, y_tr_fac)
            oof_df.loc[test_mask, f"PRED_FACIES_{m_name}"] = clf.predict(X_te_fac)

        # 2. Permeability Regression Fold (predicting LOG10_PERM)
        imp_perm = SimpleImputer(strategy="median")
        scl_perm = StandardScaler()
        X_tr_perm = scl_perm.fit_transform(imp_perm.fit_transform(full_df.loc[train_mask, perm_features]))
        X_te_perm = scl_perm.transform(imp_perm.transform(full_df.loc[test_mask, perm_features]))
        y_tr_perm = full_df.loc[train_mask, "LOG10_PERM"].to_numpy(dtype=float)

        for m_name, reg in _build_regressors(config).items():
            reg.fit(X_tr_perm, y_tr_perm)
            oof_df.loc[test_mask, f"PRED_LOG10_PERM_{m_name}"] = reg.predict(X_te_perm)

        # 3. Effective Porosity Regression Fold (predicting PHI_E from basic wireline curves)
        imp_por = SimpleImputer(strategy="median")
        scl_por = StandardScaler()
        X_tr_por = scl_por.fit_transform(imp_por.fit_transform(full_df.loc[train_mask, por_features]))
        X_te_por = scl_por.transform(imp_por.transform(full_df.loc[test_mask, por_features]))
        y_tr_por = full_df.loc[train_mask, "PHI_E"].to_numpy(dtype=float)

        for m_name, reg in _build_regressors(config).items():
            reg.fit(X_tr_por, y_tr_por)
            oof_df.loc[test_mask, f"PRED_PHI_E_{m_name}"] = np.clip(reg.predict(X_te_por), 0.0, 0.45)

    # Aggregate LOWO metrics across all folds
    y_true_fac = oof_df["ELECTROFACIES"].to_numpy(dtype=int)
    y_true_perm = oof_df["LOG10_PERM"].to_numpy(dtype=float)
    y_true_por = oof_df["PHI_E"].to_numpy(dtype=float)

    facies_rows = []
    perm_rows = []
    por_rows = []
    conf_matrices: Dict[str, np.ndarray] = {}

    for m_name in model_names:
        y_pf = oof_df[f"PRED_FACIES_{m_name}"].to_numpy(dtype=int)
        facies_rows.append(
            {
                "Model": m_name,
                "Macro_F1": round(float(f1_score(y_true_fac, y_pf, average="macro")), 4),
                "Weighted_F1": round(float(f1_score(y_true_fac, y_pf, average="weighted")), 4),
                "Balanced_Accuracy": round(float(balanced_accuracy_score(y_true_fac, y_pf)), 4),
            }
        )
        conf_matrices[m_name] = confusion_matrix(y_true_fac, y_pf, labels=[0, 1, 2, 3])

        y_pk = oof_df[f"PRED_LOG10_PERM_{m_name}"].to_numpy(dtype=float)
        perm_rows.append(
            {
                "Model": m_name,
                "R2": round(float(r2_score(y_true_perm, y_pk)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_true_perm, y_pk))), 4),
                "MAE": round(float(mean_absolute_error(y_true_perm, y_pk)), 4),
            }
        )

        y_pp = oof_df[f"PRED_PHI_E_{m_name}"].to_numpy(dtype=float)
        por_rows.append(
            {
                "Model": m_name,
                "R2": round(float(r2_score(y_true_por, y_pp)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_true_por, y_pp))), 4),
                "MAE": round(float(mean_absolute_error(y_true_por, y_pp)), 4),
            }
        )

    # Fit explainable Random Forest / XGBoost on full well-domain permeability features for SHAP analysis
    X_all_perm = full_df[perm_features].fillna(0.0).to_numpy(dtype=float)
    y_all_perm = full_df["LOG10_PERM"].to_numpy(dtype=float)
    rf_shap_model = _build_regressors(config)["RandomForest"]
    rf_shap_model.fit(X_all_perm, y_all_perm)

    # Subsample up to 200 representative depth points for fast, clean SHAP beeswarm computation
    rng = np.random.default_rng(int(config.get("project", {}).get("seed", 42)))
    idx_sub = rng.choice(len(X_all_perm), size=min(200, len(X_all_perm)), replace=False)
    X_shap_well = X_all_perm[idx_sub]
    explainer_well = shap.TreeExplainer(rf_shap_model)
    shap_vals_well = np.array(explainer_well.shap_values(X_shap_well, check_additivity=False), dtype=float)

    return (
        pd.DataFrame(facies_rows),
        pd.DataFrame(perm_rows),
        pd.DataFrame(por_rows),
        oof_df,
        conf_matrices,
        fold_audit,
        perm_features,
        X_shap_well,
        shap_vals_well,
    )


def _assemble_seismic_well_dataset(
    seismic: SeismicVolume,
    tie_results: Dict[str, WellTieResult],
    seismic_attributes: Dict[str, np.ndarray],
    inversion: InversionResult,
) -> Tuple[pd.DataFrame, List[str]]:
    """Extract co-located time-domain well targets and seismic attribute + inverted AI feature vectors."""
    candidate_features = [
        "Inverted_AI",
        "LFM_AI",
        "Relative_AI",
        "Strat_Rel_Depth",
        "Seismic_Amplitude",
        "Envelope",
        "Sweetness",
        "Instantaneous_Frequency",
        "Cosine_of_Phase",
        "RMS_Amplitude",
        "Energy",
        "Spectral_Low_Envelope",
        "Spectral_High_Envelope",
        "GLCM_Texture_Chaos",
        "Structural_Continuity",
        "Apparent_Dip",
    ]

    well_rows = []
    for w_name, res in tie_results.items():
        il_idx = int(np.argmin(np.abs(seismic.ilines - res.inline)))
        xl_idx = int(np.argmin(np.abs(seismic.xlines - res.xline)))
        t_df = res.time_df.copy()

        # Use strictly blind-well LFM and Inverted AI for training/evaluating LOWO cross-validation
        df_feat = pd.DataFrame(
            {
                "WELL": w_name,
                "INLINE": res.inline,
                "XLINE": res.xline,
                "TWT": t_df["TWT"].to_numpy(dtype=float),
                "PHI_E": t_df["PHI_E"].to_numpy(dtype=float),
                "LOG10_PERM": t_df["LOG10_PERM"].to_numpy(dtype=float),
                "ELECTROFACIES": t_df["ELECTROFACIES"].to_numpy(dtype=int),
                "Inverted_AI": t_df["AI_INV_BLIND"].to_numpy(dtype=float),
                "LFM_AI": t_df["AI_LFM_BLIND"].to_numpy(dtype=float),
                "Relative_AI": t_df["AI_REL_BLIND"].to_numpy(dtype=float),
                "Strat_Rel_Depth": t_df["STRAT_REL_DEPTH"].to_numpy(dtype=float),
            }
        )

        # Attach co-located 3D seismic attributes (averaged in a 3x3 trace neighborhood for robust tie alignment)
        i0, i1 = max(0, il_idx - 1), min(len(seismic.ilines), il_idx + 2)
        j0, j1 = max(0, xl_idx - 1), min(len(seismic.xlines), xl_idx + 2)
        for attr_name, cube in seismic_attributes.items():
            df_feat[attr_name] = np.mean(cube[i0:i1, j0:j1, :], axis=(0, 1))

        well_rows.append(df_feat)

    combined = pd.concat(well_rows, axis=0, ignore_index=True)
    return combined, candidate_features


def stepwise_seismic_attribute_selection(
    seismic_well_df: pd.DataFrame,
    candidate_features: List[str],
    max_features: int = 7,
    seed: int = 42,
) -> Tuple[List[str], pd.DataFrame]:
    """Perform Hampson-Russell style Step-Wise Forward Multi-Attribute Feature Selection using LOWO CV.

    Always anchors on `Inverted_AI` (fundamental physical bridge from post-stack inversion) and
    greedily adds the seismic attribute that minimizes Leave-One-Well-Out cross-validation RMSE
    for Effective Porosity (`PHI_E`).
    """
    selected: List[str] = ["Inverted_AI"]
    remaining = [f for f in candidate_features if f != "Inverted_AI"]
    well_names = sorted(seismic_well_df["WELL"].unique())
    y_all = seismic_well_df["PHI_E"].to_numpy(dtype=float)

    history_rows = []

    def evaluate_feature_subset(feat_list: List[str]) -> Tuple[float, float]:
        oof_preds = np.zeros_like(y_all)
        X_raw = seismic_well_df[feat_list].to_numpy(dtype=float)
        for w in well_names:
            te_mask = (seismic_well_df["WELL"] == w).to_numpy()
            tr_mask = ~te_mask
            scl = StandardScaler()
            X_tr = scl.fit_transform(X_raw[tr_mask])
            X_te = scl.transform(X_raw[te_mask])
            reg = RandomForestRegressor(n_estimators=30, max_depth=7, min_samples_leaf=3, random_state=seed, n_jobs=1)
            reg.fit(X_tr, y_all[tr_mask])
            oof_preds[te_mask] = reg.predict(X_te)
        rmse = float(np.sqrt(mean_squared_error(y_all, oof_preds)))
        r2 = float(r2_score(y_all, oof_preds))
        return rmse, r2

    base_rmse, base_r2 = evaluate_feature_subset(selected)
    history_rows.append(
        {
            "Step": 1,
            "Added_Feature": "Inverted_AI",
            "LOWO_CV_RMSE": round(base_rmse, 5),
            "LOWO_CV_R2": round(base_r2, 4),
        }
    )

    for step in range(2, max_features + 1):
        best_feat = None
        best_rmse = float("inf")
        best_r2 = -float("inf")

        for cand in remaining:
            trial_subset = selected + [cand]
            rmse_c, r2_c = evaluate_feature_subset(trial_subset)
            if rmse_c < best_rmse:
                best_rmse = rmse_c
                best_r2 = r2_c
                best_feat = cand

        if best_feat is None:
            break
        selected.append(best_feat)
        remaining.remove(best_feat)
        history_rows.append(
            {
                "Step": step,
                "Added_Feature": best_feat,
                "LOWO_CV_RMSE": round(best_rmse, 5),
                "LOWO_CV_R2": round(best_r2, 4),
            }
        )

    history_df = pd.DataFrame(history_rows)
    # Truncate at the step with minimum LOWO CV RMSE (minimum of 4 features for multi-attribute richness)
    best_step_idx = max(3, int(history_df["LOWO_CV_RMSE"].idxmin()))
    optimal_features = selected[: best_step_idx + 1]
    logger.info("Step-wise multi-attribute selection chose %d features: %s", len(optimal_features), optimal_features)
    return optimal_features, history_df


def run_ml_characterization(
    wells: Dict[str, WellData],
    seismic: SeismicVolume,
    tie_results: Dict[str, WellTieResult],
    seismic_attributes: Dict[str, np.ndarray],
    inversion: InversionResult,
    config: Dict[str, Any],
) -> MLCharacterizationResult:
    """Run complete Stage 1 (Well-Domain LOWO) and Stage 2 (Seismic-to-Reservoir 3D Prediction + SHAP)."""
    # --- STAGE 1: Well-Log Domain LOWO CV ---
    (
        s1_fac_metrics,
        s1_perm_metrics,
        s1_por_metrics,
        s1_oof_df,
        s1_conf_mats,
        fold_audit,
        shap_well_features,
        shap_well_X,
        shap_well_values,
    ) = run_stage1_well_domain_lowo(wells, config)

    # --- STAGE 2: Seismic-to-Reservoir Spatial Domain ---
    seismic_well_df, candidate_features = _assemble_seismic_well_dataset(
        seismic,
        tie_results,
        seismic_attributes,
        inversion,
    )

    max_attrs = int(config.get("ml", {}).get("max_selected_attributes", 7))
    seed = int(config.get("project", {}).get("seed", 42))
    selected_features, stepwise_df = stepwise_seismic_attribute_selection(
        seismic_well_df,
        candidate_features,
        max_features=max_attrs,
        seed=seed,
    )

    well_names = sorted(seismic_well_df["WELL"].unique())
    model_names = ["RandomForest", "XGBoost", "LightGBM"]

    s2_oof_df = seismic_well_df[["WELL", "INLINE", "XLINE", "TWT", "PHI_E", "LOG10_PERM", "ELECTROFACIES"]].copy()
    for m_name in model_names:
        s2_oof_df[f"PRED_PHI_E_{m_name}"] = np.nan
        s2_oof_df[f"PRED_LOG10_PERM_{m_name}"] = np.nan
        s2_oof_df[f"PRED_FACIES_{m_name}"] = 0

    for held_out_well in well_names:
        te_mask = (seismic_well_df["WELL"] == held_out_well).to_numpy()
        tr_mask = ~te_mask

        tr_wells = set(seismic_well_df.loc[tr_mask, "WELL"].unique())
        te_wells = set(seismic_well_df.loc[te_mask, "WELL"].unique())
        assert tr_wells.isdisjoint(te_wells), f"Stage 2 LOWO leakage detected for {held_out_well}"

        fold_audit.append(
            {
                "stage": "Stage2_Seismic_Domain",
                "held_out_well": held_out_well,
                "train_wells": sorted(tr_wells),
                "test_wells": sorted(te_wells),
                "n_train_samples": int(np.sum(tr_mask)),
                "n_test_samples": int(np.sum(te_mask)),
            }
        )

        imp = SimpleImputer(strategy="median")
        scl = StandardScaler()
        X_tr = scl.fit_transform(imp.fit_transform(seismic_well_df.loc[tr_mask, selected_features]))
        X_te = scl.transform(imp.transform(seismic_well_df.loc[te_mask, selected_features]))

        y_tr_por = seismic_well_df.loc[tr_mask, "PHI_E"].to_numpy(dtype=float)
        y_tr_perm = seismic_well_df.loc[tr_mask, "LOG10_PERM"].to_numpy(dtype=float)
        y_tr_fac = seismic_well_df.loc[tr_mask, "ELECTROFACIES"].to_numpy(dtype=int)

        for m_name, reg in _build_regressors(config).items():
            reg.fit(X_tr, y_tr_por)
            s2_oof_df.loc[te_mask, f"PRED_PHI_E_{m_name}"] = np.clip(reg.predict(X_te), 0.0, 0.45)

        for m_name, reg in _build_regressors(config).items():
            reg.fit(X_tr, y_tr_perm)
            s2_oof_df.loc[te_mask, f"PRED_LOG10_PERM_{m_name}"] = reg.predict(X_te)

        for m_name, clf in _build_classifiers(config).items():
            clf.fit(X_tr, y_tr_fac)
            s2_oof_df.loc[te_mask, f"PRED_FACIES_{m_name}"] = clf.predict(X_te)

    # Compute Stage 2 LOWO Metrics across models
    y_s2_por = s2_oof_df["PHI_E"].to_numpy(dtype=float)
    y_s2_perm = s2_oof_df["LOG10_PERM"].to_numpy(dtype=float)
    y_s2_fac = s2_oof_df["ELECTROFACIES"].to_numpy(dtype=int)

    s2_por_rows, s2_perm_rows, s2_fac_rows = [], [], []
    for m_name in model_names:
        p_por = s2_oof_df[f"PRED_PHI_E_{m_name}"].to_numpy(dtype=float)
        s2_por_rows.append(
            {
                "Model": m_name,
                "R2": round(float(r2_score(y_s2_por, p_por)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_s2_por, p_por))), 4),
                "MAE": round(float(mean_absolute_error(y_s2_por, p_por)), 4),
            }
        )

        p_perm = s2_oof_df[f"PRED_LOG10_PERM_{m_name}"].to_numpy(dtype=float)
        s2_perm_rows.append(
            {
                "Model": m_name,
                "R2": round(float(r2_score(y_s2_perm, p_perm)), 4),
                "RMSE": round(float(np.sqrt(mean_squared_error(y_s2_perm, p_perm))), 4),
                "MAE": round(float(mean_absolute_error(y_s2_perm, p_perm)), 4),
            }
        )

        p_fac = s2_oof_df[f"PRED_FACIES_{m_name}"].to_numpy(dtype=int)
        s2_fac_rows.append(
            {
                "Model": m_name,
                "Macro_F1": round(float(f1_score(y_s2_fac, p_fac, average="macro")), 4),
                "Weighted_F1": round(float(f1_score(y_s2_fac, p_fac, average="weighted")), 4),
                "Balanced_Accuracy": round(float(balanced_accuracy_score(y_s2_fac, p_fac)), 4),
            }
        )

    # --- Full 3D Spatial Reservoir Volume Prediction ---
    # Assemble 3D feature matrix of shape (n_il * n_xl * n_samp, n_selected_features)
    n_il, n_xl, n_samp = seismic.shape
    n_voxels = n_il * n_xl * n_samp

    full_cube_dict: Dict[str, np.ndarray] = {
        "Inverted_AI": inversion.inverted_ai,
        "LFM_AI": inversion.lfm_ai,
        "Relative_AI": inversion.relative_ai,
        "Strat_Rel_Depth": inversion.strat_rel_depth,
    }
    full_cube_dict.update(seismic_attributes)

    X_3d_flat = np.column_stack([full_cube_dict[f].reshape(n_voxels) for f in selected_features])

    # Build full-well training matrix using the full-field inverted AI at well locations
    X_train_full = seismic_well_df[selected_features].copy()
    for idx_row, row in seismic_well_df.iterrows():
        il_i = int(np.argmin(np.abs(seismic.ilines - int(row["INLINE"]))))
        xl_i = int(np.argmin(np.abs(seismic.xlines - int(row["XLINE"]))))
        t_i = int(np.argmin(np.abs(seismic.twt_ms - float(row["TWT"]))))
        for f_name in selected_features:
            X_train_full.loc[idx_row, f_name] = float(full_cube_dict[f_name][il_i, xl_i, t_i])

    X_tr_raw = X_train_full.to_numpy(dtype=float)
    scl_full = StandardScaler()
    X_tr_scaled = scl_full.fit_transform(X_tr_raw)
    X_3d_scaled = scl_full.transform(X_3d_flat)

    # Ensemble average across Random Forest, XGBoost, and LightGBM for robust 3D property prediction
    por_preds_list = []
    perm_preds_list = []
    fac_probs_list = []

    for m_name, reg_por in _build_regressors(config).items():
        reg_por.fit(X_tr_scaled, y_s2_por)
        por_preds_list.append(reg_por.predict(X_3d_scaled))

    for m_name, reg_perm in _build_regressors(config).items():
        reg_perm.fit(X_tr_scaled, y_s2_perm)
        perm_preds_list.append(reg_perm.predict(X_3d_scaled))

    for m_name, clf_fac in _build_classifiers(config).items():
        clf_fac.fit(X_tr_scaled, y_s2_fac)
        fac_probs_list.append(clf_fac.predict_proba(X_3d_scaled))

    phi_e_3d = np.clip(np.mean(por_preds_list, axis=0), 0.005, 0.45).reshape(n_il, n_xl, n_samp)
    log10_perm_3d = np.clip(np.mean(perm_preds_list, axis=0), -2.5, 3.5).reshape(n_il, n_xl, n_samp)
    perm_md_3d = (10.0 ** log10_perm_3d).reshape(n_il, n_xl, n_samp)

    mean_fac_probs = np.mean(fac_probs_list, axis=0)  # (n_voxels, 4)
    facies_3d = np.argmax(mean_fac_probs, axis=1).reshape(n_il, n_xl, n_samp)
    shoal_prob_3d = mean_fac_probs[:, 3].reshape(n_il, n_xl, n_samp)

    # Compute Stage 2 SHAP values on tree regressor (RandomForest trained on raw unscaled physical units for interpretability)
    rf_s2_shap = _build_regressors(config)["RandomForest"]
    rf_s2_shap.fit(X_tr_raw, y_s2_por)
    explainer_s2 = shap.TreeExplainer(rf_s2_shap)
    shap_vals_s2 = np.array(explainer_s2.shap_values(X_tr_raw), dtype=float)

    logger.info(
        "Completed ML Characterization. Stage 1 Facies Macro-F1 (best=%.3f), Stage 2 Seismic Porosity R2 (best=%.3f)",
        s1_fac_metrics["Macro_F1"].max(),
        pd.DataFrame(s2_por_rows)["R2"].max(),
    )

    return MLCharacterizationResult(
        stage1_facies_metrics=s1_fac_metrics,
        stage1_perm_metrics=s1_perm_metrics,
        stage1_por_metrics=s1_por_metrics,
        stage1_oof_df=s1_oof_df,
        stage1_confusion_matrices=s1_conf_mats,
        selected_seismic_features=selected_features,
        stepwise_selection_history=stepwise_df,
        stage2_por_metrics=pd.DataFrame(s2_por_rows),
        stage2_perm_metrics=pd.DataFrame(s2_perm_rows),
        stage2_facies_metrics=pd.DataFrame(s2_fac_rows),
        stage2_oof_df=s2_oof_df,
        predicted_phi_e_3d=phi_e_3d,
        predicted_log10_perm_3d=log10_perm_3d,
        predicted_perm_md_3d=perm_md_3d,
        predicted_facies_3d=facies_3d,
        predicted_shoal_prob_3d=shoal_prob_3d,
        shap_well_features=shap_well_features,
        shap_well_X=shap_well_X,
        shap_well_values=shap_well_values,
        shap_seismic_features=selected_features,
        shap_seismic_X=X_tr_raw,
        shap_seismic_values=shap_vals_s2,
        lowo_fold_audit=fold_audit,
    )
