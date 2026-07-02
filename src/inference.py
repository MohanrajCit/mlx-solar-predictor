"""
inference.py — End-to-end inference pipeline.

Usage:
  1. Standalone: python -m src.inference
     → Trains all 3 models, ensembles, writes submission.csv

  2. As module: import and call run_full_pipeline()
"""

import numpy as np
import pandas as pd
from pathlib import Path

from src.config import (
    TARGET_COL, ID_COL, MODEL_DIR, DROP_COLS,
    ENSEMBLE_WEIGHTS, USE_LOG1P_TARGET,
)
from src.preprocess import preprocess
from src.feature_engineering import engineer_features, get_feature_columns
from src.train_catboost import train_catboost
from src.train_lightgbm import train_lightgbm
from src.train_xgboost import train_xgboost
from src.ensemble import weighted_average, optimize_weights
from src.utils import (
    rmse, set_seed, save_submission, log_experiment,
    print_fold_summary,
)


def run_full_pipeline(
    optimize_ensemble: bool = True,
    submission_filename: str = "submission.csv",
) -> dict:
    """
    Full pipeline: preprocess → feature engineering → train 3 models
    → ensemble → save submission.

    Returns
    -------
    dict with keys: cv_scores, ensemble_rmse, weights, submission_path
    """
    set_seed()

    # -- Step 1: Preprocess --
    print("=" * 60)
    print("  STEP 1: PREPROCESSING")
    print("=" * 60)
    train_df, test_df = preprocess()

    # -- Step 2: Feature engineering --
    print("\n" + "=" * 60)
    print("  STEP 2: FEATURE ENGINEERING")
    print("=" * 60)
    train_df = engineer_features(train_df)
    test_df = engineer_features(test_df)
    feature_cols = get_feature_columns(train_df, DROP_COLS)

    y_train = train_df[TARGET_COL].values
    test_ids = test_df[ID_COL].values

    # -- Step 3: Train models --
    print("\n" + "=" * 60)
    print("  STEP 3A: CATBOOST TRAINING")
    print("=" * 60)
    cb_oof, cb_test, cb_scores = train_catboost(
        train_df, test_df, feature_cols
    )

    print("\n" + "=" * 60)
    print("  STEP 3B: LIGHTGBM TRAINING")
    print("=" * 60)
    lgb_oof, lgb_test, lgb_scores = train_lightgbm(
        train_df, test_df, feature_cols
    )

    print("\n" + "=" * 60)
    print("  STEP 3C: XGBOOST TRAINING")
    print("=" * 60)
    xgb_oof, xgb_test, xgb_scores = train_xgboost(
        train_df, test_df, feature_cols
    )

    # Save individual predictions for later use
    model_dir = Path(MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    np.save(model_dir / "catboost_oof.npy", cb_oof)
    np.save(model_dir / "catboost_test.npy", cb_test)
    np.save(model_dir / "lgbm_oof.npy", lgb_oof)
    np.save(model_dir / "lgbm_test.npy", lgb_test)
    np.save(model_dir / "xgb_oof.npy", xgb_oof)
    np.save(model_dir / "xgb_test.npy", xgb_test)

    # -- Step 4: Ensemble --
    print("\n" + "=" * 60)
    print("  STEP 4: ENSEMBLE")
    print("=" * 60)

    oof_list = [cb_oof, lgb_oof, xgb_oof]
    test_list = [cb_test, lgb_test, xgb_test]

    # Individual OOF scores
    print("\nIndividual model OOF RMSE:")
    print(f"  CatBoost : {rmse(y_train, cb_oof):.6f}")
    print(f"  LightGBM : {rmse(y_train, lgb_oof):.6f}")
    print(f"  XGBoost  : {rmse(y_train, xgb_oof):.6f}")

    if optimize_ensemble:
        weights, oof_rmse = optimize_weights(oof_list, y_train)
        oof_ensemble = weighted_average(oof_list, weights.tolist())
    else:
        weights = np.array(ENSEMBLE_WEIGHTS)
        weights /= weights.sum()
        oof_ensemble = weighted_average(oof_list, weights.tolist())

    # Final blended test predictions
    test_ensemble = weighted_average(test_list, weights.tolist())

    # Nighttime hard-clipping (radiation is near 0 at night)
    train_night_mask = train_df["is_daytime"] == 0
    test_night_mask = test_df["is_daytime"] == 0
    
    oof_ensemble[train_night_mask] = 0.0
    test_ensemble[test_night_mask] = 0.0
    
    oof_rmse = rmse(y_train, oof_ensemble)
    
    print(f"\nEnsemble OOF RMSE (post-clipping): {oof_rmse:.6f}")

    # -- Step 5: Save submission --
    print("\n" + "=" * 60)
    print("  STEP 5: SAVE SUBMISSION")
    print("=" * 60)
    sub_path = save_submission(test_ids, test_ensemble, submission_filename)

    # -- Step 6: Log experiment --
    log_experiment(
        model_name="ensemble_cb_lgb_xgb",
        features_used=f"{len(feature_cols)} features",
        cv_rmse=oof_rmse,
        notes=f"Weights: CB={weights[0]:.3f}, LGB={weights[1]:.3f}, XGB={weights[2]:.3f}",
    )

    return {
        "cv_scores": {
            "catboost": np.mean(cb_scores),
            "lightgbm": np.mean(lgb_scores),
            "xgboost": np.mean(xgb_scores),
        },
        "ensemble_rmse": oof_rmse,
        "weights": weights,
        "submission_path": sub_path,
    }


if __name__ == "__main__":
    results = run_full_pipeline()
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  CatBoost CV  : {results['cv_scores']['catboost']:.6f}")
    print(f"  LightGBM CV  : {results['cv_scores']['lightgbm']:.6f}")
    print(f"  XGBoost CV   : {results['cv_scores']['xgboost']:.6f}")
    print(f"  Ensemble RMSE: {results['ensemble_rmse']:.6f}")
    print(f"  Submission   : {results['submission_path']}")
    print("=" * 60)
