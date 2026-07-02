"""
train_lightgbm.py — LightGBM training with K-Fold CV, OOF predictions,
                      and feature importance tracking.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import KFold, TimeSeriesSplit
import lightgbm as lgb

from src.config import (
    LIGHTGBM_PARAMS, N_FOLDS, RANDOM_SEED, TARGET_COL,
    MODEL_DIR, DROP_COLS, USE_LOG1P_TARGET,
)
from src.preprocess import preprocess
from src.feature_engineering import engineer_features, get_feature_columns
from src.utils import rmse, set_seed, log_experiment, print_fold_summary, print_feature_importance


def train_lightgbm(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    params: dict | None = None,
    n_folds: int = N_FOLDS,
    use_time_split: bool = False,
    use_log1p: bool = USE_LOG1P_TARGET,
    save_models: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """
    Train LightGBM with K-Fold CV.

    Returns
    -------
    oof_preds  : np.ndarray — out-of-fold predictions on train
    test_preds : np.ndarray — averaged predictions on test
    fold_scores: list[float] — per-fold RMSE values
    """
    set_seed()
    params = params or LIGHTGBM_PARAMS.copy()

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET_COL].values.copy()
    X_test = test_df[feature_cols].values

    # Optional target transform
    if use_log1p:
        # Clip negative targets to 0 (sensor noise) before log1p
        y_train = np.clip(y_train, 0.0, None)
        y_train = np.log1p(y_train)
        print("[LGBM] Using log1p transform (clipped < 0 to 0)")
    else:
        shift = 0

    oof_preds = np.zeros(len(X_train))
    test_preds = np.zeros(len(X_test))
    fold_scores = []
    importances = np.zeros(len(feature_cols))

    # Choose CV strategy
    if use_time_split:
        cv = TimeSeriesSplit(n_splits=n_folds)
        print(f"[LGBM] Using TimeSeriesSplit ({n_folds} folds)")
    else:
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
        print(f"[LGBM] Using KFold ({n_folds} folds)")

    model_dir = Path(MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)

    # Extract early stopping params
    n_estimators = params.pop("n_estimators", 3000)
    early_stopping = 200

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        print(f"\n{'-' * 40} Fold {fold_idx + 1}/{n_folds} {'-' * 40}")

        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            **params,
        )
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(stopping_rounds=early_stopping),
                lgb.log_evaluation(period=100),
            ],
        )

        val_pred = model.predict(X_val)
        test_fold_pred = model.predict(X_test)

        # Inverse transform if needed
        if use_log1p:
            val_pred_orig = np.expm1(val_pred)
            y_val_orig = np.expm1(y_val)
            test_fold_pred_orig = np.expm1(test_fold_pred)
        else:
            val_pred_orig = val_pred
            y_val_orig = y_val
            test_fold_pred_orig = test_fold_pred

        fold_rmse = rmse(y_val_orig, val_pred_orig)
        fold_scores.append(fold_rmse)

        oof_preds[val_idx] = val_pred_orig
        test_preds += test_fold_pred_orig / n_folds

        importances += model.feature_importances_ / n_folds

        if save_models:
            joblib.dump(model, model_dir / f"lgbm_fold{fold_idx}.pkl")

    print_fold_summary(fold_scores)
    print_feature_importance(feature_cols, importances)

    return oof_preds, test_preds, fold_scores


def main():
    """Standalone execution: preprocess → engineer → train → log."""
    train_df, test_df = preprocess()
    train_df = engineer_features(train_df)
    test_df = engineer_features(test_df)
    feature_cols = get_feature_columns(train_df, DROP_COLS)

    oof, test_preds, scores = train_lightgbm(train_df, test_df, feature_cols)

    cv_rmse = np.mean(scores)
    log_experiment(
        model_name="lightgbm_baseline",
        features_used=f"{len(feature_cols)} features",
        cv_rmse=cv_rmse,
        notes="LightGBM baseline with full feature set",
    )

    # Save OOF and test predictions for ensembling
    np.save(MODEL_DIR / "lgbm_oof.npy", oof)
    np.save(MODEL_DIR / "lgbm_test.npy", test_preds)
    print(f"[LGBM] CV RMSE: {cv_rmse:.6f}")


if __name__ == "__main__":
    main()
