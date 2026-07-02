"""
ensemble.py — Ensemble methods for combining model predictions.

Supports:
  1. Weighted averaging (configurable weights)
  2. OOF-based weight optimization (minimize RMSE on OOF predictions)
  3. Simple averaging (equal weights)
"""

import numpy as np
from scipy.optimize import minimize

from src.config import ENSEMBLE_WEIGHTS, TARGET_COL, MODEL_DIR
from src.utils import rmse


# ----------------------------------------------
# Weighted average ensemble
# ----------------------------------------------
def weighted_average(
    predictions: list[np.ndarray],
    weights: list[float] | None = None,
) -> np.ndarray:
    """
    Blend predictions using weighted averaging.

    Parameters
    ----------
    predictions : list of np.ndarray — one per model
    weights     : list of float — must sum to 1.0 (auto-normalized if not)

    Returns
    -------
    np.ndarray — blended predictions
    """
    if weights is None:
        weights = ENSEMBLE_WEIGHTS

    # Normalize weights
    weights = np.array(weights, dtype=np.float64)
    weights /= weights.sum()

    assert len(predictions) == len(weights), \
        f"Got {len(predictions)} predictions but {len(weights)} weights"

    blended = np.zeros_like(predictions[0], dtype=np.float64)
    for pred, w in zip(predictions, weights):
        blended += pred * w

    return blended


# ----------------------------------------------
# Simple average ensemble
# ----------------------------------------------
def simple_average(predictions: list[np.ndarray]) -> np.ndarray:
    """Equal-weight average of all model predictions."""
    weights = [1.0 / len(predictions)] * len(predictions)
    return weighted_average(predictions, weights)


# ----------------------------------------------
# OOF-based weight optimization
# ----------------------------------------------
def optimize_weights(
    oof_predictions: list[np.ndarray],
    y_true: np.ndarray,
    verbose: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Find optimal blend weights by minimizing RMSE on OOF predictions.

    Uses scipy.optimize.minimize with constraints:
      - weights sum to 1
      - each weight ∈ [0, 1]

    Parameters
    ----------
    oof_predictions : list of np.ndarray — OOF predictions from each model
    y_true          : np.ndarray — actual target values

    Returns
    -------
    optimal_weights : np.ndarray
    best_rmse       : float
    """
    n_models = len(oof_predictions)
    oof_stack = np.column_stack(oof_predictions)

    def _objective(w):
        blended = oof_stack @ w
        return rmse(y_true, blended)

    # Initial guess: equal weights
    x0 = np.ones(n_models) / n_models

    # Constraints: weights sum to 1
    constraints = {"type": "eq", "fun": lambda w: w.sum() - 1.0}

    # Bounds: each weight between 0 and 1
    bounds = [(0.0, 1.0)] * n_models

    result = minimize(
        _objective, x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    optimal_weights = result.x
    best_rmse = result.fun

    if verbose:
        print(f"\n{'=' * 50}")
        print(f"  OOF Weight Optimization Results")
        print(f"{'=' * 50}")
        model_names = ["CatBoost", "LightGBM", "XGBoost"]
        for i, (name, w) in enumerate(zip(model_names[:n_models], optimal_weights)):
            print(f"  {name:15s}: {w:.4f}")
        print(f"{'-' * 50}")
        print(f"  Optimized RMSE : {best_rmse:.6f}")
        print(f"{'=' * 50}\n")

    return optimal_weights, best_rmse


# ----------------------------------------------
# Full ensemble pipeline
# ----------------------------------------------
def ensemble_from_saved(
    y_true: np.ndarray | None = None,
    optimize: bool = True,
    model_dir=None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Load saved OOF/test predictions and create ensemble.

    Looks for:
      models/catboost_oof.npy, models/lgbm_oof.npy, models/xgb_oof.npy
      models/catboost_test.npy, models/lgbm_test.npy, models/xgb_test.npy

    Returns
    -------
    test_ensemble  : np.ndarray — ensembled test predictions
    optimal_weights: np.ndarray or None
    """
    from pathlib import Path
    model_dir = Path(model_dir or MODEL_DIR)

    # Load predictions
    oof_preds = []
    test_preds = []
    names = []

    for name, oof_file, test_file in [
        ("CatBoost", "catboost_oof.npy", "catboost_test.npy"),
        ("LightGBM", "lgbm_oof.npy", "lgbm_test.npy"),
        ("XGBoost", "xgb_oof.npy", "xgb_test.npy"),
    ]:
        oof_path = model_dir / oof_file
        test_path = model_dir / test_file
        if oof_path.exists() and test_path.exists():
            oof_preds.append(np.load(oof_path))
            test_preds.append(np.load(test_path))
            names.append(name)
            print(f"[ENSEMBLE] Loaded {name}")
        else:
            print(f"[ENSEMBLE] Skipping {name} (files not found)")

    if len(oof_preds) == 0:
        raise FileNotFoundError("No model predictions found. Train models first.")

    # Individual model OOF scores
    if y_true is not None:
        print(f"\n{'-' * 50}")
        print(f"  Individual Model OOF RMSE")
        print(f"{'-' * 50}")
        for name, oof in zip(names, oof_preds):
            score = rmse(y_true, oof)
            print(f"  {name:15s}: {score:.6f}")
        print()

    # Optimize weights or use defaults
    if optimize and y_true is not None:
        weights, _ = optimize_weights(oof_preds, y_true)
    else:
        n = len(test_preds)
        weights = np.array(ENSEMBLE_WEIGHTS[:n])
        weights /= weights.sum()
        print(f"[ENSEMBLE] Using default weights: {weights}")

    # Blend test predictions
    test_ensemble = weighted_average(test_preds, weights.tolist())

    # Report ensemble OOF RMSE
    if y_true is not None:
        oof_ensemble = weighted_average(oof_preds, weights.tolist())
        ens_rmse = rmse(y_true, oof_ensemble)
        print(f"[ENSEMBLE] Final ensemble OOF RMSE: {ens_rmse:.6f}")

    return test_ensemble, weights


if __name__ == "__main__":
    from src.preprocess import preprocess
    from src.feature_engineering import engineer_features

    train_df, _ = preprocess()
    train_df = engineer_features(train_df)
    y_true = train_df[TARGET_COL].values

    test_ensemble, weights = ensemble_from_saved(y_true=y_true, optimize=True)
    print(f"\nEnsemble test predictions shape: {test_ensemble.shape}")
