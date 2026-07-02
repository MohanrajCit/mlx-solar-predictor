"""
utils.py — Shared utilities for the MLX Solar Radiation pipeline.

Includes:
  • RMSE calculation
  • Experiment logging to CSV
  • Random seed setting
  • Feature importance summary
  • Submission file writer
"""

import os
import csv
import random
import datetime
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import mean_squared_error

from src.config import EXPERIMENT_LOG, SUBMISSION_DIR, RANDOM_SEED, ID_COL


# ----------------------------------------------
# Metrics
# ----------------------------------------------
def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return np.sqrt(mean_squared_error(y_true, y_pred))


# ----------------------------------------------
# Reproducibility
# ----------------------------------------------
def set_seed(seed: int = RANDOM_SEED) -> None:
    """Set random seed across Python, NumPy for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# ----------------------------------------------
# Experiment tracking
# ----------------------------------------------
def log_experiment(
    model_name: str,
    features_used: str,
    cv_rmse: float,
    lb_score: float | None = None,
    notes: str = "",
) -> None:
    """
    Append one row to experiments/experiment_log.csv.

    Parameters
    ----------
    model_name   : e.g. "catboost_v1"
    features_used: brief description or count
    cv_rmse      : cross-validated RMSE
    lb_score     : leaderboard score (fill in after submission)
    notes        : free-text notes
    """
    log_path = Path(EXPERIMENT_LOG)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists()

    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp", "model_name", "features_used",
                "cv_rmse", "lb_score", "notes",
            ])
        writer.writerow([
            datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            model_name,
            features_used,
            f"{cv_rmse:.6f}",
            lb_score if lb_score is not None else "",
            notes,
        ])
    print(f"[LOG] Experiment logged -> {log_path}")


# ----------------------------------------------
# Feature importance
# ----------------------------------------------
def print_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    top_n: int = 25,
) -> pd.DataFrame:
    """
    Print and return a sorted feature importance DataFrame.
    """
    fi = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    print(f"\n{'-' * 50}")
    print(f"  Top-{top_n} Feature Importances")
    print(f"{'-' * 50}")
    for i, row in fi.head(top_n).iterrows():
        bar = "#" * int(row["importance"] / fi["importance"].max() * 30)
        print(f"  {row['feature']:30s} {row['importance']:10.1f}  {bar}")
    print()
    return fi


# ----------------------------------------------
# Submission writer
# ----------------------------------------------
def save_submission(
    test_ids: np.ndarray,
    predictions: np.ndarray,
    filename: str = "submission.csv",
) -> Path:
    """
    Write Kaggle-ready submission CSV.

    Format: ID, Radiation
    """
    sub_dir = Path(SUBMISSION_DIR)
    sub_dir.mkdir(parents=True, exist_ok=True)
    filepath = sub_dir / filename

    sub = pd.DataFrame({
        ID_COL: test_ids.astype(int),
        "Target": predictions,
    })
    sub.to_csv(filepath, index=False)
    print(f"[SUBMIT] Saved -> {filepath}  ({len(sub)} rows)")
    return filepath


# ----------------------------------------------
# Fold RMSE summary
# ----------------------------------------------
def print_fold_summary(fold_scores: list[float]) -> None:
    """Pretty-print per-fold RMSE and overall statistics."""
    print(f"\n{'=' * 50}")
    print(f"  Fold RMSE Summary")
    print(f"{'=' * 50}")
    for i, score in enumerate(fold_scores):
        print(f"  Fold {i + 1}: {score:.6f}")
    print(f"{'-' * 50}")
    print(f"  Mean : {np.mean(fold_scores):.6f}")
    print(f"  Std  : {np.std(fold_scores):.6f}")
    print(f"{'=' * 50}\n")
