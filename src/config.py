"""
config.py — Central configuration for the MLX Solar Radiation pipeline.

All paths, hyperparameters, feature lists, and experiment settings
live here so nothing is hard-coded elsewhere in the project.
"""

import os
from pathlib import Path

# ----------------------------------------------
# Paths
# ----------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
SUBMISSION_DIR = PROJECT_ROOT / "submissions"
EXPERIMENT_DIR = PROJECT_ROOT / "experiments"

TRAIN_CSV = DATA_DIR / "train_df_1.csv"
TEST_CSV = DATA_DIR / "test_df_1.csv"
EXPERIMENT_LOG = EXPERIMENT_DIR / "experiment_log.csv"

# ----------------------------------------------
# Reproducibility
# ----------------------------------------------
RANDOM_SEED = 42

# ----------------------------------------------
# Target column
# ----------------------------------------------
TARGET_COL = "Radiation"
ID_COL = "ID"

# ----------------------------------------------
# Cross-validation
# ----------------------------------------------
N_FOLDS = 5

# ----------------------------------------------
# Feature groups (populated after feature engineering)
# ----------------------------------------------
# These are the columns the models will train on.
# Updated dynamically in the training scripts, but
# you can override them here for quick experiments.
DROP_COLS = [ID_COL, TARGET_COL, "UNIXTime", "Data", "Time",
             "TimeSunRise", "TimeSunSet"]

# ----------------------------------------------
# CatBoost defaults
# ----------------------------------------------
CATBOOST_PARAMS = {
    "iterations": 3000,
    "learning_rate": 0.05,
    "depth": 8,
    "l2_leaf_reg": 5,
    "random_seed": RANDOM_SEED,
    "verbose": 100,
    "early_stopping_rounds": 200,
    "loss_function": "RMSE",
    "eval_metric": "RMSE",
    "task_type": "CPU",       # switch to "GPU" if available
}

# ----------------------------------------------
# LightGBM defaults
# ----------------------------------------------
LIGHTGBM_PARAMS = {
    "objective": "regression",
    "metric": "rmse",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "max_depth": 8,
    "min_child_samples": 20,
    "reg_alpha": 0.1,
    "reg_lambda": 5.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "n_estimators": 3000,
    "random_state": RANDOM_SEED,
    "verbosity": -1,
    "n_jobs": -1,
}

# ----------------------------------------------
# XGBoost defaults
# ----------------------------------------------
XGBOOST_PARAMS = {
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "learning_rate": 0.05,
    "max_depth": 8,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 5.0,
    "n_estimators": 3000,
    "random_state": RANDOM_SEED,
    "tree_method": "hist",
    "verbosity": 0,
    "n_jobs": -1,
}

# ----------------------------------------------
# Ensemble weights  (CatBoost, LightGBM, XGBoost)
# ----------------------------------------------
ENSEMBLE_WEIGHTS = [0.35, 0.35, 0.30]

# ----------------------------------------------
# Target transformation
# ----------------------------------------------
USE_LOG1P_TARGET = False  # set True to test log1p transform
