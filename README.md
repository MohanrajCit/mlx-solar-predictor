<div align="center">

# ☀️ MLX Solar Radiation Prediction
**Professional-grade, modular Machine Learning pipeline for predicting solar radiation from environmental sensor data.**

[![Python](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Latest-yellow.svg)](https://catboost.ai/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Latest-blue.svg)](https://lightgbm.readthedocs.io/en/latest/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Latest-orange.svg)](https://xgboost.readthedocs.io/en/latest/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

</div>

---

## 📖 Table of Contents
- [About The Project](#-about-the-project)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
- [System Architecture](#-system-architecture)
- [Feature Engineering](#-feature-engineering)
- [Training & Evaluation](#-training--evaluation)
- [Configuration](#-configuration)
- [Experiment Tracking](#-experiment-tracking)
- [License](#-license)
- [Contact](#-contact)

---

## 🎯 About The Project

This repository contains a robust, competition-ready Machine Learning pipeline developed for the **MLX Solar Radiation Prediction Challenge**. The project implements an advanced ensemble of Gradient Boosting Decision Trees (GBDTs) - specifically **CatBoost, LightGBM, and XGBoost** - optimized to predict solar radiation metrics accurately based on meteorological and temporal data.

### 🌍 The Problem It Solves
Solar radiation prediction is critical for optimizing solar power grid operations, managing renewable energy distribution, and forecasting energy yields. Unpredictable weather and atmospheric conditions lead to grid instability and economic inefficiencies. By precisely forecasting solar irradiance, energy providers can dynamically balance load, reduce reliance on backup fossil fuels, and maximize the economic viability of solar farms.

### 💡 What We Have Done Uniquely
While standard ML approaches rely heavily on throwing raw sensor data into black-box models, our solution distinguishes itself through:
- **Physics-Informed Feature Engineering**: Instead of relying solely on raw data, we inject astronomical domain knowledge by analytically calculating daylight duration, distance from solar noon, and proxy solar elevation.

- **Algorithmic Ensemble Optimization**: Rather than manual trial-and-error, our pipeline uses `scipy.optimize` to mathematically discover the global optimal weighting of our CatBoost, LightGBM, and XGBoost models based on Out-Of-Fold (OOF) predictions.
- **Dynamic Notebook Compilation**: The project features a unique programmatic generation tool (`generate_notebook.py`) that compiles our heavily modularized Python codebase back into standalone, Kaggle-friendly Jupyter notebooks, eliminating the copy-paste errors typical in competitive data science workflows.


---

## 🏗️ Project Structure

```text
mix_solar/
│
├── data/                       # Raw and processed datasets
│   ├── train_df_1.csv          # Training data (20,005 rows)
│   └── test_df_1.csv           # Test data (3,335 rows)
│
├── notebooks/                  # Exploratory Data Analysis (EDA) & Prototyping
│   ├── generate_notebook.py    # Auto-generates baseline notebooks
│   ├── generate_winning_notebook.py
│   └── generate_grandmaster_notebook.py
│
├── src/                        # Core source code
│   ├── config.py               # Centralized configuration (hyperparameters, paths)
│   ├── utils.py                # Helper functions (RMSE, logging, submissions)
│   ├── preprocess.py           # Data loading, cleaning, and imputation
│   ├── feature_engineering.py  # Domain-specific feature generation
│   ├── train_catboost.py       # CatBoost training script
│   ├── train_lightgbm.py       # LightGBM training script
│   ├── train_xgboost.py        # XGBoost training script
│   ├── ensemble.py             # Blending & weight optimization
│   └── inference.py            # End-to-end execution pipeline
│
├── experiments/                # Experiment tracking logs
│   └── experiment_log.csv      
│
├── models/                     # Serialized model artifacts & OOF predictions
├── submissions/                # Final Kaggle-ready CSV submissions
├── .gitignore                  # Git ignore rules
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

---

## 🚀 Getting Started

Follow these instructions to set up the project locally and reproduce the pipeline.

### Prerequisites
- Python 3.8 or higher
- Pip package manager

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/mix_solar.git
   cd mix_solar
   ```

2. **Set up a virtual environment (Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

---

## ⚙️ System Architecture

```mermaid
graph TD
    A["Raw Data (Train/Test)"] --> B["Preprocess & Clean"]
    B --> C["Physics-Informed Feature Engineering"]
    C --> D{"Model Training"}
    D -->|"K-Fold CV"| E["CatBoost"]
    D -->|"K-Fold CV"| F["LightGBM"]
    D -->|"K-Fold CV"| G["XGBoost"]
    E --> H("OOF Predictions")
    F --> H
    G --> H
    H --> I["Scipy Optimize Weights"]
    I --> J("Ensemble Blending")
    J --> K["Final Submission CSV"]
```

### 1. End-to-End Execution
To run the entire pipeline automatically through all stages shown above:
```bash
python -m src.inference
```

### 2. Individual Model Training
You can train models individually for targeted experimentation:
```bash
python -m src.train_catboost
python -m src.train_lightgbm
python -m src.train_xgboost
```

### 3. Ensembling
Once individual models are trained and Out-Of-Fold (OOF) predictions are saved, you can run the ensembling script to find the optimal blending weights:
```bash
python -m src.ensemble
```

---

## 🔬 Feature Engineering

The pipeline extracts maximum predictive power through advanced feature engineering:

| Category | Features | Description |
|----------|----------|-------------|
| **Temporal** | `hour`, `minute`, `weekday`, `month`, `dayofyear` | Base calendar & time attributes |
| **Cyclical** | `hour_sin/cos`, `wind_sin/cos`, `month_sin/cos`, `doy_sin/cos` | Trigonometric encoding for periodic features |
| **Solar Physics** | `daylight_duration`, `distance_from_noon`, `is_daytime` | Domain-informed solar heuristics |
| **Interactions** | `temp_humidity`, `temp_pressure`, `solar_temp` | Non-linear cross-term interactions |
| **Boundary/Flags** | `wind_calm`, `humidity_high`, `temp_squared` | Threshold-based categorical indicators |

---

## 📊 Training & Evaluation

- **Validation Strategy:** 5-fold Stratified/K-Fold Cross-Validation (configurable in `config.py`).
- **Metric:** Root Mean Squared Error (RMSE).

- **Ensemble Strategy:** Scipy Optimize is utilized to find the optimal convex combination of model weights that minimizes the OOF RMSE.

---

## 🛠️ Configuration

All project hyperparameters, paths, and behaviors are centralized in `src/config.py`. Adjust this file to modify model architectures without touching the core code.

```python
# Example from config.py
CATBOOST_PARAMS = {
    'iterations': 1500,
    'learning_rate': 0.03,
    'depth': 6,
    'eval_metric': 'RMSE'
}

ENSEMBLE_WEIGHTS = [0.4, 0.3, 0.3]  # Default Fallback Weights
USE_LOG1P_TARGET = False            # Target Transformation Flag
```

---

## 📝 Experiment Tracking

To maintain a scientific approach to modeling, every execution is automatically logged to `experiments/experiment_log.csv`. 

| timestamp | model_name | features_used | cv_rmse | lb_score | notes |
|-----------|-----------|---------------|---------|----------|-------|
| 2026-07-02 | catboost_v1 | 42 | 12.345 | 12.110 | Baseline with cyclical features |

---

## 📜 License

This project is licensed under the MIT License - see the LICENSE file for details. *(Note: Code usage must comply with Kaggle competition rules if applicable).*

## 📬 Contact

For questions or collaboration, please open an issue or submit a pull request.
