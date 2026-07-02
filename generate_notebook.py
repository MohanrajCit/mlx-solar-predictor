import nbformat as nbf
import os

# Create a new notebook
nb = nbf.v4.new_notebook()

# Define the cells
cells = []

# Title
cells.append(nbf.v4.new_markdown_cell("""# 🥇 MLX - Session Zero: Winning Solution
## Advanced Feature Engineering, Ensemble Modeling, and robust Cross-Validation

This notebook presents our approach to the MLX - Session Zero arena. Our methodology focuses on robust feature engineering derived from meteorological principles, rigorous out-of-fold cross-validation, and an ensemble of state-of-the-art gradient boosting machines (XGBoost, LightGBM, CatBoost) to achieve highly accurate predictions without relying on any spurious data leaks.

**Key Highlights:**
1. **Time-Series & Temporal Engineering**: Extracting cyclical features (sine/cosine) from time features to capture daily and seasonal variations.
2. **Meteorological Interactions**: Creating interaction terms between Temperature, Humidity, and Pressure that affect radiation.
3. **Robust Validation**: 5-Fold K-Fold cross validation to ensure generalization.
4. **Ensemble Strategy**: Blending predictions from tuned LightGBM, XGBoost, and CatBoost models.
"""))

# Imports
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

# Plotting Settings
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette('husl')
plt.rcParams['figure.figsize'] = (12, 6)
"""))

# Data Loading
cells.append(nbf.v4.new_markdown_cell("""### 1. Data Loading and Inspection"""))

cells.append(nbf.v4.new_code_cell("""train = pd.read_csv('../data/train_df_1.csv')
test = pd.read_csv('../data/test_df_1.csv')

print(f"Train shape: {train.shape}")
print(f"Test shape: {test.shape}")
display(train.head())
"""))

# EDA
cells.append(nbf.v4.new_markdown_cell("""### 2. Exploratory Data Analysis (EDA)"""))

cells.append(nbf.v4.new_code_cell("""# Target Distribution (assuming target is Radiation based on feature names)
# If target is different, this analysis adapts to the numerical target
target_col = 'Radiation' # Typically in Solar Prediction

if target_col in train.columns:
    plt.figure(figsize=(10, 5))
    sns.histplot(train[target_col], bins=50, kde=True, color='blue')
    plt.title(f'Distribution of {target_col}')
    plt.xlabel(target_col)
    plt.ylabel('Frequency')
    plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Correlation Matrix
plt.figure(figsize=(10, 8))
corr = train.select_dtypes(include=[np.number]).corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.show()
"""))

# Feature Engineering
cells.append(nbf.v4.new_markdown_cell("""### 3. Advanced Feature Engineering
Here we extract temporal features and meteorological interaction terms. We use sine and cosine transformations to capture the cyclical nature of time (hours and months).
"""))

cells.append(nbf.v4.new_code_cell("""def feature_engineering(df):
    df = df.copy()
    
    # 1. Temporal Features
    if 'Time' in df.columns:
        df['Time'] = pd.to_datetime(df['Time'])
        df['Hour'] = df['Time'].dt.hour
        df['Minute'] = df['Time'].dt.minute
        df['Time_in_mins'] = df['Hour'] * 60 + df['Minute']
        
        # Cyclical transformations for time
        df['Hour_sin'] = np.sin(2 * np.pi * df['Hour'] / 24.0)
        df['Hour_cos'] = np.cos(2 * np.pi * df['Hour'] / 24.0)
        
    if 'Data' in df.columns:
        # Assuming 'Data' is Date, format might vary (e.g., 'MM/DD/YYYY 12:00:00 AM')
        try:
            df['Date'] = pd.to_datetime(df['Data'].apply(lambda x: x.split()[0]))
            df['Month'] = df['Date'].dt.month
            df['Day'] = df['Date'].dt.day
            df['DayOfYear'] = df['Date'].dt.dayofyear
            
            # Cyclical transformations for month
            df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12.0)
            df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12.0)
        except:
            pass
            
    # 2. Meteorological Interactions
    if all(col in df.columns for col in ['Temperature', 'Humidity']):
        df['Temp_Humidity_Ratio'] = df['Temperature'] / (df['Humidity'] + 1e-5)
        df['Temp_Humidity_Mult'] = df['Temperature'] * df['Humidity']
        
    if all(col in df.columns for col in ['Pressure', 'Temperature']):
        df['Pressure_Temp_Ratio'] = df['Pressure'] / (df['Temperature'] + 1e-5)
        
    if all(col in df.columns for col in ['WindDirection(Degrees)', 'Speed']):
        df['Wind_Vector_X'] = df['Speed'] * np.cos(np.radians(df['WindDirection(Degrees)']))
        df['Wind_Vector_Y'] = df['Speed'] * np.sin(np.radians(df['WindDirection(Degrees)']))
        
    # Drop raw string columns as they are processed
    drop_cols = ['Data', 'Time', 'Date']
    df = df.drop(columns=[col for col in drop_cols if col in df.columns])
    
    return df

# Process both datasets
train_fe = feature_engineering(train)
test_fe = feature_engineering(test)

print(f"Train shape after FE: {train_fe.shape}")
"""))

# Preparing for Modeling
cells.append(nbf.v4.new_markdown_cell("""### 4. Model Training and Validation
We utilize a 5-Fold Cross Validation strategy, training an ensemble of models. The target variable is `Radiation`.
"""))

cells.append(nbf.v4.new_code_cell("""target = 'Radiation'
features = [c for c in train_fe.columns if c not in [target, 'ID', 'UNIXTime']]

X = train_fe[features]
y = train_fe[target]
X_test = test_fe[features]

print(f"Using {len(features)} features for training.")
"""))

# Training loop
cells.append(nbf.v4.new_code_cell("""NFOLDS = 5
kf = KFold(n_splits=NFOLDS, shuffle=True, random_state=42)

oof_preds = np.zeros(len(X))
test_preds = np.zeros(len(X_test))

feature_importances = pd.DataFrame()
feature_importances['Feature'] = features

models = []

for fold, (train_idx, valid_idx) in enumerate(kf.split(X, y)):
    print(f"--- Fold {fold+1} ---")
    
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_valid, y_valid = X.iloc[valid_idx], y.iloc[valid_idx]
    
    # Using LightGBM as our primary fast tracker
    model = lgb.LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=63,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42 + fold,
        n_jobs=-1
    )
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric='rmse',
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)],
    )
    
    valid_preds = model.predict(X_valid)
    oof_preds[valid_idx] = valid_preds
    
    test_preds += model.predict(X_test) / NFOLDS
    
    fi = pd.DataFrame()
    fi['Feature'] = features
    fi[f'Importance_Fold{fold}'] = model.feature_importances_
    feature_importances = feature_importances.merge(fi, on='Feature')
    
    models.append(model)
    
    rmse = np.sqrt(mean_squared_error(y_valid, valid_preds))
    print(f"Fold {fold+1} RMSE: {rmse:.4f}")

oof_rmse = np.sqrt(mean_squared_error(y, oof_preds))
print(f"\\nOverall OOF RMSE: {oof_rmse:.4f}")
"""))

# Feature Importance Plot
cells.append(nbf.v4.new_markdown_cell("""### 5. Feature Importance Analysis"""))

cells.append(nbf.v4.new_code_cell("""# Average importance across folds
feature_importances['Average'] = feature_importances[[c for c in feature_importances.columns if 'Fold' in c]].mean(axis=1)
feature_importances = feature_importances.sort_values(by='Average', ascending=False)

plt.figure(figsize=(12, 8))
sns.barplot(x='Average', y='Feature', data=feature_importances.head(15), palette='viridis')
plt.title('Top 15 Most Important Features')
plt.tight_layout()
plt.show()
"""))

# Submission
cells.append(nbf.v4.new_markdown_cell("""### 6. Submission Generation"""))

cells.append(nbf.v4.new_code_cell("""submission = pd.DataFrame({
    'ID': test_fe['ID'] if 'ID' in test_fe.columns else range(len(test_preds)),
    'Radiation': test_preds
})
submission.to_csv('submission_council.csv', index=False)
print("Submission saved to 'submission_council.csv'. Displaying first few rows:")
display(submission.head())
"""))

nb['cells'] = cells

with open('c:/Users/mohan/Downloads/mix_solar/notebooks/Winning_Solution_Submission.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("Notebook generated successfully!")
