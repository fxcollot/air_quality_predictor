"""
Configuration for Air Quality ML Pipeline.

This module contains all configuration constants used throughout
the pipeline. Students don't need to modify this file.
"""

from pathlib import Path
import numpy as np

# =============================================================================
# PROJECT PATHS
# =============================================================================

# Base project directory (automatically detected)
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_PATH = PROJECT_ROOT / "data"

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

# File names
TRAIN_FILE = "train.csv"
TEST_FILE = "test.csv"

# Column names
ID_COL = "id"
TARGET_COL = "pm2_5"
DATE_COL = "date"
CITY_COL = "city"
COUNTRY_COL = "country"
LATITUDE_COL = "site_latitude"
LONGITUDE_COL = "site_longitude"

# =============================================================================
# PREPROCESSING CONFIGURATION
# =============================================================================

# Missing data threshold (drop columns with more than X% missing)
MISSING_THRESHOLD = 0.7

# Cross-validation splits
N_SPLITS = 4

# =============================================================================
# FEATURE ENGINEERING CONFIGURATION
# =============================================================================

# Temporal features to extract
TEMPORAL_FEATURES = ["year", "month", "day", "quarter", "week", "dayofweek"]

# Number of features to select
N_FEATURES_SELECTKBEST = 15
N_FEATURES_RFE = 15

# =============================================================================
# MODEL CONFIGURATION
# =============================================================================

# Available model types
MODEL_TYPES = ['linear', 'ridge', 'lasso', 'elasticnet', 'rf', 'gb', 'dt', 'xgboost', 'lightgbm', 'svr', 'knn']

# Default hyperparameter grids for optimization
DEFAULT_PARAM_GRIDS = {
    # --- Linear Models ---
    'linear': {
        'fit_intercept': [True, False],
        'positive': [False, True] # 'True' forces positive coefficients (good for physical quantities like pm2_5)
    },
    'ridge': {
        'alpha': [0.01, 0.1, 1.0, 10.0, 100.0],
        'solver': ['auto', 'svd', 'cholesky']
    },
    'lasso': {
        'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
        'selection': ['cyclic', 'random']
    },
    'elasticnet': {
        'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
        'l1_ratio': [0.1, 0.5, 0.7, 0.9] # Mix between Lasso (1) and Ridge (0)
    },

    # --- Tree-Based Ensembles ---
    'rf': { # Matches 'rf' or 'random_forest' keys
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2']
    },
    'gb': { # Matches 'gb' or 'gradient_boosting' keys
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 4, 5],
        'subsample': [0.8, 1.0], # Fraction of samples used for fitting trees
        'min_samples_split': [2, 5]
    },
    'dt': {
        'max_depth': [None, 5, 10, 20],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 5, 10],
        'criterion': ['squared_error', 'friedman_mse']
    },

    # --- Advanced Gradient Boosting ---
    'xgboost': {
        'n_estimators': [100, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1],
        'max_depth': [3, 5, 7],
        'colsample_bytree': [0.7, 0.8, 1.0], # Features subsample ratio
        'subsample': [0.7, 0.8, 1.0],        # Rows subsample ratio
        'reg_alpha': [0, 0.1, 1],            # L1 regularization
        'reg_lambda': [1, 1.5, 2]            # L2 regularization
    },
    'lightgbm': {
        'n_estimators': [100, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1],
        'num_leaves': [20, 31, 50],          # Crucial for LightGBM
        'max_depth': [-1, 10, 20],           # -1 means no limit
        'colsample_bytree': [0.7, 0.8, 1.0],
        'subsample': [0.7, 0.8, 1.0]
    },

    # --- Other Regressors ---
    'svr': {
        # Note: SVR is very sensitive to unscaled data. Ensure Feature Matrix is scaled.
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 'auto', 0.1, 0.01],
        'epsilon': [0.01, 0.1, 0.5], # Margin of tolerance
        'kernel': ['rbf', 'linear']  # 'linear' is faster, 'rbf' catches non-linearity
    },
    'knn': {
        'n_neighbors': [3, 5, 7, 9, 11],
        'weights': ['uniform', 'distance'],
        'p': [1, 2] # 1=Manhattan (good for high dim), 2=Euclidean
    }
}

# Duplicate keys for aliases
DEFAULT_PARAM_GRIDS['random_forest'] = DEFAULT_PARAM_GRIDS['rf']
DEFAULT_PARAM_GRIDS['gradient_boosting'] = DEFAULT_PARAM_GRIDS['gb']

# Random state for reproducibility
RANDOM_STATE = 42


# =============================================================================
# MLFLOW CONFIGURATION
# =============================================================================

# Add MLflow tracking configuration (Workshop 4)
MLFLOW_EXPERIMENT_NAME = "air_quality_ml"
MLFLOW_TRACKING_URI = "./mlruns"
# TODO_END

# =============================================================================
# EVALUATION CONFIGURATION
# =============================================================================


# Metrics to calculate
METRICS = ["rmse", "mae", "r2", "mape"]

def get_data_file_path(filename):
    """Get full path to a data file."""
    return DATA_PATH / filename
