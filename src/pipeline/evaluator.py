"""
Model evaluation module for Air Quality ML Pipeline.

This module provides core evaluation functionality used by the package.
For detailed evaluation with visualizations, see utils.evaluation_utils.
"""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from typing import Any, Dict, Optional, Tuple, Union


# Import GridSearchCV for hyperparameter optimization (Workshop 3)

from sklearn.model_selection import GridSearchCV

# Import MLflow (Workshop 4)

import mlflow

from utils.config import N_SPLITS, RANDOM_STATE
from utils.logger import get_logger, LogLevel


class Evaluator:
    """
    Core evaluator for air quality prediction models.
    
    This class handles basic model evaluation including cross-validation
    and metrics calculation used by the package components.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        pass
    
    def calculate_metrics(self, y_true, y_pred):
        """
        Calculate comprehensive regression metrics.
        
        Args:
            y_true: True target values
            y_pred: Predicted values
            
        Returns:
            Dictionary with calculated metrics
        """
        # Calculate comprehensive regression metrics
        rmse = root_mean_squared_error(y_true, y_pred)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)

        # Create metrics dictionary
        metrics = {
            'rmse': rmse,
            'mae': mae,
            'r2': r2
        }
        return metrics

    def cross_validate_model(self, model, X, y, groups=None):
        """
        Perform cross-validation using GroupKFold.

        This method uses GroupKFold to ensure entire cities are either in training
        OR validation, never both, preventing data leakage.

        Args:
            model: Scikit-learn model to evaluate
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)

        Returns:
            Dictionary with cross-validation results
        """
        logger = get_logger()
        model_name = model.__class__.__name__
        logger.info(f"Cross-validating {model_name}...", LogLevel.NORMAL)

        # 1. Define splitting strategy
        if groups is not None:
            cv = GroupKFold(n_splits=N_SPLITS)
            split_generator = cv.split(X, y, groups=groups)
            cv_type = "GroupKFold"
        else:
            cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
            split_generator = cv.split(X, y)
            cv_type = "KFold"

        # Store metrics for aggregation
        fold_metrics = {"rmse": [], "r2": [], "mae": []}

        # 2. Iterate directly over splits (No intermediate 'fold' column needed)
        for i, (train_idx, val_idx) in enumerate(split_generator):
            # Use .iloc to access by position (safe against non-reset indexes)
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            # Clone the model to ensure a fresh start for each fold
            model_fold = clone(model)

            # Train and Predict
            model_fold.fit(X_train, y_train)
            y_pred = model_fold.predict(X_val)

            # Calculate metrics
            rmse = root_mean_squared_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred)
            mae = mean_absolute_error(y_val, y_pred)

            fold_metrics["rmse"].append(rmse)
            fold_metrics["r2"].append(r2)
            fold_metrics["mae"].append(mae)

            logger.info(f"  Fold {i}: RMSE={rmse:.4f}, R2={r2:.4f}")

        # 3. Aggregate results
        cv_results = {}
        for metric, values in fold_metrics.items():
            cv_results[f"{metric}_mean"] = np.mean(values)
            cv_results[f"{metric}_std"] = np.std(values)

        # 4. MLflow Logging
        if mlflow.active_run():
            logger.info(f"Logging metrics to MLflow run: {mlflow.active_run().info.run_id}")

            # Log aggregated metrics
            for k, v in cv_results.items():
                mlflow.log_metric(f"cv.{k}", v)

            # Log metadata
            mlflow.log_metric("cv.n_splits", N_SPLITS)
            mlflow.log_metric("cv.train_rows", X.shape[0])
            mlflow.log_metric("cv.features", X.shape[1])

            mlflow.log_param("cv_type", cv_type)
            mlflow.log_param("group_used", bool(groups is not None))

        # Final summary log
        if logger.level >= LogLevel.NORMAL:
            logger.info(f"  CV Average: RMSE={cv_results['rmse_mean']:.3f} ± {cv_results['rmse_std']:.3f}")

        return cv_results


    def hyperparameter_optimization_cv(
        self,
        model: Any,
        param_grid: Dict[str, Any],
        X: Union[np.ndarray, Any],
        y: Union[np.ndarray, Any],
        groups: Optional[np.ndarray] = None
        ) -> Tuple[Any, Dict[str, Any], float]:
        """
        Perform hyperparameter optimization using GridSearchCV with geographic cross-validation.

        This method combines GridSearchCV with GroupKFold to ensure that entire cities
        are either in training OR validation during hyperparameter search, preventing data leakage.

        Args:
            model: Scikit-learn model to optimize
            param_grid: Dictionary of hyperparameters to search
            X: Feature matrix
            y: Target variable
            groups: Grouping variable for GroupKFold (e.g., cities)

        Returns:
            Tuple of (best_model, best_params, best_score)
        """
        # Récupération du logger (supposé défini globalement ou dans la classe)
        logger = get_logger()
        logger.info(f"Optimizing hyperparameters for {model.__class__.__name__}...", LogLevel.NORMAL)

        # ---------------------------------------------------------
        # Add hyperparameter optimization with geographic cross-validation
        # ---------------------------------------------------------

        # 1. Configure Cross-Validation strategy
        # Build GroupKFold BEFORE calling GridSearchCV logic
        if groups is not None:
            n_unique_groups = len(np.unique(groups))
            # Ensure we don't ask for more splits than we have groups
            cv = GroupKFold(n_splits=min(N_SPLITS, n_unique_groups))
        else:
            # Fallback to standard K-Fold logic (int)
            cv = N_SPLITS

        # 2. GridSearchCV definition
        # We define it here to keep the definition clean regardless of the fit method
        gscv = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring='neg_root_mean_squared_error',
            cv=cv,
            n_jobs=-1,
            verbose=1
        )

        # 3. Fit grid search correctly
        # Handling the passing of groups only if they exist
        if groups is not None:
            gscv.fit(X, y, groups=groups)
        else:
            gscv.fit(X, y)

        # 4. Extract results
        # GridSearchCV returns negative RMSE for maximization, convert back to positive
        best_model = gscv.best_estimator_
        best_params = gscv.best_params_
        best_score = -gscv.best_score_

        # 5. Logging results
        logger.success(f"Best RMSE: {best_score:.3f}")

        return best_model, best_params, best_score