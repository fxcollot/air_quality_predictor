"""
Model training module for Air Quality ML Pipeline.

This module handles model training, comparison and evaluation.
"""

from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

import xgboost as xgboost
import lightgbm
import mlflow

from utils.config import MODEL_TYPES, RANDOM_STATE
from .evaluator import Evaluator
from utils.logger import get_logger


class ModelTrainer:
    """
    Model trainer for air quality prediction.

    Handles training of different regression models, model comparison,
    and model persistence.
    """

    def __init__(self):
        """Initialize the model trainer."""
        self.trained_models = {}
        self.evaluator = Evaluator()
        self.best_model = None
        self.best_model_name = None

    def create_model(self, model_type, **params):
        """
        Create a model instance of the specified type.

        Args:
            model_type: Type of model key (e.g., 'linear', 'rf', 'xgboost')
            **params: Model-specific parameters passed from GridSearchCV

        Returns:
            Initialized model instance compatible with sklearn API
        """
        # Clean string input
        model_type = model_type.lower().strip()

        # --- Linear Models ---
        if model_type == 'linear':
            model = LinearRegression(**params)
        elif model_type == 'ridge':
            model = Ridge(random_state=RANDOM_STATE, **params)
        elif model_type == 'lasso':
            model = Lasso(random_state=RANDOM_STATE, **params)
        elif model_type == 'elasticnet':
            model = ElasticNet(random_state=RANDOM_STATE, **params)

        # --- Tree-Based Ensembles ---
        elif model_type == 'rf' or model_type == 'random_forest':
            model = RandomForestRegressor(random_state=RANDOM_STATE, **params)
        elif model_type == 'gb' or model_type == 'gradient_boosting':
            model = GradientBoostingRegressor(random_state=RANDOM_STATE, **params)
        elif model_type == 'dt':
            model = DecisionTreeRegressor(random_state=RANDOM_STATE, **params)

        # --- Advanced Gradient Boosting ---
        elif model_type == "xgboost":
            model = xgboost.XGBRegressor(
                objective='reg:squarederror',
                random_state=RANDOM_STATE,
                **params
            )
        elif model_type == "lightgbm":
            # LGBMRegressor is preferred over LGBMModel for sklearn GridSearch compatibility
            model = lightgbm.LGBMModel(
                objective='regression',
                random_state=RANDOM_STATE,
                verbose=-1,
                **params
            )

        # --- Other Regressors ---
        elif model_type == 'svr':
            # Note: SVR does not naturally support RFE unless kernel='linear'
            model = SVR(**params)
        elif model_type == 'knn':
            model = KNeighborsRegressor(**params)

        else:
            raise ValueError(f"Unknown model type: {model_type}. Available: {MODEL_TYPES}")

        return model

    def train_single_model(self, X, y, model_type='linear', **model_params):
        """
        Train a single model.

        Args:
            X: Feature matrix
            y: Target variable
            model_type: Type of model to train
            **model_params: Model-specific parameters

        Returns:
            Trained model instance
        """
        logger = get_logger()
        logger.substep(f"Training {model_type.title()} Model")

        # Add MLflow parameter logging (Workshop 4)
        if mlflow.active_run():
            mlflow.log_params({
                'model_type': model_type,
                'n_features': X.shape[1], # Safer than len(X) for DataFrames/Arrays
                'n_samples': len(y),
                **model_params
            })

        # Train the model
        model = self.create_model(model_type, **model_params)

        # Fit logic
        # Some models (like LGBM) might output text during fit despite verbose=False,
        # but generally standard fit works for all included models.
        model.fit(X, y)

        # Store trained model
        self.trained_models[model_type] = model

        # Calculate training score for immediate feedback
        y_pred = model.predict(X)
        metrics = self.evaluator.calculate_metrics(y, y_pred)
        train_score = metrics.get("r2", 0) # Use .get for safety

        # Logging
        with logger.indent():
            logger.model_info(f"Training R² score: {train_score:.4f}")

        logger.success(f"{model_type.title()} model training completed")

        return model

    def predict(self, model, X):
        """
        Make predictions using a trained model.

        Args:
            model: Trained model
            X: Feature matrix

        Returns:
            Predictions array
        """
        logger = get_logger()

        # Make predictions using model
        predictions = model.predict(X)

        # Logging
        logger.success(f"Generated {len(predictions)} predictions")

        return predictions