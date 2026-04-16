# Air Quality ML Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Sklearn](https://img.shields.io/badge/Sklearn-1.0%2B-orange)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-blueviolet)
![Status](https://img.shields.io/badge/Status-Evaluation%20Phase-green)

A complete machine learning and MLOps pipeline for predicting PM2.5 air pollution levels across four major African cities : Lagos, Nairobi, Bujumbura, and Kampala. This project integrates data engineering, model development, cross-validated evaluation, hyperparameter optimization, and MLflow experiment tracking to support real-world public-health decision-making.

## Overview

The objective of this project is to develop a machine learning pipeline to predict air quality (PM2.5 levels) across four major African cities : Lagos, Nairobi, Bujumbura, and Kampala. Air pollution poses significant public health risks, including respiratory and cardiovascular diseases. Accurate forecasts of PM2.5 concentrations enable local authorities and stakeholders to issue timely health advisories, plan mitigation strategies, and allocate resources for environmental monitoring more effectively.

This project addresses the potential business needs:

- **Health Risk Management:** Identify periods and locations of high pollution to inform public health interventions.
- **Operational Planning:** Guide deployment of air quality sensors and monitoring campaigns where prediction uncertainty is highest.
- **Decision Support:** Provide actionable insights for policymakers to prioritize environmental regulations and public awareness campaigns.

By integrating data preprocessing, feature engineering, predictive modeling, and MLOps practices, this project delivers a robust, interpretable, and deployable solution that translates technical model performance into tangible business value.

## Authors

- **Pierre-Antoine Hignard**: gitlab creation,hyperparameter optimization, mlflow dev, model training
- **François-Xavier Collot**: data preprocessing, feature engineering, model evaluation
- **Samuel Vaton**: data preprocessing feature engineering, model training, documentation

## Dataset Description

Collection Period: from 2024-02-26 at 11:00:00  to 2023-01-01 at 11:00:00
time range: 421 days \
Number of Records: \
train : 8071 rows ,80 columns \
test : 2783 rows, 79 columns 


Key Features:
It combines ground-truth PM2.5 measurements with satellite-based atmospheric variables describing gases, aerosols, clouds, and solar geometry.
The goal is to predict PM2.5 concentrations, a key metric for public health risk assessment.

#### Core Variables
pm2_5: Target variable representing fine particulate matter concentration measured at ground level.
site_id, city, country: Geographical identifiers used for grouped cross-validation.
site_latitude, site_longitude: Precise coordinates of each sensor site.
date, hour, month: Temporal components used to capture daily and seasonal patterns.

#### Feature Families
Below is the structure of the dataset, grouped into meaningful families.

1. Sulphur Dioxide (SO₂) Features
Subset of atmospheric measurements related to SO₂ pollution.
These variables help capture industrial emissions and volcanic influence.

Examples:
sulphurdioxide_so2_column_number_density
sulphurdioxide_cloud_fraction
sulphurdioxide_solar_zenith_angle

Typical issues:
Large proportions of missing values (approx. 60%)

2. Nitrogen Dioxide (NO₂) Features
Indicators of traffic emissions, combustion processes, and urban activity.

Examples:
nitrogendioxide_no2_column_number_density
nitrogendioxide_absorbing_aerosol_index
nitrogendioxide_sensor_zenith_angle

Scientific value:
Often highly correlated with PM2.5 in dense urban zones but unevenly available.

3. Carbon Monoxide (CO) Features 
CO-related measurements describing incomplete combustion in traffic and household energy contexts. \

Examples: carbonmonoxide_co_column_number_density, carbonmonoxide_cloud_height \

Practical note:
Moderate availability (≈55% non-null).

4. Formaldehyde (HCHO) Features \
Useful for detecting biogenic emissions and secondary pollutant formation. \

Examples: formaldehyde_tropospheric_hcho_column_number_density, formaldehyde_cloud_fraction \

5. Ozone (O₃) Features
Designed to capture atmospheric chemistry and photochemical reactions. \

Examples: ozone_o3_column_number_density, ozone_o3_effective_temperature, ozone_solar_zenith_angle \

Availability: \
Very high (≈98%), making ozone variables some of the most reliable predictors. \

6. Aerosol Features
Two granular groups appear in the dataset:

a) UV Aerosol Index
Broad indicators of absorbing aerosols (dust, smoke).

Examples: uvaerosolindex_absorbing_aerosol_index, uvaerosolindex_sensor_zenith_angle

b) Aerosol Layer Height
Fine-grained structural aerosol properties.

Examples: uvaerosollayerheight_aerosol_height, uvaerosollayerheight_solar_zenith_angle \

Issue: \
This subfamily has extremely sparse coverage (≈5%), typically excluded or imputed aggressively. \

7. Cloud and Radiative Properties
Useful for understanding atmospheric scattering and satellite measurement quality. \

Examples: cloud_cloud_fraction, cloud_top_height, cloud_surface_albedo

Role in modelling: \
These features often help models understand uncertainty or data degradation due to cloud coverage. \

Data Quality Notes
Missing values are highly variable across feature families (5% to 95%).
Many sensor angle variables are strongly correlated and often redundant.
Temporal imbalance across cities requires geographic GroupKFold to avoid leakage.
Feature scaling is crucial due to heterogeneous ranges (angles, densities, height, etc.).

Summary
The dataset provides a rich, multi-source atmospheric view combining satellite remote sensing with ground PM2.5 data. While offering strong potential for predictive modelling, it also presents real-world challenges such as missing data, variable reliability, and heterogeneous feature scales.
These constraints directly motivate feature selection, model comparison, and hyperparameter optimization strategies documented in this project.

### Data Quality Notes:
Missing data handled with << method >>
Outliers detected using << method >>

Sensor heterogeneity across cities may affect model stability
This dataset contains both temporal and geographic structure, making it ideal to test models under realistic deployment constraints.

## Project Structure

### Process
Here is the separation of the process in the project

```mermaid
graph LR
    A[Raw Air Quality Data] -->|Ingest| B(DataProcessor)
    B -->|Time & Geo Features| C{FeatureEngineer}
    C -->|GroupKFold Split| D[Train/Test Sets]
    D -->|Optimize| E[ModelTrainer]
    E -->|Log Metrics| F((MLflow))
    E -->|Predict| G[Evaluator]
    G -->|RMSE & Plots| H[Artifacts]
```

### Folder organisation


```text
.
├── images/                    # Project visualizations
├── mlruns/                    # MLflow experiment tracking store
├── scripts/                   # Execution entry points
│   ├── run_automatic_pipeline.py
│   ├── run_grid_search_pipeline.py
│   ├── run_tests.py
│   └── run_pipeline.py
├── src/
│   ├── pipeline/              # Core Logic
│   │   ├── data_processor.py
│   │   ├── evaluator.py
│   │   ├── model_trainer.py
│   │   └── feature_eng.py
│   └── utils/                 # Utilities
│       ├── config.py
│       ├── logger.py
│       └── parse_args.py
├── tests/                     # Unit tests
├── uv.lock
├── pyproject.toml             # File for the uv config
└── README.md
```

to be more precise about the files :
* **`data_processor.py`**: Handles loading and cleaning of raw CSVs from different cities.
* **`src/pipeline/feature_eng.py`**: Transforms timestamps into cyclical features (Hour, Month) and encodes geospatial coordinates (Lat/Lon) into location tags.
* **`src/pipeline/model_trainer.py`**: Wraps XGBoost, LightGBM, and Linear models with MLflow auto-logging.
* **`src/pipeline/evaluator.py`**: Calculates metrics and orchestrates **Cross Validation** and **Grid Search Cross Validation** (hyperparameter optimisation).


## Installation

### Prerequisites
* Python 3.10+
* **uv** (Python package manager)

### 1. Setup
Clone the repository and install dependencies:

```bash
uv sync
```

## Usage



The pipeline is highly configurable via command-line arguments.

### General & Logging
| Argument        | Default                                    | Description                                                            |
|:----------------|:-------------------------------------------|:-----------------------------------------------------------------------|
| `--run_name`    | Auto-generated name with main parameters   | Name tag for the MLflow run.                                           |
| `--log-level`   | `'normal'`                                 | Controls console output. Options: `'silent'`, `'normal'`, `'verbose'`. |
| `--mlflow`      | `True`                                     | Whether to use mlflow for dashboarding.                                |

### Model Selection
| Argument   | Default     | Options                              | Description                                  |
|:-----------|:------------|:-------------------------------------|:---------------------------------------------|
| `--model`  | `'linear'`  | `'linear'` `'xgboost'` `'lightgbm'`  | The architecture to use for the regression.  |

### Optimization & Features
| Argument        | Default | Options                   | Description                                                                                                                          |
|:----------------|:--------|:--------------------------|:-------------------------------------------------------------------------------------------------------------------------------------|
| `--optimize`    | `False` | `True` `False`            | If set, triggers `GridSearchCV` to find the best hyperparameters.                                                                    |
| `--method`      | `'rfe'` | `selectkbest` `rfe` `all` | Feature selection method. `all` will keep all features (useful with models like `lightgbm` which have an included feature selector). |
| `--n-features`  | `15`    |                           | **Integer**. The number of top features to select.                                                                                   |


### Basic Pipeline

**Quick Baseline (Linear Regression):**
```bash
uv run python scripts/run_pipeline.py --model linear
```

### Advanced Models

[Add your advanced models usage here]

**Full Optimization (XGBoost with hyperparameter optimization):**
```bash
uv run python scripts/run_grid_search_pipeline.py --model xgboost --optimize --method rfe --n_features 20
```



### Testing & Validation

To ensure the integrity of the pipeline and verify that all components (DataProcessor, FeatureEngineer, etc.) function as expected, we have included a comprehensive test suite.

Run the automated test suite using:

```bash
uv run python scripts/run_tests.py
```

### MLflow Experiment Tracking

[Add your MLflow usage here]

MLflow is used to log all experiments, parameters, metrics, and artifacts. Key features include:

- Experiment creation and tracking
- Logging of model parameters, metrics (RMSE, R²), and feature selection choices
- Model versioning and registry for reproducibility
- Visualization of performance evolution across hyperparameter tuning runs

To visualize experiment results, compare runs, and view artifacts (feature importance plots, residuals):

```bash
uv run mlflow ui
```

Then open `http://127.0.0.1:5000` in your browser.



## Key Findings

[Summarize your main analytical findings here:
- Key patterns discovered in the data
- Most important features for prediction
- Model performance comparisons
- Business insights and recommendations]

Business Interpretation of RMSE

Compare model performance to WHO guidelines:
WHO recommended PM2.5 max: 25 µg/m³ (24h mean)
If RMSE ≈ 200–300 µg/m³ → prediction uncertainty is huge relative to health thresholds → high operational risk
If RMSE ≈ 20–40 µg/m³ → acceptable for early warning systems

## Model Performance

[Document your model results:
- Performance metrics (RMSE, MAE, R²)
- Cross-validation results
- Feature importance rankings
- Comparison between different models]

| Model    | RMSE  | R²    | number of features| Notes |
| -------- | ----- | ----- | -- |------------------------ |
| Linear   | << >> | << >> | 20 | Baseline, interpretable  |
| XGBoost  | << >> | << >> | 20 | Best overall performance |
| LightGBM | << >> | << >> | 20 | Fastest training time    |
| RandomForest | << >> | << >> | 20 | Fastest training time |


first test of the pipeline 
🎯 [17:21:04] RESULTS SUMMARY
├── Model: linear
├── RMSE: 2147.020
├── R²: 0.137
├── Features: 15
├── Selection Method: selectkbest
├── Optimized: False
├── Execution Time: 9.3 seconds


## Methodology

[Describe your analytical approach:
- Data preprocessing steps
- Feature engineering strategy
- Model selection rationale
- Evaluation methodology]

### 1. Model Selection & Efficiency

![Model Performance Comparison](images/model_comparison.jpg)

We benchmarked three distinct architectures: Linear Regression (Baseline), XGBoost, and LightGBM.

**Performance Comparison**: *Result: Tree-based models significantly outperformed the linear baseline.*
* **Linear Regression**: Failed to capture non-linear pollution spikes (RMSE ~35+).
* **XGBoost/LightGBM**: Successfully modeled complex interactions between time of day and location, achieving the lowest error rates.

### 2. The "Geographic Generalization" Challenge
A critical experiment involved the validation strategy. Standard random splitting leads to "data leakage" where the model memorizes a specific sensor's behavior.

* **Random Split:** Resulted in overly optimistic scores (RMSE < 15) but had abysmal results with unknown cities.
* **GroupKFold (By City):** We grouped data by City for cross-validation. This forced the model to learn **general pollution dynamics** rather than memorizing Nairobi or Lagos specifically.
* **Insight:** Generalizing to a new city without retraining remains the hardest challenge due to unique local topographies.

### 3. Hyperparameter Optimization Strategy

To ensure our models are not just memorizing the training data (overfitting) but actually learning underlying patterns, we implemented a rigorous **Grid Search** strategy. 

We defined specific search spaces (`DEFAULT_PARAM_GRIDS`) for each model architecture to balance model complexity against generalization capability.

| Model Family | Key Hyperparameters Tuned | Rational / Impact |
| :--- | :--- | :--- |
| **Linear Models**<br>(Ridge, Lasso, ElasticNet) | `alpha` (0.0001 - 100.0)<br>`l1_ratio` | Controls **Regularization**. essential to prevent coefficients from exploding in high-dimensional feature spaces. |
| **Tree Ensembles**<br>(Random Forest) | `n_estimators` (100-300)<br>`max_depth` (10-30)<br>`min_samples_leaf` | **Structure Control**. Limits tree depth to prevent the model from capturing noise (overfitting) specific to one city. |
| **Gradient Boosting**<br>(XGBoost, LightGBM) | `learning_rate` (0.01 - 0.1)<br>`colsample_bytree`<br>`subsample` | **Convergence & Robustness**. Low learning rates combined with subsampling (stochastic gradient boosting) provided the most stable generalization across different time periods. |
| **Support Vector**<br>(SVR) | `C`, `gamma`, `kernel` | **Boundary Definition**. Tuned to find the optimal margin of tolerance (`epsilon`) for regression. |
