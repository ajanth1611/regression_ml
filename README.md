# 🏠 Housing Price Prediction Using Machine Learning

A Machine Learning regression project that predicts house prices based on property characteristics, amenities, and housing features. This project explores multiple regression algorithms, feature engineering, cross-validation, hyperparameter optimization, and model explainability to build a reliable prediction pipeline.

## 📌 Project Overview

The objective of this project is to develop a Machine Learning pipeline capable of predicting housing prices using structured housing data.

Instead of relying on a single algorithm, this project compares multiple regression models and evaluates how feature engineering and hyperparameter tuning influence predictive performance.

The project follows an end-to-end Machine Learning workflow, from data inspection and preprocessing to model evaluation and model persistence.

## 🎯 Objectives

- Analyze housing data and identify important patterns.
- Perform data preprocessing and feature engineering.
- Build and compare multiple regression models.
- Evaluate models using appropriate regression metrics.
- Apply K-Fold Cross-Validation.
- Optimize model hyperparameters using GridSearchCV.
- Identify important predictive features using Permutation Importance.
- Analyze prediction errors through residual visualization.
- Save the selected model for future predictions.

## 📂 Dataset

**Dataset:** Housing.csv

The dataset contains housing information, including:

| Feature | Description |
|---|---|
| area | Total property area |
| bedrooms | Number of bedrooms |
| bathrooms | Number of bathrooms |
| stories | Number of floors |
| mainroad | Main road connectivity |
| guestroom | Guest room availability |
| basement | Basement availability |
| hotwaterheating | Hot water heating availability |
| airconditioning | Air conditioning availability |
| parking | Number of parking spaces |
| prefarea | Preferred residential area |
| furnishingstatus | Furnishing condition |
| price | Target variable |

**Target Variable:** `price`

## 🛠️ Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## ⚙️ Machine Learning Workflow

### 1. Data Inspection
- Dataset shape and data types.
- Missing-value analysis.
- Duplicate detection.
- Statistical summary.
- Target variable inspection.

### 2. Feature Engineering

Created additional features to capture relationships that may improve prediction performance.

| New Feature | Description |
|---|---|
| area_per_bedroom | Area divided by number of bedrooms |
| total_rooms | Combined bedrooms and bathrooms |
| amenities_count | Total available amenities |

### 3. Data Preprocessing

Implemented preprocessing using Scikit-learn pipelines.

**Numerical Features**
- Median imputation.
- StandardScaler normalization.

**Categorical Features**
- Most frequent value imputation.
- One-Hot Encoding.
- Unknown category handling.

Used ColumnTransformer to combine numerical and categorical preprocessing.

### 4. Model Development

Implemented and compared three regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

### 5. Model Evaluation

Used the following evaluation metrics:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| MSE | Penalizes larger prediction errors |
| RMSE | Measures prediction error in the target's original units |
| R² Score | Measures the proportion of target variance explained by the model |

### 6. Cross-Validation

Implemented 5-Fold K-Fold Cross-Validation to evaluate model performance across multiple training and validation splits.

### 7. Hyperparameter Optimization

Used GridSearchCV to identify suitable hyperparameters for:

- Decision Tree Regressor
- Random Forest Regressor

Model selection is based on cross-validation performance rather than repeatedly selecting models using test-set results.

### 8. Model Explainability

Implemented Permutation Feature Importance to understand how individual input features influence model performance.

### 9. Residual Analysis

Visualized prediction errors to investigate:
- Prediction bias.
- Error distribution.
- Patterns in residuals.
- Potential model weaknesses.

## 📊 Visualizations

The project includes:

- Actual vs Predicted Price Plot.
- Residual Distribution.
- Residuals vs Predictions.
- Feature Correlation Heatmap.
- Permutation Feature Importance.
- Decision Tree Visualization.
- Random Forest Tree Visualization.

## 📁 Project Structure

```text
Housing-Price-Prediction/
│
├── Housing.csv
│
├── housing_price_prediction.py
│
├── best_housing_model.pkl
│
├── README.md
│
└── requirements.txt
```

## 🚀 Installation & Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Directory

```bash
cd Housing-Price-Prediction
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Project

```bash
python housing_price_prediction.py
```

The pipeline will perform preprocessing, feature engineering, model tuning, cross-validation, model selection, final evaluation, and visualization.

The selected model will be saved as:

```text
best_housing_model.pkl
```

## 📈 Experimental Analysis

The project investigates two feature configurations:

- **Experiment A:** Original dataset features.
- **Experiment B:** Original features combined with engineered features.

Both experiments use identical training and testing rows to ensure a fair comparison.

The final model is selected using cross-validation performance, followed by
