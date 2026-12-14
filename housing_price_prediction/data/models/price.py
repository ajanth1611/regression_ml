
# ============================================================
# HOUSING PRICE PREDICTION - PROFESSIONAL ML PIPELINE
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import (
    train_test_split,
    KFold,
    cross_validate,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor, plot_tree


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "C:\\Users\\user\\OneDrive\\Desktop\\ml_proj\\housing_price_prediction\\data\\Housing.csv"

MODEL_PATH = BASE_DIR / "best_housing_model.pkl"


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_data(path):

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = pd.read_csv(path)

    print("\nDataset Loaded Successfully!")
    print("Shape:", data.shape)

    return data


# ============================================================
# 3. DATA INSPECTION
# ============================================================

def inspect_data(data):

    print("\n========== DATA INSPECTION ==========")

    print("\nShape:")
    print(data.shape)

    print("\nData Types:")
    print(data.dtypes)

    print("\nMissing Values:")
    print(data.isnull().sum())

    print("\nDuplicate Rows:")
    print(data.duplicated().sum())

    print("\nStatistical Summary:")
    print(data.describe())

    print("\nTarget Distribution:")
    print(data["price"].describe())


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def feature_engineering(data):

    data = data.copy()

    print("\n========== FEATURE ENGINEERING ==========")

    # Feature 1: Area per bedroom
    data["area_per_bedroom"] = (
        data["area"] /
        data["bedrooms"].replace(0, np.nan)
    )

    # Feature 2: Total rooms
    data["total_rooms"] = (
        data["bedrooms"] +
        data["bathrooms"]
    )

    # Feature 3: Amenities count
    amenities = [
        "mainroad",
        "guestroom",
        "basement",
        "hotwaterheating",
        "airconditioning",
        "prefarea"
    ]

    data["amenities_count"] = (
        data[amenities]
        .eq("yes")
        .sum(axis=1)
    )

    print("\nNew Features:")
    print([
        "area_per_bedroom",
        "total_rooms",
        "amenities_count"
    ])

    return data


# ============================================================
# 5. TRAIN TEST SPLIT
# ============================================================

def split_data(original_data, engineered_data):

    # Generate indices once so both experiments
    # use exactly the same training/test rows.

    indices = np.arange(len(original_data))

    train_indices, test_indices = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    y = original_data["price"]

    X_original = original_data.drop(
        columns=["price"]
    )

    X_engineered = engineered_data.drop(
        columns=["price"]
    )

    X_original_train = X_original.iloc[train_indices]
    X_original_test = X_original.iloc[test_indices]

    X_engineered_train = X_engineered.iloc[train_indices]
    X_engineered_test = X_engineered.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    print("\n========== DATA SPLITTING ==========")

    print("Training samples:", len(train_indices))
    print("Testing samples:", len(test_indices))

    return (
        X_original_train,
        X_original_test,
        X_engineered_train,
        X_engineered_test,
        y_train,
        y_test
    )


# ============================================================
# 6. PREPROCESSING
# ============================================================

def create_preprocessor(X):

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    preprocessor = ColumnTransformer([
        (
            "num",
            numerical_pipeline,
            numerical_features
        ),
        (
            "cat",
            categorical_pipeline,
            categorical_features
        )
    ])

    return preprocessor


# ============================================================
# 7. MODEL CREATION
# ============================================================

def create_models(preprocessor):

    models = {

        "Linear Regression": Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("regression", LinearRegression())
        ]),

        "Decision Tree": Pipeline([
            ("preprocessor", clone(preprocessor)),
            (
                "regression",
                DecisionTreeRegressor(
                    random_state=RANDOM_STATE
                )
            )
        ]),

        "Random Forest": Pipeline([
            ("preprocessor", clone(preprocessor)),
            (
                "regression",
                RandomForestRegressor(
                    random_state=RANDOM_STATE,
                    n_jobs=-1
                )
            )
        ])

    }

    return models


# ============================================================
# 8. CROSS VALIDATION
# ============================================================

def cross_validate_models(models, X_train, y_train):

    cv = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "r2": "r2",
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error"
    }

    results = []

    print("\n========== CROSS VALIDATION ==========")

    for name, estimator in models.items():

        scores = cross_validate(
            clone(estimator),
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        mean_r2 = scores["test_r2"].mean()
        mean_mae = -scores["test_mae"].mean()
        mean_rmse = -scores["test_rmse"].mean()

        std_r2 = scores["test_r2"].std()

        results.append({
            "Model": name,
            "CV R2": mean_r2,
            "CV R2 Std": std_r2,
            "CV MAE": mean_mae,
            "CV RMSE": mean_rmse
        })

        print(f"\n{name}")
        print(f"Mean R2: {mean_r2:.4f}")
        print(f"R2 Std: {std_r2:.4f}")
        print(f"Mean MAE: {mean_mae:.2f}")
        print(f"Mean RMSE: {mean_rmse:.2f}")

    return pd.DataFrame(results)


# ============================================================
# 9. HYPERPARAMETER TUNING
# ============================================================

def tune_models(models, X_train, y_train):

    param_grid = {

        "Decision Tree": {
            "regression__max_depth": [3, 5, 7, 10, None],
            "regression__min_samples_split": [2, 5, 10],
            "regression__min_samples_leaf": [1, 2, 4]
        },

        "Random Forest": {
            "regression__n_estimators": [100, 200],
            "regression__max_depth": [5, 10, None],
            "regression__min_samples_split": [2, 5],
            "regression__min_samples_leaf": [1, 2]
        }

    }

    tuned_models = {}

    cv = KFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\n========== HYPERPARAMETER TUNING ==========")

    for name, estimator in models.items():

        if name not in param_grid:

            tuned_models[name] = clone(estimator)
            continue

        print(f"\nTuning {name}...")

        grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid[name],
            cv=cv,
            scoring="r2",
            n_jobs=-1,
            return_train_score=True
        )

        grid.fit(X_train, y_train)

        tuned_models[name] = grid.best_estimator_

        print("Best Parameters:")
        print(grid.best_params_)

        print(
            "Best CV R2:",
            round(grid.best_score_, 4)
        )

    return tuned_models


# ============================================================
# 10. MODEL SELECTION USING CV
# ============================================================

def select_best_model(
    original_models,
    engineered_models,
    X_original_train,
    X_engineered_train,
    y_train
):

    print("\n========== MODEL SELECTION ==========")

    original_results = cross_validate_models(
        original_models,
        X_original_train,
        y_train
    )

    engineered_results = cross_validate_models(
        engineered_models,
        X_engineered_train,
        y_train
    )

    # Store model and corresponding feature dataset together.

    candidates = {}

    for name, model in original_models.items():

        candidates[f"Original | {name}"] = (
            model,
            X_original_train
        )

    for name, model in engineered_models.items():

        candidates[f"Engineered | {name}"] = (
            model,
            X_engineered_train
        )

    combined_results = pd.concat([
        original_results.assign(
            Experiment="Original Features"
        ),
        engineered_results.assign(
            Experiment="Engineered Features"
        )
    ], ignore_index=True)

    print("\n========== CV COMPARISON ==========")

    print(
        combined_results.to_string(index=False)
    )

    # Select the best candidate using cross-validation only.

    best_name = None
    best_score = float("-inf")

    for name, (estimator, X_train) in candidates.items():

        scores = cross_validate(
            clone(estimator),
            X_train,
            y_train,
            cv=KFold(
                n_splits=CV_FOLDS,
                shuffle=True,
                random_state=RANDOM_STATE
            ),
            scoring="r2",
            n_jobs=-1
        )

        mean_score = scores["test_score"].mean()

        print(f"{name}: {mean_score:.4f}")

        if mean_score > best_score:

            best_score = mean_score
            best_name = name

    print("\nSelected Model:", best_name)
    print("Selected CV R2:", round(best_score, 4))

    best_model, selected_X_train = candidates[best_name]

    return (
        clone(best_model),
        best_name,
        selected_X_train,
        combined_results
    )


# ============================================================
# 11. FINAL MODEL EVALUATION
# ============================================================

def evaluate_final_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test
):

    print("\n========== FINAL MODEL EVALUATION ==========")

    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    results = {

        "Train R2": r2_score(
            y_train,
            train_predictions
        ),

        "Test R2": r2_score(
            y_test,
            test_predictions
        ),

        "Test MAE": mean_absolute_error(
            y_test,
            test_predictions
        ),

        "Test MSE": mean_squared_error(
            y_test,
            test_predictions
        ),

        "Test RMSE": np.sqrt(
            mean_squared_error(
                y_test,
                test_predictions
            )
        )

    }

    for metric, value in results.items():

        print(f"{metric}: {value:.4f}")

    return test_predictions, results


# ============================================================
# 12. PREDICTION VISUALIZATION
# ============================================================

def plot_actual_vs_predicted(y_test, predictions):

    plt.figure(figsize=(8, 6))

    sns.scatterplot(
        x=y_test,
        y=predictions,
        alpha=0.7
    )

    low = min(y_test.min(), predictions.min())
    high = max(y_test.max(), predictions.max())

    plt.plot(
        [low, high],
        [low, high],
        "r--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")

    plt.title("Actual vs Predicted House Prices")

    plt.legend()
    plt.tight_layout()
    plt.show()


# ============================================================
# 13. RESIDUAL ANALYSIS
# ============================================================

def plot_residuals(y_test, predictions):

    residuals = np.asarray(y_test) - predictions

    fig, axes = plt.subplots(
        1, 2,
        figsize=(13, 5)
    )

    sns.scatterplot(
        x=predictions,
        y=residuals,
        ax=axes[0]
    )

    axes[0].axhline(
        y=0,
        color="red",
        linestyle="--"
    )

    axes[0].set_title("Residuals vs Predictions")
    axes[0].set_xlabel("Predicted Price")
    axes[0].set_ylabel("Residuals")

    sns.histplot(
        residuals,
        kde=True,
        ax=axes[1]
    )

    axes[1].set_title("Residual Distribution")
    axes[1].set_xlabel("Prediction Error")

    plt.tight_layout()
    plt.show()


# ============================================================
# 14. CORRELATION HEATMAP
# ============================================================

def plot_correlation(data):

    correlation = data.select_dtypes(
        include=["number"]
    ).corr()

    plt.figure(figsize=(12, 8))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Feature Correlation Matrix")

    plt.tight_layout()
    plt.show()


# ============================================================
# 15. FEATURE IMPORTANCE
# ============================================================

def plot_feature_importance(model, X_test, y_test):

    print("\n========== PERMUTATION IMPORTANCE ==========")

    result = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="r2",
        n_jobs=-1
    )

    importance = pd.DataFrame({

        "Feature": X_test.columns,

        "Importance": result.importances_mean,

        "Importance Std": result.importances_std

    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print(importance.to_string(index=False))

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance,
        x="Importance",
        y="Feature"
    )

    plt.title("Permutation Feature Importance")

    plt.tight_layout()
    plt.show()

    return importance


# ============================================================
# 16. DECISION TREE VISUALIZATION
# ============================================================

def decision_tree_visualization(model):

    if not isinstance(
        model.named_steps["regression"],
        DecisionTreeRegressor
    ):
        print("Selected model is not a Decision Tree.")
        return

    preprocessor = model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    tree_model = model.named_steps["regression"]

    plt.figure(figsize=(20, 10))

    plot_tree(
        tree_model,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8
    )

    plt.title("Decision Tree Visualization")

    plt.tight_layout()
    plt.show()


# ============================================================
# 17. RANDOM FOREST VISUALIZATION
# ============================================================

def random_forest_visualization(model, n_trees=3):

    if not isinstance(
        model.named_steps["regression"],
        RandomForestRegressor
    ):
        print("Selected model is not a Random Forest.")
        return

    preprocessor = model.named_steps["preprocessor"]

    feature_names = preprocessor.get_feature_names_out()

    forest = model.named_steps["regression"]

    for i, tree in enumerate(forest.estimators_[:n_trees]):

        plt.figure(figsize=(20, 10))

        plot_tree(
            tree,
            feature_names=feature_names,
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=8
        )

        plt.title(f"Random Forest Tree {i + 1}")

        plt.tight_layout()
        plt.show()


# ============================================================
# 18. SAVE MODEL
# ============================================================

def save_model(model, path):

    joblib.dump(model, path)

    print("\nModel Saved Successfully!")
    print("Location:", path)


# ============================================================
# 19. MAIN FUNCTION
# ============================================================

def main():

    print("\n")
    print("=" * 55)
    print("       HOUSING PRICE PREDICTION SYSTEM")
    print("=" * 55)

    # Step 1: Load dataset

    original_data = load_data(DATA_PATH)

    # Step 2: Inspect dataset

    inspect_data(original_data)

    # Step 3: Feature engineering

    engineered_data = feature_engineering(
        original_data
    )

    # Step 4: Split data using identical row indices

    (
        X_original_train,
        X_original_test,
        X_engineered_train,
        X_engineered_test,
        y_train,
        y_test
    ) = split_data(
        original_data,
        engineered_data
    )

    # Step 5: Original feature models

    original_preprocessor = create_preprocessor(
        X_original_train
    )

    original_models = create_models(
        original_preprocessor
    )

    # Step 6: Engineered feature models

    engineered_preprocessor = create_preprocessor(
        X_engineered_train
    )

    engineered_models = create_models(
        engineered_preprocessor
    )

    # Step 7: Hyperparameter tuning

    tuned_models = tune_models(
        engineered_models,
        X_engineered_train,
        y_train
    )

    # Step 8: Select best model using CV

    (
        best_model,
        best_model_name,
        selected_X_train,
        comparison_results
    ) = select_best_model(
        original_models,
        tuned_models,
        X_original_train,
        X_engineered_train,
        y_train
    )

    # Step 9: Select matching test features

    if best_model_name.startswith("Original"):

        X_test = X_original_test

    else:

        X_test = X_engineered_test

    # Step 10: Final evaluation on untouched test data

    predictions, final_metrics = evaluate_final_model(
        best_model,
        selected_X_train,
        y_train,
        X_test,
        y_test
    )

    # Step 11: Visualizations

    print("\n========== VISUALIZATION ==========")

    plot_actual_vs_predicted(
        y_test,
        predictions
    )

    plot_residuals(
        y_test,
        predictions
    )

    plot_correlation(
        engineered_data
    )

    plot_feature_importance(
        best_model,
        X_test,
        y_test
    )

    # Step 12: Model-specific visualizations

    if best_model_name.endswith("Decision Tree"):

        decision_tree_visualization(best_model)

    elif best_model_name.endswith("Random Forest"):

        random_forest_visualization(best_model)

    # Step 13: Save final model

    save_model(
        best_model,
        MODEL_PATH
    )

    # Step 14: Final report

    print("\n" + "=" * 55)
    print("                 FINAL REPORT")
    print("=" * 55)

    print("Selected Model:", best_model_name)

    for metric, value in final_metrics.items():

        print(f"{metric}: {value:.4f}")

    print("\nPipeline Completed Successfully!")


# ============================================================
# 20. EXECUTION
# ============================================================

if __name__ == "__main__":
     main()
