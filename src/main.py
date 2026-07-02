import numpy as np
import os
import sys

# Ensure we can import from the src folder
sys.path.append(os.path.join(os.path.dirname(__file__), ''))

from src.preprocessing import load_and_preprocess_data
from src.random_forest import RandomForestRegressor
from src.evaluation import (
    GroupKFold,
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_error,
    r2_score,
    normalized_root_mean_squared_error
)


def run_experiment():
    # ---------------------------------------------------------
    # 1. Setup and Data Loading
    # ---------------------------------------------------------
    print(">>> Starting Experiment: Task 2 (Random Forest from Scratch)")

    # Adjust this path if your CSV is in a different location
    data_path = "../data/Life-Expectancy-Data-Updated.csv"

    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return

    # Load data using our custom module
    X, y, groups, feature_names = load_and_preprocess_data(data_path)

    # ---------------------------------------------------------
    # 2. Configuration
    # ---------------------------------------------------------
    n_splits = 5
    n_estimators = 10  # Number of trees (Keep low for testing, increase for final run)
    max_depth = 10  # Maximum depth of trees
    min_samples_split = 2
    max_features = None

    # Initialize Validator
    gkf = GroupKFold(n_splits=n_splits)

    # Storage for metrics
    scores = {
        "MSE": [],
        "RMSE": [],
        "MAE": [],
        "R2": [],
        "NRMSE": []
    }

    # Storage for feature importances across folds
    fold_feature_importances = []

    # ---------------------------------------------------------
    # 3. Cross-Validation Loop
    # ---------------------------------------------------------
    print(f"\n>>> Starting GroupKFold Cross-Validation ({n_splits} folds)...")

    fold = 1
    for train_idx, test_idx in gkf.split(X, y, groups):
        # Split data
        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # Initialize and Train Model
        rf = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            max_features=max_features
        )

        print(f"\nTraining Fold {fold}...")
        rf.fit(X_train, y_train)

        # Predictions
        y_pred = rf.predict(X_test)

        # Calculate Metrics using our scratch implementations
        mse = mean_squared_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        nrmse = normalized_root_mean_squared_error(y_test, y_pred)

        # Store results
        scores["MSE"].append(mse)
        scores["RMSE"].append(rmse)
        scores["MAE"].append(mae)
        scores["R2"].append(r2)
        scores["NRMSE"].append(nrmse)

        # Store feature importance for this fold
        fold_feature_importances.append(rf.feature_importances_)

        print(f"  Fold {fold} Results: RMSE={rmse:.4f}, R2={r2:.4f}")
        fold += 1

    # ---------------------------------------------------------
    # 4. Final Results & Discussion
    # ---------------------------------------------------------
    print("\n" + "=" * 40)
    print("FINAL EXPERIMENTAL RESULTS (Average across folds)")
    print("=" * 40)

    # Calculate Mean and Std for all metrics
    for metric, values in scores.items():
        mean_score = np.mean(values)
        std_score = np.std(values)
        print(f"{metric}: {mean_score:.4f} (+/- {std_score:.4f})")

    print("\n" + "=" * 40)
    print("FEATURE IMPORTANCE (Top 5)")
    print("=" * 40)

    # Average importance across all folds
    avg_importance = np.mean(fold_feature_importances, axis=0)

    # Sort indices by importance (descending)
    sorted_indices = np.argsort(avg_importance)[::-1]

    for i in range(min(5, len(feature_names))):
        idx = sorted_indices[i]
        print(f"{i + 1}. {feature_names[idx]}: {avg_importance[idx]:.6f}")


if __name__ == "__main__":
    run_experiment()