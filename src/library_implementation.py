import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_validate
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Import your custom preprocessing to ensure data consistency
from preprocessing import load_and_preprocess_data


def run_library_experiment():
    print(">>> Starting Experiment: Task 2 (Scikit-Learn Implementation)")

    # 1. Load Data
    # We use the exact same cleaning steps as the scratch model for fair comparison
    X, y, groups, feature_names = load_and_preprocess_data("../data/Life-Expectancy-Data-Updated.csv")

    # 2. Setup the Model and Hyperparameters
    rf = RandomForestRegressor(random_state=42)

    # Grid Search for Hyperparameter Optimization (Requirement)
    # We test different combinations to find the "perfect" model
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [10, 20, None],
        'min_samples_leaf': [1, 4],
        'max_features': ['sqrt', 0.5]
    }

    # 3. Validation Strategy: GroupKFold
    # CRITICAL: We pass the 'groups' parameter to GridSearchCV
    gkf = GroupKFold(n_splits=5)

    print(f"\n>>> Running Grid Search with GroupKFold Validation...")

    # GridSearchCV automates the training/validation loop we wrote from scratch
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=gkf,
        scoring='neg_root_mean_squared_error',  # Sklearn maximizes score, so we use negative RMSE
        n_jobs=-1,  # Use all CPU cores
        verbose=1
    )

    # Fit the grid search
    # Note: groups must be passed here for GroupKFold to work
    grid_search.fit(X, y, groups=groups)

    # 4. Best Results
    best_model = grid_search.best_estimator_
    print("\n" + "=" * 40)
    print("BEST HYPERPARAMETERS FOUND")
    print("=" * 40)
    print(grid_search.best_params_)

    # Convert negative RMSE back to positive
    best_rmse = -grid_search.best_score_
    print(f"Best CV RMSE: {best_rmse:.4f}")

    # 5. Final Evaluation on Full Cross-Validation (Double Check)
    # We run cross_validate to get all metrics (R2, MAE) for the final report
    scoring = {
        'rmse': 'neg_root_mean_squared_error',
        'mae': 'neg_mean_absolute_error',
        'r2': 'r2'
    }

    cv_results = cross_validate(
        best_model, X, y, groups=groups, cv=gkf, scoring=scoring
    )

    print("\n" + "=" * 40)
    print("FINAL LIBRARY RESULTS (Average across folds)")
    print("=" * 40)
    print(f"RMSE: {-cv_results['test_rmse'].mean():.4f} (+/- {cv_results['test_rmse'].std():.4f})")
    print(f"MAE:  {-cv_results['test_mae'].mean():.4f} (+/- {cv_results['test_mae'].std():.4f})")
    print(f"R2:   {cv_results['test_r2'].mean():.4f} (+/- {cv_results['test_r2'].std():.4f})")

    # 6. Explainability with SHAP (Requirement: Explainability)
    # This generates the "Feature Importance" plots for your report
    print("\n>>> Generating SHAP Explanations...")

    # Create a SHAP explainer
    explainer = shap.TreeExplainer(best_model)
    shap_values = explainer.shap_values(X)

    # Plot 1: Summary Plot (Global Importance)
    plt.figure()
    plt.title("SHAP Feature Importance Summary")
    shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.show()  # Saves or shows the plot

    # Plot 2: Bar Chart (Simpler view)
    plt.figure()
    shap.summary_plot(shap_values, X, feature_names=feature_names, plot_type="bar", show=False)
    plt.title("Feature Importance (SHAP Bar)")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    run_library_experiment()