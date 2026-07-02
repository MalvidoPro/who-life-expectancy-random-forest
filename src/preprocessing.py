import pandas as pd
import numpy as np


def load_and_preprocess_data(filepath):
    """
    Loads the WHO dataset and performs the specific preprocessing steps
    identified in the Data Analysis phase (Component 2).

    Returns:
        X (numpy array): The feature matrix.
        y (numpy array): The target vector (Life_expectancy).
        groups (numpy array): The Country identifiers (for GroupKFold).
        feature_names (list): List of feature names for importance plotting.
    """
    # 1. Load Data
    df = pd.read_csv(filepath)

    # 2. Drop Redundant Features (Multicollinearity)
    # As identified in EDA, these have corr > 0.9 with other features
    cols_to_drop = [
        'Under_five_deaths',
        'Thinness_five_nine_years',
        'Income_composition_of_resources'
    ]
    df = df.drop(columns=cols_to_drop, errors='ignore')

    # 3. Separate Target
    target_col = 'Life_expectancy'
    y = df[target_col].values

    # 4. Handle Categorical Features (Label Encoding)
    # Random Forest works well with Label Encoding (assigning a number to each category)
    # We need to encode 'Region' and 'Country'.
    # Note: 'Status' (Developed/Developing) is usually already encoded in this dataset,
    # but if it's text, we should encode it too.

    # Check for object columns
    categorical_cols = df.select_dtypes(include=['object']).columns

    for col in categorical_cols:
        # Simple label encoding: replace unique values with integers 0, 1, 2...
        df[col] = df[col].astype('category').cat.codes

    # 5. Extract Groups for Validation
    # We need the 'Country' column to ensure we don't split years of the same country
    # between train and test sets.
    if 'Country' in df.columns:
        groups = df['Country'].values
    else:
        # Fallback if Country was somehow dropped (shouldn't happen)
        groups = np.zeros(len(df))

    # 6. Final Feature Matrix
    # Drop the target from X
    X_df = df.drop(columns=[target_col])

    # Convert to numpy (The "From Scratch" model requires Numpy arrays)
    X = X_df.values
    feature_names = X_df.columns.tolist()

    print(f"Data Loaded Successfully.")
    print(f"Observations: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"Redundant columns dropped: {cols_to_drop}")

    return X, y, groups, feature_names


# Example usage for testing this module independently
if __name__ == "__main__":
    # Adjust path as necessary
    X, y, groups, feats = load_and_preprocess_data("../data/Life-Expectancy-Data-Updated.csv")
    print("Feature names:", feats)