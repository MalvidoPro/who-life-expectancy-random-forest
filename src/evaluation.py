import numpy as np


# ==========================================
# 1. Regression Metrics (From Scratch)
# ==========================================

def mean_squared_error(y_true, y_pred):
    """
    Calculates Mean Squared Error (MSE).
    Formula: (1/n) * Σ(y_true - y_pred)^2
    """
    return np.mean((y_true - y_pred) ** 2)


def root_mean_squared_error(y_true, y_pred):
    """
    Calculates Root Mean Squared Error (RMSE).
    Formula: sqrt(MSE)
    """
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mean_absolute_error(y_true, y_pred):
    """
    Calculates Mean Absolute Error (MAE).
    Formula: (1/n) * Σ|y_true - y_pred|
    """
    return np.mean(np.abs(y_true - y_pred))


def r2_score(y_true, y_pred):
    """
    Calculates R-squared (Coefficient of Determination).
    Formula: 1 - (SS_res / SS_tot)
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    # Avoid division by zero if variance is 0
    if ss_tot == 0:
        return 0.0

    return 1 - (ss_res / ss_tot)


def normalized_root_mean_squared_error(y_true, y_pred):
    """
    Calculates Normalized Root Mean Squared Error (NRMSE).
    Formula: RMSE / (max(y_true) - min(y_true))
    """
    rmse = root_mean_squared_error(y_true, y_pred)
    y_range = np.max(y_true) - np.min(y_true)

    if y_range == 0:
        return 0.0

    return rmse / y_range


# ==========================================
# 2. Validation Strategy (From Scratch)
# ==========================================

class GroupKFold:
    """
    GroupKFold cross-validator implemented from scratch.

    Ensures that the same group (e.g., Country) is not represented in both
    training and test sets to prevent data leakage in Panel Data.
    """

    def __init__(self, n_splits=5):
        self.n_splits = n_splits

    def split(self, X, y, groups):
        """
        Generates indices to split data into training and test set.

        Args:
            X: Feature matrix
            y: Target vector
            groups: Group labels (e.g., Country names/IDs)

        Yields:
            train_indices, test_indices
        """
        # 1. Find unique groups (unique countries)
        unique_groups = np.unique(groups)
        n_groups = len(unique_groups)

        # 2. Shuffle groups to ensure random distribution
        # (We shuffle a copy of the unique groups, not the data itself)
        indices = np.arange(n_groups)
        np.random.shuffle(indices)
        unique_groups = unique_groups[indices]

        # 3. Calculate fold size (number of countries per fold)
        fold_size = n_groups // self.n_splits

        # 4. Generate splits
        for i in range(self.n_splits):
            start = i * fold_size
            stop = (i + 1) * fold_size

            # If it's the last fold, take all remaining groups
            if i == self.n_splits - 1:
                stop = n_groups

            # Identify test groups for this fold
            test_groups = unique_groups[start:stop]

            # Create boolean masks
            # Check if each sample's group is in the test_groups list
            test_mask = np.isin(groups, test_groups)
            train_mask = ~test_mask

            # Convert boolean masks to integer indices
            # np.where returns a tuple, we take the first element [0]
            train_indices = np.where(train_mask)[0]
            test_indices = np.where(test_mask)[0]

            yield train_indices, test_indices