import numpy as np


class Node:
    """
    A helper class representing a node in the Decision Tree.
    """

    def __init__(self, feature_index=None, threshold=None, left=None, right=None, value=None):
        # Decision node attributes
        self.feature_index = feature_index  # Index of feature to split on
        self.threshold = threshold  # Value to split at
        self.left = left  # Left child Node
        self.right = right  # Right child Node
        self.var_reduction = 0.0  # Amount of variance reduced by this split (for importance)

        # Leaf node attributes
        self.value = value  # The prediction value (mean of target) if this is a leaf


class DecisionTree:
    """
    A Decision Tree Regressor implemented from scratch.
    """

    def __init__(self, max_depth=10, min_samples_split=2, max_features=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features  # Number of features to consider for best split
        self.root = None

        # To store feature importances for this single tree
        self.feature_importances_ = None

    def fit(self, X, y):
        """
        Builds the tree using the training data.
        """
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_)
        self.root = self._build_tree(X, y)
        return self

    def predict(self, X):
        """
        Predicts target values for the given samples.
        """
        predictions = [self._predict_sample(x, self.root) for x in X]
        return np.array(predictions)

    def _build_tree(self, X, y, depth=0):
        """
        Recursively builds the tree.
        """
        n_samples, n_features = X.shape

        # 1. Check stopping criteria
        if (n_samples < self.min_samples_split) or (depth >= self.max_depth) or (np.var(y) == 0):
            leaf_value = np.mean(y)
            return Node(value=leaf_value)

        # 2. Find the best split
        best_split = self._get_best_split(X, y, n_features)

        # 3. If a valid split was found, recurse
        if best_split["var_reduction"] > 0:
            # Record feature importance (Variance Reduction * Weighted Samples)
            # This logic mimics standard implementations like sklearn
            self.feature_importances_[best_split["feature_index"]] += best_split["var_reduction"] * n_samples

            left_subtree = self._build_tree(best_split["X_left"], best_split["y_left"], depth + 1)
            right_subtree = self._build_tree(best_split["X_right"], best_split["y_right"], depth + 1)

            node = Node(
                feature_index=best_split["feature_index"],
                threshold=best_split["threshold"],
                left=left_subtree,
                right=right_subtree
            )
            node.var_reduction = best_split["var_reduction"]
            return node

        # 4. If no improvement, return leaf
        return Node(value=np.mean(y))

    def _get_best_split(self, X, y, n_features):
        """
        Iterates through features and thresholds to find the split that minimizes MSE.
        """
        best_split = {"var_reduction": -1, "feature_index": None, "threshold": None,
                      "X_left": None, "y_left": None, "X_right": None, "y_right": None}

        current_uncertainty = np.var(y)  # Initial MSE (Variance)

        # Feature Randomness Logic
        # Handle float (percentage) vs int (count) vs None (sqrt default)
        n_features_to_select = n_features  # Default all

        if self.max_features is not None:
            if isinstance(self.max_features, float):
                # If float (e.g., 0.5), select 50% of features
                n_features_to_select = int(n_features * self.max_features)
                # Ensure at least 1 feature is selected
                n_features_to_select = max(1, n_features_to_select)
            elif isinstance(self.max_features, int):
                n_features_to_select = self.max_features
            elif self.max_features == 'sqrt':
                n_features_to_select = int(np.sqrt(n_features))

        # Ensure we don't try to select more features than exist
        n_features_to_select = min(n_features_to_select, n_features)

        # Select random feature indices
        feature_indices = np.random.choice(n_features, n_features_to_select, replace=False)

        for feature_idx in feature_indices:
            # Get unique values to identify potential thresholds
            feature_values = X[:, feature_idx]
            thresholds = np.unique(feature_values)

            # Simple optimization: skip if too many unique values, sample them instead?
            # For strict scratch compliance, we iterate all, but for speed on large data:
            if len(thresholds) > 100:
                thresholds = np.percentile(thresholds, np.linspace(0, 100, 50))

            for threshold in thresholds:
                X_left, y_left, X_right, y_right = self._split(X, y, feature_idx, threshold)

                if len(y_left) > 0 and len(y_right) > 0:
                    # Calculate Cost (Weighted MSE)
                    # Note: Minimizing Weighted MSE is equivalent to Maximizing Variance Reduction
                    n = len(y)
                    n_l, n_r = len(y_left), len(y_right)

                    mse_left = np.var(y_left)
                    mse_right = np.var(y_right)

                    # Cost function J(k, tk) from your document
                    weighted_mse = (n_l / n) * mse_left + (n_r / n) * mse_right

                    # Variance reduction = Parent_Variance - Weighted_Child_Variance
                    var_reduction = current_uncertainty - weighted_mse

                    if var_reduction > best_split["var_reduction"]:
                        best_split["var_reduction"] = var_reduction
                        best_split["feature_index"] = feature_idx
                        best_split["threshold"] = threshold
                        best_split["X_left"] = X_left
                        best_split["y_left"] = y_left
                        best_split["X_right"] = X_right
                        best_split["y_right"] = y_right

        return best_split

    def _split(self, X, y, feature_index, threshold):
        """
        Splits the dataset based on the threshold.
        """
        # Boolean mask
        left_mask = X[:, feature_index] <= threshold
        right_mask = ~left_mask
        return X[left_mask], y[left_mask], X[right_mask], y[right_mask]

    def _predict_sample(self, x, node):
        """
        Traverses the tree to predict a single sample.
        """
        if node.value is not None:
            return node.value

        if x[node.feature_index] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)


class RandomForestRegressor:
    """
    A Random Forest Regressor implemented from scratch.
    """

    def __init__(self, n_estimators=10, max_depth=10, min_samples_split=2, max_features=None):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features

        self.trees = []
        self.feature_importances_ = None  # Global feature importance

    def fit(self, X, y):
        """
        Trains the Random Forest using Bootstrap Aggregating (Bagging).
        """
        self.trees = []
        n_samples, n_features = X.shape
        self.feature_importances_ = np.zeros(n_features)

        # Default max_features to sqrt(n_features) if not set (standard for RF)
        if self.max_features is None:
            # Cast to int because it's an index count
            self.max_features = int(np.sqrt(n_features))

        print(f"Training Random Forest with {self.n_estimators} trees...")

        for i in range(self.n_estimators):
            # 1. Bootstrap Sampling (Sampling with replacement)
            # We select n_samples random indices, allowing duplicates
            idxs = np.random.choice(n_samples, n_samples, replace=True)
            X_sample = X[idxs]
            y_sample = y[idxs]

            # 2. Train a Decision Tree on this sample
            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=self.max_features
            )
            tree.fit(X_sample, y_sample)

            # 3. Store the tree
            self.trees.append(tree)

            # 4. Aggregate feature importances
            self.feature_importances_ += tree.feature_importances_

            # Optional: Simple progress print
            if (i + 1) % 5 == 0 or i == 0:
                print(f"  Tree {i + 1}/{self.n_estimators} built.")

        # Normalize feature importances
        self.feature_importances_ /= self.n_estimators
        return self

    def predict(self, X):
        """
        Aggregates predictions from all trees (Mean).
        """
        # Collect predictions from every tree
        # Shape: (n_estimators, n_test_samples)
        tree_preds = np.array([tree.predict(X) for tree in self.trees])

        # Average across the 0-th axis (average of trees)
        # Eq (3) in your document: h(x) = 1/K * Sum(Tk(x))
        y_pred = np.mean(tree_preds, axis=0)
        return y_pred