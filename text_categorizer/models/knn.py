from typing import Any, Dict, Tuple

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from text_categorizer.utils.exceptions import ModelError


def train_knn(X_train: np.ndarray, y_train: np.ndarray, config: Dict[str, Any]) -> KNeighborsClassifier:
    """
    Trains a K-Nearest Neighbors (KNN) classifier.

    Args:
        X_train (np.ndarray): Training vectors (n_samples, n_features).
        y_train (np.ndarray): Training labels (n_samples,).
        config (Dict[str, Any]): Configuration dictionary for KNN parameters.

    Returns:
        KNeighborsClassifier: The fitted KNN classifier.

    Raises:
        ModelError: If training fails or input is invalid.
    """
    if not isinstance(X_train, np.ndarray) or X_train.ndim != 2:
        raise ModelError("X_train must be a 2D numpy array.")
    if not isinstance(y_train, np.ndarray) or y_train.ndim != 1:
        raise ModelError("y_train must be a 1D numpy array.")
    if len(X_train) != len(y_train):
        raise ModelError("X_train and y_train must have the same number of samples.")

    try:
        knn_params = {
            "n_neighbors": config.get("n_neighbors", 5),
            "weights": config.get("weights", "distance"),
            "metric": config.get("metric", "euclidean"),
        }
        knn_model = KNeighborsClassifier(**knn_params)
        knn_model.fit(X_train, y_train)
        return knn_model

    except Exception as e:
        raise ModelError(f"Error during KNN training: {e}")


def predict_knn(model: KNeighborsClassifier, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Predicts using a trained KNN classifier.

    Args:
        model (KNeighborsClassifier): The fitted KNN classifier.
        X_test (np.ndarray): Test vectors (n_samples, n_features).

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - predictions (np.ndarray): Predicted labels for each sample.
            - probabilities (np.ndarray): Predicted probabilities for each sample.

    Raises:
        ModelError: If prediction fails or input is invalid.
    """
    if not isinstance(model, KNeighborsClassifier):
        raise ModelError("Input model must be a fitted KNeighborsClassifier instance.")
    if not isinstance(X_test, np.ndarray) or X_test.ndim != 2:
        raise ModelError("X_test must be a 2D numpy array.")

    try:
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        return predictions, probabilities

    except Exception as e:
        raise ModelError(f"Error during KNN prediction: {e}")
