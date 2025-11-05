from typing import Dict, List

import numpy as np
from sklearn import metrics

from text_categorizer.utils.exceptions import ModelError


def calculate_clustering_purity(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculates the clustering purity score.

    Purity is a measure of the extent to which clusters contain a single class.
    Higher is better.

    Args:
        y_true (np.ndarray): Ground truth class labels.
        y_pred (np.ndarray): Predicted cluster labels.

    Returns:
        float: The purity score (between 0.0 and 1.0).

    Raises:
        ModelError: If input arrays are invalid.
    """
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise ModelError("Input labels must be numpy arrays.")
    if y_true.shape != y_pred.shape:
        raise ModelError("Ground truth and predicted labels must have the same shape.")

    # Compute confusion matrix
    contingency_matrix = metrics.cluster.contingency_matrix(y_true, y_pred)
    # Return purity
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, metric_names: List[str]) -> Dict[str, float]:
    """
    Calculates various evaluation metrics for classification or clustering.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_pred (np.ndarray): Predicted labels.
        metric_names (List[str]): List of metric names to calculate (e.g., 'accuracy', 'f1_score', 'purity').

    Returns:
        Dict[str, float]: A dictionary mapping metric names to their calculated values.

    Raises:
        ModelError: If input arrays are invalid or an unsupported metric is requested.
    """
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise ModelError("Input labels must be numpy arrays.")
    if y_true.shape != y_pred.shape:
        raise ModelError("Ground truth and predicted labels must have the same shape.")

    results = {}
    for metric_name in metric_names:
        if metric_name == "accuracy":
            results["accuracy"] = metrics.accuracy_score(y_true, y_pred)
        elif metric_name == "f1_score":
            results["f1_score"] = metrics.f1_score(y_true, y_pred, average="weighted")
        elif metric_name == "precision":
            results["precision"] = metrics.precision_score(y_true, y_pred, average="weighted")
        elif metric_name == "recall":
            results["recall"] = metrics.recall_score(y_true, y_pred, average="weighted")
        elif metric_name == "purity":
            results["purity"] = calculate_clustering_purity(y_true, y_pred)
        else:
            raise ModelError(f"Unsupported metric: {metric_name}")
    return results
