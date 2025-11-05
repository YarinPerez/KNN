from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from text_categorizer.utils.exceptions import ModelError


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, labels: List[str], config: Optional[Dict[str, Any]] = None
) -> plt.Figure:
    """
    Plots a confusion matrix.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_pred (np.ndarray): Predicted labels.
        labels (List[str]): List of label names for the axes.
        config (Optional[Dict[str, Any]]): Visualization configuration (e.g., figsize, dpi).

    Returns:
        plt.Figure: Matplotlib figure object.

    Raises:
        ModelError: If input arrays are invalid.
    """
    if not isinstance(y_true, np.ndarray) or not isinstance(y_pred, np.ndarray):
        raise ModelError("Input labels must be numpy arrays.")
    if y_true.shape != y_pred.shape:
        raise ModelError("Ground truth and predicted labels must have the same shape.")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        raise ModelError("Labels must be a list of strings.")

    if config is None:
        config = {}

    figsize = config.get("figsize", (10, 8))
    dpi = config.get("dpi", 300)

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=labels, columns=labels)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Confusion Matrix")
    ax.set_ylabel("True Label")
    ax.set_xlabel("Predicted Label")

    return fig
