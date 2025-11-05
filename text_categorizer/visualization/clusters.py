from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from text_categorizer.utils.exceptions import ModelError


def plot_clusters(
    vectors: np.ndarray, labels: np.ndarray, method: str = "tsne", config: Optional[Dict[str, Any]] = None
) -> plt.Figure:
    """
    Visualizes clusters in 2D space using dimensionality reduction.

    Args:
        vectors (np.ndarray): High-dimensional vectors.
        labels (np.ndarray): Cluster or category labels.
        method (str): Dimensionality reduction method ('pca', 'tsne'). Defaults to 'tsne'.
        config (Optional[Dict[str, Any]]): Visualization configuration (e.g., figsize, dpi).

    Returns:
        plt.Figure: Matplotlib figure object.

    Raises:
        ModelError: If input arrays are invalid or an unsupported method is provided.
    """
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise ModelError("Input vectors must be a 2D numpy array.")
    if not isinstance(labels, np.ndarray) or labels.ndim != 1:
        raise ModelError("Input labels must be a 1D numpy array.")
    if vectors.shape[0] != labels.shape[0]:
        raise ModelError("Number of samples in vectors and labels must match.")

    if config is None:
        config = {}

    figsize = config.get("figsize", (12, 8))
    dpi = config.get("dpi", 300)

    # Perform dimensionality reduction
    if method == "pca":
        reducer = PCA(n_components=2, random_state=config.get("random_state", 42))
    elif method == "tsne":
        reducer = TSNE(
            n_components=2, random_state=config.get("random_state", 42), perplexity=min(5, vectors.shape[0] - 1)
        )  # perplexity must be less than n_samples
    else:
        raise ModelError(f"Unsupported dimensionality reduction method: {method}. Choose 'pca' or 'tsne'.")

    try:
        reduced_vectors = reducer.fit_transform(vectors)
    except Exception as e:
        raise ModelError(f"Error during dimensionality reduction with {method}: {e}")

    # Plotting
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    unique_labels = np.unique(labels)
    for label in unique_labels:
        mask = labels == label
        ax.scatter(reduced_vectors[mask, 0], reduced_vectors[mask, 1], label=f"Cluster {label}", alpha=0.7)

    ax.set_title(f"Cluster Visualization ({method.upper()})")
    ax.set_xlabel(f"{method.upper()} Component 1")
    ax.set_ylabel(f"{method.upper()} Component 2")
    ax.legend()
    ax.grid(True)

    return fig
