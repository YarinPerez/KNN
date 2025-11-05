from typing import Any, Dict, Tuple

import numpy as np
from sklearn.cluster import KMeans

from text_categorizer.utils.exceptions import ModelError


def run_kmeans(
    vectors: np.ndarray, n_clusters: int, config: Dict[str, Any]
) -> Tuple[np.ndarray, KMeans, Dict[str, Any]]:
    """
    Runs K-means clustering on the provided vectors.

    Args:
        vectors (np.ndarray): Normalized feature vectors (n_samples, n_features).
        n_clusters (int): The number of clusters to form.
        config (Dict[str, Any]): Configuration dictionary for K-means parameters.

    Returns:
        Tuple[np.ndarray, KMeans, Dict[str, Any]]:
            - cluster_labels (np.ndarray): Assigned cluster labels for each sample.
            - fitted_model (KMeans): The fitted KMeans model.
            - cluster_info (Dict[str, Any]): Dictionary with centroids, inertia, and iterations.

    Raises:
        ModelError: If clustering fails or input is invalid.
    """
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise ModelError("Input vectors must be a 2D numpy array.")
    if not isinstance(n_clusters, int) or n_clusters <= 0:
        raise ModelError("n_clusters must be a positive integer.")

    try:
        kmeans_params = {
            "n_clusters": n_clusters,
            "init": config.get("init", "k-means++"),
            "n_init": config.get("n_init", 10),
            "max_iter": config.get("max_iter", 300),
            "algorithm": config.get("algorithm", "lloyd"),
            "random_state": config.get("random_state", 42),  # Ensure reproducibility
        }
        kmeans = KMeans(**kmeans_params)
        cluster_labels = kmeans.fit_predict(vectors)

        cluster_info = {
            "centroids": kmeans.cluster_centers_,
            "inertia": kmeans.inertia_,
            "n_iterations": kmeans.n_iter_,
        }

        return cluster_labels, kmeans, cluster_info

    except Exception as e:
        raise ModelError(f"Error during K-means clustering: {e}")
