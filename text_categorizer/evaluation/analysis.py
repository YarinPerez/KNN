import numpy as np
import pandas as pd
from typing import List, Dict, Any

from text_categorizer.utils.exceptions import ModelError

def analyze_clusters(vectors: np.ndarray, cluster_labels: np.ndarray, feature_names: List[str], top_n: int = 10) -> Dict[str, Any]:
    """
    Analyzes cluster characteristics, such as top keywords per cluster.

    Args:
        vectors (np.ndarray): Feature vectors (e.g., TF-IDF matrix).
        cluster_labels (np.ndarray): Assigned cluster labels for each sample.
        feature_names (List[str]): List of feature names (e.g., vocabulary from TF-IDF).
        top_n (int): Number of top features to retrieve per cluster.

    Returns:
        Dict[str, Any]: A dictionary containing cluster analysis results.
            - 'top_features': A dictionary where keys are cluster IDs and values are lists of top feature names.
            - 'cluster_sizes': A dictionary where keys are cluster IDs and values are the number of samples in each cluster.

    Raises:
        ModelError: If input arrays are invalid or analysis fails.
    """
    if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
        raise ModelError("Input vectors must be a 2D numpy array.")
    if not isinstance(cluster_labels, np.ndarray) or cluster_labels.ndim != 1:
        raise ModelError("Input cluster_labels must be a 1D numpy array.")
    if vectors.shape[0] != cluster_labels.shape[0]:
        raise ModelError("Number of samples in vectors and cluster_labels must match.")
    if not isinstance(feature_names, list) or not all(isinstance(f, str) for f in feature_names):
        raise ModelError("feature_names must be a list of strings.")
    if vectors.shape[1] != len(feature_names):
        raise ModelError("Number of features in vectors must match the length of feature_names.")

    analysis_results = {
        "top_features": {},
        "cluster_sizes": {},
    }

    unique_clusters = np.unique(cluster_labels)

    for cluster_id in unique_clusters:
        # Get samples belonging to the current cluster
        cluster_samples_indices = np.where(cluster_labels == cluster_id)[0]
        cluster_vectors = vectors[cluster_samples_indices]

        analysis_results["cluster_sizes"][int(cluster_id)] = len(cluster_samples_indices)

        if len(cluster_samples_indices) == 0:
            analysis_results["top_features"][int(cluster_id)] = []
            continue

        # Calculate the mean vector for the cluster
        cluster_centroid = np.mean(cluster_vectors, axis=0)

        # Get top features for this cluster
        top_feature_indices = cluster_centroid.argsort()[-top_n:][::-1]
        top_feature_names = [feature_names[i] for i in top_feature_indices]
        analysis_results["top_features"][int(cluster_id)] = top_feature_names

    return analysis_results

def compare_methods(clustering_results: Dict[str, Any], classification_results: Dict[str, Any]) -> pd.DataFrame:
    """
    Compares clustering vs classification performance.

    Args:
        clustering_results (Dict[str, Any]): K-means results and metrics.
        classification_results (Dict[str, Any]): KNN results and metrics.

    Returns:
        pd.DataFrame: Comparison DataFrame with side-by-side metrics.
    """
    comparison_data = {
        "Metric": [],
        "Clustering": [],
        "Classification": []
    }

    # Assuming both results dicts have similar metric keys
    for metric_name in clustering_results.keys():
        if metric_name in classification_results:
            comparison_data["Metric"].append(metric_name)
            comparison_data["Clustering"].append(clustering_results[metric_name])
            comparison_data["Classification"].append(classification_results[metric_name])
    
    return pd.DataFrame(comparison_data)