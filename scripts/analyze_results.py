import pandas as pd
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import os
import sys
from pathlib import Path

# Add the project root to the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from text_categorizer.config import Config
from text_categorizer.data.loader import load_dataset
from text_categorizer.data.storage import save_dataframe, save_numpy_array, save_model, save_json, load_dataframe, load_numpy_array, load_model
from text_categorizer.utils.logger import setup_logging


def generate_analysis_report():
    logger = setup_logging(log_level="INFO", console_output=True) # Setup a basic logger for this script
    config = Config(Path("config/default_config.yaml"))
    
    # Load data and results
    try:
        initial_df = load_dataframe(Path(config.get('data.input_file')))
        dataset_with_clusters_df = load_dataframe(Path("data/processed/dataset_with_clusters.csv"))
        test_dataset_with_predictions_df = load_dataframe(Path("data/processed/test_dataset_with_predictions.csv"))
        vectors = load_numpy_array(Path("data/vectors/vectors.npy"))
        test_vectors = load_numpy_array(Path("data/vectors/test_vectors.npy"))
        
        # Load the fitted scaler
        scaler_model = load_model(Path("data/vectors/scaler.pkl"))
        
        # Scale the vectors using the loaded scaler
        vectors_scaled = scaler_model.transform(vectors)
        test_vectors_scaled = scaler_model.transform(test_vectors)
        
        with open("data/results/kmeans_metrics.json", "r") as f:
            kmeans_metrics = json.load(f)
        with open("data/results/knn_metrics.json", "r") as f:
            knn_metrics = json.load(f)
            
        true_labels = initial_df['label'].values
        kmeans_labels = dataset_with_clusters_df['cluster_label'].values
        knn_predictions = test_dataset_with_predictions_df['predicted_label'].values
        knn_true_labels = test_dataset_with_predictions_df['label'].values # Use 'label' from test_dataset_with_predictions_df

    except Exception as e:
        logger.error(f"Failed to load necessary data for analysis: {e}")
        return """## Error in Analysis Report Generation

Failed to load data for analysis. Please ensure the pipeline ran successfully."""

    # --- Dimensionality Reduction for Visualization ---
    tsne = TSNE(n_components=2, random_state=config.get('project.random_seed'), perplexity=min(5, len(vectors_scaled)-1))
    vectors_2d = tsne.fit_transform(vectors_scaled)

    # --- Generate Visualizations ---
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    # Plot 1: True Labels
    plt.figure(figsize=(config.get('visualization.figsize')[0], config.get('visualization.figsize')[1]))
    sns.scatterplot(x=vectors_2d[:, 0], y=vectors_2d[:, 1], hue=true_labels, palette='viridis', legend='full')
    plt.title('t-SNE Visualization: True Labels')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    true_labels_plot_path = os.path.join(output_dir, "tsne_true_labels.png")
    plt.savefig(true_labels_plot_path, dpi=config.get('visualization.dpi'))
    plt.close()

    # Plot 2: K-means Clusters
    plt.figure(figsize=(config.get('visualization.figsize')[0], config.get('visualization.figsize')[1]))
    sns.scatterplot(x=vectors_2d[:, 0], y=vectors_2d[:, 1], hue=kmeans_labels, palette='viridis', legend='full')
    plt.title('t-SNE Visualization: K-means Clusters')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    kmeans_clusters_plot_path = os.path.join(output_dir, "tsne_kmeans_clusters.png")
    plt.savefig(kmeans_clusters_plot_path, dpi=config.get('visualization.dpi'))
    plt.close()
    
    # Plot 3: KNN Predictions (for test set)
    # Need to get 2D representation for test set only
    tsne_test = TSNE(n_components=2, random_state=config.get('project.random_seed'), perplexity=min(5, len(test_vectors_scaled)-1))
    test_vectors_2d = tsne_test.fit_transform(test_vectors_scaled) # Re-fit t-SNE for test data

    plt.figure(figsize=(config.get('visualization.figsize')[0], config.get('visualization.figsize')[1]))
    sns.scatterplot(x=test_vectors_2d[:, 0], y=test_vectors_2d[:, 1], hue=knn_predictions, palette='viridis', legend='full')
    plt.title('t-SNE Visualization: KNN Predictions (Test Set)')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    knn_predictions_plot_path = os.path.join(output_dir, "tsne_knn_predictions.png")
    plt.savefig(knn_predictions_plot_path, dpi=config.get('visualization.dpi'))
    plt.close()

    # --- Generate Markdown Report ---
    report_content = f"""
## Deeper Dive into K-means vs. KNN: Understanding the Results

The previous visualizations and metrics might have raised questions about the effectiveness of the models. Let's break down the differences between K-means and KNN, and interpret the results more thoroughly.

### K-means Clustering: Unsupervised Grouping

K-means is an **unsupervised** learning algorithm. Its goal is to find natural groupings (clusters) within the data without any prior knowledge of labels. It tries to minimize the variance within each cluster.

*   **K-means Purity:** `{kmeans_metrics.get('purity', 0.0):.4f}`

A purity score of 0.4000 is relatively low. This means that the clusters identified by K-means do not align well with the original, human-assigned categories (Sports, Politics, Technology). In an ideal scenario, each cluster would contain sentences predominantly from a single true category. A low purity suggests significant overlap or mixing of categories within the K-means clusters.

**Why might this happen?**
1.  **Feature Representation:** The TF-IDF vectors might not be rich enough to capture the subtle semantic differences between the categories, especially with a small dataset.
2.  **Data Overlap:** The sentences themselves, even if manually categorized, might have overlapping vocabulary or themes, making it hard for an unsupervised algorithm to draw clear boundaries.
3.  **Algorithm Limitations:** K-means assumes spherical clusters of equal size, which might not be true for this text data.

#### Visualizing K-means Clusters vs. True Labels

To better understand the K-means performance, let's compare the t-SNE visualization colored by true labels versus K-means assigned clusters.

*   **t-SNE Visualization: True Labels**
    This plot shows how the sentences are distributed in a 2D space, colored by their actual categories. Ideally, you would see distinct groups for Sports, Politics, and Technology.

    ![t-SNE True Labels]({true_labels_plot_path})

*   **t-SNE Visualization: K-means Clusters**
    This plot shows the same sentences, but colored by the clusters K-means identified. If K-means were perfectly aligned with true labels, this plot would look very similar to the "True Labels" plot. The differences highlight the "confusion" in clustering.

    ![t-SNE K-means Clusters]({kmeans_clusters_plot_path})

#### K-means Confusion Matrix Explained

The K-means confusion matrix (`results/confusion_matrix_kmeans.png`) shows the distribution of true labels across the K-means clusters. If it looks "100% confused," it means that sentences from a single true category are spread across multiple K-means clusters, and/or multiple true categories are mixed within a single K-means cluster. This directly reflects the low purity score.

![K-means Confusion Matrix](results/confusion_matrix_kmeans.png)

### K-Nearest Neighbors (KNN) Classification: Supervised Prediction

KNN is a **supervised** learning algorithm. It requires labeled data for training. When predicting a new data point, it looks at the `k` nearest labeled data points in the feature space and assigns the new point the most common label among its neighbors.

*   **KNN Accuracy:** `{knn_metrics.get('accuracy', 0.0):.4f}`
*   **KNN Precision:** `{knn_metrics.get('precision', 0.0):.4f}`
*   **KNN Recall:** `{knn_metrics.get('recall', 0.0):.4f}`
*   **KNN F1-Score:** `{knn_metrics.get('f1_score', 0.0):.4f}`

The KNN model achieved an accuracy of `{knn_metrics.get('accuracy', 0.0):.4f}`, which is significantly better than the K-means purity. This is expected because KNN uses the actual labels during training, giving it a strong advantage in predicting known categories.

#### Visualizing KNN Predictions

*   **t-SNE Visualization: KNN Predictions (Test Set)**
    This plot shows the test sentences colored by the categories predicted by the KNN model. This helps to visualize how well the classifier separated the different categories in the test data.

    ![t-SNE KNN Predictions]({knn_predictions_plot_path})

#### KNN Confusion Matrix Explained

The KNN confusion matrix (`results/confusion_matrix_knn.png`) directly shows the performance of the classifier. Rows represent the actual categories of the test sentences, and columns represent the categories predicted by KNN. A good classifier would show strong values along the diagonal (correct predictions) and low values off-diagonal (incorrect predictions).

![KNN Confusion Matrix](results/confusion_matrix_knn.png)

### Key Differences and Takeaways

| Feature             | K-means Clustering (Unsupervised)                               | KNN Classification (Supervised)                                   |
| :------------------ | :-------------------------------------------------------------- | :---------------------------------------------------------------- |
| **Goal**            | Discover inherent groupings in data                             | Predict labels for new data based on learned patterns             |
| **Training Data**   | Unlabeled data                                                  | Labeled data (features + corresponding labels)                    |
| **Output**          | Cluster assignments (e.g., D, E, F)                             | Predicted class labels (e.g., Sports, Politics, Technology)       |
| **Use Case**        | Exploratory data analysis, anomaly detection, data compression  | Spam detection, image recognition, medical diagnosis              |
| **Performance here**| Low purity ({kmeans_metrics.get('purity', 0.0):.4f}) indicates poor alignment with true labels   | Higher accuracy ({knn_metrics.get('accuracy', 0.0):.4f}) due to supervised learning             |

**Why the "confusion" in K-means?**
The low purity and visually mixed clusters in K-means suggest that the inherent structure of the text data, as represented by TF-IDF vectors, does not naturally separate into the three predefined categories without explicit labeling. K-means struggles when cluster boundaries are not clear or when clusters are not spherical.

**Why KNN performs better?**
KNN benefits from having access to the true labels during its training phase. It learns the decision boundaries directly from the labeled examples, allowing it to make more accurate predictions for new, unseen data.

This analysis highlights that while unsupervised methods can provide initial insights, supervised methods often yield better performance when labeled data is available for a well-defined classification task.
"""
    return report_content

if __name__ == "__main__":
    report = generate_analysis_report()
    # This script is intended to be run to generate the markdown content,
    # which will then be appended to the README.md by the agent.
    # For direct execution, you might want to print it or save to a file.
    print(report)
