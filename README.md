# Text Categorization, Clustering, and Classification System

## Project Overview
This project implements a text categorization system that demonstrates unsupervised clustering (K-means) and supervised classification (KNN) techniques. It processes text sentences, applies machine learning algorithms, and provides a comparative analysis of clustering versus classification approaches. The system is designed with a modular architecture, robust configuration management, and comprehensive logging.

## Features
- **Data Pipeline:** Complete pipeline for text preprocessing, vectorization, and normalization.
- **K-means Clustering:** Unsupervised category discovery with K-means (k=3).
- **KNN Classification:** Supervised prediction using KNN.
- **Comparative Analysis:** Side-by-side performance evaluation of clustering and classification.
- **Visualization:** Clear visualizations of results, cluster characteristics, and performance metrics.
- **Configuration Management:** Externalized parameters via YAML files for reproducibility.
- **Logging & Error Handling:** Robust logging and custom exception hierarchy.

## Installation

### Prerequisites
- Python 3.8+
- `uv` for virtual environment management (recommended)

### Setup with `uv`
1. **Create a virtual environment:**
   ```bash
   uv venv
   ```
2. **Activate the virtual environment:**
   For Windows (PowerShell):
   ```bash
   .\.venv\Scripts\Activate.ps1
   ```
   For Linux/macOS (Bash/Zsh):
   ```bash
   source ./.venv/bin/activate
   ```
3. **Install core dependencies and the project in editable mode:**
   ```bash
   uv pip install -r requirements.txt
   uv pip install -e .
   ```

## Usage

### Configuration
The project uses YAML files for managing configuration parameters, located in the `config/` directory.

*   `config/default_config.yaml`: This file contains the default parameters for the entire pipeline, including settings for data loading, preprocessing, vectorization, model training (K-means and KNN), and evaluation. It serves as a baseline configuration for running the system.
*   `config/experiment_config.yaml`: This file is intended for custom experiments. Users can modify this file or create new ones to test different parameters or configurations without altering the default settings. When running `run_pipeline.py`, you can specify a different configuration file using the `--config` argument.

#### Configuration Parameters Explained

The `config/default_config.yaml` file centralizes all configurable parameters for the text categorization pipeline. Here's a breakdown of what each section and its parameters control:

##### `project`
General project settings.
- `name`: (string) The name of the project.
- `version`: (string) The version of the project.
- `random_seed`: (integer) A seed for random number generators to ensure reproducibility of results.

##### `data`
Settings related to data loading and initial processing.
- `input_file`: (string) Path to the raw CSV file containing sentences and their true labels.
- `categories`: (list of strings) A list of expected categories in the dataset (e.g., "Sports", "Politics", "Technology").
- `test_size`: (float) The proportion of the dataset to be used as the test set for supervised models (e.g., KNN).
- `min_sentence_length`: (integer) Minimum number of words a sentence must have to be included.
- `max_sentence_length`: (integer) Maximum number of words a sentence can have to be included.

##### `preprocessing`
Controls text cleaning and normalization steps.
- `lowercase`: (boolean) Whether to convert all text to lowercase.
- `remove_punctuation`: (boolean) Whether to remove punctuation from the text.
- `remove_stopwords`: (boolean) Whether to remove common stopwords (e.g., "the", "is").
- `apply_lemmatization`: (boolean) Whether to apply lemmatization (reducing words to their base form).
- `stopwords_language`: (string) The language for stopwords removal (e.g., "english").

##### `vectorization`
Defines how text is converted into numerical vectors.
- `method`: (string) The vectorization method to use (e.g., "tfidf", "embeddings").
- `tfidf`: Parameters specific to the TF-IDF vectorization method.
    - `max_features`: (integer) The maximum number of features (words) to consider for TF-IDF.
    - `ngram_range`: (list of integers) The lower and upper bound for the n-grams to be extracted (e.g., `[1, 2]` for unigrams and bigrams).
    - `min_df`: (integer/float) When building the vocabulary, ignore terms that have a document frequency strictly lower than the given threshold.
    - `max_df`: (integer/float) When building the vocabulary, ignore terms that have a document frequency strictly higher than the given threshold.
- `embeddings`: Parameters specific to sentence embedding methods.
    - `model`: (string) The pre-trained model to use for generating sentence embeddings.
- `normalization`:
    - `method`: (string) The method to normalize vectors (e.g., "standard" for StandardScaler).

##### `kmeans`
Parameters for the K-means clustering algorithm.
- `n_clusters`: (integer) The number of clusters to form.
- `n_init`: (integer) Number of times the K-means algorithm will be run with different centroid seeds.
- `max_iter`: (integer) Maximum number of iterations of the K-means algorithm for a single run.
- `algorithm`: (string) The algorithm to use for K-means computation (e.g., "lloyd", "elkan").
- `cluster_labels`: (list of strings) Custom labels to assign to the clusters for better interpretability.

##### `knn`
Parameters for the K-Nearest Neighbors classification algorithm.
- `n_neighbors`: (integer) Number of neighbors to use for classification.
- `metric`: (string) The distance metric to use (e.g., "euclidean", "cosine").
- `weights`: (string) Weight function used in prediction (e.g., "uniform", "distance").

##### `evaluation`
Settings for model evaluation.
- `metrics`: (list of strings) A list of performance metrics to calculate (e.g., "accuracy", "precision", "recall", "f1_score", "purity").
- `top_n_features`: (integer) Number of top features/keywords to extract for cluster analysis.

##### `visualization`
Controls how plots and charts are generated.
- `plot_format`: (string) The file format for saving plots (e.g., "png", "jpeg").
- `dpi`: (integer) The resolution of the saved plots in dots per inch.
- `figsize`: (list of integers) The width and height of the figures in inches.
- `dimensionality_reduction`: (string) The technique used to reduce dimensions for visualization (e.g., "tsne", "pca").

##### `logging`
Configures the application's logging behavior.
- `level`: (string) The minimum logging level to capture (e.g., "INFO", "DEBUG", "WARNING", "ERROR").
- `format`: (string) The format string for log messages.
- `file`: (string) The path to the log file.
- `console`: (boolean) Whether to output log messages to the console.

##### `caching`
Settings for caching intermediate results to speed up pipeline execution.
- `enabled`: (boolean) Whether caching is enabled.
- `cache_dir`: (string) The directory where cached files will be stored.
- `invalidate_on_config_change`: (boolean) Whether to invalidate the cache if the configuration file changes.


## Understanding the Pipeline and Results

This project implements a comprehensive text categorization pipeline that takes raw text data through several stages to perform both unsupervised clustering and supervised classification. The `run_pipeline.py` script orchestrates this entire process, generating various intermediate and final results, culminating in a detailed Markdown analysis report.

### Pipeline Stages:
1.  **Data Loading:** Loads initial and test datasets from `data/raw/sentences.csv` and `data/raw/test_sentences.csv` respectively. These datasets contain sentences and their corresponding true labels (e.g., Sports, Politics, Technology).
2.  **Preprocessing:** Cleans, tokenizes, and normalizes the text data. This involves converting text to lowercase, removing punctuation, and optionally removing stopwords and applying lemmatization. The processed data is saved to `data/processed/preprocessed_dataset.csv`.
3.  **Vectorization:** Converts the preprocessed text into numerical feature vectors using TF-IDF (Term Frequency-Inverse Document Frequency). These vectors represent the textual content in a format suitable for machine learning algorithms. The vectors and related models (e.g., TF-IDF vectorizer, scaler) are saved in the `data/vectors/` directory.
4.  **K-means Clustering:** Applies the K-means algorithm to group similar sentences into clusters (k=3). This is an unsupervised learning approach to discover inherent categories within the data. The clustering results, including assigned cluster labels, model, and analysis (e.g., top keywords per cluster), are saved in `data/results/`.
5.  **KNN Classification:** Trains a K-Nearest Neighbors (KNN) classifier on the original dataset (using true labels) and then predicts categories for the test dataset. This is a supervised learning approach. The trained KNN model and predictions for the test set are saved.
6.  **Evaluation & Visualization:** Calculates various performance metrics for both K-means and KNN (e.g., purity, accuracy, precision, recall, F1-score). It also generates visualizations such as cluster plots and confusion matrices to help understand model performance and cluster characteristics. These are saved in the `results/` directory.

### Key Results Generated:
*   **Processed Datasets (`data/processed/`):**
    *   `initial_dataset.csv`: The loaded dataset before any processing.
    *   `preprocessed_dataset.csv`: The dataset after cleaning, tokenization, and normalization.
    *   `dataset_with_clusters.csv`: The initial dataset augmented with the assigned K-means cluster labels.
    *   `test_dataset_with_predictions.csv`: The test dataset with predicted labels from the KNN classifier.

*   **Vectorization Models & Data (`data/vectors/`):**
    *   `vectors.npy`: The numerical feature vectors generated from the text data.
    *   `tfidf_vectorizer.pkl`: The fitted TF-IDF vectorizer model (if TF-IDF method is used).
    *   `scaler.pkl`: The fitted vector scaler model (e.g., StandardScaler).
    *   `feature_names.json`: A JSON file containing the feature names (e.g., words) used by the TF-IDF vectorizer.

*   **Model Outputs & Metrics (`data/results/`):**
    *   `kmeans_model.pkl`: The trained K-means clustering model.
    *   `kmeans_cluster_info.json`: Information about the K-means clusters, including centroids and iteration details.
    *   `kmeans_cluster_analysis.json`: Detailed analysis of K-means clusters, such as top keywords per cluster.
    *   `kmeans_metrics.json`: Performance metrics for K-means clustering (e.g., purity).
    *   `knn_model.pkl`: The trained K-Nearest Neighbors classification model.
    *   `knn_metrics.json`: Performance metrics for KNN classification (e.g., accuracy, precision, recall, F1-score).

*   **Visualizations (`results/`):**
    *   `clusters_kmeans_labels.png`: A 2D visualization of the K-means clusters (e.g., using t-SNE for dimensionality reduction).
    *   `confusion_matrix_kmeans.png`: A confusion matrix showing the alignment between true labels and K-means cluster assignments.
    *   `confusion_matrix_knn.png`: A confusion matrix showing the performance of the KNN classifier against true labels.

*   **Project Explanation (`docs/project_explanation.md`):**
    *   A comprehensive Markdown file summarizing the pipeline execution, key findings, metrics, and embedded visualizations.

These outputs collectively provide a comprehensive view of the text categorization process, from raw data to model evaluation and insights.

## Project Structure

```
text_categorizer/
├── __init__.py
├── config.py              # Configuration management
├── data/
│   ├── __init__.py
│   ├── loader.py          # Data loading and validation
│   └── storage.py         # Data persistence
├── preprocessing/
│   ├── __init__.py
│   ├── cleaner.py         # Text cleaning
│   ├── tokenizer.py       # Tokenization
│   └── normalizer.py      # Text normalization
├── vectorization/
│   ├── __init__.py
│   ├── tfidf.py           # TF-IDF vectorizer
│   ├── embeddings.py      # Sentence embeddings
│   └── scaler.py          # Vector normalization
├── models/
│   ├── __init__.py
│   ├── kmeans.py          # K-means clustering
│   └── knn.py             # KNN classification
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py         # Performance metrics
│   └── analysis.py        # Comparative analysis
├── visualization/
│   ├── __init__.py
│   ├── clusters.py        # Cluster visualization
│   └── performance.py     # Performance charts
└── utils/
    ├── __init__.py
    ├── logger.py          # Logging utilities
    └── exceptions.py      # Custom exceptions

scripts/
├── run_pipeline.py        # CLI interface
└── generate_report.py     # Report generation

config/
├── default_config.yaml    # Default parameters
└── experiment_config.yaml # Custom experiments

data/
├── raw/                   # Original datasets
├── processed/             # Preprocessed data
├── vectors/               # Vectorized data
└── results/               # Model outputs

logs/                      # Application logs
tests/                     # Unit and integration tests
requirements.txt
README.md
setup.py
```

## Deliverables

### Code Deliverables
1. Data collection and preprocessing module
2. Vectorization and normalization module
3. K-means clustering implementation
4. KNN classification implementation
5. Evaluation and visualization module
6. Main execution script or notebook

### Documentation Deliverables
1. README with setup instructions (this file)
2. Requirements.txt with dependencies
3. API documentation for key functions
4. Results report with findings and insights

### Data Deliverables
1. Original dataset (30-50 sentences with labels)
2. Preprocessed dataset
3. Vectorized dataset
4. Test dataset for KNN
5. Results files (metrics, confusion matrices)

### Visualization Deliverables
1. Cluster visualization (2D/3D scatter plot)
2. Confusion matrices (K-means vs original, KNN vs K-means)
3. Feature importance charts
4. Performance comparison charts

## Development Plan
Refer to `docs/PLANNING.MD` for the detailed development timeline and milestones.

## Product Requirements
Refer to `docs/PRD.md` for detailed product requirements and acceptance criteria.

## Walkthrough Example: Running the Text Categorization Pipeline

This section provides a step-by-step guide on how to execute the text categorization pipeline and understand its outputs.

### 1. Ensure Environment Setup

Before running the pipeline, make sure your Python environment is set up as described in the [Installation](#installation) section. This includes activating the virtual environment and installing all dependencies.

```bash
# Activate the virtual environment (Windows PowerShell example)
.\.venv\Scripts\Activate.ps1

# Install core dependencies and the project in editable mode (if not already done)
uv pip install -r requirements.txt
uv pip install -e .
```

### 2. Execute the Pipeline

The entire text categorization and analysis pipeline can be run using the `run_pipeline.py` script with the default configuration.

```bash
C:/25D/L16/KNN/.venv/Scripts/python.exe scripts/run_pipeline.py --config config/default_config.yaml
```

**What happens during execution:**

The script will perform the following actions, logging its progress to the console and `logs/pipeline.log`:

*   **Data Loading:** It loads the raw sentences from `data/raw/sentences.csv` and `data/raw/test_sentences.csv`.
*   **Preprocessing:** Each sentence undergoes cleaning (lowercasing, punctuation removal), tokenization, and normalization. The processed data is saved to `data/processed/preprocessed_dataset.csv`.
*   **Vectorization:** The preprocessed text is converted into numerical TF-IDF vectors. These vectors, along with the fitted TF-IDF vectorizer and scaler, are saved in `data/vectors/`.
*   **K-means Clustering:** The K-means algorithm is applied to the vectorized data to group sentences into 3 clusters. The model, cluster assignments, and analysis (e.g., top keywords per cluster) are saved in `data/results/`.
*   **K-means Evaluation & Visualization:** Performance metrics (like purity) are calculated, and visualizations are generated:
    *   `results/clusters_kmeans_labels.png`: A 2D plot showing the K-means clusters.
    *   `results/confusion_matrix_kmeans.png`: A confusion matrix comparing K-means clusters to true labels.
*   **KNN Classification:** A K-Nearest Neighbors classifier is trained on the original labeled data and used to predict categories for the test dataset. The trained model and predictions are saved.
*   **KNN Evaluation & Visualization:** Performance metrics (accuracy, precision, recall, F1-score) are calculated, and a confusion matrix is generated:
    *   `results/confusion_matrix_knn.png`: A confusion matrix showing KNN predictions against true labels.
*   **Markdown Report Generation:** A comprehensive markdown report (`results/analysis_report.md`) is generated, summarizing all steps, metrics, and embedding the generated visualizations.

### 3. Review the Outputs

After the pipeline completes, you can examine the generated files to understand the project's results.

#### a. Visualizations

The `results/` directory contains the generated plots:

*   **K-means Cluster Visualization (`results/clusters_kmeans_labels.png`):**
    This plot shows the sentences projected into a 2D space (using t-SNE for dimensionality reduction) and colored according to their assigned K-means cluster. It helps visualize how the unsupervised algorithm grouped the data.

    ![K-means Cluster Visualization](results/clusters_kmeans_labels.png)

*   **K-means Confusion Matrix (`results/confusion_matrix_kmeans.png`):**
    This heatmap illustrates the alignment between the K-means clusters and the original true labels. Rows represent true categories, and columns represent K-means clusters. A strong diagonal indicates good alignment.

    ![K-means Confusion Matrix](results/confusion_matrix_kmeans.png)

*   **KNN Confusion Matrix (`results/confusion_matrix_knn.png`):**
    This confusion matrix shows the performance of the KNN classifier. Rows represent the true categories of the test sentences, and columns represent the categories predicted by the KNN model. It helps identify where the model is performing well and where it's making errors.

    ![KNN Confusion Matrix](results/confusion_matrix_knn.png)

#### b. Detailed Analysis Report

For a complete overview of the pipeline's execution, including detailed metrics, top keywords per cluster, and a comparative analysis, refer to the generated markdown report:

*   `results/analysis_report.md`

This report consolidates all findings and provides a narrative explanation of the results.

## Deeper Dive into K-means vs. KNN: Understanding the Results

This section provides a more in-depth look at the performance of K-means clustering and KNN classification, explaining the observed results and their implications.

### K-means Clustering: Unsupervised Grouping

K-means is an **unsupervised** learning algorithm designed to discover inherent groupings (clusters) within data without prior knowledge of labels. It aims to partition `n` observations into `k` clusters where each observation belongs to the cluster with the nearest mean (centroid).

    **K-Means Metrics:**
    ```json
    {
      "purity": 0.7333333333333333
    }

A purity score of `0.7333` indicates that the clusters identified by K-means show a reasonable alignment with the original, human-assigned categories (Sports, Politics, Technology). While not perfect, it suggests that the inherent structure of the text data, as represented by TF-IDF vectors, has some natural separation that K-means can identify. K-means can still struggle when:
    *   The true clusters are not spherical or of similar variance.
    *   The feature representation (TF-IDF in this case) does not sufficiently capture the semantic nuances that define the true categories.
    *   The dataset size is small, leading to less robust cluster formation.

#### Visualizing K-means Clusters vs. True Labels

To understand this better, compare the t-SNE visualizations:

t-SNE (t-Distributed Stochastic Neighbor Embedding) is a dimensionality reduction technique particularly well-suited for the visualization of high-dimensional datasets. It maps high-dimensional data to a lower-dimensional space (typically 2D or 3D) in such a way that similar data points are modeled by nearby points and dissimilar data points are modeled by distant points with high probability. This makes it excellent for visualizing clusters and the overall structure of complex data, like the TF-IDF vectors of text. In these plots, each point represents a sentence, and its position relative to other points indicates its similarity in the high-dimensional feature space.

*   **t-SNE Visualization: True Labels** (`results/tsne_true_labels.png`)

![t-SNE Visualization: True Labels](results/tsne_true_labels.png)
This plot shows sentences colored by their actual categories. Ideally, distinct, well-separated groups for Sports, Politics, and Technology would be visible.

*   **t-SNE Visualization: K-means Clusters** (`results/tsne_kmeans_clusters.png`)

![t-SNE Visualization: K-means Clusters](results/tsne_kmeans_clusters.png)
This plot shows the same sentences, but colored by the clusters K-means identified. The visual differences between this and the "True Labels" plot highlight the discrepancy between the algorithm's discovered clusters and the actual categories.

#### K-means Confusion Matrix Explained

The K-means confusion matrix (`results/confusion_matrix_kmeans.png`) further illustrates the distribution of true labels across the K-means clusters.

![K-means Confusion Matrix](results/confusion_matrix_kmeans.png)
A "confused" matrix (where values are spread across rows/columns rather than concentrated on the diagonal) directly reflects the purity score, indicating that sentences from a single true category are often distributed across multiple K-means clusters, and vice-versa.

### K-Nearest Neighbors (KNN) Classification: Supervised Prediction

KNN is a **supervised** learning algorithm that requires labeled data for training. It classifies a new data point by finding the `k` nearest data points in the training set and assigning the new point the most frequent label among its neighbors.

    **KNN Metrics:**
    ```json
    {
      "accuracy": 1.0,
      "precision": 1.0,
      "recall": 1.0,
      "f1_score": 1.0
    }

The KNN model achieved perfect scores across all metrics (`1.0000`). This is a significant improvement over K-means purity and is expected because KNN leverages the actual labels during its training phase. By learning from explicitly labeled examples, KNN can establish clear decision boundaries that accurately separate the categories, leading to highly accurate predictions on the test set.

#### Visualizing KNN Predictions

*   **t-SNE Visualization: KNN Predictions (Test Set)** (`results/tsne_knn_predictions.png`)

![t-SNE Visualization: KNN Predictions (Test Set)](results/tsne_knn_predictions.png)
This plot shows the test sentences colored by the categories predicted by the KNN model. The clear separation of colors in this visualization demonstrates the classifier's effectiveness in distinguishing between the different categories.

#### KNN Confusion Matrix Explained

The KNN confusion matrix (`results/confusion_matrix_knn.png`) directly reflects the classifier's performance.

![KNN Confusion Matrix](results/confusion_matrix_knn.png)
With perfect scores, this matrix would show all values concentrated along the diagonal, indicating that all test sentences were correctly classified into their true categories.

### Key Differences and Takeaways

| Feature             | K-means Clustering (Unsupervised)                               | KNN Classification (Supervised)                                   |
| :------------------ | :-------------------------------------------------------------- | :---------------------------------------------------------------- |
| **Goal**            | Discover inherent groupings in data                             | Predict labels for new data based on learned patterns             |
| **Training Data**   | Unlabeled data                                                  | Labeled data (features + corresponding labels)                    |
| **Output**          | Cluster assignments (e.g., Cluster 0, Cluster 1, Cluster 2)     | Predicted class labels (e.g., Sports, Politics, Technology)       |
| **Use Case**        | Exploratory data analysis, anomaly detection, data compression  | Spam detection, image recognition, medical diagnosis              |
| **Performance here**| Moderate purity (0.7333) indicates reasonable alignment with true labels   | High accuracy (1.0000) due to supervised learning                 |

**Why the difference in performance?**
The stark difference in performance highlights the fundamental distinction between unsupervised and supervised learning. K-means, without access to true labels, attempts to find patterns solely based on feature similarity, which in this case, did not perfectly align with the predefined categories. KNN, on the other hand, directly learns from the provided labels, enabling it to build a highly accurate model for classification when such labels are available and representative. This project demonstrates that while unsupervised methods can offer initial insights into data structure, supervised methods generally yield superior performance for well-defined classification tasks with sufficient labeled data.

It is important to note that a perfect accuracy of 1.0000 for the KNN model, while seemingly ideal, can sometimes indicate potential issues such as:
*   **Overfitting:** The model might have learned the training data too precisely, including noise, which could lead to poor generalization on new, unseen data.
*   **Data Leakage:** Information from the test set might have inadvertently influenced the training process. This is a common pitfall where data that should only be available during testing is used during training.
*   **Simple Dataset:** The dataset might be exceptionally simple, with categories that are perfectly separable in the feature space, making the classification task trivial.
*   **Small Dataset:** With very small datasets, it's statistically easier to achieve perfect scores, potentially by chance or due to specific data splits.

Further investigation, such as using cross-validation, expanding the dataset, or carefully reviewing the data pipeline for any leakage, would be beneficial to confirm the robustness and generalizability of this high accuracy.

### Configuration
The project uses YAML files for managing configuration parameters, located in the `config/` directory.

*   `config/default_config.yaml`: This file contains the default parameters for the entire pipeline, including settings for data loading, preprocessing, vectorization, model training (K-means and KNN), and evaluation. It serves as a baseline configuration for running the system.
*   `config/experiment_config.yaml`: This file is intended for custom experiments. Users can modify this file or create new ones to test different parameters or configurations without altering the default settings. When running `run_pipeline.py`, you can specify a different configuration file using the `--config` argument.
