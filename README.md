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

### Generating Comparative Visualizations

To generate the comparative performance visualizations (trend lines, heatmaps, and bar charts) discussed in the "Data Analysis" section, follow these steps:

1.  **Extract Metrics:** First, extract the performance metrics from the individual analysis reports into a structured JSON file.
    ```bash
    uv run python scripts/extract_metrics.py
    ```
    This will create `results/extracted_metrics.json`.

2.  **Generate Plots:** Next, run the visualization script to generate the plots based on the extracted metrics.
    ```bash
    uv run python scripts/generate_visualizations.py
    ```
    This will save `performance_trend_lines.png`, `heatmap_performance.png`, and `side_by_side_bar_charts.png` to the `results/` directory.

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
├── generate_report.py     # Report generation
├── extract_metrics.py     # Extracts performance metrics from analysis reports
└── generate_visualizations.py # Generates comparative visualizations from extracted metrics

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

## Data Analysis: K-means vs. KNN Performance

This section provides a data-driven analysis of the K-means clustering and K-Nearest Neighbors (KNN) classification performance across various configurations, specifically examining the impact of dataset size and the number of neighbors/clusters. The objective is to draw clear conclusions regarding the strengths and weaknesses of each algorithm under different data availability scenarios.

### K-means Clustering Analysis (Purity Scores)

**Observations:** K-means purity, which measures the alignment of clusters with true labels, showed interesting trends:

*   **Large Dataset (300 sentences):** Purity consistently hovered around **0.4000** across different KNN 'K' values (which do not affect K-means clustering itself). This suggests a stable intrinsic grouping by K-means for this dataset size.

*   **Medium Dataset (30 sentences):** A slight increase in purity to **0.4333** was observed. This might indicate that with fewer data points, K-means can sometimes find slightly 'purer' groupings, or it could be due to the specific data distribution in these smaller subsets.

*   **Small Dataset (9 sentences):** The highest purity of **0.4444** was achieved. This trend of increasing purity with decreasing data size for K-means could be a characteristic of the purity metric or the dataset's structure, where smaller, less complex subsets might align better with true labels.

### K-Nearest Neighbors (KNN) Classification Analysis (Accuracy Scores)

**Observations:** KNN accuracy, representing the proportion of correctly predicted labels, demonstrated a strong dependency on dataset size:

*   **Large Dataset (300 sentences):** KNN exhibited robust performance with accuracies ranging from **0.9000 to 0.9167**. Optimal accuracy (0.9167) was achieved with 2 or 5 neighbors, indicating that with sufficient data, KNN is a highly effective and stable classifier.
    *   *Example metrics for KNN (2 neighbors, 300 sentences):* Accuracy: 0.9167, Precision: 0.9206, Recall: 0.9167, F1-Score: 0.9174.

*   **Medium Dataset (30 sentences):** Accuracy significantly dropped to a range of **0.3333 to 0.6667**. The best performance (0.6667) was with 2 neighbors, but increasing neighbors to 5 led to lower accuracy (0.3333). This highlights KNN's sensitivity to data sparsity, as its ability to find relevant neighbors diminishes with fewer training examples.

*   **Small Dataset (9 sentences):** KNN struggled considerably, with accuracies between **0.0000 and 0.3333**. A 0.0000 accuracy with 3 neighbors indicates a complete failure in classification. This severely degraded performance underscores the necessity of sufficient data density for KNN to form meaningful neighborhoods.

### Comparative Summary

| Metric \ Sample Size | 300 sentences        | 30 sentences         | 9 sentences          |
|:----------------------|:---------------------|:---------------------|:---------------------|
| **K-means Purity**    | ~0.4000              | ~0.4333              | ~0.4444              |
| **KNN Accuracy**      | 0.9000 - 0.9167      | 0.3333 - 0.6667      | 0.0000 - 0.3333      |

### Conclusions

From these observations, several key conclusions can be drawn:

1.  **K-means Consistency:** K-means purity remained relatively consistent and even slightly improved with smaller datasets. This suggests that K-means effectively identifies inherent structures within the data, irrespective of dataset size, though purity alone may not fully capture the quality of unsupervised grouping across varying data scales.
2.  **KNN Data Dependency:** KNN classification accuracy is highly dependent on the dataset size. It performs exceptionally well with ample labeled data but struggles significantly with sparser datasets. This reinforces that supervised methods like KNN require a critical mass of labeled data for effective generalization.
3.  **Algorithm Suitability:** For tasks requiring the discovery of intrinsic data groupings without prior labels, K-means can provide consistent insights. For predictive tasks where labeled data is abundant, KNN is a powerful and reliable classifier. When labeled data is scarce, KNN's performance degrades sharply, making it less suitable.
4.  **K-means Purity vs. KNN Accuracy:** The observed lower purity for K-means compared to KNN's accuracy is a direct consequence of their fundamental differences. K-means is an unsupervised algorithm that seeks inherent data structures without knowledge of true labels. Its purity metric assesses how well these discovered clusters align with external, predefined labels. In contrast, KNN is a supervised algorithm that explicitly learns to predict these labels from training data. Therefore, K-means' lower purity does not necessarily indicate poor clustering performance, but rather a divergence between the naturally occurring data groupings and the human-defined categories. KNN, by leveraging labeled data, is designed to optimize for accuracy in predicting these specific categories.

### Suggested Visualizations for Enhanced Understanding

To further enhance the understanding of these results, the following visualizations could be beneficial:

1.  **Performance Trend Lines:** A line graph showing K-means purity and KNN accuracy (y-axis) against dataset size (x-axis) for different 'K' values (for KNN) or fixed 'K' (for K-means). This would visually emphasize the trends and dependencies observed.
    ![Performance Trend Lines](results/performance_trend_lines.png)

2.  **Heatmap of Performance Metrics:** A heatmap illustrating the performance (purity/accuracy) across different combinations of dataset size and 'K' values (for KNN). This could quickly highlight optimal configurations and performance drop-offs.
    ![Heatmap of Performance Metrics](results/heatmap_performance.png)

3.  **Side-by-Side Bar Charts:** Bar charts comparing K-means purity and KNN accuracy for each dataset size, allowing for a direct visual comparison of their relative performance under varying data conditions.
    ![Side-by-Side Bar Charts](results/side_by_side_bar_charts.png)

4.  **Confusion Matrix Evolution:** A series of confusion matrices (as already generated) but perhaps with a clearer visual emphasis on how the distribution of predictions changes with dataset size, especially for KNN.
    *   **K-means Confusion Matrix:**
        ![K-means Confusion Matrix](results/confusion_matrix_kmeans.png)
    *   **KNN Confusion Matrix:**
        ![KNN Confusion Matrix](results/confusion_matrix_knn.png)

## Data Generation Challenges and the Case of Perfect KNN Accuracy

During the development and testing of this text categorization system, certain challenges and observations arose, particularly concerning the synthetic data generation process and its impact on model performance.

### The Problem of Oversimplified Data

Initial iterations of data generation sometimes produced datasets that were overly simplistic or contained characteristics that inadvertently led to inflated performance metrics for supervised models like KNN. Originally, data was generated with very clear keywords specific to each category, which contributed to this oversimplification. This approach was later changed to use more ambiguous keywords and sentence structures to create a more challenging and realistic dataset, aiming to prevent KNN from overfitting to overly distinct patterns.

A notable instance of this was observed in the `docs/Leaked_data/K_5_100_sentences_no_id/analysis_report.md` where the K-Nearest Neighbors (KNN) classifier achieved an accuracy of **1.0000** (100%).

Another aspect of data generation involved appending "Sentence {number} for {category}" to the test sentences. This was investigated as a potential source of overfitting or data leakage. However, after removing this appended phrase, there was no significant change observed in both K-means purity and KNN accuracy. Consequently, this phrase was permanently excluded from the generated data as it is not an intrinsic part of the sentence content and did not impact model performance.

While perfect accuracy might seem desirable, in real-world machine learning scenarios, it often serves as a red flag, indicating one of the following:

*   **Data Leakage:** Information from the target variable (labels) inadvertently "leaks" into the features used for training, making the prediction task trivial.
*   **Oversimplified Dataset:** The dataset is too small, too clean, or too perfectly separable, not accurately reflecting the complexity and noise of real-world data. This can happen if the generated sentences for different categories are too distinct and lack any overlap or ambiguity.
*   **Trivial Task:** The classification problem itself is too easy for the model, meaning the features provide an almost direct mapping to the labels.

### Analysis of the 1.0000 KNN Accuracy Case

In the specific case of `K_5_100_sentences_no_id` (referencing `docs/Leaked_data/K_5_100_sentences_no_id/analysis_report.md`), the perfect KNN accuracy suggests that the generated sentences for the different categories were highly distinct and easily separable in the feature space. The TF-IDF vectors likely formed very clear boundaries, allowing KNN to classify every test instance correctly.

To visually illustrate this, consider the confusion matrices from this specific "leaked data" scenario:

*   **K-means Confusion Matrix (Leaked Data):**
    This matrix shows how K-means clustered the data. Even with highly separable data, K-means (an unsupervised method) doesn't perfectly align its clusters with the true labels, demonstrating its objective to find inherent groupings rather than matching predefined categories.
    ![K-means Confusion Matrix Leaked Data](docs/Leaked_data/K_5_100_sentences_no_id/confusion_matrix_kmeans.png)

*   **KNN Confusion Matrix (Leaked Data):**
    This matrix clearly shows the 100% accuracy achieved by KNN. The perfect diagonal indicates that every instance was correctly classified, which, in this context, points to the oversimplified nature of the generated data rather than a universally perfect model.
    ![KNN Confusion Matrix Leaked Data](docs/Leaked_data/K_5_100_sentences_no_id/confusion_matrix_knn.png)

This scenario, while demonstrating the model's ability to learn, underscores a critical aspect of data science: **the quality and realism of the data are paramount.** An artificially perfect dataset can mask the true challenges of a problem and lead to models that perform poorly on unseen, more complex real-world data. It highlights the importance of robust and diverse data generation techniques that introduce sufficient variability and ambiguity to truly test the capabilities of machine learning algorithms.

Future improvements to the data generation process should focus on creating more nuanced and challenging datasets to ensure that model evaluations are more representative of real-world performance.

### Configuration
The project uses YAML files for managing configuration parameters, located in the `config/` directory.

*   `config/default_config.yaml`: This file contains the default parameters for the entire pipeline, including settings for data loading, preprocessing, vectorization, model training (K-means and KNN), and evaluation. It serves as a baseline configuration for running the system.
*   `config/experiment_config.yaml`: This file is intended for custom experiments. Users can modify this file or create new ones to test different parameters or configurations without altering the default settings. When running `run_pipeline.py`, you can specify a different configuration file using the `--config` argument.
