import argparse
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from text_categorizer.config import Config
from text_categorizer.data.loader import load_dataset, validate_dataset
from text_categorizer.data.storage import save_dataframe, save_json, save_model, save_numpy_array
from text_categorizer.evaluation.analysis import analyze_clusters
from text_categorizer.evaluation.metrics import calculate_metrics
from text_categorizer.models.kmeans import run_kmeans
from text_categorizer.models.knn import predict_knn, train_knn
from text_categorizer.preprocessing.cleaner import clean_text
from text_categorizer.preprocessing.normalizer import lemmatize_tokens, remove_stopwords
from text_categorizer.preprocessing.tokenizer import tokenize_text
from text_categorizer.utils.exceptions import ConfigurationError, TextCategorizerError
from text_categorizer.utils.logger import setup_logging
from text_categorizer.vectorization.embeddings import SentenceEmbeddingsVectorizer
from text_categorizer.vectorization.scaler import VectorScaler
from text_categorizer.vectorization.tfidf import TFIDFVectorizerWrapper
from text_categorizer.visualization.clusters import plot_clusters
from text_categorizer.visualization.performance import plot_confusion_matrix


def main():
    parser = argparse.ArgumentParser(description="Run the text categorization pipeline.")
    parser.add_argument(
        "--config", type=str, default="config/default_config.yaml", help="Path to the configuration file (JSON)."
    )
    parser.add_argument(
        "--output_dir", type=str, default="results", help="Output directory for results."
    )
    args = parser.parse_args()

    # Load configuration
    try:
        config_path = Path(args.config)
        app_config = Config(config_path)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return
    except ConfigurationError as e:
        print(f"Error loading configuration: {e}")
        return

    # Setup logging
    log_level = app_config.get("logging.level", "INFO").upper()
    log_file_path = Path(
        app_config.get("logging.file", f"logs/pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    )
    console_output = app_config.get("logging.console", True)
    logger = setup_logging(log_level=log_level, log_file=log_file_path, console_output=console_output)

    logger.info("Starting text categorization pipeline...")
    logger.debug(f"Configuration loaded: {app_config}")

    output_path = Path(args.output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # --- Data Loading ---
    try:
        data_config = app_config.get("data")
        input_file = Path(data_config["input_file"])
        categories = data_config["categories"]

        logger.info(f"Loading dataset from {input_file}...")
        df = load_dataset(input_file, validate=True)
        logger.info(f"Dataset loaded with {len(df)} samples.")

        is_valid, errors = validate_dataset(df, categories)
        if not is_valid:
            raise TextCategorizerError(f"Dataset validation failed: {'. '.join(errors)}")

        df = df.drop(columns=["id"], errors="ignore")  # Ensure 'id' column is not used after validation

        save_dataframe(df, Path("data/processed/initial_dataset.csv"))
        logger.info("Initial dataset saved to data/processed/initial_dataset.csv")

    except TextCategorizerError as e:
        logger.error(f"Data loading failed: {e}")
        return

    # --- Preprocessing ---
    try:
        preprocessing_config = app_config.get("preprocessing")
        logger.info("Starting text preprocessing...")

        df["cleaned_text"] = df["text"].apply(
            lambda x: clean_text(
                x,
                lowercase=preprocessing_config.get("lowercase", True),
                remove_punctuation=preprocessing_config.get("remove_punctuation", True),
            )
        )
        logger.info("Text cleaning complete.")

        df["tokens"] = df["cleaned_text"].apply(tokenize_text)
        logger.info("Tokenization complete.")

        if preprocessing_config.get("remove_stopwords", False):
            df["tokens"] = df["tokens"].apply(
                lambda x: remove_stopwords(x, preprocessing_config.get("stopwords_language", "english"))
            )
            logger.info("Stopword removal complete.")

        if preprocessing_config.get("apply_lemmatization", False):
            df["tokens"] = df["tokens"].apply(lemmatize_tokens)
            logger.info("Lemmatization complete.")

        df["processed_text"] = df["tokens"].apply(lambda x: " ".join(x))
        save_dataframe(df, Path("data/processed/preprocessed_dataset.csv"))
        logger.info("Preprocessing complete. Processed dataset saved to data/processed/preprocessed_dataset.csv")

    except TextCategorizerError as e:
        logger.error(f"Preprocessing failed: {e}")
        return

    # --- Vectorization ---
    try:
        vectorization_config = app_config.get("vectorization")
        vectorization_method = vectorization_config.get("method", "tfidf")

        vectors = None
        vectorizer_obj = None
        feature_names = None

        if vectorization_method == "tfidf":
            tfidf_config = vectorization_config.get("tfidf", {})
            vectorizer_obj = TFIDFVectorizerWrapper(
                max_features=tfidf_config.get("max_features"),
                ngram_range=tuple(tfidf_config.get("ngram_range", (1, 1))),
                min_df=tfidf_config.get("min_df", 1),
                max_df=tfidf_config.get("max_df", 1.0),
            )
            vectors = vectorizer_obj.fit_transform(df["processed_text"].tolist())
            feature_names = vectorizer_obj.feature_names
            logger.info(f"TF-IDF vectorization complete. Shape: {vectors.shape}")

        elif vectorization_method == "embeddings":
            embeddings_config = vectorization_config.get("embeddings", {})
            vectorizer_obj = SentenceEmbeddingsVectorizer(model_name=embeddings_config.get("model", "all-MiniLM-L6-v2"))
            vectors = vectorizer_obj.encode(df["processed_text"].tolist())
            logger.info(f"Sentence embeddings complete. Shape: {vectors.shape}")

        else:
            raise ConfigurationError(f"Unsupported vectorization method: {vectorization_method}")

        # Normalize vectors
        normalization_config = vectorization_config.get("normalization", {})
        scaler_method = normalization_config.get("method", "standard")
        scaler_obj = VectorScaler(method=scaler_method)
        vectors = scaler_obj.fit_transform(vectors)
        logger.info(f"Vector normalization ({scaler_method}) complete.")

        save_numpy_array(vectors, Path("data/vectors/vectors.npy"))
        if vectorization_method == "tfidf":
            save_model(vectorizer_obj.vectorizer, Path("data/vectors/tfidf_vectorizer.pkl"))
            save_json({"feature_names": feature_names}, Path("data/vectors/feature_names.json"))
        save_model(scaler_obj.scaler, Path("data/vectors/scaler.pkl"))
        logger.info("Vectors and vectorization models saved.")

    except TextCategorizerError as e:
        logger.error(f"Vectorization failed: {e}")
        return

    # --- K-means Clustering ---
    try:
        kmeans_config = app_config.get("kmeans")
        n_clusters = kmeans_config.get("n_clusters", 3)
        logger.info(f"Running K-means clustering with {n_clusters} clusters...")

        cluster_labels, kmeans_model, cluster_info = run_kmeans(vectors, n_clusters, kmeans_config)
        df["cluster_label"] = cluster_labels
        save_model(kmeans_model, output_path / "kmeans_model.pkl")
        cluster_info["centroids"] = kmeans_model.cluster_centers_.tolist()
        save_json(cluster_info, output_path / "kmeans_cluster_info.json")
        save_dataframe(df, Path("data/processed/dataset_with_clusters.csv"))
        logger.info("K-means clustering complete. Model and results saved.")

        # Cluster Analysis
        if feature_names:
            cluster_analysis_results = analyze_clusters(
                vectors, cluster_labels, feature_names, app_config.get("evaluation.top_n_features", 10)
            )
            save_json(cluster_analysis_results, output_path / "kmeans_cluster_analysis.json")
            logger.info("K-means cluster analysis complete. Results saved.")

        # K-means Evaluation
        # Map cluster labels to true labels for purity/accuracy calculation
        # This is a simplified mapping, a more robust approach would involve Hungarian algorithm
        true_labels_encoded = df["label"].astype("category").cat.codes.values
        kmeans_metrics = calculate_metrics(true_labels_encoded, cluster_labels, ["purity"])
        save_json(kmeans_metrics, output_path / "kmeans_metrics.json")
        logger.info(f"K-means evaluation complete. Purity: {kmeans_metrics.get('purity'):.4f}")

        # Visualization
        vis_config = app_config.get("visualization")
        cluster_plot_fig = plot_clusters(
            vectors, cluster_labels, method=vis_config.get("dimensionality_reduction", "tsne"), config=vis_config
        )
        cluster_plot_fig.savefig(output_path / f"clusters_kmeans_labels.{vis_config.get('plot_format', 'png')}")
        logger.info("K-means cluster visualization saved.")

        # Confusion Matrix for K-means (mapping clusters to true labels)
        # For simplicity, we'll use the most frequent true label in each cluster as its assigned true label
        # A more rigorous approach would use the Hungarian algorithm for optimal mapping
        cluster_to_true_label = {}
        for cluster_id in np.unique(cluster_labels):
            mask = cluster_labels == cluster_id
            most_frequent_true_label = df[mask]["label"].mode()[0]
            cluster_to_true_label[cluster_id] = most_frequent_true_label

        mapped_kmeans_labels = np.array([cluster_to_true_label[cl] for cl in cluster_labels])
        mapped_kmeans_labels_encoded = pd.Series(mapped_kmeans_labels).astype("category").cat.codes.values

        true_labels_str = [categories[i] for i in true_labels_encoded]
        mapped_kmeans_labels_str = [categories[i] for i in mapped_kmeans_labels_encoded]
        confusion_matrix_kmeans_fig = plot_confusion_matrix(
            np.array(true_labels_str), np.array(mapped_kmeans_labels_str), labels=categories, config=vis_config
        )
        confusion_matrix_kmeans_fig.savefig(
            output_path / f"confusion_matrix_kmeans.{vis_config.get('plot_format', 'png')}"
        )
        logger.info("K-means confusion matrix visualization saved.")

    except TextCategorizerError as e:
        logger.error(f"K-means clustering failed: {e}")
        return

    # --- KNN Classification ---
    try:
        knn_config = app_config.get("knn")
        test_data_config = app_config.get("data.test_data", {"input_file": "data/raw/test_sentences.csv"})
        test_input_file = Path(test_data_config["input_file"])

        logger.info(f"Loading test dataset from {test_input_file}...")
        df_test = load_dataset(test_input_file, validate=True)
        logger.info(f"Test dataset loaded with {len(df_test)} samples.")

        is_valid, errors = validate_dataset(df_test, categories)
        if not is_valid:
            raise TextCategorizerError(f"Test dataset validation failed: {'. '.join(errors)}")

        df_test = df_test.drop(columns=["id"], errors="ignore")  # Ensure 'id' column is not used after validation

        # Preprocess test data
        df_test["cleaned_text"] = df_test["text"].apply(
            lambda x: clean_text(
                x,
                lowercase=preprocessing_config.get("lowercase", True),
                remove_punctuation=preprocessing_config.get("remove_punctuation", True),
            )
        )
        df_test["tokens"] = df_test["cleaned_text"].apply(tokenize_text)
        if preprocessing_config.get("remove_stopwords", False):
            df_test["tokens"] = df_test["tokens"].apply(
                lambda x: remove_stopwords(x, preprocessing_config.get("stopwords_language", "english"))
            )
        if preprocessing_config.get("apply_lemmatization", False):
            df_test["tokens"] = df_test["tokens"].apply(lemmatize_tokens)
        df_test["processed_text"] = df_test["tokens"].apply(lambda x: " ".join(x))
        logger.info("Test data preprocessing complete.")

        # Vectorize test data using the *fitted* vectorizer and scaler
        test_vectors = None
        if vectorization_method == "tfidf":
            test_vectors = vectorizer_obj.vectorizer.transform(df_test["processed_text"].tolist()).toarray()
        elif vectorization_method == "embeddings":
            test_vectors = vectorizer_obj.encode(df_test["processed_text"].tolist())
        test_vectors = scaler_obj.scaler.transform(test_vectors)
        logger.info(f"Test data vectorization and normalization complete. Shape: {test_vectors.shape}")
        save_numpy_array(test_vectors, Path("data/vectors/test_vectors.npy"))

        # Train KNN model on original data with true labels
        y_train_true_encoded = df["label"].astype("category").cat.codes.values
        knn_model = train_knn(vectors, y_train_true_encoded, knn_config)
        save_model(knn_model, output_path / "knn_model.pkl")
        logger.info("KNN model trained on original data with true labels. Model saved.")

        # Predict on test data
        knn_predictions_encoded, knn_probabilities = predict_knn(knn_model, test_vectors)

        # Convert encoded predictions back to original labels
        idx_to_category = {code: cat for code, cat in enumerate(categories)}
        knn_predictions = np.array([idx_to_category[code] for code in knn_predictions_encoded])
        df_test["predicted_label"] = knn_predictions
        save_dataframe(df_test, Path("data/processed/test_dataset_with_predictions.csv"))
        logger.info("KNN predictions complete. Test dataset with predictions saved.")

        # KNN Evaluation
        y_test_true_encoded = df_test["label"].astype("category").cat.codes.values
        knn_metrics = calculate_metrics(
            y_test_true_encoded, knn_predictions_encoded, ["accuracy", "precision", "recall", "f1_score"]
        )
        save_json(knn_metrics, output_path / "knn_metrics.json")
        logger.info(f"KNN evaluation complete. Accuracy: {knn_metrics.get('accuracy'):.4f}")

        # Visualization
        y_test_true_str = [categories[i] for i in y_test_true_encoded]
        knn_predictions_str = [categories[i] for i in knn_predictions_encoded]
        confusion_matrix_knn_fig = plot_confusion_matrix(
            np.array(y_test_true_str), np.array(knn_predictions_str), labels=categories, config=vis_config
        )
        confusion_matrix_knn_fig.savefig(output_path / f"confusion_matrix_knn.{vis_config.get('plot_format', 'png')}")
        logger.info("KNN confusion matrix visualization saved.")

    except TextCategorizerError as e:
        logger.error(f"KNN classification failed: {e}")
        return

    logger.info("Text categorization pipeline finished successfully.")

    # --- Generate Markdown Report ---
    try:
        # Collect all necessary data and paths for the report
        report_data = {
            "app_config": app_config,
            "initial_df_head": df.head().to_markdown(index=False),
            "preprocessed_df_head": df[["text", "processed_text", "cluster_label"]]
            .head()
            .to_markdown(index=False),  # Assuming cluster_label exists
            "kmeans_metrics": kmeans_metrics,
            "cluster_analysis_results": cluster_analysis_results,
            "knn_metrics": knn_metrics,
            "categories": categories,
            "cluster_plot_path": Path(f"results/clusters_kmeans_labels.{vis_config.get('plot_format', 'png')}").name,
            "confusion_matrix_kmeans_path": Path(
                f"results/confusion_matrix_kmeans.{vis_config.get('plot_format', 'png')}"
            ).name,
            "confusion_matrix_knn_path": Path(
                f"results/confusion_matrix_knn.{vis_config.get('plot_format', 'png')}"
            ).name,
            "total_sentences": len(df),
        }

        generate_markdown_report(report_data, output_path)
        logger.info("Markdown analysis report generated.")
    except Exception as e:
        logger.error(f"Failed to generate markdown report: {e}")

    logging.shutdown()


def generate_markdown_report(data, output_path):
    report_content = """# Text Categorization Pipeline Analysis Report

"""
    report_content += f"""**Date:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
"""
    report_content += f"""**Project Name:** {data["app_config"].get("project.name", "text_categorization")}
"""
    report_content += f"""**Version:** {data["app_config"].get("project.version", "1.0.0")}

"""
    report_content += """This report details the execution and results of the text categorization pipeline, covering data preprocessing, K-means clustering, KNN classification, and their respective evaluations.

"""

    report_content += """## 1. Data Overview and Preprocessing

"""
    report_content += f"""The pipeline processed a total of **{data["total_sentences"]}** sentences. The initial dataset looked like this:

"""
    report_content += f"""{data["initial_df_head"]}

"""
    report_content += """After cleaning, tokenization, and optional stopword removal/lemmatization, the data was vectorized. An example of the preprocessed data (with assigned cluster labels) is shown below:

"""
    report_content += f"""{data["preprocessed_df_head"]}

"""

    report_content += """## 2. K-means Clustering Analysis

"""
    report_content += f"""K-means clustering was performed with **{data["app_config"].get("kmeans.n_clusters", 3)}** clusters to identify natural groupings within the text data. The clustering achieved a purity of **{data["kmeans_metrics"].get("purity", 0.0):.4f}**.

"""

    if data["cluster_analysis_results"] and "top_features" in data["cluster_analysis_results"]:
        report_content += """### Top Keywords per Cluster

"""
        for cluster_id, features in data["cluster_analysis_results"]["top_features"].items():
            report_content += f"""- **Cluster {cluster_id}**: {", ".join(features)}
"""
        report_content += """
"""

    report_content += """### Cluster Visualization
"""
    report_content += f"""The clusters were visualized using {data["app_config"].get("visualization.dimensionality_reduction", "t-SNE")} for dimensionality reduction. The plot is saved as `{data["cluster_plot_path"]}`.

"""
    report_content += f"""![K-means Cluster Visualization]({data["cluster_plot_path"]})

"""

    report_content += """### K-means Confusion Matrix
"""
    report_content += f"""A confusion matrix comparing the K-means cluster assignments to the ground truth labels provides insight into cluster alignment. The plot is saved as `{data["confusion_matrix_kmeans_path"]}`.

"""
    report_content += f"""![K-means Confusion Matrix]({data["confusion_matrix_kmeans_path"]})

"""

    report_content += """## 3. KNN Classification Analysis

"""
    report_content += f"""A K-Nearest Neighbors (KNN) classifier was trained on the original labeled data and evaluated on a separate test set. The model used **{data["app_config"].get("knn.n_neighbors", 5)}** neighbors with a **{data["app_config"].get("knn.metric", "euclidean")}** distance metric.

"""
    report_content += """### KNN Performance Metrics

"""
    report_content += """| Metric      | Value    |
"""
    report_content += """|-------------|----------|
"""
    report_content += f"""| Accuracy    | {data["knn_metrics"].get("accuracy", 0.0):.4f} |
"""
    report_content += f"""| Precision   | {data["knn_metrics"].get("precision", 0.0):.4f} |
"""
    report_content += f"""| Recall      | {data["knn_metrics"].get("recall", 0.0):.4f} |
"""
    report_content += f"""| F1-Score    | {data["knn_metrics"].get("f1_score", 0.0):.4f} |

"""

    report_content += """### KNN Confusion Matrix
"""
    report_content += f"""The confusion matrix for the KNN classifier provides a detailed view of its predictive performance. The plot is saved as `{data["confusion_matrix_knn_path"]}`.

"""
    report_content += f"""![KNN Confusion Matrix]({data["confusion_matrix_knn_path"]})

"""

    report_content += """## 4. Comparative Analysis

"""
    report_content += """Comparing the unsupervised K-means clustering with the supervised KNN classification:

"""
    report_content += """| Approach | K-means (Purity) | KNN (Accuracy) |
"""
    report_content += """|----------|------------------|----------------|
"""
    report_content += f"""| Score    | {data["kmeans_metrics"].get("purity", 0.0):.4f}          | {data["knn_metrics"].get("accuracy", 0.0):.4f}         |

"""
    report_content += """This comparison highlights the inherent differences between unsupervised category discovery and supervised prediction. K-means aims to find natural groupings, while KNN aims to predict predefined categories based on labeled examples.

"""

    markdown_report_path = output_path / "analysis_report.md"
    markdown_report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(markdown_report_path, "w", encoding="utf-8") as f:
        f.write(report_content)


if __name__ == "__main__":
    main()
