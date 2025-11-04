import pytest
from pathlib import Path
import pandas as pd
import numpy as np
import json
import os

# Assuming run_pipeline.py is in the scripts directory
from scripts.run_pipeline import main

# Define paths relative to the project root
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "default_config.json"
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "sentences.csv"
TEST_RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "test_sentences.csv"

# Define expected output paths
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
VECTORS_DIR = PROJECT_ROOT / "data" / "vectors"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
LOGS_DIR = PROJECT_ROOT / "logs"

@pytest.fixture(scope="module", autouse=True)
def setup_and_teardown_pipeline_test():
    # Setup: Ensure raw data and config exist
    # This part is handled by previous steps, just ensure they are there
    assert RAW_DATA_PATH.exists(), f"Raw data file not found: {RAW_DATA_PATH}"
    assert TEST_RAW_DATA_PATH.exists(), f"Test raw data file not found: {TEST_RAW_DATA_PATH}"
    assert CONFIG_PATH.exists(), f"Config file not found: {CONFIG_PATH}"

    # Ensure output directories exist
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    VECTORS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Yield control to tests
    yield

    # Teardown: Clean up generated files and directories
    print("\nCleaning up generated files...")
    for path in [PROCESSED_DIR, VECTORS_DIR, RESULTS_DIR, LOGS_DIR]:
        if path.exists():
                            for item in path.iterdir():
                                if item.is_file():
                                    try:
                                        item.unlink()
                                    except PermissionError as e:
                                        print(f"Warning: Could not delete {item} due to permission error: {e}")            # Only remove directory if it's empty or if we want to remove it even if not empty
            # For now, just remove files, keep dirs for next runs if needed

def test_full_pipeline_execution():
    # Run the main pipeline function
    # We need to simulate command line arguments
    import sys
    sys.argv = ["run_pipeline.py", "--config", str(CONFIG_PATH)]
    
    try:
        main()
    except Exception as e:
        pytest.fail(f"Pipeline execution failed with an unexpected error: {e}")

    # Assert that expected output files are created
    expected_files = [
        PROCESSED_DIR / "initial_dataset.csv",
        PROCESSED_DIR / "preprocessed_dataset.csv",
        VECTORS_DIR / "vectors.npy",
        VECTORS_DIR / "tfidf_vectorizer.pkl",
        VECTORS_DIR / "feature_names.json",
        VECTORS_DIR / "scaler.pkl",
        RESULTS_DIR / "kmeans_model.pkl",
        RESULTS_DIR / "kmeans_cluster_info.json",
        PROCESSED_DIR / "dataset_with_clusters.csv",
        RESULTS_DIR / "kmeans_cluster_analysis.json",
        RESULTS_DIR / "kmeans_metrics.json",
        PROJECT_ROOT / "results" / "clusters_kmeans_labels.png",
        PROJECT_ROOT / "results" / "confusion_matrix_kmeans.png",
        RESULTS_DIR / "knn_model.pkl",
        PROCESSED_DIR / "test_dataset_with_predictions.csv",
        RESULTS_DIR / "knn_metrics.json",
        PROJECT_ROOT / "results" / "confusion_matrix_knn.png",
    ]

    for f in expected_files:
        assert f.exists(), f"Expected output file not found: {f}"

    # Basic content validation for some files
    df_initial = pd.read_csv(PROCESSED_DIR / "initial_dataset.csv")
    assert not df_initial.empty
    assert "text" in df_initial.columns

    df_preprocessed = pd.read_csv(PROCESSED_DIR / "preprocessed_dataset.csv")
    assert not df_preprocessed.empty
    assert "processed_text" in df_preprocessed.columns

    vectors = np.load(VECTORS_DIR / "vectors.npy")
    assert vectors.shape[0] == len(df_preprocessed)

    with open(RESULTS_DIR / "kmeans_metrics.json", 'r') as f:
        kmeans_metrics = json.load(f)
    assert "purity" in kmeans_metrics

    with open(RESULTS_DIR / "knn_metrics.json", 'r') as f:
        knn_metrics = json.load(f)
    assert "accuracy" in knn_metrics

    # Check log file creation (we expect at least one log file)
    log_files = list(LOGS_DIR.glob("pipeline_*.log"))
    assert len(log_files) > 0
