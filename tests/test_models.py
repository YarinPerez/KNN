import unittest

import numpy as np

from text_categorizer.config import Config
from text_categorizer.evaluation.analysis import analyze_clusters
from text_categorizer.evaluation.metrics import calculate_metrics
from text_categorizer.models.kmeans import run_kmeans
from text_categorizer.models.knn import predict_knn, train_knn


class TestModels(unittest.TestCase):
    def setUp(self):
        self.config = Config.load("C:/25D/L16/KNN/config/default_config.json")
        self.vectors = np.random.rand(30, 10)
        self.labels = np.random.randint(0, 3, 30)

    def test_run_kmeans(self):
        cluster_labels, model, info = run_kmeans(self.vectors, self.config)
        self.assertEqual(len(cluster_labels), 30)
        self.assertEqual(len(np.unique(cluster_labels)), 3)

    def test_knn(self):
        model = train_knn(self.vectors, self.labels, self.config)
        predictions, probabilities = predict_knn(model, self.vectors)
        self.assertEqual(len(predictions), 30)
        self.assertEqual(probabilities.shape, (30, 3))

    def test_calculate_metrics(self):
        metrics = calculate_metrics(self.labels, self.labels, ["accuracy", "purity"])
        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["purity"], 1.0)

    def test_analyze_clusters(self):
        feature_names = [f"feature_{i}" for i in range(10)]
        analysis = analyze_clusters(self.vectors, self.labels, feature_names)
        self.assertIn("top_features", analysis)
        self.assertEqual(len(analysis["top_features"]), 3)


if __name__ == "__main__":
    unittest.main()
