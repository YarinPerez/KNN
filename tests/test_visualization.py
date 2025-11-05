import unittest

import matplotlib.pyplot as plt
import numpy as np

from text_categorizer.config import Config
from text_categorizer.visualization.clusters import plot_clusters
from text_categorizer.visualization.performance import plot_confusion_matrix


class TestVisualization(unittest.TestCase):
    def setUp(self):
        self.config = Config.load("C:/25D/L16/KNN/config/default_config.json")
        self.vectors = np.random.rand(40, 10)
        self.labels = np.random.randint(0, 3, 40)

    def test_plot_clusters(self):
        fig = plot_clusters(self.vectors, self.labels, self.config)
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)

    def test_plot_confusion_matrix(self):
        fig = plot_confusion_matrix(self.labels, self.labels, np.unique(self.labels))
        self.assertIsInstance(fig, plt.Figure)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
