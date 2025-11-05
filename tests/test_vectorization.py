import unittest

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from text_categorizer.config import Config
from text_categorizer.vectorization.embeddings import create_sentence_embeddings
from text_categorizer.vectorization.scaler import create_scaler
from text_categorizer.vectorization.tfidf import create_tfidf_vectorizer


class TestVectorization(unittest.TestCase):
    def setUp(self):
        self.config = Config.load("C:/25D/L16/KNN/config/default_config.json")
        self.texts = ["This is a test sentence", "This is another test sentence"]

    def test_create_tfidf_vectorizer(self):
        vectorizer = create_tfidf_vectorizer(self.config)
        self.assertIsInstance(vectorizer, TfidfVectorizer)

    def test_create_sentence_embeddings(self):
        embeddings = create_sentence_embeddings(self.texts, self.config)
        self.assertIsInstance(embeddings, np.ndarray)
        self.assertEqual(embeddings.shape[0], len(self.texts))

    def test_create_scaler(self):
        self.config.set("vectorization.normalization.method", "standard")
        scaler = create_scaler(self.config)
        self.assertIsInstance(scaler, StandardScaler)

        self.config.set("vectorization.normalization.method", "minmax")
        scaler = create_scaler(self.config)
        self.assertIsInstance(scaler, MinMaxScaler)


if __name__ == "__main__":
    unittest.main()
