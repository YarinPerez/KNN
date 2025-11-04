from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Optional
import numpy as np

from text_categorizer.utils.exceptions import VectorizationError

class TFIDFVectorizerWrapper:
    """
    A wrapper around TfidfVectorizer to provide a consistent interface.
    """
    def __init__(self, max_features: Optional[int] = None, ngram_range: tuple = (1, 1), min_df: int = 1, max_df: float = 1.0):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df
        )
        self.feature_names: Optional[List[str]] = None

    def fit(self, texts: List[str]):
        """
        Fits the TF-IDF vectorizer to the provided text data.
        """
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise VectorizationError("Input texts for TF-IDF fit must be a list of strings.")
        self.vectorizer.fit(texts)
        self.feature_names = self.vectorizer.get_feature_names_out().tolist()
        return self

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Transforms the text data into TF-IDF vectors.
        """
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise VectorizationError("Input texts for TF-IDF transform must be a list of strings.")
        return self.vectorizer.transform(texts).toarray()

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """
        Fits and transforms the text data into TF-IDF vectors.
        """
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise VectorizationError("Input texts for TF-IDF fit_transform must be a list of strings.")
        vectors = self.vectorizer.fit_transform(texts).toarray()
        self.feature_names = self.vectorizer.get_feature_names_out().tolist()
        return vectors