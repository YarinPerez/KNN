from sklearn.preprocessing import StandardScaler, MinMaxScaler
import numpy as np
from typing import Union

from text_categorizer.utils.exceptions import VectorizationError

class VectorScaler:
    """
    A wrapper for vector scaling (StandardScaler or MinMaxScaler).
    """
    def __init__(self, method: str = "standard"):
        if method == "standard":
            self.scaler = StandardScaler()
        elif method == "minmax":
            self.scaler = MinMaxScaler()
        else:
            raise VectorizationError(f"Unsupported scaling method: {method}. Choose 'standard' or 'minmax'.")

    def fit(self, vectors: np.ndarray):
        """
        Fits the scaler to the provided vectors.
        """
        if not isinstance(vectors, np.ndarray):
            raise VectorizationError("Input vectors for scaler fit must be a numpy array.")
        self.scaler.fit(vectors)
        return self

    def transform(self, vectors: np.ndarray) -> np.ndarray:
        """
        Transforms the vectors using the fitted scaler.
        """
        if not isinstance(vectors, np.ndarray):
            raise VectorizationError("Input vectors for scaler transform must be a numpy array.")
        return self.scaler.transform(vectors)

    def fit_transform(self, vectors: np.ndarray) -> np.ndarray:
        """
        Fits and transforms the vectors.
        """
        if not isinstance(vectors, np.ndarray):
            raise VectorizationError("Input vectors for scaler fit_transform must be a numpy array.")
        return self.scaler.fit_transform(vectors)