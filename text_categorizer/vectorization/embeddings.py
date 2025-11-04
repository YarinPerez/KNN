from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

from text_categorizer.utils.exceptions import VectorizationError

class SentenceEmbeddingsVectorizer:
    """
    A wrapper for SentenceTransformer models to generate sentence embeddings.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            self.model = SentenceTransformer(model_name)
        except Exception as e:
            raise VectorizationError(f"Could not load SentenceTransformer model {model_name}: {e}")

    def encode(self, sentences: List[str]) -> np.ndarray:
        """
        Generates embeddings for a list of sentences.

        Args:
            sentences (List[str]): A list of sentences to encode.

        Returns:
            np.ndarray: A 2D numpy array where each row is the embedding for a sentence.

        Raises:
            VectorizationError: If input is not a list of strings or encoding fails.
        """
        if not isinstance(sentences, list) or not all(isinstance(s, str) for s in sentences):
            raise VectorizationError("Input for sentence embedding must be a list of strings.")
        
        try:
            embeddings = self.model.encode(sentences)
            return np.array(embeddings)
        except Exception as e:
            raise VectorizationError(f"Error during sentence embedding encoding: {e}")