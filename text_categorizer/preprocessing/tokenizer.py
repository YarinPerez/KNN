from typing import List

from text_categorizer.utils.exceptions import PreprocessingError


def tokenize_text(text: str) -> List[str]:
    """
    Tokenizes a given text into a list of words.

    Args:
        text (str): The input text string.

    Returns:
        List[str]: A list of tokens (words).

    Raises:
        PreprocessingError: If the input text is empty or invalid.
    """
    if not isinstance(text, str) or not text.strip():
        raise PreprocessingError("Input text for tokenization cannot be empty or non-string.")

    # Simple whitespace tokenization. More advanced tokenizers (e.g., NLTK, SpaCy) could be integrated here.
    tokens = text.split()

    return tokens
