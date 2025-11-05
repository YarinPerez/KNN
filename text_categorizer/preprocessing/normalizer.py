from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from text_categorizer.utils.exceptions import PreprocessingError

# Download necessary NLTK data (only once)
try:
    nltk.data.find("corpora/stopwords")
except LookupError:
    nltk.download("stopwords")
try:
    nltk.data.find("corpora/wordnet")
except LookupError:
    nltk.download("wordnet")


def remove_stopwords(tokens: List[str], language: str = "english") -> List[str]:
    """
    Removes stopwords from a list of tokens.

    Args:
        tokens (List[str]): A list of word tokens.
        language (str): The language of the stopwords. Defaults to 'english'.

    Returns:
        List[str]: A list of tokens with stopwords removed.

    Raises:
        PreprocessingError: If tokens are invalid or language is unsupported.
    """
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise PreprocessingError("Input tokens for stopword removal must be a list of strings.")

    try:
        stop_words = set(stopwords.words(language))
    except OSError:
        raise PreprocessingError(f"Stopword list for language '{language}' not found. Please check NLTK data.")

    filtered_tokens = [word for word in tokens if word not in stop_words]
    return filtered_tokens


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """
    Applies lemmatization to a list of tokens.

    Args:
        tokens (List[str]): A list of word tokens.

    Returns:
        List[str]: A list of lemmatized tokens.

    Raises:
        PreprocessingError: If tokens are invalid.
    """
    if not isinstance(tokens, list) or not all(isinstance(t, str) for t in tokens):
        raise PreprocessingError("Input tokens for lemmatization must be a list of strings.")

    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in tokens]
    return lemmatized_tokens
