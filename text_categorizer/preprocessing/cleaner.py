import re

from text_categorizer.utils.exceptions import PreprocessingError


def clean_text(text: str, lowercase: bool = True, remove_punctuation: bool = True) -> str:
    """
    Cleans raw text data by converting to lowercase, removing punctuation, and extra whitespace.

    Args:
        text (str): The raw input text.
        lowercase (bool): Whether to convert text to lowercase. Defaults to True.
        remove_punctuation (bool): Whether to remove punctuation marks. Defaults to True.

    Returns:
        str: The cleaned text string.

    Raises:
        PreprocessingError: If the input text is empty or invalid.
    """
    if not isinstance(text, str) or not text.strip():
        raise PreprocessingError("Input text for cleaning cannot be empty or non-string.")

    if lowercase:
        text = text.lower()

    if remove_punctuation:
        # Remove punctuation (keep alphanumeric and spaces)
        text = re.sub(r"[^\w\s]", "", text)

    # Remove extra whitespace, including newlines and tabs, and strip leading/trailing spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text
