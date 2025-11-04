import pandas as pd
from pathlib import Path
from typing import List, Tuple

from text_categorizer.utils.exceptions import DataError

def load_dataset(filepath: Path, validate: bool = True) -> pd.DataFrame:
    """
    Load and validate dataset from a CSV file.

    Args:
        filepath: Path to the CSV file.
        validate: Whether to validate data format.

    Returns:
        DataFrame with columns: [id, text, label]

    Raises:
        DataError: If file not found or invalid format.
    """
    if not filepath.exists():
        raise DataError(f"Dataset file not found: {filepath}")

    try:
        df = pd.read_csv(filepath)
    except Exception as e:
        raise DataError(f"Error loading dataset from {filepath}: {e}")

    if validate:
        # Basic validation: check for required columns
        required_columns = ['id', 'text', 'label']
        if not all(col in df.columns for col in required_columns):
            raise DataError(f"Dataset must contain columns: {required_columns}. Found: {df.columns.tolist()}")
        
        # Check for empty text or labels
        if df['text'].isnull().any() or df['label'].isnull().any():
            raise DataError("Dataset contains null values in 'text' or 'label' columns.")

    return df

def validate_dataset(df: pd.DataFrame, categories: List[str]) -> Tuple[bool, List[str]]:
    """
    Validate dataset format and content.

    Args:
        df: Input DataFrame.
        categories: Expected category labels.

    Returns:
        (is_valid, error_messages)
    """
    errors = []
    is_valid = True

    if not all(col in df.columns for col in ['id', 'text', 'label']):
        is_valid = False
        errors.append("DataFrame must contain 'id', 'text', and 'label' columns.")
        return is_valid, errors

    if df['text'].isnull().any():
        is_valid = False
        errors.append("Null values found in 'text' column.")

    if df['label'].isnull().any():
        is_valid = False
        errors.append("Null values found in 'label' column.")

    if not df['label'].isin(categories).all():
        is_valid = False
        invalid_labels = df[~df['label'].isin(categories)]['label'].unique().tolist()
        errors.append(f"Invalid labels found: {invalid_labels}. Expected categories: {categories}")

    # Check for sentence length (assuming min_sentence_length and max_sentence_length from config)
    # This part would typically use the Config object, but for now, we'll skip it or use placeholders.
    # For a more complete implementation, the config object would be passed or accessed globally.

    return is_valid, errors