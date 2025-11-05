import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from text_categorizer.utils.exceptions import DataError


def save_dataframe(df: pd.DataFrame, filepath: Path):
    """
    Saves a pandas DataFrame to a CSV file.
    """
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
    except Exception as e:
        raise DataError(f"Error saving DataFrame to {filepath}: {e}")


def load_dataframe(filepath: Path) -> pd.DataFrame:
    """
    Loads a pandas DataFrame from a CSV file.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"DataFrame file not found: {filepath}")
    try:
        return pd.read_csv(filepath)
    except Exception as e:
        raise DataError(f"Error loading DataFrame from {filepath}: {e}")


def save_numpy_array(array: np.ndarray, filepath: Path):
    """
    Saves a NumPy array to a .npy file.
    """
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        np.save(filepath, array)
    except Exception as e:
        raise DataError(f"Error saving NumPy array to {filepath}: {e}")


def load_numpy_array(filepath: Path) -> np.ndarray:
    """
    Loads a NumPy array from a .npy file.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"NumPy array file not found: {filepath}")
    try:
        return np.load(filepath)
    except Exception as e:
        raise DataError(f"Error loading NumPy array from {filepath}: {e}")


def save_model(model: Any, filepath: Path):
    """
    Saves a trained model using joblib.
    """
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, filepath)
    except Exception as e:
        raise DataError(f"Error saving model to {filepath}: {e}")


def load_model(filepath: Path) -> Any:
    """
    Loads a trained model using joblib.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    try:
        return joblib.load(filepath)
    except Exception as e:
        raise DataError(f"Error loading model from {filepath}: {e}")


def save_json(data: dict, filepath: Path):
    """
    Saves a dictionary to a JSON file.
    """
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        raise DataError(f"Error saving JSON to {filepath}: {e}")


def load_json(filepath: Path) -> dict:
    """
    Loads a dictionary from a JSON file.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"JSON file not found: {filepath}")
    try:
        with open(filepath, "r") as f:
            return json.load(f)
    except Exception as e:
        raise DataError(f"Error loading JSON from {filepath}: {e}")
