import os
import unittest

import pandas as pd

from text_categorizer.config import Config
from text_categorizer.data.loader import load_dataset, validate_dataset
from text_categorizer.utils.exceptions import DataError


class TestLoader(unittest.TestCase):
    def setUp(self):
        self.test_csv_path = "test_sentences.csv"
        self.config = Config.load("C:/25D/L16/KNN/config/default_config.json")
        with open(self.test_csv_path, "w") as f:
            f.write("id,text,label\n")
            f.write("1,This is a test sentence.,Sports\n")
            f.write("2,This is another test sentence.,Politics\n")

    def tearDown(self):
        os.remove(self.test_csv_path)

    def test_load_dataset(self):
        df = load_dataset(self.test_csv_path, config=self.config)
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 2)
        self.assertTrue(all(col in df.columns for col in ["id", "text", "label"]))

    def test_validate_dataset(self):
        df = pd.DataFrame(
            {
                "id": [1, 2],
                "text": ["This is a test", "This is another test sentence"],
                "label": ["Sports", "Technology"],
            }
        )
        is_valid, errors = validate_dataset(df, self.config)
        self.assertFalse(is_valid)

        df = pd.DataFrame(
            {
                "id": [1, 2],
                "text": ["This is a test sentence", "This is another test sentence"],
                "label": ["Sports", "InvalidLabel"],
            }
        )
        is_valid, errors = validate_dataset(df, self.config)
        self.assertFalse(is_valid)

    def test_load_dataset_invalid(self):
        with open(self.test_csv_path, "a") as f:
            f.write("3,Short,Sports\n")
        with self.assertRaises(DataError):
            load_dataset(self.test_csv_path, config=self.config)


if __name__ == "__main__":
    unittest.main()
