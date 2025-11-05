import json
import os
import unittest

from text_categorizer.config import Config
from text_categorizer.utils.exceptions import ConfigurationError


class TestConfig(unittest.TestCase):
    def setUp(self):
        self.test_config_path = "test_config.json"
        self.update_config_path = "update_config.json"
        with open(self.test_config_path, "w") as f:
            json.dump({"a": 1, "b": {"c": 2}}, f)
        with open(self.update_config_path, "w") as f:
            json.dump({"b": {"d": 3}, "e": 4}, f)

    def tearDown(self):
        os.remove(self.test_config_path)
        os.remove(self.update_config_path)

    def test_load(self):
        config = Config.load(self.test_config_path)
        self.assertEqual(config.get("a"), 1)
        self.assertEqual(config.get("b.c"), 2)

    def test_get(self):
        config = Config.load(self.test_config_path)
        self.assertEqual(config.get("b.c"), 2)
        self.assertIsNone(config.get("b.x"))
        self.assertEqual(config.get("b.x", "default"), "default")

    def test_set(self):
        config = Config.load(self.test_config_path)
        config.set("b.c", 3)
        self.assertEqual(config.get("b.c"), 3)
        config.set("f.g", 5)
        self.assertEqual(config.get("f.g"), 5)

    def test_update(self):
        config = Config.load(self.test_config_path)
        config.update(self.update_config_path)
        self.assertEqual(config.get("a"), 1)
        self.assertEqual(config.get("b.c"), 2)
        self.assertEqual(config.get("b.d"), 3)
        self.assertEqual(config.get("e"), 4)

    def test_file_not_found(self):
        with self.assertRaises(ConfigurationError):
            Config.load("non_existent_file.json")

    def test_invalid_json(self):
        with open("invalid.json", "w") as f:
            f.write("invalid json")
        with self.assertRaises(ConfigurationError):
            Config.load("invalid.json")
        os.remove("invalid.json")


if __name__ == "__main__":
    unittest.main()
