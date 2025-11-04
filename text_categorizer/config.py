import json
import yaml
from pathlib import Path

class Config:
    """
    Manages the loading and access of configuration parameters from a YAML file.
    """
    _instance = None

    def __new__(cls, config_path: Path = None):
        if cls._instance is None:
            cls._instance = super(Config, cls).__new__(cls)
            cls._instance._config = {}
            if config_path:
                cls._instance.load(config_path)
        return cls._instance

    def load(self, config_path: Path):
        """
        Loads configuration from a specified YAML file.
        """
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        with open(config_path, 'r') as f:
            self._config.update(yaml.safe_load(f))

    def get(self, key: str, default=None):
        """
        Retrieves a configuration value using a dot-separated key.
        Example: config.get('section.subsection.key')
        """
        keys = key.split('.')
        value = self._config
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        return value

    def set(self, key: str, value):
        """
        Sets a configuration value using a dot-separated key.
        Example: config.set('section.subsection.key', new_value)
        """
        keys = key.split('.')
        target = self._config
        for i, k in enumerate(keys):
            if i == len(keys) - 1:
                target[k] = value
            else:
                if not isinstance(target, dict):
                    raise TypeError(f"Cannot set value: '{'.'.join(keys[:i+1])}' is not a dictionary.")
                if k not in target:
                    target[k] = {}
                target = target[k]

    def __str__(self):
        return json.dumps(self._config, indent=2)

    def __repr__(self):
        return f"Config({self._config})"