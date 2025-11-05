class TextCategorizerError(Exception):
    """Base exception for all custom errors"""

    pass


class DataError(TextCategorizerError):
    """Data loading, validation, or format errors"""

    pass


class PreprocessingError(TextCategorizerError):
    """Text preprocessing errors"""

    pass


class VectorizationError(TextCategorizerError):
    """Vectorization or normalization errors"""

    pass


class ModelError(TextCategorizerError):
    """Model training or prediction errors"""

    pass


class ConfigurationError(TextCategorizerError):
    """Configuration loading or validation errors"""

    pass
