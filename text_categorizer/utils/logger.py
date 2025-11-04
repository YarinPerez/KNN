import logging
import os
from datetime import datetime
from pathlib import Path

def setup_logging(log_level: str = "INFO", log_file: Path = None, console_output: bool = True):
    """
    Sets up the logging configuration for the application.

    Args:
        log_level (str): The minimum logging level (e.g., "DEBUG", "INFO", "WARNING", "ERROR").
        log_file (Path): Optional path to a log file. If provided, logs will be written to this file.
        console_output (bool): Whether to output logs to the console.
    """
    # Create a logger instance
    logger = logging.getLogger("text_categorizer")
    logger.setLevel(log_level)

    # Define a formatter
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Clear existing handlers to prevent duplicate logs
    if logger.hasHandlers():
        logger.handlers.clear()

    # Console handler
    if console_output:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    # File handler
    if log_file:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger

# Example usage (can be called from main script)
# if __name__ == "__main__":
#     log_dir = Path("logs")
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_file_path = log_dir / f"pipeline_{timestamp}.log"
#     logger = setup_logging(log_level="DEBUG", log_file=log_file_path, console_output=True)
#     logger.info("Logging setup complete.")
#     logger.debug("This is a debug message.")
#     logger.error("This is an error message.")