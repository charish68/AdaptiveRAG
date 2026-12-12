"""Project logging.

Call ``configure_logging`` once at a process entry point. Library modules
should use ``logging.getLogger(__name__)`` and should not call ``print``.
"""

from __future__ import annotations

import logging
from pathlib import Path


_LOGGER_NAME = "adaptiverag"


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Attach a stream handler, and optionally a file handler, to the project logger.

    Existing handlers are replaced so repeated calls from tests do not
    duplicate lines.

    Args:
        level: A standard logging level name such as ``INFO`` or ``DEBUG``.
        log_file: Optional UTF-8 log path. Parent directories are created.

    Returns:
        The ``adaptiverag`` logger.

    Raises:
        ValueError: ``level`` is not a known logging level name.
    """
    if not isinstance(level, str):
        raise ValueError(f"Unknown log level: {level}")
    level_name = level.upper()
    if level_name not in logging.getLevelNamesMapping():
        raise ValueError(f"Unknown log level: {level}")

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(level_name)
    logger.propagate = False
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger
