"""One rotating log file, so problems on someone else's computer can be diagnosed.

The log holds events and errors (with stack traces), never question or document text.
"""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import DATA_DIR

LOGGER_NAME = "orgmind"
MAX_BYTES = 1_000_000
BACKUPS = 3


def log_path(data_dir: str | Path | None = None) -> Path:
    return Path(data_dir or DATA_DIR) / "logs" / "orgmind.log"


def setup_logging(data_dir: str | Path | None = None) -> logging.Logger:
    """Configure the ``orgmind`` logger once (calling it again adds no duplicate handlers)."""
    logger = logging.getLogger(LOGGER_NAME)
    path = log_path(data_dir)
    if any(getattr(h, "baseFilename", None) == str(path.resolve()) for h in logger.handlers):
        return logger
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(path, maxBytes=MAX_BYTES, backupCount=BACKUPS, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, os.getenv("ORGMIND_LOG_LEVEL", "INFO").upper(), logging.INFO))
    logger.propagate = False
    return logger


def tail(lines: int = 100, data_dir: str | Path | None = None) -> list[str]:
    """The last ``lines`` lines of the log (newest last)."""
    path = log_path(data_dir)
    if not path.exists():
        return []
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - 200_000))
        data = handle.read().decode("utf-8", errors="replace")
    return data.splitlines()[-max(1, lines):]
