"""Project-wide logging setup.

Named ``log`` rather than ``logging`` so it never shadows the standard library module.

Usage::

    from lungrisk.common.log import get_logger
    logger = get_logger(__name__)
"""

from __future__ import annotations

import logging
from pathlib import Path

ROOT_LOGGER_NAME = "lungrisk"
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _root() -> logging.Logger:
    root = logging.getLogger(ROOT_LOGGER_NAME)
    if not any(getattr(h, "_lungrisk_console", False) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
        handler._lungrisk_console = True  # type: ignore[attr-defined]
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.propagate = False
    return root


def get_logger(name: str = ROOT_LOGGER_NAME) -> logging.Logger:
    """Return a logger under the ``lungrisk`` hierarchy with a console handler attached."""
    _root()
    if name == ROOT_LOGGER_NAME or name.startswith(f"{ROOT_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{ROOT_LOGGER_NAME}.{name}")


def add_file_handler(path: str | Path, level: int = logging.INFO) -> logging.Handler:
    """Also write all ``lungrisk`` logs to ``path`` (used to keep a log per run)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, DATE_FORMAT))
    _root().addHandler(handler)
    return handler
