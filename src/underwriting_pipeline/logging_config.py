"""Logging setup with structlog: readable console output locally, JSON lines in CI.

JSON is used when ``CI=true`` or ``LOG_FORMAT=json``; anything else gives console output.
"""

import os
import sys

import structlog


def json_logs_enabled() -> bool:
    """True when CI=true or LOG_FORMAT=json (read from the environment on each call)."""
    return (
        os.environ.get("CI", "").strip().lower() == "true"
        or os.environ.get("LOG_FORMAT", "").strip().lower() == "json"
    )


def configure_logging() -> None:
    """Configure structlog for this process: JSON renderer in CI or with LOG_FORMAT=json."""
    renderer = (
        structlog.processors.JSONRenderer()
        if json_logs_enabled()
        else structlog.dev.ConsoleRenderer()
    )
    structlog.configure(
        processors=[
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            renderer,
        ],
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=False,
    )
