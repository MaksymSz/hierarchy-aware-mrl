"""CLI logging to stderr; support timestamped file logging."""

import datetime
import logging
import sys
from pathlib import Path


class ColoredFormatter(logging.Formatter):
    """Format log records with ANSI colors for terminal stderr output."""

    COLORS = {
        logging.DEBUG: "\033[36m",       # Cyan
        logging.INFO: "\033[32m",        # Green
        logging.WARNING: "\033[33m",     # Yellow
        logging.ERROR: "\033[31m",       # Red
        logging.CRITICAL: "\033[1;31m",  # Bold Red
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        orig_levelname = record.levelname
        color = self.COLORS.get(record.levelno, "")
        if color and sys.stderr.isatty():
            record.levelname = f"{color}{orig_levelname}{self.RESET}"
        result = super().format(record)
        record.levelname = orig_levelname
        return result


def get_timestamped_log_file(root: Path, stage: str = "collect") -> Path:
    """Return a path to a timestamped log file: logs/<stage>/<YYYYMMDD_HHMMSS>.log."""
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = root / "logs" / stage
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / f"{timestamp}.log"


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> None:
    """Configure root logger with colored stderr output and optional file logging."""
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    root_logger.handlers.clear()

    stderr_handler = logging.StreamHandler(sys.stderr)
    stderr_handler.setLevel(level)
    stderr_handler.setFormatter(ColoredFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    root_logger.addHandler(stderr_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        )
        root_logger.addHandler(file_handler)
