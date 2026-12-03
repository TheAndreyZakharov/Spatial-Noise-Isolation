"""Local structured diagnostics with bounded rotating files."""

import json
import logging
import math
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOGGER_NAME = "spatial_noise_isolation"
SAFE_FIELDS = frozenset(
    {
        "block_size",
        "callback_queue_depth",
        "capture_dropouts",
        "dsp_queue_depth",
        "elapsed_seconds",
        "frames_processed",
        "input_device_index",
        "input_clock_corrections",
        "input_lag_samples",
        "log_path",
        "mode_from",
        "mode_to",
        "monitor_buffer_ms",
        "output_clock_correction_ppm",
        "output_overflows",
        "output_underflows",
        "page",
        "primary_channel",
        "processed_samples",
        "reason",
        "recorder_dropped_blocks",
        "recorder_queue_depth",
        "reference_channel",
        "reference_device_index",
        "transition_blocks",
        "user_data_bytes",
        "command",
        "device_index",
        "duration_ms",
        "error_type",
        "mode",
        "sample_rate",
        "status",
        "tracks",
    }
)


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = getattr(record, "sni_event", "message")
        fields = getattr(record, "sni_fields", {})
        payload: dict[str, object] = {
            "time_utc": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "event": event,
            "message": record.getMessage(),
        }
        if isinstance(fields, dict):
            for name, value in fields.items():
                if (
                    name in SAFE_FIELDS
                    and isinstance(value, (str, int, float, bool, type(None)))
                    and not (isinstance(value, float) and not math.isfinite(value))
                ):
                    payload[name] = value
        return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def log_directory() -> Path:
    """Return the project-local log directory next to the source tree."""
    return Path(__file__).resolve().parents[2] / "logs"


def configure_logging(directory: Path | None = None, level: int = logging.INFO) -> Path | None:
    """Configure one rotating handler; return None if logging cannot be opened."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    logger.propagate = False
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    root = directory or log_directory()
    try:
        root.mkdir(parents=True, exist_ok=True)
        path = root / "sni.jsonl"
        handler = RotatingFileHandler(
            path, maxBytes=2 * 1024 * 1024, backupCount=5, encoding="utf-8"
        )
    except OSError:
        logger.addHandler(logging.NullHandler())
        return None
    handler.setFormatter(JSONFormatter())
    logger.addHandler(handler)
    return path


def log_event(level: int, event: str, message: str, **fields: object) -> None:
    if not isinstance(event, str) or not event or not event.replace("_", "").isalnum():
        raise ValueError("Diagnostic event name must contain letters, digits or underscores")
    logging.getLogger(LOGGER_NAME).log(
        level,
        message,
        extra={"sni_event": event, "sni_fields": fields},
    )
