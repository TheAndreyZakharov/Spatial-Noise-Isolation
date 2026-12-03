import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pytest

from spatial_noise_isolation.logging_setup import (
    LOGGER_NAME,
    configure_logging,
    log_directory,
    log_event,
)


def test_default_log_directory_is_inside_the_project() -> None:
    project_root = Path(__file__).resolve().parents[1]
    assert log_directory() == project_root / "logs"


def test_structured_logs_rotate_without_audio_samples(tmp_path) -> None:
    path = configure_logging(tmp_path)
    assert path is not None
    logger = logging.getLogger(LOGGER_NAME)
    assert len(logger.handlers) == 1
    handler = logger.handlers[0]
    assert isinstance(handler, RotatingFileHandler)
    assert handler.maxBytes == 2 * 1024 * 1024
    assert handler.backupCount == 5
    handler.maxBytes = 500
    try:
        for index in range(10):
            log_event(
                logging.INFO,
                "audio_stopped",
                "Audio streams stopped",
                capture_dropouts=index,
                audio_samples=[0.1, 0.2],
            )
        handler.flush()
        assert path.with_name("sni.jsonl.1").is_file()
        row = json.loads(path.read_text().splitlines()[-1])
        assert row["event"] == "audio_stopped"
        assert row["capture_dropouts"] == 9
        assert "audio_samples" not in row
        assert "time_utc" in row
        with pytest.raises(ValueError):
            log_event(logging.INFO, "bad event", "Invalid event")
    finally:
        logger.removeHandler(handler)
        handler.close()
