"""Unit tests verifying PII Zero-Leakage logging safeguards."""

import logging

import pytest

from dataset_pipeline.logging_utils import PIISanitizingFilter, sanitize_log_text


def test_sanitize_log_text_masks_structured_pii() -> None:
    """Structured PII strings must be scrubbed before emission."""
    raw_message = (
        "entity=E001 rrn=980514-1234567 phone=010-1234-5678 "
        "email=user.test@example.co.kr card=1234-5678-9012-3456"
    )
    sanitized = sanitize_log_text(raw_message)

    assert "980514-1234567" not in sanitized
    assert "010-1234-5678" not in sanitized
    assert "user.test@example.co.kr" not in sanitized
    assert "1234-5678-9012-3456" not in sanitized
    assert "entity=E001" in sanitized


def test_pii_sanitizing_filter_scrubs_log_records(caplog: pytest.LogCaptureFixture) -> None:
    """Attached logging filter must mask formatted arguments in LogRecord."""
    logger = logging.getLogger("test.pii.zero_leak")
    logger.setLevel(logging.INFO)
    logger.propagate = True

    filt = PIISanitizingFilter()
    logger.addFilter(filt)
    try:
        with caplog.at_level(logging.INFO, logger="test.pii.zero_leak"):
            logger.info("detected phone=%s for entity_id=%s", "010-9999-8888", "E042")
    finally:
        logger.removeFilter(filt)

    assert len(caplog.records) == 1
    rendered = caplog.records[0].getMessage()
    assert "010-9999-8888" not in rendered
    assert "[MASKED_PHONE]" in rendered
    assert "entity_id=E042" in rendered
