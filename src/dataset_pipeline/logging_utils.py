"""PII-safe logging utilities enforcing the Zero-Leakage rule."""

import logging
import re

# Conservative patterns to ensure no raw PII slips through safe logging wrappers.
_REDACT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{6}[-\s]?[1-8]\d{6}\b"), "[MASKED_ID]"),
    (re.compile(r"\b01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}\b"), "[MASKED_PHONE]"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[MASKED_EMAIL]"),
    (re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[MASKED_CARD]"),
)


class PIISanitizingFilter(logging.Filter):
    """Logging filter that scrubs accidental structured PII patterns from messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize formatted log text in-place before emission.

        Args:
            record: LogRecord about to be handled.

        Returns:
            Always True so the sanitized record is emitted.
        """
        rendered = record.getMessage()
        sanitized = sanitize_log_text(rendered)
        record.msg = sanitized
        record.args = ()
        return True


def sanitize_log_text(message: str) -> str:
    """Mask any accidental structured PII pattern in a log string.

    Args:
        message: Candidate log message string.

    Returns:
        Sanitized message with structured PII patterns masked.
    """
    result = message
    for pattern, replacement in _REDACT_PATTERNS:
        result = pattern.sub(replacement, result)
    return result


def get_pipeline_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a PII-safe pipeline logger.

    Args:
        name: Module logger name.
        level: Logging level threshold.

    Returns:
        Configured Logger instance with PIISanitizingFilter attached.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        handler.addFilter(PIISanitizingFilter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
