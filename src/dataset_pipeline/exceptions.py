"""Custom exception hierarchy for the dataset pipeline."""


class DatasetPipelineError(Exception):
    """Base exception for all dataset pipeline failures."""


class ConfigurationError(DatasetPipelineError):
    """Raised when configuration values or environment variables are invalid."""


class DataIngestionError(DatasetPipelineError):
    """Raised when loading, cleaning, or chunking source datasets fails."""


class OffsetIntegrityError(DatasetPipelineError):
    """Raised when span offsets fail integrity or overlap validation."""


class CheckpointError(DatasetPipelineError):
    """Raised when reading or writing pipeline checkpoints fails."""


class LLMAPIError(DatasetPipelineError):
    """Raised when Gemini or local SLM inference fails after retries."""


class BudgetExceededError(DatasetPipelineError):
    """Raised when cumulative API spending reaches MAX_API_BUDGET_USD."""


class PipelineValidationError(DatasetPipelineError):
    """Raised when synthesized prompts or outputs fail schema/PII constraints."""
