"""Central configuration constants, model identifiers, and PII label mappings."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
RESOURCES_DATA_DIR: Path = DATA_DIR / "resources"
INTERMEDIATE_DATA_DIR: Path = DATA_DIR / "intermediate"
REVIEW_QUEUE_DIR: Path = DATA_DIR / "review_queue"
FINAL_DATA_DIR: Path = DATA_DIR / "final"

# Oracle utility and labeling thresholds (Step 5)
UTILITY_TAU: float = 0.85
UTILITY_DELTA: float = 0.05
BERTSCORE_WEIGHT: float = 0.6
ROUGEL_WEIGHT: float = 0.4

# Judge edge-case thresholds (Step 6 — v2 strict filter: every rubric >= 4, total >= 13)
JUDGE_MIN_RUBRIC_PASS: int = 4
JUDGE_MIN_TOTAL_PASS: int = 13

# Train / Validation / Test split ratios
SPLIT_RATIOS: dict[Literal["train", "val", "test"], float] = {
    "train": 0.8,
    "val": 0.1,
    "test": 0.1,
}

# Model identifiers (overridable via environment variables)
KOPII_NER_MODEL: str = os.getenv("KOPII_NER_MODEL", "seongyeon1/ko-pii-ner-roberta-base")
ORACLE_MLX_MODEL: str = os.getenv("ORACLE_MLX_MODEL", "mlx-community/Qwen2.5-32B-Instruct-4bit")
BERTSCORE_MODEL: str = os.getenv("BERTSCORE_MODEL", "beomi/KcELECTRA-base-v2022")
GEMINI_SYNTH_MODEL: str = os.getenv("GEMINI_SYNTH_MODEL", "gemini-3.8-flash")
GEMINI_ORACLE_MODEL: str = os.getenv("GEMINI_ORACLE_MODEL", "gemini-3.8-flash")
GEMINI_JUDGE_MODEL: str = os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.8-flash")
GEMINI_MODEL_QUOTA_FALLBACKS: dict[str, str] = {
    "gemini-3.8-flash": "gemini-3.6-flash",
}
ORACLE_BACKEND: str = os.getenv("ORACLE_BACKEND", "gemini")
CLASSIFIER_BASE_MODEL: str = "klue/roberta-base"

# API cost guard and pricing (USD per 1M input / output tokens; 20,000 KRW ceiling safety cap)
MAX_API_BUDGET_USD: float = float(os.getenv("MAX_API_BUDGET_USD", "12.00"))
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
}
DEFAULT_MODEL_PRICING_PER_1M: tuple[float, float] = (1.00, 4.00)

# Protected PII Taxonomy (12 active types = 5 high-risk + 7 task-aware)
HIGH_RISK_PII_TYPES: frozenset[str] = frozenset(
    {
        "RRN",
        "FOREIGNER_ID",
        "PASSPORT",
        "DRIVER_LICENSE",
        "CARD_NUMBER",
    }
)

TASK_AWARE_PII_TYPES: frozenset[str] = frozenset(
    {
        "PERSON",
        "PHONE",
        "EMAIL",
        "ADDRESS",
        "BANK_ACCOUNT",
        "DATE_OF_BIRTH",
        "AFFILIATION",
    }
)

ALL_ACTIVE_PII_TYPES: frozenset[str] = HIGH_RISK_PII_TYPES | TASK_AWARE_PII_TYPES

# Mapping from seongyeon1/ko-pii-ner-roberta-base (20 labels) to 12 active PII types.
# Out-of-scope 8 labels are mapped to None to exclude them cleanly while keeping
# a minimal extension hook for future expansion.
KOPII_LABEL_MAP: dict[str, str | None] = {
    "RRN": "RRN",
    "FOREIGNER_REG_NUM": "FOREIGNER_ID",
    "PASSPORT_NUM": "PASSPORT",
    "DRIVER_LICENSE_NUM": "DRIVER_LICENSE",
    "CARD_NUM": "CARD_NUMBER",
    "PERSON_NAME": "PERSON",
    "PHONE_NUM": "PHONE",
    "EMAIL": "EMAIL",
    "ADDRESS": "ADDRESS",
    "ACCOUNT_NUM": "BANK_ACCOUNT",
    "DOB": "DATE_OF_BIRTH",
    "AFFILIATION": "AFFILIATION",
    # Excluded 8 out-of-scope labels (minimal extension hook)
    "AGE": None,
    "BIZ_REG_NUM": None,
    "IP_ADDRESS": None,
    "PLATE_NUM": None,
    "POSITION": None,
    "SENSITIVE_ATTR": None,
    "URL_PERSONAL": None,
    "USER_ID": None,
}

TASK_TYPES: tuple[str, ...] = ("T1", "T2", "T3", "T4", "T5")

# Step 1 ingestion & semantic chunking parameters
RANDOM_SEED: int = 42
MAX_TOTAL_RAW_CHUNKS: int = 9000
MIN_CHUNK_CHARS: int = 120
TARGET_CHUNK_CHARS: int = 420
MAX_CHUNK_CHARS: int = 650
MERGE_TAIL_MAX_CHARS: int = 750
MIN_HANGUL_CHARS: int = 20

# Step 2 NER + Regex detection parameters
NER_BATCH_SIZE: int = 32
NER_MAX_LENGTH: int = 512
NER_STRIDE: int = 64
NER_MIN_CONFIDENCE: float = 0.50
STEP2_CHECKPOINT_FLUSH_SIZE: int = 500
SPAN_HYBRID_OVERLAP_RATIO: float = 0.50

# Step 3 Virtualization, rare-type core augmentation, and offline noise pool parameters
NOISE_POOL_SIZE: int = 5000
STEP3_MAX_AUGMENTED_TEXT_CHARS: int = 780
STEP3_RARE_AUGMENT_TARGETS: dict[str, int] = {
    "BANK_ACCOUNT": 1000,
    "DATE_OF_BIRTH": 950,
    "ADDRESS": 400,
}

# Step 4, 5, 6 parameters
PILOT_SAMPLE_COUNT: int = 25
STEP4_MAX_RETRIES: int = 2
LLM_API_MAX_RETRIES: int = 5
STEP4_CONCURRENCY: int = 8
STEP5A_SAMPLE_CONCURRENCY: int = 3
STEP5A_CANONICAL_CONCURRENCY: int = 5
STEP6_CONCURRENCY: int = 8
HIGH_RISK_PREMASK_TOKEN: str = "[MASKED_HIGH_RISK]"
INSUFFICIENT_INFO_TOKEN: str = "[INSUFFICIENT_INFO]"
T3_VALUE_EXTRACTION_RETAIN_OVERRIDE: bool = True
T4_EXACT_MATCH_OVERRIDE: bool = True
T1_PERSON_NO_RETAIN_GUARD: bool = True
T5_ABSTRACT_PARAPHRASE_GUARD: bool = True
T5_ABSTRACT_BERT_RECOVERY_FLOOR: float = 0.86
UNUSED_ENTITY_SEMANTIC_REDACT_GUARD: bool = True
UNUSED_ENTITY_BERT_FLOOR: float = 0.78
LONG_TEXT_DILUTION_ABSTRACT_GUARD: bool = True
HIGH_RISK_FLATTEN_STRIP_EMPTY: bool = True
BERTSCORE_NUM_LAYERS: int = 12
KLUE_MAX_TOKENS: int = 512
FLATTEN_WINDOW_CHARS: int = 420

DomainType = Literal["RESUME", "TRADE_CONTRACT"]


@dataclass(frozen=True)
class SourceDatasetSpec:
    """Configuration for a single Hugging Face source dataset in Step 1.

    Attributes:
        dataset_id: Hugging Face dataset repository identifier.
        split: Split name to read from Hugging Face.
        domain: Target document domain category.
        text_columns: Ordered tuple of column names containing document text.
        chunk_quota: Maximum number of cleaned chunks to emit for this dataset.
        max_source_rows: Safety cap on source rows scanned while filling quota.
        reconstruct_double_space_lines: Whether to convert 2+ spaces to newlines
            for single-line punctuation-stripped datasets.
    """

    dataset_id: str
    split: str
    domain: DomainType
    text_columns: tuple[str, ...]
    chunk_quota: int
    max_source_rows: int
    reconstruct_double_space_lines: bool = False


# Resume-only source datasets for December demo focus (trade contract dataset excluded).
STEP1_DATASET_SPECS: tuple[SourceDatasetSpec, ...] = (
    SourceDatasetSpec(
        dataset_id="lumo-947/resume-matching-dataset-v2",
        split="train",
        domain="RESUME",
        text_columns=("resume", "selfintro"),
        chunk_quota=6000,
        max_source_rows=8000,
        reconstruct_double_space_lines=False,
    ),
    SourceDatasetSpec(
        dataset_id="recuse/resume-jd-match-kr",
        split="train",
        domain="RESUME",
        text_columns=("resume",),
        chunk_quota=3000,
        max_source_rows=8000,
        reconstruct_double_space_lines=True,
    ),
)
