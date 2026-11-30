"""Pydantic v2 schemas for core gateway models and dataset pipeline checkpoints."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PIIType = Literal[
    "RRN",
    "FOREIGNER_ID",
    "PASSPORT",
    "DRIVER_LICENSE",
    "CARD_NUMBER",
    "PERSON",
    "PHONE",
    "EMAIL",
    "ADDRESS",
    "BANK_ACCOUNT",
    "DATE_OF_BIRTH",
    "AFFILIATION",
]
DetectionMethod = Literal["REGEX", "NER", "HYBRID"]
PolicyAction = Literal["REDACT", "ABSTRACT", "RETAIN"]
DecisionSource = Literal["SECURITY_RULE", "TASK_AWARE"]
TaskType = Literal["T1", "T2", "T3", "T4", "T5"]
DomainType = Literal["RESUME", "TRADE_CONTRACT"]
SplitName = Literal["train", "val", "test"]


# ---------------------------------------------------------------------------
# 4 Core Gateway Schemas (GEMINI.md Section 4)
# ---------------------------------------------------------------------------


class InputItem(BaseModel):
    """Single multimodal input item inside a user Request."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1)
    source_type: Literal["TEXT", "IMAGE", "PDF"]
    content_ref: str = Field(..., min_length=1)


class Request(BaseModel):
    """Top-level user request schema."""

    model_config = ConfigDict(extra="forbid")

    task_text: str = Field(..., min_length=1)
    inputs: list[InputItem] = Field(default_factory=list)


class UTLSource(BaseModel):
    """Origin metadata for a source contributing to a UnifiedTextLayer."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(..., min_length=1)
    source_type: Literal["TEXT", "IMAGE", "PDF"]
    source_role: Literal["TASK", "DOCUMENT"]


class UTLSegment(BaseModel):
    """Character-offset mapping segment linking UTL text to source locations."""

    model_config = ConfigDict(extra="forbid")

    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    source_id: str = Field(..., min_length=1)
    locations: dict[str, object] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_span(self) -> "UTLSegment":
        """Ensure end offset is strictly greater than start offset."""
        if self.end <= self.start:
            raise ValueError("UTLSegment end must be greater than start.")
        return self


class UnifiedTextLayer(BaseModel):
    """Unified text representation across text, image, and PDF inputs."""

    model_config = ConfigDict(extra="forbid")

    full_text: str
    sources: list[UTLSource] = Field(default_factory=list)
    segments: list[UTLSegment] = Field(default_factory=list)


class PIIEntity(BaseModel):
    """Detected PII entity storing metadata and offsets without raw text."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    type: PIIType
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    detection_method: DetectionMethod

    @model_validator(mode="after")
    def validate_span(self) -> "PIIEntity":
        """Ensure end offset is strictly greater than start offset."""
        if self.end <= self.start:
            raise ValueError("PIIEntity end must be greater than start.")
        return self


class TaskAwareDecision(BaseModel):
    """Policy decision assigned to an individual PII entity."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    action: PolicyAction
    decision_source: DecisionSource


# ---------------------------------------------------------------------------
# Step 1 Ingestion Output & Quality Report Schemas
# ---------------------------------------------------------------------------


class RawDocumentRecord(BaseModel):
    """Cleaned, semantically chunked source document emitted by Step 1."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainType
    source_dataset: str = Field(..., min_length=1)
    source_column: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    total_chunks_in_group: int = Field(..., ge=1)
    char_length: int = Field(..., ge=1)
    raw_text: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_char_length(self) -> "RawDocumentRecord":
        """Ensure stored char_length matches the actual raw_text length."""
        if self.char_length != len(self.raw_text):
            raise ValueError("char_length must exactly match len(raw_text).")
        return self


class DatasetStats(BaseModel):
    """Aggregate statistics for a single source dataset in Step 1."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    domain: DomainType
    rows_scanned: int = Field(..., ge=0)
    unique_source_groups: int = Field(..., ge=0)
    duplicate_source_rows_skipped: int = Field(..., ge=0)
    chunks_emitted: int = Field(..., ge=0)
    duplicate_chunks_skipped: int = Field(..., ge=0)
    short_or_invalid_chunks_dropped: int = Field(..., ge=0)


class LengthSummary(BaseModel):
    """Summary quantiles for chunk character lengths."""

    model_config = ConfigDict(extra="forbid")

    min_chars: int
    p25_chars: int
    median_chars: int
    p75_chars: int
    p95_chars: int
    max_chars: int


class Step1IngestionReport(BaseModel):
    """Quality, distribution, and leakage-verification report for Step 1."""

    model_config = ConfigDict(extra="forbid")

    total_chunks: int = Field(..., ge=0)
    total_unique_groups: int = Field(..., ge=0)
    max_total_cap: int = Field(..., ge=1)
    group_overlap_across_splits: int = Field(..., ge=0)
    html_tag_residual_chunks: int = Field(..., ge=0)
    control_char_residual_chunks: int = Field(..., ge=0)
    counts_by_domain: dict[str, int]
    counts_by_split: dict[str, int]
    groups_by_split: dict[str, int]
    length_summary: LengthSummary
    rough_pii_pattern_doc_counts: dict[str, int]
    per_dataset: list[DatasetStats]


# ---------------------------------------------------------------------------
# Step 2 NER + Regex Detection Output & Profiling Report Schemas
# ---------------------------------------------------------------------------


class DetectedPIIEntity(PIIEntity):
    """PIIEntity enriched with canonical grouping and confidence for offline dataset steps."""

    model_config = ConfigDict(extra="forbid")

    canonical_id: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)


class Step2DocumentRecord(BaseModel):
    """Structured document record emitted by Step 2 NER + Regex detection."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainType
    source_dataset: str = Field(..., min_length=1)
    raw_text: str = Field(..., min_length=1)
    entities: list[DetectedPIIEntity] = Field(default_factory=list)
    excluded_out_of_scope_counts: dict[str, int] = Field(default_factory=dict)


class Step2DetectionReport(BaseModel):
    """Aggregate detection quality and 7-type Task-Aware profiling report for Step 2."""

    model_config = ConfigDict(extra="forbid")

    total_documents: int = Field(..., ge=0)
    documents_with_any_pii: int = Field(..., ge=0)
    documents_with_task_aware_pii: int = Field(..., ge=0)
    documents_without_pii: int = Field(..., ge=0)
    total_entities: int = Field(..., ge=0)
    total_high_risk_entities: int = Field(..., ge=0)
    total_task_aware_entities: int = Field(..., ge=0)
    overlap_violations: int = Field(..., ge=0)
    offset_bound_violations: int = Field(..., ge=0)
    counts_by_pii_type: dict[str, int]
    doc_coverage_by_pii_type: dict[str, int]
    counts_by_detection_method: dict[str, int]
    counts_by_domain_and_type: dict[str, dict[str, int]]
    excluded_out_of_scope_totals: dict[str, int]
    rare_task_aware_types_for_step3: list[str]


# ---------------------------------------------------------------------------
# Step 3 Virtual PII Substitution & Noise Augmentation Schemas
# ---------------------------------------------------------------------------


EntityOrigin = Literal["VIRTUALIZED", "CORE_AUGMENTED"]


class Step3Entity(BaseModel):
    """Virtualized or core-augmented PII entity indexed against Step 3 text."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    type: PIIType
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    canonical_id: str = Field(..., min_length=1)
    origin: EntityOrigin = "VIRTUALIZED"

    @model_validator(mode="after")
    def validate_span(self) -> "Step3Entity":
        """Ensure end offset is strictly greater than start offset."""
        if self.end <= self.start:
            raise ValueError("Step3Entity end must be greater than start.")
        return self


class NoisePII(BaseModel):
    """Injected background noise PII metadata for Step 3 -> Step 4 handoff."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    type: PIIType
    value: str = Field(..., min_length=1)
    start_in_noise: int = Field(..., ge=0)
    end_in_noise: int = Field(..., gt=0)


class InjectedNoise(BaseModel):
    """Offline everyday background noise paired with its NoisePII descriptor."""

    model_config = ConfigDict(extra="forbid")

    noise_id: str = Field(..., min_length=1)
    pii_noise: NoisePII
    background_noise: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_noise_offset(self) -> "InjectedNoise":
        """Ensure background_noise slice matches pii_noise.value."""
        s = self.pii_noise.start_in_noise
        e = self.pii_noise.end_in_noise
        if self.background_noise[s:e] != self.pii_noise.value:
            raise ValueError("NoisePII offsets do not match background_noise substring.")
        return self


class Step3DocumentRecord(BaseModel):
    """Virtualized and noise-paired document record emitted by Step 3."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainType
    source_dataset: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    entities: list[Step3Entity] = Field(default_factory=list)
    injected_noise: InjectedNoise


class Step3VirtualizationReport(BaseModel):
    """Comprehensive verification and distribution report for Step 3."""

    model_config = ConfigDict(extra="forbid")

    input_step2_documents: int = Field(..., ge=0)
    skipped_no_pii_documents: int = Field(..., ge=0)
    total_output_documents: int = Field(..., ge=0)
    total_unique_groups: int = Field(..., ge=0)
    group_overlap_across_splits: int = Field(..., ge=0)
    noise_pool_size: int = Field(..., ge=0)
    total_core_entities: int = Field(..., ge=0)
    virtualized_entities: int = Field(..., ge=0)
    core_augmented_entities: int = Field(..., ge=0)
    total_noise_entities: int = Field(..., ge=0)
    offset_integrity_failures: int = Field(..., ge=0)
    noise_collision_count: int = Field(..., ge=0)
    canonical_consistency_failures: int = Field(..., ge=0)
    counts_by_domain: dict[str, int]
    counts_by_split: dict[str, int]
    core_counts_by_pii_type: dict[str, int]
    core_doc_coverage_by_pii_type: dict[str, int]
    augmented_counts_by_pii_type: dict[str, int]
    noise_counts_by_pii_type: dict[str, int]
    length_summary: LengthSummary


# ---------------------------------------------------------------------------
# Shared API Usage & Step 4-6 Schemas
# ---------------------------------------------------------------------------


class APIUsageSummary(BaseModel):
    """Cumulative token and estimated USD cost metadata for API steps."""

    model_config = ConfigDict(extra="forbid")

    calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thought_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)


Step4EntityOrigin = Literal["VIRTUALIZED", "CORE_AUGMENTED", "NOISE"]


class Step4Entity(BaseModel):
    """PII entity indexed against Step 4 fused text (core + injected noise)."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    type: PIIType
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    canonical_id: str = Field(..., min_length=1)
    origin: Step4EntityOrigin

    @model_validator(mode="after")
    def validate_span(self) -> "Step4Entity":
        """Ensure end offset is strictly greater than start offset."""
        if self.end <= self.start:
            raise ValueError("Step4Entity end must be greater than start.")
        return self


class Step4SynthesizedRecord(BaseModel):
    """Implicit H2AI task-synthesized record emitted by Step 4."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainType
    source_dataset: str = Field(..., min_length=1)
    task_type: TaskType
    task_text: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    entities: list[Step4Entity] = Field(default_factory=list)


class Step4SynthesisReport(BaseModel):
    """Verification and balance report for Step 4 synthesis."""

    model_config = ConfigDict(extra="forbid")

    target_count: int = Field(..., ge=0)
    total_samples: int = Field(..., ge=0)
    failed_samples: int = Field(..., ge=0)
    total_entities: int = Field(..., ge=0)
    task_text_pii_leakage_count: int = Field(..., ge=0)
    offset_integrity_failures: int = Field(..., ge=0)
    counts_by_task_type: dict[str, int]
    counts_by_domain: dict[str, int]
    counts_by_split: dict[str, int]
    counts_by_pii_type: dict[str, int]
    api_usage: APIUsageSummary


class CanonicalSimulationRaw(BaseModel):
    """Raw Oracle 3-way simulation outputs for one canonical Task-Aware entity group."""

    model_config = ConfigDict(extra="forbid")

    canonical_id: str = Field(..., min_length=1)
    entity_ids: list[str] = Field(..., min_length=1)
    pii_type: PIIType
    placeholder_token: str = Field(..., min_length=1)
    y_redact: str
    y_abstract: str
    y_abstract_reversed: str
    orig_contains_value: bool
    abstract_contains_placeholder: bool
    reverse_sub_hit: bool


class Step5ARawRecord(BaseModel):
    """Checkpoint record emitted by Step 5A before similarity scoring."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainType
    task_type: TaskType
    task_text: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    oracle_backend: str = Field(..., min_length=1)
    oracle_model: str = Field(..., min_length=1)
    y_orig: str
    high_risk_entity_ids: list[str] = Field(default_factory=list)
    simulations: list[CanonicalSimulationRaw] = Field(default_factory=list)


class Step5AGenerationReport(BaseModel):
    """Summary metrics for Step 5A Oracle response generation."""

    model_config = ConfigDict(extra="forbid")

    total_samples: int = Field(..., ge=0)
    total_canonical_simulations: int = Field(..., ge=0)
    total_high_risk_skipped: int = Field(..., ge=0)
    oracle_backend: str
    oracle_model: str
    orig_contains_value_count: int = Field(..., ge=0)
    reverse_sub_hit_count: int = Field(..., ge=0)
    reverse_sub_hit_rate: float = Field(..., ge=0.0, le=1.0)
    insufficient_info_redact_count: int = Field(..., ge=0)
    insufficient_info_abstract_count: int = Field(..., ge=0)
    api_usage: APIUsageSummary


class EntityOracleScore(BaseModel):
    """Detailed similarity scores supporting Step 5B policy decisions."""

    model_config = ConfigDict(extra="forbid")

    u_redact: float = Field(..., ge=0.0, le=1.0)
    u_abstract: float = Field(..., ge=0.0, le=1.0)
    s_bert_redact: float = Field(..., ge=0.0, le=1.0)
    s_rouge_redact: float = Field(..., ge=0.0, le=1.0)
    s_bert_abstract: float = Field(..., ge=0.0, le=1.0)
    s_rouge_abstract: float = Field(..., ge=0.0, le=1.0)
    reverse_sub_hit: bool
    t3_value_extraction_override: bool = False
    t4_exact_override: bool = False
    unused_semantic_redact_override: bool = False
    dilution_abstract_override: bool = False


class Step5LabeledEntity(BaseModel):
    """Entity labeled with 3-class privacy action and oracle score metadata."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., min_length=1)
    type: PIIType
    action: PolicyAction
    decision_source: DecisionSource
    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)
    canonical_id: str = Field(..., min_length=1)
    origin: Step4EntityOrigin
    oracle_score: EntityOracleScore | None = None


class Step5LabeledRecord(BaseModel):
    """Policy-labeled document record emitted by Step 5B."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainType
    task_type: TaskType
    task_text: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    entities: list[Step5LabeledEntity] = Field(default_factory=list)


class Step5ScoringReport(BaseModel):
    """Aggregate distribution and scoring diagnostics for Step 5B."""

    model_config = ConfigDict(extra="forbid")

    total_samples: int = Field(..., ge=0)
    total_entities: int = Field(..., ge=0)
    high_risk_entities: int = Field(..., ge=0)
    task_aware_entities: int = Field(..., ge=0)
    counts_by_action: dict[str, int]
    counts_by_task_and_action: dict[str, dict[str, int]]
    counts_by_pii_and_action: dict[str, dict[str, int]]
    t3_value_extraction_override_count: int = Field(default=0, ge=0)
    t4_exact_override_count: int = Field(..., ge=0)
    unused_semantic_redact_override_count: int = Field(default=0, ge=0)
    dilution_abstract_override_count: int = Field(default=0, ge=0)
    mean_u_redact: float = Field(..., ge=0.0, le=1.0)
    mean_u_abstract: float = Field(..., ge=0.0, le=1.0)
    reverse_sub_hit_rate: float = Field(..., ge=0.0, le=1.0)


class JudgeScores(BaseModel):
    """Three 1-5 rubric scores plus sum (3-15) from Step 6 LLM-as-a-Judge."""

    model_config = ConfigDict(extra="forbid")

    labeling: int = Field(..., ge=1, le=5)
    sufficiency: int = Field(..., ge=1, le=5)
    consistency: int = Field(..., ge=1, le=5)
    total: int = Field(..., ge=3, le=15)


class JudgeValidation(BaseModel):
    """Step 6 validation outcome, CoT reasoning, and edge-case reason flags."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["PASS", "EDGE_CASE"]
    scores: JudgeScores
    reasoning: str = Field(..., min_length=1)
    edge_case_reasons: list[str] = Field(default_factory=list)
    all_retain_sufficiency_override: bool = False


class Step6JudgedRecord(BaseModel):
    """Final judged sample with 3-rubric validation metadata."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainType
    task_type: TaskType
    task_text: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    entities: list[Step5LabeledEntity] = Field(default_factory=list)
    validation: JudgeValidation


class FlattenedTrainingSample(BaseModel):
    """Entity-level flattened sample formatted for klue/roberta-base 3-class fine-tuning."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str = Field(..., min_length=1)
    doc_id: str = Field(..., min_length=1)
    group_id: str = Field(..., min_length=1)
    split: SplitName
    task_type: TaskType
    entity_id: str = Field(..., min_length=1)
    entity_type: PIIType
    action: PolicyAction
    task_text: str = Field(..., min_length=1)
    context_window: str = Field(..., min_length=1)
    target_start_in_window: int = Field(..., ge=0)
    target_end_in_window: int = Field(..., gt=0)
    was_window_sliced: bool = False


class Step6JudgeReport(BaseModel):
    """Summary report for Step 6 Judge evaluation, edge-case isolation, and split."""

    model_config = ConfigDict(extra="forbid")

    total_judged: int = Field(..., ge=0)
    pass_count: int = Field(..., ge=0)
    edge_case_count: int = Field(..., ge=0)
    pass_rate: float = Field(..., ge=0.0, le=1.0)
    mean_scores: dict[str, float]
    edge_case_reason_counts: dict[str, int]
    final_pass_by_split: dict[str, int]
    group_overlap_across_splits: int = Field(..., ge=0)
    flattened_entity_samples: int = Field(..., ge=0)
    flattened_by_split: dict[str, int]
    counts_by_task_type: dict[str, int]
    counts_by_pii_type: dict[str, int]
    counts_by_action: dict[str, int]
    api_usage: APIUsageSummary

