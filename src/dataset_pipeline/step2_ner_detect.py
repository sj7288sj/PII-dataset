"""Step 2: Local KoPII RoBERTa Base + Regex PII detection, filtering, and profiling."""

import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from dataset_pipeline.config import (
    HIGH_RISK_PII_TYPES,
    INTERMEDIATE_DATA_DIR,
    KOPII_LABEL_MAP,
    KOPII_NER_MODEL,
    NER_BATCH_SIZE,
    NER_MAX_LENGTH,
    NER_MIN_CONFIDENCE,
    NER_STRIDE,
    RAW_DATA_DIR,
    TASK_AWARE_PII_TYPES,
)
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError, OffsetIntegrityError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.regex_detector import detect_regex_candidates
from dataset_pipeline.schemas import (
    PIIType,
    RawDocumentRecord,
    Step2DetectionReport,
    Step2DocumentRecord,
)
from dataset_pipeline.span_utils import (
    CandidateSpan,
    assert_no_overlaps,
    build_detected_entities,
    resolve_overlapping_spans,
)

LOGGER = get_pipeline_logger(__name__)

_EDGE_STRIP_CHARS = ' \t\n\r"\'`()[]{}<>,;:'
_CORP_DOT_SUFFIXES = ("Co.", "Ltd.", "Inc.", "Corp.")
_RARE_COVERAGE_THRESHOLD_RATIO = 0.05
_HONORIFIC_FOLLOW_RE = re.compile(
    r"^\s*(?:님|씨|과장|팀장|부장|대리|차장|대표|이사|매니저|담당자|"
    r"선임|책임|수석|교수|사원|주임|실장|관세사)"
)
_PASSPORT_VALID_RE = re.compile(r"^[A-Za-z](?:\d{7,8}|\d{3}[A-Za-z]\d{4})$")
_ALL_CAPS_CODE_RE = re.compile(r"^[A-Z0-9._/-]+$")
_HAS_ALPHA_RE = re.compile(r"[가-힣A-Za-z]")


def _count_digit_or_mask(surface: str) -> int:
    """Count numeric digits and standard masking symbols inside a candidate span."""
    return len(re.sub(r"[^0-9*XO○]", "", surface))


def is_valid_ner_span(
    pii_type: PIIType,
    text: str,
    start: int,
    end: int,
) -> bool:
    """Apply strict type-specific structural sanity checks to suppress NER hallucinations.

    Args:
        pii_type: Mapped 12-class PII type.
        text: Backing raw document text.
        start: Inclusive start character index.
        end: Exclusive end character index.

    Returns:
        True if the span passes structural sanity validation for pii_type.
    """
    surface = text[start:end]
    if not surface or "\n" in surface:
        return False

    if pii_type in ("RRN", "FOREIGNER_ID"):
        return _count_digit_or_mask(surface) == 13
    if pii_type == "CARD_NUMBER":
        return 13 <= _count_digit_or_mask(surface) <= 19
    if pii_type == "PASSPORT":
        return _PASSPORT_VALID_RE.fullmatch(surface) is not None
    if pii_type == "DRIVER_LICENSE":
        return _count_digit_or_mask(surface) >= 10
    if pii_type == "EMAIL":
        return "@" in surface and "." in surface.split("@", 1)[-1]
    if pii_type == "PHONE":
        return _count_digit_or_mask(surface) >= 8
    if pii_type == "BANK_ACCOUNT":
        digit_cnt = _count_digit_or_mask(surface)
        return 10 <= digit_cnt <= 16 and not re.match(r"^(?:19|20)\d{2}-", surface)
    if pii_type == "DATE_OF_BIRTH":
        return re.search(r"\d{2,4}", surface) is not None
    if pii_type in ("AFFILIATION", "ADDRESS"):
        return len(surface) >= 2 and _HAS_ALPHA_RE.search(surface) is not None
    if pii_type == "PERSON":
        if not _HAS_ALPHA_RE.search(surface) or _ALL_CAPS_CODE_RE.fullmatch(surface):
            return False
        if len(surface) == 1:
            return _HONORIFIC_FOLLOW_RE.match(text[end : end + 8]) is not None
        return True
    return True


@dataclass(frozen=True)
class _RawNERSpan:
    """Intermediate BIO-decoded span prior to KOPII_LABEL_MAP filtering."""

    raw_label: str
    start: int
    end: int
    score: float


def _refine_ner_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim stray edge punctuation and Markdown bold markers from an NER span.

    Args:
        text: Backing raw text.
        start: Raw inclusive start index.
        end: Raw exclusive end index.

    Returns:
        Refined (start, end) pair within valid string bounds.
    """
    s = max(0, min(start, len(text)))
    e = max(s, min(end, len(text)))
    while s < e and text[s] in _EDGE_STRIP_CHARS:
        s += 1
    while e > s and text[e - 1] in _EDGE_STRIP_CHARS:
        e -= 1
    if text[s:e].startswith("**"):
        s += 2
    if text[s:e].endswith("**"):
        e -= 2
    if e > s and text[e - 1] == "." and not text[s:e].endswith(_CORP_DOT_SUFFIXES):
        e -= 1
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def decode_bio_spans(
    offsets: Sequence[tuple[int, int]],
    labels: Sequence[str],
    probs: Sequence[float],
    text: str = "",
) -> list[_RawNERSpan]:
    """Decode token-level BIO tags and probabilities into character spans.

    Args:
        offsets: Token character offset pairs (start, end) from fast tokenizer.
        labels: Predicted BIO label string per token.
        probs: Softmax probability for the predicted label per token.
        text: Optional backing text used to prevent bridging across newlines.

    Returns:
        List of decoded _RawNERSpan instances.
    """
    spans: list[_RawNERSpan] = []
    cur_label: str | None = None
    cur_start = 0
    cur_end = 0
    cur_scores: list[float] = []

    def _flush() -> None:
        nonlocal cur_label, cur_scores
        if cur_label is not None and cur_end > cur_start and cur_scores:
            mean_score = sum(cur_scores) / len(cur_scores)
            spans.append(_RawNERSpan(cur_label, cur_start, cur_end, mean_score))
        cur_label = None
        cur_scores = []

    for (tok_start, tok_end), tag, prob in zip(offsets, labels, probs, strict=True):
        if tok_start == tok_end or tag == "O" or "-" not in tag:
            _flush()
            continue

        prefix, entity_type = tag.split("-", 1)
        crosses_newline = bool(text) and "\n" in text[cur_end:tok_start]
        is_continuation = (
            prefix == "I"
            and cur_label == entity_type
            and tok_start <= cur_end + 1
            and not crosses_newline
        )
        if is_continuation:
            cur_end = max(cur_end, tok_end)
            cur_scores.append(prob)
        else:
            _flush()
            cur_label = entity_type
            cur_start = tok_start
            cur_end = tok_end
            cur_scores = [prob]

    _flush()
    return spans


def map_and_filter_ner_spans(
    text: str,
    raw_spans: Sequence[_RawNERSpan],
    min_confidence: float = NER_MIN_CONFIDENCE,
) -> tuple[list[CandidateSpan], dict[str, int]]:
    """Map 20-class KoPII spans into 12 active PII types and exclude out-of-scope 8 types.

    Args:
        text: Backing raw text.
        raw_spans: Decoded BIO spans with raw KoPII labels.
        min_confidence: Minimum mean token probability to accept an NER span.

    Returns:
        Tuple of (active_candidates, excluded_out_of_scope_counts).
    """
    dedup_best: dict[tuple[PIIType, int, int], float] = {}
    excluded_counts: Counter[str] = Counter()

    for span in raw_spans:
        if span.score < min_confidence:
            continue
        mapped = KOPII_LABEL_MAP.get(span.raw_label)
        if mapped is None:
            if span.raw_label in KOPII_LABEL_MAP:
                excluded_counts[span.raw_label] += 1
            continue

        start, end = _refine_ner_bounds(text, span.start, span.end)
        pii_type = cast(PIIType, mapped)
        if start >= end or not is_valid_ner_span(pii_type, text, start, end):
            continue
        key = (pii_type, start, end)
        prev = dedup_best.get(key, -1.0)
        if span.score > prev:
            dedup_best[key] = span.score

    candidates = [
        CandidateSpan(
            pii_type=pii_type,
            start=start,
            end=end,
            source="NER",
            score=score,
            is_structured_regex=False,
        )
        for (pii_type, start, end), score in dedup_best.items()
    ]
    return candidates, dict(sorted(excluded_counts.items()))


class KoPIINERDetector:
    """Batched token-classification wrapper for seongyeon1/ko-pii-ner-roberta-base."""

    def __init__(
        self,
        model_id: str = KOPII_NER_MODEL,
        max_length: int = NER_MAX_LENGTH,
        stride: int = NER_STRIDE,
        min_confidence: float = NER_MIN_CONFIDENCE,
    ) -> None:
        self._model_id = model_id
        self._max_length = max_length
        self._stride = stride
        self._min_confidence = min_confidence
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"

        LOGGER.info("Loading KoPII NER model | model=%s | device=%s", model_id, self._device)
        try:
            self._tokenizer: Any = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            self._model: Any = AutoModelForTokenClassification.from_pretrained(model_id)
            self._model.to(self._device)
            self._model.eval()
        except (OSError, ValueError, RuntimeError) as exc:
            raise DataIngestionError(f"Failed to load NER model '{model_id}'.") from exc

        raw_id2label: dict[int | str, str] = self._model.config.id2label
        self._id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}

    def predict_batch(
        self,
        texts: Sequence[str],
    ) -> list[tuple[list[CandidateSpan], dict[str, int]]]:
        """Run batched sliding-window NER inference and return mapped candidates per text.

        Args:
            texts: Batch of raw document strings.

        Returns:
            List of (ner_candidates, excluded_counts) aligned with input texts.
        """
        if not texts:
            return []

        encoded = self._tokenizer(
            list(texts),
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            max_length=self._max_length,
            stride=self._stride,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        sample_mapping: list[int] = encoded.pop("overflow_to_sample_mapping").tolist()
        offset_mappings: list[list[list[int]]] = encoded.pop("offset_mapping").tolist()
        model_inputs = {k: v.to(self._device) for k, v in encoded.items()}

        with torch.inference_mode():
            logits = self._model(**model_inputs).logits
            probs = torch.softmax(logits, dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)

        pred_ids_cpu: list[list[int]] = pred_ids.cpu().tolist()
        max_probs_cpu: list[list[float]] = max_probs.cpu().tolist()

        per_doc_raw: list[list[_RawNERSpan]] = [[] for _ in texts]
        for win_idx, doc_idx in enumerate(sample_mapping):
            win_offsets = [(pair[0], pair[1]) for pair in offset_mappings[win_idx]]
            win_labels = [self._id2label[idx] for idx in pred_ids_cpu[win_idx]]
            win_scores = max_probs_cpu[win_idx]
            per_doc_raw[doc_idx].extend(
                decode_bio_spans(win_offsets, win_labels, win_scores, text=texts[doc_idx])
            )

        return [
            map_and_filter_ner_spans(text, raw_spans, min_confidence=self._min_confidence)
            for text, raw_spans in zip(texts, per_doc_raw, strict=True)
        ]


def build_step2_record(
    raw_record: RawDocumentRecord,
    ner_candidates: Sequence[CandidateSpan],
    excluded_counts: dict[str, int],
) -> Step2DocumentRecord:
    """Combine NER and Regex candidates, resolve overlaps, and create Step2DocumentRecord.

    Args:
        raw_record: Input document from Step 1.
        ner_candidates: Active 12-class NER candidates.
        excluded_counts: Counts of excluded out-of-scope KoPII labels.

    Returns:
        Validated Step2DocumentRecord with zero overlapping spans.
    """
    regex_candidates = detect_regex_candidates(raw_record.raw_text)
    merged_candidates = [*regex_candidates, *ner_candidates]
    resolved = resolve_overlapping_spans(merged_candidates, raw_record.raw_text)
    entities = build_detected_entities(raw_record.raw_text, resolved)

    return Step2DocumentRecord(
        doc_id=raw_record.doc_id,
        group_id=raw_record.group_id,
        split=raw_record.split,
        domain=raw_record.domain,
        source_dataset=raw_record.source_dataset,
        raw_text=raw_record.raw_text,
        entities=entities,
        excluded_out_of_scope_counts=excluded_counts,
    )


def _load_step1_records(input_path: Path) -> list[RawDocumentRecord]:
    """Load and validate all Step 1 JSONL records."""
    if not input_path.exists():
        raise DataIngestionError(f"Step 1 input file not found: '{input_path}'.")
    try:
        lines = input_path.read_text(encoding="utf-8").splitlines()
        return [RawDocumentRecord.model_validate_json(line) for line in lines if line.strip()]
    except (OSError, ValueError) as exc:
        raise DataIngestionError(f"Failed to read Step 1 records from '{input_path}'.") from exc


def _load_completed_doc_ids(output_path: Path) -> set[str]:
    """Read already-checkpointed doc_ids to support idempotent resumption."""
    if not output_path.exists():
        return set()
    completed: set[str] = set()
    try:
        with output_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                doc_id = payload.get("doc_id")
                if isinstance(doc_id, str):
                    completed.add(doc_id)
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Corrupted Step 2 checkpoint at '{output_path}'.") from exc
    return completed


def _validate_and_count_record(
    rec: Step2DocumentRecord,
    type_counts: Counter[str],
    doc_cov: Counter[str],
    method_counts: Counter[str],
    domain_type_counts: dict[str, Counter[str]],
    excluded_totals: Counter[str],
) -> tuple[int, int, int, int, bool, bool]:
    """Validate span integrity for one record and accumulate report counters."""
    overlap_err = 0
    bound_err = 0
    try:
        assert_no_overlaps(rec.entities, len(rec.raw_text))
    except OffsetIntegrityError:
        overlap_err += 1
        for ent in rec.entities:
            if ent.start < 0 or ent.end > len(rec.raw_text) or ent.start >= ent.end:
                bound_err += 1

    high_risk_cnt = 0
    task_aware_cnt = 0
    seen_types: set[str] = set()
    for ent in rec.entities:
        type_counts[ent.type] += 1
        method_counts[ent.detection_method] += 1
        domain_type_counts[rec.domain][ent.type] += 1
        seen_types.add(ent.type)
        if ent.type in HIGH_RISK_PII_TYPES:
            high_risk_cnt += 1
        elif ent.type in TASK_AWARE_PII_TYPES:
            task_aware_cnt += 1

    for pii_type in seen_types:
        doc_cov[pii_type] += 1
    for excl_label, cnt in rec.excluded_out_of_scope_counts.items():
        excluded_totals[excl_label] += cnt

    return (
        overlap_err,
        bound_err,
        high_risk_cnt,
        task_aware_cnt,
        bool(rec.entities),
        task_aware_cnt > 0,
    )


def build_step2_report(records: Sequence[Step2DocumentRecord]) -> Step2DetectionReport:
    """Audit all Step 2 records and build the 7-type Task-Aware profiling report.

    Args:
        records: Complete list of Step2DocumentRecord instances.

    Returns:
        Validated Step2DetectionReport.
    """
    type_counts: Counter[str] = Counter()
    doc_cov: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()
    domain_type_counts: dict[str, Counter[str]] = {"RESUME": Counter(), "TRADE_CONTRACT": Counter()}
    excluded_totals: Counter[str] = Counter()

    totals = Counter[str]()
    for rec in records:
        ov_err, bd_err, hr_cnt, ta_cnt, has_any, has_ta = _validate_and_count_record(
            rec, type_counts, doc_cov, method_counts, domain_type_counts, excluded_totals
        )
        totals["overlap_err"] += ov_err
        totals["bound_err"] += bd_err
        totals["high_risk"] += hr_cnt
        totals["task_aware"] += ta_cnt
        totals["entities"] += len(rec.entities)
        totals["docs_any"] += int(has_any)
        totals["docs_ta"] += int(has_ta)

    total_docs = len(records)
    rare_cutoff = max(1, int(total_docs * _RARE_COVERAGE_THRESHOLD_RATIO))
    rare_types = sorted(
        pii_type for pii_type in TASK_AWARE_PII_TYPES if doc_cov[pii_type] < rare_cutoff
    )

    return Step2DetectionReport(
        total_documents=total_docs,
        documents_with_any_pii=totals["docs_any"],
        documents_with_task_aware_pii=totals["docs_ta"],
        documents_without_pii=total_docs - totals["docs_any"],
        total_entities=totals["entities"],
        total_high_risk_entities=totals["high_risk"],
        total_task_aware_entities=totals["task_aware"],
        overlap_violations=totals["overlap_err"],
        offset_bound_violations=totals["bound_err"],
        counts_by_pii_type=dict(sorted(type_counts.items())),
        doc_coverage_by_pii_type=dict(sorted(doc_cov.items())),
        counts_by_detection_method=dict(sorted(method_counts.items())),
        counts_by_domain_and_type={
            dom: dict(sorted(cnts.items())) for dom, cnts in sorted(domain_type_counts.items())
        },
        excluded_out_of_scope_totals=dict(sorted(excluded_totals.items())),
        rare_task_aware_types_for_step3=rare_types,
    )


def _write_report_atomic(report: Step2DetectionReport, report_path: Path) -> None:
    """Persist Step 2 JSON profiling report atomically."""
    tmp_path = report_path.with_suffix(".json.tmp")
    try:
        payload = json.dumps(report.model_dump(), ensure_ascii=False, indent=2)
        tmp_path.write_text(payload + "\n", encoding="utf-8")
        tmp_path.replace(report_path)
    except OSError as exc:
        raise CheckpointError(f"Failed to write Step 2 report to '{report_path}'.") from exc


def _process_pending_batches(
    pending: Sequence[RawDocumentRecord],
    output_jsonl: Path,
    batch_size: int,
    resume: bool,
    detector: KoPIINERDetector | None,
) -> None:
    """Run batched NER + Regex inference over pending records and flush checkpoints."""
    active_detector = detector if detector is not None else KoPIINERDetector()
    mode = "a" if resume and output_jsonl.exists() else "w"
    start_time = time.monotonic()
    processed = 0

    try:
        with output_jsonl.open(mode, encoding="utf-8") as handle:
            for offset in range(0, len(pending), batch_size):
                batch = pending[offset : offset + batch_size]
                ner_results = active_detector.predict_batch([rec.raw_text for rec in batch])
                for raw_rec, (ner_cands, excl_counts) in zip(batch, ner_results, strict=True):
                    step2_rec = build_step2_record(raw_rec, ner_cands, excl_counts)
                    handle.write(step2_rec.model_dump_json() + "\n")
                handle.flush()
                processed += len(batch)
                if processed % 512 < batch_size or processed == len(pending):
                    elapsed = time.monotonic() - start_time
                    LOGGER.info(
                        "Step 2 progress | processed=%d/%d | elapsed=%.1fs",
                        processed,
                        len(pending),
                        elapsed,
                    )
    except OSError as exc:
        raise CheckpointError(f"Failed writing Step 2 checkpoint '{output_jsonl}'.") from exc


def run_step2_pipeline(
    input_path: Path = RAW_DATA_DIR / "raw_documents.jsonl",
    output_dir: Path = INTERMEDIATE_DATA_DIR,
    batch_size: int = NER_BATCH_SIZE,
    resume: bool = True,
    detector: KoPIINERDetector | None = None,
) -> Step2DetectionReport:
    """Execute Step 2 NER + Regex detection across all Step 1 documents with checkpointing.

    Args:
        input_path: Path to Step 1 raw_documents.jsonl.
        output_dir: Directory for step2_detected.jsonl and step2_report.json.
        batch_size: Inference batch size for KoPII RoBERTa Base.
        resume: Skip doc_ids already persisted in step2_detected.jsonl.
        detector: Optional pre-initialized KoPIINERDetector (for testing/injection).

    Returns:
        Final Step2DetectionReport covering all processed records.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "step2_detected.jsonl"
    report_path = output_dir / "step2_report.json"

    raw_records = _load_step1_records(input_path)
    completed_ids = _load_completed_doc_ids(output_jsonl) if resume else set()
    pending = [rec for rec in raw_records if rec.doc_id not in completed_ids]

    LOGGER.info(
        "Starting Step 2 detection | total=%d | resumed=%d | pending=%d | batch_size=%d",
        len(raw_records),
        len(completed_ids),
        len(pending),
        batch_size,
    )

    if pending:
        _process_pending_batches(pending, output_jsonl, batch_size, resume, detector)

    all_lines = output_jsonl.read_text(encoding="utf-8").splitlines()
    all_records = [Step2DocumentRecord.model_validate_json(ln) for ln in all_lines if ln.strip()]
    report = build_step2_report(all_records)
    if report.overlap_violations != 0 or report.offset_bound_violations != 0:
        raise OffsetIntegrityError(
            "Step 2 output failed zero-overlap / offset-bounds verification."
        )

    _write_report_atomic(report, report_path)
    LOGGER.info(
        "Step 2 completed | docs=%d | entities=%d | high_risk=%d | task_aware=%d | rare=%s",
        report.total_documents,
        report.total_entities,
        report.total_high_risk_entities,
        report.total_task_aware_entities,
        ",".join(report.rare_task_aware_types_for_step3) or "none",
    )
    return report


if __name__ == "__main__":
    run_step2_pipeline()
