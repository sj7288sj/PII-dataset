"""Step 1: Hugging Face source dataset ingestion, cleaning, chunking, and group splitting."""

import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from kiwipiepy import Kiwi

from dataset_pipeline.config import (
    MAX_CHUNK_CHARS,
    MAX_TOTAL_RAW_CHUNKS,
    MERGE_TAIL_MAX_CHARS,
    MIN_CHUNK_CHARS,
    MIN_HANGUL_CHARS,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SPLIT_RATIOS,
    STEP1_DATASET_SPECS,
    TARGET_CHUNK_CHARS,
    SourceDatasetSpec,
)
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.schemas import (
    DatasetStats,
    DomainType,
    LengthSummary,
    RawDocumentRecord,
    SplitName,
    Step1IngestionReport,
)

LOGGER = get_pipeline_logger(__name__)

_BLOCK_HTML_RE = re.compile(r"</?(?:br|p|div|li|tr|h[1-6])\b[^>]*>", re.IGNORECASE)
_ANY_HTML_RE = re.compile(r"<[a-zA-Z/][^>]*>")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff]")
_HANGUL_RE = re.compile(r"[가-힣]")
_SENT_FALLBACK_RE = re.compile(r"(?<=[.!?])\s+")

_ROUGH_PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "phone_like": re.compile(r"01[016789][-\s.]?\d{3,4}[-\s.]?\d{4}"),
    "email_like": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "account_or_ref_like": re.compile(r"\b\d{2,4}-\d{2,6}-\d{2,7}\b"),
    "date_or_dob_like": re.compile(r"(?:19|20)\d{2}[년./-]\s*\d{1,2}[월./-]\s*\d{1,2}"),
    "university_like": re.compile(r"[가-힣A-Za-z*X○O]{1,10}대학교"),
    "company_like": re.compile(r"(?:\(주\)|주식회사|Co\.,?\s*Ltd\.?|Corp\.?|Inc\.?)"),
    "address_like": re.compile(
        r"(?:서울|부산|대구|인천|광주|대전|울산|경기|강원|충북|충남|전북|전남|경북|경남|제주)"
        r"[가-힣\s]{1,15}(?:구|시|군|로|길|동)"
    ),
    "masked_marker_like": re.compile(r"(?:XX|OO|○○|\*{2,})"),
}


@dataclass(frozen=True)
class _PendingGroup:
    """In-memory group of deduplicated chunks originating from one source document."""

    group_id: str
    domain: DomainType
    source_dataset: str
    chunks: tuple[tuple[str, str], ...]


class SentenceSegmenter:
    """Lazy Korean sentence splitter backed by kiwipiepy with regex fallback."""

    def __init__(self) -> None:
        self._kiwi: Kiwi | None = None

    def _get_kiwi(self) -> Kiwi:
        """Lazily initialize Kiwi tokenizer once per process."""
        if self._kiwi is None:
            self._kiwi = Kiwi()
        return self._kiwi

    def split_sentences(self, text: str) -> list[str]:
        """Split a Korean text block into sentences without breaking tokens.

        Args:
            text: Single-paragraph text exceeding the chunk size ceiling.

        Returns:
            List of non-empty sentence strings in original order.
        """
        try:
            kiwi = self._get_kiwi()
            sentences = [sent.text.strip() for sent in kiwi.split_into_sents(text)]
            cleaned = [s for s in sentences if s]
            if cleaned:
                return cleaned
        except (RuntimeError, ValueError) as exc:
            LOGGER.warning("Kiwi sentence split fallback triggered: %s", type(exc).__name__)
        return [seg.strip() for seg in _SENT_FALLBACK_RE.split(text) if seg.strip()]


def clean_raw_text(text: str, reconstruct_double_space_lines: bool = False) -> str:
    """Normalize HTML, control characters, and whitespace while preserving structure.

    Args:
        text: Raw document text from a Hugging Face dataset row.
        reconstruct_double_space_lines: Convert 2+ spaces to newlines when a source
            dataset stripped punctuation/newlines into single-line text.

    Returns:
        Cleaned text ready for semantic chunking.
    """
    normalized = html.unescape(text)
    normalized = unicodedata.normalize("NFC", normalized)
    normalized = _BLOCK_HTML_RE.sub("\n", normalized)
    normalized = _ANY_HTML_RE.sub(" ", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHAR_RE.sub("", normalized)
    normalized = normalized.replace("\t", " ")

    has_multiple_double_spaces = len(re.findall(r" {2,}", normalized)) >= 3
    if reconstruct_double_space_lines and "\n" not in normalized and has_multiple_double_spaces:
        normalized = re.sub(r" {2,}", "\n", normalized)

    cleaned_lines = [re.sub(r" {2,}", " ", line).strip() for line in normalized.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _split_oversized_sentence(sentence: str, max_chars: int) -> list[str]:
    """Split an unusually long run-on sentence on whitespace boundaries.

    Args:
        sentence: Single sentence whose length exceeds max_chars.
        max_chars: Maximum allowed character length per piece.

    Returns:
        List of whitespace-bounded text segments.
    """
    words = sentence.split(" ")
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        added_len = len(word) + (1 if current else 0)
        if current and current_len + added_len > max_chars:
            pieces.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += added_len

    if current:
        pieces.append(" ".join(current))
    return pieces


def _expand_to_atomic_units(
    cleaned_text: str,
    max_chars: int,
    segmenter: SentenceSegmenter,
) -> list[tuple[str, str]]:
    """Decompose cleaned text into paragraph/line/sentence atomic units.

    Each tuple is (separator_before_unit, unit_text).

    Args:
        cleaned_text: Pre-cleaned text string.
        max_chars: Upper length bound for any single atomic unit.
        segmenter: Korean sentence segmenter instance.

    Returns:
        Ordered list of (separator, text) atomic units.
    """
    units: list[tuple[str, str]] = []
    paragraphs = [p.strip() for p in cleaned_text.split("\n\n") if p.strip()]

    for para_idx, paragraph in enumerate(paragraphs):
        para_sep = "\n\n" if para_idx > 0 else ""
        if len(paragraph) <= max_chars:
            units.append((para_sep, paragraph))
            continue

        lines = [line.strip() for line in paragraph.split("\n") if line.strip()]
        for line_idx, line in enumerate(lines):
            line_sep = para_sep if line_idx == 0 else "\n"
            if len(line) <= max_chars:
                units.append((line_sep, line))
                continue

            sentences = segmenter.split_sentences(line)
            for sent_idx, sentence in enumerate(sentences):
                sent_sep = line_sep if sent_idx == 0 else " "
                if len(sentence) <= max_chars:
                    units.append((sent_sep, sentence))
                else:
                    sub_pieces = _split_oversized_sentence(sentence, max_chars)
                    for sub_idx, piece in enumerate(sub_pieces):
                        piece_sep = sent_sep if sub_idx == 0 else " "
                        units.append((piece_sep, piece))
    return units


def _is_valid_chunk(text: str, min_chars: int, min_hangul_chars: int) -> bool:
    """Check whether a chunk meets length and Korean content quality thresholds.

    Args:
        text: Candidate chunk text.
        min_chars: Minimum total character count.
        min_hangul_chars: Minimum Korean Hangul character count.

    Returns:
        True if the chunk is valid for downstream NER and task synthesis.
    """
    if len(text) < min_chars:
        return False
    hangul_count = len(_HANGUL_RE.findall(text))
    return hangul_count >= min_hangul_chars


def split_into_chunks(
    cleaned_text: str,
    segmenter: SentenceSegmenter,
    min_chars: int = MIN_CHUNK_CHARS,
    target_chars: int = TARGET_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
    merge_tail_max_chars: int = MERGE_TAIL_MAX_CHARS,
    min_hangul_chars: int = MIN_HANGUL_CHARS,
) -> tuple[list[str], int]:
    """Pack atomic text units into context-preserving semantic chunks.

    Args:
        cleaned_text: Cleaned document text.
        segmenter: Korean sentence segmenter instance.
        min_chars: Minimum valid chunk length.
        target_chars: Preferred chunk length target.
        max_chars: Maximum chunk length before forcing a split.
        merge_tail_max_chars: Maximum length allowed when absorbing a short tail.
        min_hangul_chars: Minimum Korean character count per chunk.

    Returns:
        Tuple of (valid_chunks, dropped_short_or_invalid_count).
    """
    units = _expand_to_atomic_units(cleaned_text, max_chars, segmenter)
    raw_chunks: list[str] = []
    buffer = ""

    for sep, unit in units:
        if not buffer:
            buffer = unit
            continue

        candidate_sep = sep if sep else "\n"
        projected_len = len(buffer) + len(candidate_sep) + len(unit)
        fits_target = projected_len <= target_chars
        needs_min_fill = len(buffer) < min_chars and projected_len <= max_chars

        if fits_target or needs_min_fill:
            buffer = f"{buffer}{candidate_sep}{unit}"
        else:
            raw_chunks.append(buffer.strip())
            buffer = unit

    if buffer:
        tail = buffer.strip()
        can_merge_tail = (
            bool(raw_chunks)
            and len(tail) < min_chars
            and len(raw_chunks[-1]) + 2 + len(tail) <= merge_tail_max_chars
        )
        if can_merge_tail:
            raw_chunks[-1] = f"{raw_chunks[-1]}\n\n{tail}"
        else:
            raw_chunks.append(tail)

    valid_chunks: list[str] = []
    dropped = 0
    for chunk in raw_chunks:
        if _is_valid_chunk(chunk, min_chars=min_chars, min_hangul_chars=min_hangul_chars):
            valid_chunks.append(chunk)
        else:
            dropped += 1
    return valid_chunks, dropped


def _hash_text(text: str) -> str:
    """Compute a deterministic SHA-256 hash for whitespace-normalized text.

    Args:
        text: Text string to hash.

    Returns:
        Hexadecimal SHA-256 digest.
    """
    compact = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(compact.encode("utf-8")).hexdigest()


def _stream_hf_rows(spec: SourceDatasetSpec) -> Iterator[dict[str, object]]:
    """Stream rows from a Hugging Face dataset split without full local downloads.

    Args:
        spec: Source dataset configuration.

    Yields:
        Row dictionaries from the dataset stream.

    Raises:
        DataIngestionError: If loading or streaming the Hugging Face dataset fails.
    """
    try:
        dataset_stream = load_dataset(spec.dataset_id, split=spec.split, streaming=True)
        for row in dataset_stream:
            if isinstance(row, dict):
                yield row
    except (OSError, ValueError, RuntimeError, ConnectionError) as exc:
        raise DataIngestionError(
            f"Failed to stream dataset '{spec.dataset_id}' (split='{spec.split}')."
        ) from exc


def _extract_cleaned_columns(
    row: dict[str, object],
    spec: SourceDatasetSpec,
) -> list[tuple[str, str]]:
    """Extract and clean non-empty text columns from a single dataset row.

    Args:
        row: Source dataset row dictionary.
        spec: Source dataset specification.

    Returns:
        List of (column_name, cleaned_text) tuples.
    """
    cleaned_cols: list[tuple[str, str]] = []
    for col in spec.text_columns:
        raw_val = row.get(col)
        if isinstance(raw_val, str) and raw_val.strip():
            cleaned = clean_raw_text(
                raw_val,
                reconstruct_double_space_lines=spec.reconstruct_double_space_lines,
            )
            if cleaned:
                cleaned_cols.append((col, cleaned))
    return cleaned_cols


def _collect_group_chunks(
    cleaned_cols: Sequence[tuple[str, str]],
    segmenter: SentenceSegmenter,
    seen_chunk_hashes: set[str],
) -> tuple[list[tuple[str, str]], int, int]:
    """Chunk and deduplicate all cleaned columns belonging to one source document.

    Args:
        cleaned_cols: Cleaned (column_name, text) pairs from one source row.
        segmenter: Korean sentence segmenter instance.
        seen_chunk_hashes: Global set of already-seen chunk digests (mutated).

    Returns:
        Tuple of (unique_chunks, duplicate_chunks_skipped, dropped_invalid_chunks).
    """
    group_chunks: list[tuple[str, str]] = []
    dup_chunks = 0
    dropped_chunks = 0

    for col_name, cleaned_text in cleaned_cols:
        split_chunks, dropped = split_into_chunks(cleaned_text, segmenter=segmenter)
        dropped_chunks += dropped
        for chunk_text in split_chunks:
            chunk_digest = _hash_text(chunk_text)
            if chunk_digest in seen_chunk_hashes:
                dup_chunks += 1
                continue
            seen_chunk_hashes.add(chunk_digest)
            group_chunks.append((col_name, chunk_text))
    return group_chunks, dup_chunks, dropped_chunks


def _build_dataset_stats(
    spec: SourceDatasetSpec,
    group_count: int,
    counters: Counter[str],
) -> DatasetStats:
    """Build DatasetStats and emit a PII-free completion summary log.

    Args:
        spec: Source dataset specification.
        group_count: Number of unique source groups collected.
        counters: Counters tracking scanned rows, chunks, duplicates, and drops.

    Returns:
        Populated DatasetStats instance.
    """
    stats = DatasetStats(
        dataset_id=spec.dataset_id,
        domain=spec.domain,
        rows_scanned=counters["rows"],
        unique_source_groups=group_count,
        duplicate_source_rows_skipped=counters["dup_src"],
        chunks_emitted=counters["chunks"],
        duplicate_chunks_skipped=counters["dup_chunk"],
        short_or_invalid_chunks_dropped=counters["dropped"],
    )
    LOGGER.info(
        "Step 1 dataset done | dataset=%s | groups=%d | chunks=%d | dup_src=%d | dup_chunk=%d",
        spec.dataset_id,
        stats.unique_source_groups,
        stats.chunks_emitted,
        stats.duplicate_source_rows_skipped,
        stats.duplicate_chunks_skipped,
    )
    return stats


def ingest_single_dataset(
    spec: SourceDatasetSpec,
    rows: Iterable[dict[str, object]],
    segmenter: SentenceSegmenter,
    seen_source_hashes: set[str],
    seen_chunk_hashes: set[str],
    start_group_seq: int,
    remaining_global_budget: int,
) -> tuple[list[_PendingGroup], DatasetStats, int]:
    """Ingest, clean, deduplicate, and chunk rows for a single source dataset.

    Args:
        spec: Dataset quota and column specification.
        rows: Iterable of raw dataset row mappings.
        segmenter: Korean sentence segmenter instance.
        seen_source_hashes: Global set of seen source document hashes (mutated).
        seen_chunk_hashes: Global set of seen chunk hashes (mutated).
        start_group_seq: Next available numeric sequence ID for group_id.
        remaining_global_budget: Remaining global chunk budget under the hard cap.

    Returns:
        Tuple of (pending_groups, dataset_stats, next_group_seq).
    """
    effective_quota = min(spec.chunk_quota, remaining_global_budget)
    groups: list[_PendingGroup] = []
    group_seq = start_group_seq
    counters = Counter[str]()

    for row in rows:
        if counters["rows"] >= spec.max_source_rows or counters["chunks"] >= effective_quota:
            break
        counters["rows"] += 1

        cleaned_cols = _extract_cleaned_columns(row, spec)
        if not cleaned_cols:
            continue

        source_digest = _hash_text("\n\n".join(text for _, text in cleaned_cols))
        if source_digest in seen_source_hashes:
            counters["dup_src"] += 1
            continue
        seen_source_hashes.add(source_digest)

        group_chunks, dup_c, drop_c = _collect_group_chunks(
            cleaned_cols, segmenter=segmenter, seen_chunk_hashes=seen_chunk_hashes
        )
        counters["dup_chunk"] += dup_c
        counters["dropped"] += drop_c
        if not group_chunks:
            continue
        if counters["chunks"] + len(group_chunks) > effective_quota:
            if counters["chunks"] > 0:
                break
            group_chunks = group_chunks[:effective_quota]

        group_id = f"GRP_{group_seq:06d}"
        groups.append(_PendingGroup(group_id, spec.domain, spec.dataset_id, tuple(group_chunks)))
        group_seq += 1
        counters["chunks"] += len(group_chunks)
        if counters["rows"] % 200 == 0:
            LOGGER.info(
                "Step 1 progress | dataset=%s | rows=%d | groups=%d | chunks=%d/%d",
                spec.dataset_id, counters["rows"], len(groups), counters["chunks"], effective_quota,
            )

    return groups, _build_dataset_stats(spec, len(groups), counters), group_seq


def assign_stratified_group_splits(
    groups: Sequence[_PendingGroup],
    seed: int = RANDOM_SEED,
) -> dict[str, SplitName]:
    """Assign deterministic 8:1:1 train/val/test splits per group_id stratified by dataset.

    Args:
        groups: All collected source document groups.
        seed: Random seed for deterministic shuffling.

    Returns:
        Mapping from group_id to its assigned split name.
    """
    rng = random.Random(seed)
    by_dataset: dict[str, list[str]] = {}
    for group in groups:
        by_dataset.setdefault(group.source_dataset, []).append(group.group_id)

    val_ratio = SPLIT_RATIOS["val"]
    test_ratio = SPLIT_RATIOS["test"]
    split_map: dict[str, SplitName] = {}

    for dataset_id in sorted(by_dataset):
        group_ids = list(by_dataset[dataset_id])
        rng.shuffle(group_ids)
        total = len(group_ids)

        if total < 3:
            for gid in group_ids:
                split_map[gid] = "train"
            continue

        val_count = max(1, round(total * val_ratio))
        test_count = max(1, round(total * test_ratio))
        train_count = total - val_count - test_count

        for idx, gid in enumerate(group_ids):
            if idx < train_count:
                split_map[gid] = "train"
            elif idx < train_count + val_count:
                split_map[gid] = "val"
            else:
                split_map[gid] = "test"
    return split_map


def materialize_records(
    groups: Sequence[_PendingGroup],
    split_map: dict[str, SplitName],
) -> list[RawDocumentRecord]:
    """Convert pending groups and group splits into validated RawDocumentRecords.

    Args:
        groups: Collected source document groups.
        split_map: Mapping of group_id to split name.

    Returns:
        Flat list of validated RawDocumentRecord instances.
    """
    records: list[RawDocumentRecord] = []
    doc_seq = 1
    for group in groups:
        assigned_split = split_map[group.group_id]
        total_in_group = len(group.chunks)
        for chunk_idx, (col_name, chunk_text) in enumerate(group.chunks):
            record = RawDocumentRecord(
                doc_id=f"DOC_{doc_seq:06d}",
                group_id=group.group_id,
                split=assigned_split,
                domain=group.domain,
                source_dataset=group.source_dataset,
                source_column=col_name,
                chunk_index=chunk_idx,
                total_chunks_in_group=total_in_group,
                char_length=len(chunk_text),
                raw_text=chunk_text,
            )
            records.append(record)
            doc_seq += 1
    return records


def _compute_length_summary(lengths: Sequence[int]) -> LengthSummary:
    """Compute quantile summary statistics for chunk lengths.

    Args:
        lengths: Non-empty sequence of chunk character lengths.

    Returns:
        LengthSummary containing min, p25, median, p75, p95, and max.
    """
    if not lengths:
        return LengthSummary(
            min_chars=0,
            p25_chars=0,
            median_chars=0,
            p75_chars=0,
            p95_chars=0,
            max_chars=0,
        )
    ordered = sorted(lengths)
    count = len(ordered)

    def _pct(ratio: float) -> int:
        idx = min(count - 1, int(ratio * (count - 1)))
        return ordered[idx]

    return LengthSummary(
        min_chars=ordered[0],
        p25_chars=_pct(0.25),
        median_chars=_pct(0.50),
        p75_chars=_pct(0.75),
        p95_chars=_pct(0.95),
        max_chars=ordered[-1],
    )


def build_step1_report(
    records: Sequence[RawDocumentRecord],
    per_dataset_stats: Sequence[DatasetStats],
    max_total_cap: int = MAX_TOTAL_RAW_CHUNKS,
) -> Step1IngestionReport:
    """Verify leakage/cleanliness invariants and build the Step 1 quality report.

    Args:
        records: Finalized list of RawDocumentRecord instances.
        per_dataset_stats: Per-dataset ingestion statistics.
        max_total_cap: Configured ceiling on total chunks.

    Returns:
        Validated Step1IngestionReport instance.
    """
    domain_counts = Counter(rec.domain for rec in records)
    split_counts = Counter(rec.split for rec in records)

    split_to_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    html_residuals = 0
    ctrl_residuals = 0
    pii_pattern_counts: dict[str, int] = {key: 0 for key in _ROUGH_PII_PATTERNS}

    for rec in records:
        split_to_groups[rec.split].add(rec.group_id)
        if _ANY_HTML_RE.search(rec.raw_text):
            html_residuals += 1
        if _CONTROL_CHAR_RE.search(rec.raw_text):
            ctrl_residuals += 1
        for key, pattern in _ROUGH_PII_PATTERNS.items():
            if pattern.search(rec.raw_text):
                pii_pattern_counts[key] += 1

    train_g = split_to_groups["train"]
    val_g = split_to_groups["val"]
    test_g = split_to_groups["test"]
    overlap_groups = (train_g & val_g) | (train_g & test_g) | (val_g & test_g)
    all_groups = train_g | val_g | test_g

    return Step1IngestionReport(
        total_chunks=len(records),
        total_unique_groups=len(all_groups),
        max_total_cap=max_total_cap,
        group_overlap_across_splits=len(overlap_groups),
        html_tag_residual_chunks=html_residuals,
        control_char_residual_chunks=ctrl_residuals,
        counts_by_domain=dict(sorted(domain_counts.items())),
        counts_by_split=dict(sorted(split_counts.items())),
        groups_by_split={k: len(v) for k, v in sorted(split_to_groups.items())},
        length_summary=_compute_length_summary([rec.char_length for rec in records]),
        rough_pii_pattern_doc_counts=pii_pattern_counts,
        per_dataset=list(per_dataset_stats),
    )


def save_step1_outputs(
    records: Sequence[RawDocumentRecord],
    report: Step1IngestionReport,
    output_dir: Path = RAW_DATA_DIR,
) -> tuple[Path, Path]:
    """Atomically persist Step 1 JSONL dataset and JSON quality report.

    Args:
        records: Validated RawDocumentRecord sequence.
        report: Computed Step1IngestionReport.
        output_dir: Target directory for raw dataset artifacts.

    Returns:
        Tuple of (jsonl_path, report_path).

    Raises:
        CheckpointError: If writing or renaming output files fails.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "raw_documents.jsonl"
    report_path = output_dir / "step1_report.json"
    tmp_jsonl = output_dir / "raw_documents.jsonl.tmp"
    tmp_report = output_dir / "step1_report.json.tmp"

    try:
        with tmp_jsonl.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(record.model_dump_json() + "\n")
        tmp_jsonl.replace(jsonl_path)

        report_json = json.dumps(report.model_dump(), ensure_ascii=False, indent=2)
        tmp_report.write_text(report_json + "\n", encoding="utf-8")
        tmp_report.replace(report_path)
    except OSError as exc:
        raise CheckpointError(f"Failed to persist Step 1 outputs in '{output_dir}'.") from exc

    LOGGER.info(
        "Step 1 outputs saved | total_chunks=%d | groups=%d | overlap=%d",
        report.total_chunks,
        report.total_unique_groups,
        report.group_overlap_across_splits,
    )
    return jsonl_path, report_path


def run_step1_pipeline(
    specs: Sequence[SourceDatasetSpec] = STEP1_DATASET_SPECS,
    output_dir: Path = RAW_DATA_DIR,
    max_total_chunks: int = MAX_TOTAL_RAW_CHUNKS,
    seed: int = RANDOM_SEED,
) -> Step1IngestionReport:
    """Execute the complete Step 1 ingestion pipeline across configured HF datasets.

    Args:
        specs: Ordered sequence of Hugging Face dataset specs.
        output_dir: Destination directory for JSONL and quality report.
        max_total_chunks: Global upper bound on total emitted chunks.
        seed: Random seed for stratified group splitting.

    Returns:
        Final Step1IngestionReport summarizing dataset quality and balance.
    """
    LOGGER.info(
        "Starting Step 1 ingestion | datasets=%d | max_total_chunks=%d",
        len(specs),
        max_total_chunks,
    )
    segmenter = SentenceSegmenter()
    seen_source_hashes: set[str] = set()
    seen_chunk_hashes: set[str] = set()
    all_groups: list[_PendingGroup] = []
    per_dataset_stats: list[DatasetStats] = []
    group_seq = 1
    total_emitted = 0

    for spec in specs:
        remaining_budget = max(0, max_total_chunks - total_emitted)
        if remaining_budget == 0:
            break
        row_stream = _stream_hf_rows(spec)
        groups, stats, group_seq = ingest_single_dataset(
            spec=spec,
            rows=row_stream,
            segmenter=segmenter,
            seen_source_hashes=seen_source_hashes,
            seen_chunk_hashes=seen_chunk_hashes,
            start_group_seq=group_seq,
            remaining_global_budget=remaining_budget,
        )
        all_groups.extend(groups)
        per_dataset_stats.append(stats)
        total_emitted += stats.chunks_emitted

    split_map = assign_stratified_group_splits(all_groups, seed=seed)
    records = materialize_records(all_groups, split_map)
    report = build_step1_report(records, per_dataset_stats, max_total_cap=max_total_chunks)

    if report.group_overlap_across_splits != 0:
        raise DataIngestionError("Detected group_id overlap across train/val/test splits.")
    if report.total_chunks > max_total_chunks:
        raise DataIngestionError(
            f"Total chunks ({report.total_chunks}) exceeded cap ({max_total_chunks})."
        )

    save_step1_outputs(records, report, output_dir=output_dir)
    return report


if __name__ == "__main__":
    run_step1_pipeline()
