"""Span conflict resolution, canonical grouping, and reverse-order offset substitution."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from dataset_pipeline.config import SPAN_HYBRID_OVERLAP_RATIO
from dataset_pipeline.exceptions import OffsetIntegrityError
from dataset_pipeline.schemas import DetectedPIIEntity, DetectionMethod, PIIEntity, PIIType

_NUMERIC_CANONICAL_TYPES: frozenset[str] = frozenset(
    {
        "PHONE",
        "BANK_ACCOUNT",
        "CARD_NUMBER",
        "RRN",
        "FOREIGNER_ID",
        "DRIVER_LICENSE",
    }
)


@dataclass(frozen=True)
class CandidateSpan:
    """Raw candidate span emitted by either Regex or NER prior to conflict resolution.

    Attributes:
        pii_type: Normalized 12-class PII type.
        start: Inclusive start character index in raw_text.
        end: Exclusive end character index in raw_text.
        source: Origin detector ('REGEX' or 'NER').
        score: Confidence score in [0.0, 1.0].
        is_structured_regex: True when matched by a high-precision structured/masked regex.
    """

    pii_type: PIIType
    start: int
    end: int
    source: Literal["REGEX", "NER"]
    score: float
    is_structured_regex: bool = False


@dataclass
class ResolvedSpan:
    """Non-overlapping resolved span with merged detection method."""

    pii_type: PIIType
    start: int
    end: int
    detection_method: DetectionMethod
    score: float


def _overlap_length(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    """Return character overlap length between two half-open intervals."""
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def _trim_span_whitespace(text: str, start: int, end: int) -> tuple[int, int]:
    """Shrink span endpoints to strip accidental leading or trailing whitespace."""
    text_len = len(text)
    clamped_start = max(0, min(start, text_len))
    clamped_end = max(clamped_start, min(end, text_len))
    while clamped_start < clamped_end and text[clamped_start].isspace():
        clamped_start += 1
    while clamped_end > clamped_start and text[clamped_end - 1].isspace():
        clamped_end -= 1
    return clamped_start, clamped_end


def assert_no_overlaps(entities: Sequence[PIIEntity], text_len: int) -> None:
    """Verify all entity spans are strictly within bounds and pairwise non-overlapping.

    Args:
        entities: Sequence of PIIEntity instances.
        text_len: Character length of the backing text.

    Raises:
        OffsetIntegrityError: If any span is out-of-bounds, empty, or overlapping.
    """
    ordered = sorted(entities, key=lambda ent: (ent.start, ent.end))
    prev_end = 0
    for ent in ordered:
        if ent.start < 0 or ent.end > text_len or ent.start >= ent.end:
            raise OffsetIntegrityError(
                f"Invalid span bounds for entity_id={ent.entity_id}: "
                f"({ent.start}, {ent.end}) in text_len={text_len}."
            )
        if ent.start < prev_end:
            raise OffsetIntegrityError(
                f"Overlapping span detected at entity_id={ent.entity_id}: "
                f"start={ent.start} < prev_end={prev_end}."
            )
        prev_end = ent.end


def _find_and_merge_overlap(
    cand: CandidateSpan,
    accepted: Sequence[ResolvedSpan],
    hybrid_overlap_ratio: float,
) -> bool:
    """Check if cand overlaps an accepted span and promote complementary matches to HYBRID."""
    for existing in accepted:
        ov = _overlap_length(cand.start, cand.end, existing.start, existing.end)
        if ov <= 0:
            continue
        shorter = min(cand.end - cand.start, existing.end - existing.start)
        same_type = cand.pii_type == existing.pii_type
        complementary = existing.detection_method != cand.source
        if same_type and complementary and (ov / shorter) >= hybrid_overlap_ratio:
            existing.detection_method = "HYBRID"
            existing.score = max(existing.score, cand.score)
        return True
    return False


def resolve_overlapping_spans(
    candidates: Sequence[CandidateSpan],
    text: str,
    hybrid_overlap_ratio: float = SPAN_HYBRID_OVERLAP_RATIO,
) -> list[ResolvedSpan]:
    """Resolve NER/Regex span conflicts deterministically with zero overlaps.

    Priority order:
      1. High-precision structured or partial-masking regex spans.
      2. Longer character spans.
      3. Higher confidence score.
      4. Earlier start index.

    Args:
        candidates: Unsorted candidate spans from Regex and NER.
        text: Backing raw text used for bounds clamping and whitespace trimming.
        hybrid_overlap_ratio: Minimum overlap fraction over the shorter span to tag HYBRID.

    Returns:
        List of non-overlapping ResolvedSpan sorted by (start, end) ascending.
    """
    cleaned: list[CandidateSpan] = []
    for cand in candidates:
        start, end = _trim_span_whitespace(text, cand.start, cand.end)
        if start < end:
            cleaned.append(
                CandidateSpan(
                    cand.pii_type, start, end, cand.source, cand.score, cand.is_structured_regex
                )
            )

    ranked = sorted(
        cleaned,
        key=lambda c: (not c.is_structured_regex, -(c.end - c.start), -c.score, c.start),
    )
    accepted: list[ResolvedSpan] = []
    for cand in ranked:
        if not _find_and_merge_overlap(cand, accepted, hybrid_overlap_ratio):
            accepted.append(
                ResolvedSpan(cand.pii_type, cand.start, cand.end, cand.source, cand.score)
            )
    accepted.sort(key=lambda item: (item.start, item.end))
    return accepted


def normalize_canonical_value(pii_type: PIIType, surface: str) -> str:
    """Normalize an entity's surface text to group repeated mentions consistently.

    Args:
        pii_type: Standardized 12-class PII type.
        surface: Substring text[start:end].

    Returns:
        Normalized comparison key used for canonical_id grouping.
    """
    compact = re.sub(r"\s+", " ", surface).strip()
    if pii_type in _NUMERIC_CANONICAL_TYPES:
        return re.sub(r"[-\s.]", "", compact).upper()
    if pii_type == "EMAIL":
        return compact.lower()
    return compact.lower()


def build_detected_entities(
    text: str,
    resolved_spans: Sequence[ResolvedSpan],
) -> list[DetectedPIIEntity]:
    """Assign sequential entity_ids and document-local canonical_ids to resolved spans.

    Args:
        text: Backing raw text.
        resolved_spans: Non-overlapping ResolvedSpan sequence sorted by start ascending.

    Returns:
        List of validated DetectedPIIEntity instances with zero overlap verified.
    """
    canonical_registry: dict[tuple[PIIType, str], str] = {}
    entities: list[DetectedPIIEntity] = []

    for idx, span in enumerate(resolved_spans, start=1):
        surface = text[span.start : span.end]
        key = (span.pii_type, normalize_canonical_value(span.pii_type, surface))
        if key not in canonical_registry:
            canonical_registry[key] = f"C{len(canonical_registry) + 1:03d}"

        entities.append(
            DetectedPIIEntity(
                entity_id=f"E{idx:03d}",
                type=span.pii_type,
                start=span.start,
                end=span.end,
                detection_method=span.detection_method,
                canonical_id=canonical_registry[key],
                confidence=round(min(1.0, max(0.0, span.score)), 4),
            )
        )

    assert_no_overlaps(entities, len(text))
    return entities


def apply_reverse_substitutions(
    text: str,
    entities: Sequence[PIIEntity],
    replacements: Mapping[str, str],
) -> tuple[str, list[PIIEntity]]:
    """Substitute multiple entity spans in descending start order and recompute offsets.

    Entities whose replacement is an empty string are deleted from the text and
    omitted from the returned entity list. Non-empty replacements update offsets
    and are strictly verified against the resulting text.

    Args:
        text: Original text containing all entities.
        entities: Non-overlapping PIIEntity sequence indexed against text.
        replacements: Mapping from entity_id to replacement string ('' to delete).

    Returns:
        Tuple of (transformed_text, updated_entities).

    Raises:
        OffsetIntegrityError: If spans overlap or recomputed offsets fail verification.
    """
    assert_no_overlaps(entities, len(text))
    ordered_asc = sorted(entities, key=lambda ent: ent.start)

    # Apply string mutations in strict descending start order (GEMINI.md Section 5).
    mutated = text
    for ent in sorted(ordered_asc, key=lambda item: item.start, reverse=True):
        if ent.entity_id not in replacements:
            continue
        new_val = replacements[ent.entity_id]
        mutated = f"{mutated[:ent.start]}{new_val}{mutated[ent.end:]}"

    # Recompute cumulative character deltas in ascending order and verify every span.
    updated_entities: list[PIIEntity] = []
    cumulative_delta = 0
    for ent in ordered_asc:
        old_len = ent.end - ent.start
        if ent.entity_id in replacements:
            new_val = replacements[ent.entity_id]
            new_start = ent.start + cumulative_delta
            new_end = new_start + len(new_val)
            cumulative_delta += len(new_val) - old_len
            if new_val:
                if mutated[new_start:new_end] != new_val:
                    raise OffsetIntegrityError(
                        f"Offset verification failed after substitution for {ent.entity_id}."
                    )
                updated_entities.append(
                    ent.model_copy(update={"start": new_start, "end": new_end})
                )
        else:
            new_start = ent.start + cumulative_delta
            new_end = ent.end + cumulative_delta
            if mutated[new_start:new_end] != text[ent.start : ent.end]:
                raise OffsetIntegrityError(
                    f"Unmodified entity shifted unexpectedly for {ent.entity_id}."
                )
            updated_entities.append(
                ent.model_copy(update={"start": new_start, "end": new_end})
            )

    assert_no_overlaps(updated_entities, len(mutated))
    return mutated, updated_entities
