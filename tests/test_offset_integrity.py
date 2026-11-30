"""Unit tests for Span Resolver, canonical grouping, and reverse-order offset integrity."""

import pytest

from dataset_pipeline.exceptions import OffsetIntegrityError
from dataset_pipeline.schemas import PIIEntity
from dataset_pipeline.span_utils import (
    CandidateSpan,
    apply_reverse_substitutions,
    assert_no_overlaps,
    build_detected_entities,
    resolve_overlapping_spans,
)


def test_apply_reverse_substitutions_varying_lengths_and_deletion() -> None:
    """Reverse-order substitution must keep exact offsets across shorter/longer/deleted spans."""
    text = "안녕하세요. 제 이름은 나무빛이고 1998년 5월 14일에 태어나 XX대학교에 재학 중입니다."
    e1_start = text.index("나무빛")
    e2_start = text.index("1998년 5월 14일")
    e3_start = text.index("XX대학교")

    entities = [
        PIIEntity(
            entity_id="E001",
            type="PERSON",
            start=e1_start,
            end=e1_start + len("나무빛"),
            detection_method="NER",
        ),
        PIIEntity(
            entity_id="E002",
            type="DATE_OF_BIRTH",
            start=e2_start,
            end=e2_start + len("1998년 5월 14일"),
            detection_method="HYBRID",
        ),
        PIIEntity(
            entity_id="E003",
            type="AFFILIATION",
            start=e3_start,
            end=e3_start + len("XX대학교"),
            detection_method="HYBRID",
        ),
    ]
    replacements = {
        "E001": "김하린학생",
        "E002": "",
        "E003": "가온과학기술대학교",
    }

    mutated, updated = apply_reverse_substitutions(text, entities, replacements)

    assert len(updated) == 2
    assert updated[0].entity_id == "E001"
    assert mutated[updated[0].start : updated[0].end] == "김하린학생"
    assert updated[1].entity_id == "E003"
    assert mutated[updated[1].start : updated[1].end] == "가온과학기술대학교"
    assert "1998년 5월 14일" not in mutated


def test_assert_no_overlaps_raises_on_conflict() -> None:
    """Overlapping spans must raise OffsetIntegrityError."""
    overlapping = [
        PIIEntity(entity_id="E001", type="PHONE", start=0, end=13, detection_method="REGEX"),
        PIIEntity(entity_id="E002", type="PHONE", start=4, end=13, detection_method="NER"),
    ]
    with pytest.raises(OffsetIntegrityError):
        assert_no_overlaps(overlapping, text_len=20)


def test_resolve_overlapping_spans_prefers_structured_regex_and_tags_hybrid() -> None:
    """Structured email regex must beat noisy particle-attached NER span and upgrade to HYBRID."""
    text = "문의는 user@example.com으로 연락 주세요."
    email_start = text.index("user@example.com")
    email_end = email_start + len("user@example.com")

    candidates = [
        CandidateSpan(
            pii_type="EMAIL",
            start=email_start,
            end=email_end,
            source="REGEX",
            score=1.0,
            is_structured_regex=True,
        ),
        CandidateSpan(
            pii_type="EMAIL",
            start=email_start,
            end=email_end + 2,  # includes Korean particle "으로"
            source="NER",
            score=0.92,
            is_structured_regex=False,
        ),
    ]

    resolved = resolve_overlapping_spans(candidates, text)

    assert len(resolved) == 1
    assert text[resolved[0].start : resolved[0].end] == "user@example.com"
    assert resolved[0].detection_method == "HYBRID"


def test_build_detected_entities_groups_repeated_mentions_under_same_canonical_id() -> None:
    """Repeated mentions of the same person or normalized phone share canonical_id."""
    text = "김하린님의 연락처는 010-1234-5678이며, 김하린님 비상연락망은 010 1234 5678입니다."
    p1 = text.index("김하린")
    p2 = text.rindex("김하린")
    ph1 = text.index("010-1234-5678")
    ph2 = text.index("010 1234 5678")

    candidates = [
        CandidateSpan("PERSON", p1, p1 + 3, "NER", 0.95, False),
        CandidateSpan("PHONE", ph1, ph1 + 13, "REGEX", 1.0, True),
        CandidateSpan("PERSON", p2, p2 + 3, "NER", 0.91, False),
        CandidateSpan("PHONE", ph2, ph2 + 13, "REGEX", 1.0, True),
    ]
    resolved = resolve_overlapping_spans(candidates, text)
    entities = build_detected_entities(text, resolved)

    assert len(entities) == 4
    assert entities[0].canonical_id == entities[2].canonical_id
    assert entities[1].canonical_id == entities[3].canonical_id
    assert entities[0].canonical_id != entities[1].canonical_id
