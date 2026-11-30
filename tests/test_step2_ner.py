"""Unit tests for Step 2 regex detection, KoPII label filtering, and checkpoint resume."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import pytest

from dataset_pipeline.regex_detector import detect_regex_candidates
from dataset_pipeline.schemas import RawDocumentRecord
from dataset_pipeline.span_utils import CandidateSpan
from dataset_pipeline.step2_ner_detect import (
    KoPIINERDetector,
    decode_bio_spans,
    is_valid_ner_span,
    map_and_filter_ner_spans,
    run_step2_pipeline,
)


class _StubNERDetector:
    """Deterministic stub replacing KoPIINERDetector for fast offline unit testing."""

    def __init__(self) -> None:
        self.calls = 0

    def predict_batch(
        self,
        texts: Sequence[str],
    ) -> list[tuple[list[CandidateSpan], dict[str, int]]]:
        """Emit synthetic NER spans and excluded out-of-scope counts."""
        self.calls += 1
        results: list[tuple[list[CandidateSpan], dict[str, int]]] = []
        for text in texts:
            cands: list[CandidateSpan] = []
            idx = text.find("김하린")
            if idx != -1:
                cands.append(CandidateSpan("PERSON", idx, idx + 3, "NER", 0.96, False))
            results.append((cands, {"AGE": 1, "POSITION": 2}))
        return results


def test_regex_detector_handles_structured_partial_masks_and_ignores_markdown_bold() -> None:
    """Regex must catch structured & masked PII while ignoring Markdown '**' and invoice codes."""
    text = (
        "**은행:** 신한은행 계좌번호 110-234-567890으로 입금하세요. "
        "선적번호 2024-001-998877, 출하일자 2024년 5월 1일, "
        "생년월일 1998년 5월 14일, 학력 XX대학교 및 OO중학교, "
        "담당자 홍*동, 연락처 010-****-1234, 이메일 test@example.com."
    )
    cands = detect_regex_candidates(text)
    found = {(c.pii_type, text[c.start : c.end]) for c in cands}

    assert ("BANK_ACCOUNT", "110-234-567890") in found
    assert ("DATE_OF_BIRTH", "1998년 5월 14일") in found
    assert ("AFFILIATION", "XX대학교") in found
    assert ("AFFILIATION", "OO중학교") in found
    assert ("PERSON", "홍*동") in found
    assert ("PHONE", "010-****-1234") in found
    assert ("EMAIL", "test@example.com") in found

    # Must NOT falsely flag trade reference number, shipping date, or Markdown '**은행:**'
    assert all(val != "2024-001-998877" for _, val in found)
    assert all(val != "2024년 5월 1일" for _, val in found)
    assert all(not val.startswith("**") and "은행" not in val for _, val in found)


def test_bio_decoding_and_kopii_20_to_12_filtering() -> None:
    """BIO decoding must map active 12 classes, strip Markdown '**', and exclude 8 labels."""
    text = "**김하린** 28세 대리"
    offsets = [(0, 2), (2, 5), (5, 7), (8, 11), (12, 14)]
    labels = ["B-PERSON_NAME", "I-PERSON_NAME", "I-PERSON_NAME", "B-AGE", "B-POSITION"]
    probs = [0.91, 0.98, 0.89, 0.95, 0.93]

    raw_spans = decode_bio_spans(offsets, labels, probs)
    active, excluded = map_and_filter_ner_spans(text, raw_spans)

    assert len(active) == 1
    assert active[0].pii_type == "PERSON"
    assert text[active[0].start : active[0].end] == "김하린"
    assert excluded == {"AGE": 1, "POSITION": 1}


def test_ner_sanity_validator_blocks_hallucinations_and_keeps_honorific_names() -> None:
    """NER sanity checks must drop malformed spans while preserving '김 팀장님' style names."""
    text = "김 팀장님 문의 / 코드 AB1234 / 짧은번호 12345 / 메일 example.com / 단독 가 문장"

    # Keep 1-char surname followed by honorific title
    idx_kim = text.index("김")
    assert is_valid_ner_span("PERSON", text, idx_kim, idx_kim + 1) is True

    # Drop isolated 1-char PERSON not followed by honorific
    idx_ga = text.index("가")
    assert is_valid_ner_span("PERSON", text, idx_ga, idx_ga + 1) is False

    # Drop malformed PASSPORT, short PHONE, non-@ EMAIL, and newline-crossing span
    idx_code = text.index("AB1234")
    idx_phone = text.index("12345")
    idx_mail = text.index("example.com")
    assert is_valid_ner_span("PASSPORT", text, idx_code, idx_code + 6) is False
    assert is_valid_ner_span("PHONE", text, idx_phone, idx_phone + 5) is False
    assert is_valid_ner_span("EMAIL", text, idx_mail, idx_mail + 11) is False
    assert is_valid_ner_span("AFFILIATION", "가온\n대학", 0, 5) is False

    # Newline must break BIO span decoding
    nl_text = "110-234\n567890"
    nl_spans = decode_bio_spans(
        [(0, 7), (8, 14)], ["B-ACCOUNT_NUM", "I-ACCOUNT_NUM"], [0.9, 0.9], nl_text
    )
    assert len(nl_spans) == 2


def test_step2_pipeline_checkpoint_resume_and_zero_leak_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Step 2 pipeline must support idempotent resume and keep logs free of raw PII."""
    step1_path = tmp_path / "raw_documents.jsonl"
    out_dir = tmp_path / "intermediate"

    recs = [
        RawDocumentRecord(
            doc_id="DOC_000001",
            group_id="GRP_000001",
            split="train",
            domain="RESUME",
            source_dataset="mock/resume",
            source_column="resume",
            chunk_index=0,
            total_chunks_in_group=1,
            char_length=len("제 이름은 김하린이고 XX대학교 졸업 후 연락처는 010-1234-5678입니다."),
            raw_text="제 이름은 김하린이고 XX대학교 졸업 후 연락처는 010-1234-5678입니다.",
        ),
        RawDocumentRecord(
            doc_id="DOC_000002",
            group_id="GRP_000002",
            split="val",
            domain="TRADE_CONTRACT",
            source_dataset="mock/trade",
            source_column="input",
            chunk_index=0,
            total_chunks_in_group=1,
            char_length=len("거래 문의는 trade@corp.co.kr으로 회신 부탁드립니다."),
            raw_text="거래 문의는 trade@corp.co.kr으로 회신 부탁드립니다.",
        ),
    ]
    step1_path.write_text(
        "\n".join(r.model_dump_json() for r in recs) + "\n",
        encoding="utf-8",
    )

    stub = _StubNERDetector()
    with caplog.at_level(logging.INFO):
        report1 = run_step2_pipeline(
            input_path=step1_path,
            output_dir=out_dir,
            batch_size=2,
            resume=True,
            detector=cast(KoPIINERDetector, stub),
        )
        # Re-run with resume=True: must skip all already-completed records without extra calls.
        report2 = run_step2_pipeline(
            input_path=step1_path,
            output_dir=out_dir,
            batch_size=2,
            resume=True,
            detector=cast(KoPIINERDetector, stub),
        )

    assert stub.calls == 1
    assert report1.total_documents == 2
    assert report2.total_documents == 2
    assert report1.overlap_violations == 0
    assert report1.offset_bound_violations == 0
    assert report1.excluded_out_of_scope_totals == {"AGE": 2, "POSITION": 4}
    assert report1.counts_by_pii_type["PERSON"] == 1
    assert report1.counts_by_pii_type["AFFILIATION"] == 1
    assert report1.counts_by_pii_type["PHONE"] == 1
    assert report1.counts_by_pii_type["EMAIL"] == 1

    logs_text = " ".join(r.getMessage() for r in caplog.records)
    assert "김하린" not in logs_text
    assert "010-1234-5678" not in logs_text
    assert "trade@corp.co.kr" not in logs_text
