"""Unit tests for Step 1 text cleaning, semantic chunking, deduplication, and group splitting."""

import logging
from pathlib import Path

import pytest

from dataset_pipeline.config import (
    ALL_ACTIVE_PII_TYPES,
    KOPII_LABEL_MAP,
    MAX_TOTAL_RAW_CHUNKS,
    STEP1_DATASET_SPECS,
    SourceDatasetSpec,
)
from dataset_pipeline.step1_ingest import (
    SentenceSegmenter,
    assign_stratified_group_splits,
    build_step1_report,
    clean_raw_text,
    ingest_single_dataset,
    materialize_records,
    save_step1_outputs,
    split_into_chunks,
)


def test_kopii_label_map_excludes_eight_out_of_scope_labels() -> None:
    """KOPII_LABEL_MAP must map exactly 12 active PII types and 8 None exclusions."""
    active_targets = {val for val in KOPII_LABEL_MAP.values() if val is not None}
    excluded_keys = [key for key, val in KOPII_LABEL_MAP.items() if val is None]

    assert len(KOPII_LABEL_MAP) == 20
    assert active_targets == ALL_ACTIVE_PII_TYPES
    assert len(excluded_keys) == 8


def test_step1_specs_are_resume_only_without_trade_contract() -> None:
    """Step 1 source specs must target resume/selfintro datasets only and fill the 9,000 cap."""
    ids = [spec.dataset_id for spec in STEP1_DATASET_SPECS]
    assert ids == [
        "lumo-947/resume-matching-dataset-v2",
        "recuse/resume-jd-match-kr",
    ]
    assert all(spec.domain == "RESUME" for spec in STEP1_DATASET_SPECS)
    assert sum(spec.chunk_quota for spec in STEP1_DATASET_SPECS) == MAX_TOTAL_RAW_CHUNKS


def test_clean_raw_text_strips_html_and_control_chars() -> None:
    """HTML tags and control characters must be removed while preserving newlines."""
    dirty = "<p>안녕하세요.\x00\u200b  테스트&nbsp;문장입니다.</p><br/><div>둘째\t줄입니다.</div>"
    cleaned = clean_raw_text(dirty)

    assert "<" not in cleaned
    assert "\x00" not in cleaned
    assert "\u200b" not in cleaned
    assert "\n" in cleaned
    assert "안녕하세요." in cleaned
    assert "둘째 줄입니다." in cleaned


def test_clean_raw_text_reconstructs_double_space_lines() -> None:
    """Single-line punctuation-stripped datasets should recover lines from 2+ spaces."""
    raw = (
        "학력 가온대학교 컴퓨터공학과  경력 테크랩 백엔드 개발  "
        "프로젝트 검색엔진 구축  연락처 010 1234 5678"
    )
    cleaned = clean_raw_text(raw, reconstruct_double_space_lines=True)

    lines = cleaned.split("\n")
    assert len(lines) == 4
    assert lines[0] == "학력 가온대학교 컴퓨터공학과"


def test_split_into_chunks_preserves_sentence_boundaries_and_length() -> None:
    """Long Korean documents must split cleanly on sentence/paragraph boundaries."""
    segmenter = SentenceSegmenter()
    sentence = (
        "가온대학교 컴퓨터공학과에서 분산 시스템과 "
        "자연어 처리 프로젝트를 주도적으로 수행했습니다."
    )
    long_doc = " ".join([sentence] * 20)

    chunks, dropped = split_into_chunks(
        long_doc,
        segmenter=segmenter,
        min_chars=120,
        target_chars=300,
        max_chars=450,
    )

    assert dropped == 0
    assert len(chunks) >= 2
    for chunk in chunks:
        assert len(chunk) >= 120
        assert len(chunk) <= 550
        assert chunk.endswith("수행했습니다.")


def test_ingest_group_integrity_dedup_and_zero_split_leakage(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify deduplication, zero split leakage, and PII-free logging."""
    spec = SourceDatasetSpec(
        dataset_id="mock/resume-test",
        split="train",
        domain="RESUME",
        text_columns=("resume", "selfintro"),
        chunk_quota=50,
        max_source_rows=50,
    )
    sample_rows: list[dict[str, object]] = []
    for idx in range(15):
        resume_txt = (
            f"지원자 번호 {idx}번의 이력서입니다. 한국대학교 소프트웨어학과를 졸업하고 "
            "백엔드 서버 개발과 데이터베이스 성능 최적화 업무를 3년간 담당했습니다. "
            "주요 기술 스택은 파이썬과 리눅스 환경의 대용량 트래픽 처리 및 분산 캐시 설계입니다."
        )
        intro_txt = (
            f"자기소개서 {idx}번 내용입니다. 팀 프로젝트에서 장애 복구 자동화 파이프라인을 "
            "설계하여 배포 안정성을 크게 향상시킨 경험이 있으며 협업과 문서화를 중시합니다. "
            "연락처는 010-1234-5678이며 이메일은 candidate@example.com입니다."
        )
        sample_rows.append({"resume": resume_txt, "selfintro": intro_txt})

    # Inject an exact duplicate of row 0 to verify deduplication.
    sample_rows.append(dict(sample_rows[0]))

    segmenter = SentenceSegmenter()
    seen_src: set[str] = set()
    seen_chunk: set[str] = set()

    with caplog.at_level(logging.INFO):
        groups, stats, _ = ingest_single_dataset(
            spec=spec,
            rows=sample_rows,
            segmenter=segmenter,
            seen_source_hashes=seen_src,
            seen_chunk_hashes=seen_chunk,
            start_group_seq=1,
            remaining_global_budget=100,
        )

    assert stats.duplicate_source_rows_skipped == 1
    assert stats.unique_source_groups == 15
    assert stats.chunks_emitted == 30

    split_map = assign_stratified_group_splits(groups, seed=42)
    records = materialize_records(groups, split_map)
    report = build_step1_report(records, [stats], max_total_cap=100)

    assert report.group_overlap_across_splits == 0
    assert report.total_chunks == 30
    assert report.total_unique_groups == 15
    assert report.html_tag_residual_chunks == 0
    assert report.control_char_residual_chunks == 0
    assert set(report.groups_by_split.keys()) == {"train", "val", "test"}

    # Ensure resume and selfintro from the same applicant share identical group_id and split.
    by_group: dict[str, set[str]] = {}
    for rec in records:
        by_group.setdefault(rec.group_id, set()).add(rec.split)
    assert all(len(splits) == 1 for splits in by_group.values())

    # Ensure no raw PII leaked into logs.
    all_logs = " ".join(r.getMessage() for r in caplog.records)
    assert "010-1234-5678" not in all_logs
    assert "candidate@example.com" not in all_logs

    jsonl_path, report_path = save_step1_outputs(records, report, output_dir=tmp_path)
    assert jsonl_path.exists()
    assert report_path.exists()
    assert len(jsonl_path.read_text(encoding="utf-8").strip().splitlines()) == 30
