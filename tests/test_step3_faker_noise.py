"""Unit tests for Step 3 virtual PII substitution, core augmentation, and noise pool."""

import logging
from pathlib import Path

import pytest

from dataset_pipeline.noise_pool import generate_background_noise_pool
from dataset_pipeline.schemas import DetectedPIIEntity, Step2DocumentRecord
from dataset_pipeline.step3_faker_noise import run_step3_pipeline, virtualize_document
from dataset_pipeline.virtual_pii_gen import VirtualPIIGenerator


def test_virtual_pii_generator_preserves_subtypes_and_formats() -> None:
    """Generator must match school/university/company subtypes and phone/DOB formats."""
    gen = VirtualPIIGenerator(seed=42)

    univ = gen.generate("AFFILIATION", "XX대학교")
    middle = gen.generate("AFFILIATION", "OO중학교")
    en_org = gen.generate("AFFILIATION", "Acme Global Ltd.")
    surname = gen.generate("PERSON", "김")
    en_person = gen.generate("PERSON", "John Smith")
    dob_dot = gen.generate("DATE_OF_BIRTH", "1998.05.14")
    phone_space = gen.generate("PHONE", "010 1234 5678")

    assert univ.endswith("대학교") and univ != "XX대학교"
    assert middle.endswith("중학교") and middle != "OO중학교"
    assert en_org.isascii() and en_org != "Acme Global Ltd."
    assert len(surname) == 1 and surname != "김"
    assert en_person.isascii() and " " in en_person
    assert "." in dob_dot and dob_dot != "1998.05.14"
    assert " " in phone_space and "-" not in phone_space


def test_virtualize_document_keeps_canonical_consistency_and_exact_offsets() -> None:
    """Repeated mentions sharing canonical_id must receive identical virtual values."""
    text = "지원자 나무빛님은 XX대학교를 졸업했고, 나무빛님 연락처는 010-****-1234입니다."
    p1 = text.index("나무빛")
    p2 = text.rindex("나무빛")
    u1 = text.index("XX대학교")
    ph = text.index("010-****-1234")

    rec = Step2DocumentRecord(
        doc_id="DOC_000001",
        group_id="GRP_000001",
        split="train",
        domain="RESUME",
        source_dataset="mock/resume",
        raw_text=text,
        entities=[
            DetectedPIIEntity(
                entity_id="E001",
                type="PERSON",
                start=p1,
                end=p1 + 3,
                detection_method="NER",
                canonical_id="C001",
                confidence=0.95,
            ),
            DetectedPIIEntity(
                entity_id="E002",
                type="AFFILIATION",
                start=u1,
                end=u1 + 5,
                detection_method="HYBRID",
                canonical_id="C002",
                confidence=1.0,
            ),
            DetectedPIIEntity(
                entity_id="E003",
                type="PERSON",
                start=p2,
                end=p2 + 3,
                detection_method="NER",
                canonical_id="C001",
                confidence=0.93,
            ),
            DetectedPIIEntity(
                entity_id="E004",
                type="PHONE",
                start=ph,
                end=ph + 13,
                detection_method="REGEX",
                canonical_id="C003",
                confidence=1.0,
            ),
        ],
    )

    gen = VirtualPIIGenerator(seed=42)
    new_text, entities, _ = virtualize_document(rec, gen)

    assert len(entities) == 4
    v_p1 = new_text[entities[0].start : entities[0].end]
    v_univ = new_text[entities[1].start : entities[1].end]
    v_p2 = new_text[entities[2].start : entities[2].end]
    v_phone = new_text[entities[3].start : entities[3].end]

    assert v_p1 == v_p2
    assert v_p1 != "나무빛"
    assert v_univ.endswith("대학교") and "XX" not in v_univ
    assert "****" not in v_phone


def test_background_noise_pool_is_balanced_and_offset_valid() -> None:
    """Generated noise pool must cover all 7 Task-Aware types with exact substring offsets."""
    pool = generate_background_noise_pool(size=70, seed=42)
    assert len(pool) == 70

    types_seen = {item.pii_type for item in pool}
    assert len(types_seen) == 7
    for item in pool:
        assert item.background_noise[item.start_in_noise : item.end_in_noise] == item.value


def test_step3_pipeline_end_to_end_augmentation_and_zero_leak_logging(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Step 3 pipeline must skip empty-PII docs, augment rare types, and keep logs PII-free."""
    step2_path = tmp_path / "step2_detected.jsonl"
    out_dir = tmp_path / "intermediate"
    pool_path = tmp_path / "resources" / "noise_pool.jsonl"

    r1_text = "안녕하세요. 제 이름은 나무빛이며 현재 XX대학교 컴퓨터공학과 재학 중입니다."
    r2_text = "담당자 박철수님, 선적 서류 확인 후 trade@realcorp.co.kr로 회신 바랍니다."
    r3_text = "개인정보가 전혀 포함되지 않은 일반 기술 설명 문단입니다."

    records = [
        Step2DocumentRecord(
            doc_id="DOC_000001",
            group_id="GRP_000001",
            split="train",
            domain="RESUME",
            source_dataset="mock/resume",
            raw_text=r1_text,
            entities=[
                DetectedPIIEntity(
                    entity_id="E001",
                    type="PERSON",
                    start=r1_text.index("나무빛"),
                    end=r1_text.index("나무빛") + 3,
                    detection_method="NER",
                    canonical_id="C001",
                    confidence=0.95,
                ),
                DetectedPIIEntity(
                    entity_id="E002",
                    type="AFFILIATION",
                    start=r1_text.index("XX대학교"),
                    end=r1_text.index("XX대학교") + 5,
                    detection_method="HYBRID",
                    canonical_id="C002",
                    confidence=1.0,
                ),
            ],
        ),
        Step2DocumentRecord(
            doc_id="DOC_000002",
            group_id="GRP_000002",
            split="val",
            domain="TRADE_CONTRACT",
            source_dataset="mock/trade",
            raw_text=r2_text,
            entities=[
                DetectedPIIEntity(
                    entity_id="E001",
                    type="PERSON",
                    start=r2_text.index("박철수"),
                    end=r2_text.index("박철수") + 3,
                    detection_method="NER",
                    canonical_id="C001",
                    confidence=0.96,
                ),
                DetectedPIIEntity(
                    entity_id="E002",
                    type="EMAIL",
                    start=r2_text.index("trade@realcorp.co.kr"),
                    end=r2_text.index("trade@realcorp.co.kr") + len("trade@realcorp.co.kr"),
                    detection_method="HYBRID",
                    canonical_id="C002",
                    confidence=1.0,
                ),
            ],
        ),
        Step2DocumentRecord(
            doc_id="DOC_000003",
            group_id="GRP_000003",
            split="test",
            domain="RESUME",
            source_dataset="mock/resume",
            raw_text=r3_text,
            entities=[],
        ),
    ]
    step2_path.write_text(
        "\n".join(r.model_dump_json() for r in records) + "\n",
        encoding="utf-8",
    )

    with caplog.at_level(logging.INFO):
        report = run_step3_pipeline(
            input_path=step2_path,
            output_dir=out_dir,
            noise_pool_path=pool_path,
            noise_pool_size=35,
            rare_augment_targets={"BANK_ACCOUNT": 1, "DATE_OF_BIRTH": 1},
            seed=42,
        )

    assert report.input_step2_documents == 3
    assert report.skipped_no_pii_documents == 1
    assert report.total_output_documents == 2
    assert report.core_augmented_entities == 2
    assert report.augmented_counts_by_pii_type == {"BANK_ACCOUNT": 1, "DATE_OF_BIRTH": 1}
    assert report.offset_integrity_failures == 0
    assert report.canonical_consistency_failures == 0
    assert report.noise_collision_count == 0
    assert report.group_overlap_across_splits == 0
    assert pool_path.exists()
    assert (out_dir / "step3_virtualized.jsonl").exists()

    logs = " ".join(r.getMessage() for r in caplog.records)
    assert "나무빛" not in logs
    assert "박철수" not in logs
    assert "trade@realcorp.co.kr" not in logs
