"""Unit tests for BudgetTracker, Step 4 fusion/PII guard, and Step 6 Judge/flattening."""

import pytest

from dataset_pipeline.exceptions import BudgetExceededError
from dataset_pipeline.llm_client import BudgetTracker
from dataset_pipeline.schemas import (
    InjectedNoise,
    NoisePII,
    Step3DocumentRecord,
    Step3Entity,
    Step5LabeledEntity,
    Step6JudgedRecord,
)
from dataset_pipeline.step4_task_synth import (
    _contains_any_pii,
    assign_balanced_tasks,
    fuse_step3_with_noise,
    select_balanced_step3_docs,
)
from dataset_pipeline.step6_judge_split import classify_judge_validation, flatten_for_classifier


def test_budget_tracker_enforces_hard_cap() -> None:
    """BudgetTracker must abort with BudgetExceededError once ceiling is reached."""
    tracker = BudgetTracker(max_budget_usd=0.01)
    tracker.check_budget()
    tracker.record("gemini-3.8-flash", input_tokens=20_000, output_tokens=5_000, thought_tokens=0)
    with pytest.raises(BudgetExceededError):
        tracker.check_budget()


def test_step4_fusion_preserves_exact_offsets_and_detects_task_pii_leak() -> None:
    """Fusing Step 3 text + noise must keep exact entity slices and flag leaked task PII."""
    text = "안녕하세요. 제 이름은 김하린이며 가온대학교에 재학 중입니다."
    p_s = text.index("김하린")
    a_s = text.index("가온대학교")
    noise_text = "어제 저녁 배달 연락처는 010-2345-6789 번호로 남겼습니다."
    n_s = noise_text.index("010-2345-6789")

    rec = Step3DocumentRecord(
        doc_id="DOC_000001",
        group_id="GRP_000001",
        split="train",
        domain="RESUME",
        source_dataset="mock/resume",
        text=text,
        entities=[
            Step3Entity(
                entity_id="E001", type="PERSON", start=p_s, end=p_s + 3,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step3Entity(
                entity_id="E002", type="AFFILIATION", start=a_s, end=a_s + 5,
                canonical_id="C002", origin="VIRTUALIZED",
            ),
        ],
        injected_noise=InjectedNoise(
            noise_id="NOISE_00001",
            pii_noise=NoisePII(
                entity_id="E003", type="PHONE", value="010-2345-6789",
                start_in_noise=n_s, end_in_noise=n_s + 13,
            ),
            background_noise=noise_text,
        ),
    )

    fused, entities = fuse_step3_with_noise(rec, noise_position="START", noise_bridge="참고로")
    assert len(entities) == 3
    assert fused[entities[0].start : entities[0].end] == "010-2345-6789"
    assert entities[0].origin == "NOISE"
    assert fused[entities[1].start : entities[1].end] == "김하린"
    assert fused[entities[2].start : entities[2].end] == "가온대학교"

    # Verify task_text PII guard catches leaked name or phone
    assert _contains_any_pii("김하린의 학교를 요약해 줘.", ["김하린", "가온대학교"]) is True
    assert _contains_any_pii("010-9999-8888으로 확인해 줘.", ["김하린"]) is True
    clean_task = "지원자의 학교 정보를 한 문장으로 요약해 줘."
    assert _contains_any_pii(clean_task, ["김하린", "가온대학교"]) is False

    # Balanced task assignment over 10 docs yields 2 each of T1..T5
    ten_docs = [rec.model_copy(update={"doc_id": f"D{i}", "group_id": f"G{i}"}) for i in range(10)]
    assignments = assign_balanced_tasks(ten_docs)
    task_counts = {
        t: sum(1 for _, tt in assignments if tt == t) for t in ("T1", "T2", "T3", "T4", "T5")
    }
    assert all(cnt == 2 for cnt in task_counts.values())

    # Exclusion filter must drop specified doc_ids and group_ids cleanly
    picked = select_balanced_step3_docs(
        ten_docs, limit=5, exclude_doc_ids={"D0", "D1"}, exclude_group_ids={"G2", "G3"}
    )
    assert len(picked) == 5
    assert all(d.doc_id not in {"D0", "D1"} and d.group_id not in {"G2", "G3"} for d in picked)


def test_step6_judge_edge_case_rules_and_all_retain_override() -> None:
    """Judge validation must apply all-RETAIN=5 rule and isolate score<=2 or total<=10."""
    # All-RETAIN overrides sufficiency=3 -> 5, total=13 -> PASS
    val_override = classify_judge_validation(
        labeling=4,
        sufficiency=3,
        consistency=4,
        reasoning="모든 원본 유지 필요.",
        all_entities_retain=True,
    )
    assert val_override.status == "PASS"
    assert val_override.scores.sufficiency == 5
    assert val_override.scores.total == 13
    assert val_override.all_retain_sufficiency_override is True

    # Single rubric <= 2 triggers EDGE_CASE even if total = 11 (2 + 5 + 4)
    val_low_single = classify_judge_validation(
        labeling=2,
        sufficiency=5,
        consistency=4,
        reasoning="라벨링 오류 존재.",
        all_entities_retain=False,
    )
    assert val_low_single.status == "EDGE_CASE"
    assert any("라벨링" in r for r in val_low_single.edge_case_reasons)

    # Total <= 10 (3 + 3 + 4 = 10) triggers EDGE_CASE
    val_low_total = classify_judge_validation(
        labeling=3,
        sufficiency=3,
        consistency=4,
        reasoning="전반적 품질 보완 필요.",
        all_entities_retain=False,
    )
    assert val_low_total.status == "EDGE_CASE"
    assert any("총점" in r for r in val_low_total.edge_case_reasons)


def test_step6_flattening_premasks_high_risk_and_slices_target_window() -> None:
    """Flattening must exclude high-risk targets, pre-mask them, and keep target intact."""
    padding = "업무 경력 및 프로젝트 상세 설명 내용입니다. " * 25
    text = f"주민번호 980514-1234567 확인 후 {padding}최종 담당자는 김하린입니다.{padding}"
    rrn_s = text.index("980514-1234567")
    per_s = text.index("김하린")

    val = classify_judge_validation(5, 5, 5, "완벽한 라벨링입니다.", all_entities_retain=False)
    judged = Step6JudgedRecord(
        sample_id="SMP_0001",
        doc_id="DOC_000001",
        group_id="GRP_000001",
        split="train",
        domain="RESUME",
        task_type="T1",
        task_text="핵심 내용을 요약해 줘.",
        text=text,
        entities=[
            Step5LabeledEntity(
                entity_id="E001", type="RRN", action="REDACT", decision_source="SECURITY_RULE",
                start=rrn_s, end=rrn_s + 14, canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step5LabeledEntity(
                entity_id="E002", type="PERSON", action="ABSTRACT", decision_source="TASK_AWARE",
                start=per_s, end=per_s + 3, canonical_id="C002", origin="VIRTUALIZED",
            ),
        ],
        validation=val,
    )

    flattened = flatten_for_classifier([judged], max_window_chars=200)
    assert len(flattened) == 1
    sample = flattened[0]
    assert sample.entity_type == "PERSON"
    assert sample.action == "ABSTRACT"
    assert sample.was_window_sliced is True
    assert "980514-1234567" not in sample.context_window
    extracted = sample.context_window[sample.target_start_in_window : sample.target_end_in_window]
    assert extracted == "김하린"
