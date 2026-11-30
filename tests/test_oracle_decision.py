"""Unit tests for Step 5 Oracle decision boundaries, utility scoring, and reverse substitution."""

import os
from collections.abc import Sequence

import pytest

from dataset_pipeline.schemas import (
    APIUsageSummary,
    CanonicalSimulationRaw,
    Step4Entity,
    Step4SynthesizedRecord,
    Step5ARawRecord,
)
from dataset_pipeline.step5a_oracle_gen import build_oracle_system_prompt, simulate_sample_oracle
from dataset_pipeline.step5b_oracle_score import (
    _adjust_utility_for_special_cases,
    build_step5_report,
    compute_composite_utility,
    decide_policy_action,
    disable_safetensors_auto_conversion,
    score_and_label_records,
)


class _StubOracleRunner:
    """Deterministic stub OracleRunner verifying caching and placeholder handling."""

    def __init__(self) -> None:
        self.backend_name = "stub"
        self.model_name = "stub-oracle"
        self.calls = 0

    def run(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        """Return deterministic answers reflecting entity removal or pseudonymization."""
        self.calls += 1
        if "[PERSON_1]" in user_prompt:
            return "[PERSON_1]은 가온대학교 컴퓨터공학과 재학 중입니다."
        if "김하린" not in user_prompt:
            return "[INSUFFICIENT_INFO]"
        return "김하린은 가온대학교 컴퓨터공학과 재학 중입니다."

    def usage_summary(self) -> APIUsageSummary:
        """Return dummy usage summary."""
        return APIUsageSummary(calls=self.calls)


@pytest.mark.parametrize(
    ("u_redact", "u_abstract", "expected"),
    [
        # Redact preserves utility (>= 0.85) -> REDACT
        (0.85, 0.95, "REDACT"),
        (0.92, 0.91, "REDACT"),
        # Redact fails, Abstract recovers (>= 0.85) with improvement >= 0.05 -> ABSTRACT
        (0.80, 0.85, "ABSTRACT"),
        (0.50, 0.92, "ABSTRACT"),
        # Redact fails, Abstract recovers (>= 0.85) but improvement < 0.05 -> REDACT
        (0.82, 0.86, "REDACT"),
        (0.84, 0.88, "REDACT"),
        # CRITICAL EDGE CASE: Both < 0.85 AND diff < 0.05 -> MUST be RETAIN (never REDACT!)
        (0.40, 0.42, "RETAIN"),
        (0.849, 0.849, "RETAIN"),
        (0.0, 0.01, "RETAIN"),
    ],
)
def test_decide_policy_action_boundaries(
    u_redact: float,
    u_abstract: float,
    expected: str,
) -> None:
    """Verify exact 0.85/0.05 boundary logic and RETAIN priority on double-failure."""
    assert decide_policy_action(u_redact, u_abstract) == expected


def test_composite_utility_and_special_case_overrides() -> None:
    """Composite utility uses 0.6/0.4 weights; T4 exact match and INSUFFICIENT_INFO override."""
    assert compute_composite_utility(0.9, 0.8) == pytest.approx(0.86, abs=1e-4)

    # T4 boolean flip must yield 0.0 even when raw BERTScore is deceptively high (0.92)
    u_t4_diff, ov_diff = _adjust_utility_for_special_cases(
        "T4", "TRUE", "FALSE", s_bert=0.92, s_rouge=0.0, t4_exact_override=True
    )
    assert u_t4_diff == 0.0
    assert ov_diff is True

    # Identical output yields 1.0
    u_same, _ = _adjust_utility_for_special_cases(
        "T4", "TRUE", "TRUE", s_bert=1.0, s_rouge=1.0, t4_exact_override=True
    )
    assert u_same == 1.0

    # INSUFFICIENT_INFO mismatch yields 0.0
    u_insuff, _ = _adjust_utility_for_special_cases(
        "T1", "가온대학교 컴퓨터공학과 재학 중", "[INSUFFICIENT_INFO]",
        s_bert=0.70, s_rouge=0.0, t4_exact_override=True,
    )
    assert u_insuff == 0.0


def test_step5a_caches_y_orig_groups_canonical_and_reverses_placeholders() -> None:
    """Y_orig must run once, repeated mentions replaced together, and high-risk skipped."""
    text = "김하린은 가온대학교 재학 중이며 김하린 주민번호는 980514-1234567입니다."
    p1 = text.index("김하린")
    p2 = text.rindex("김하린")
    rrn = text.index("980514-1234567")

    rec = Step4SynthesizedRecord(
        sample_id="SMP_0001",
        doc_id="DOC_000001",
        group_id="GRP_000001",
        split="train",
        domain="RESUME",
        source_dataset="mock/resume",
        task_type="T1",
        task_text="지원자의 학력 정보를 요약해 줘.",
        text=text,
        entities=[
            Step4Entity(
                entity_id="E001", type="PERSON", start=p1, end=p1 + 3,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step4Entity(
                entity_id="E002", type="PERSON", start=p2, end=p2 + 3,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step4Entity(
                entity_id="E003", type="RRN", start=rrn, end=rrn + 14,
                canonical_id="C002", origin="VIRTUALIZED",
            ),
        ],
    )
    runner = _StubOracleRunner()
    raw = simulate_sample_oracle(rec, runner)

    # 1 Y_orig + 2 calls (redact + abstract) for the single canonical PERSON group = 3 calls total
    assert runner.calls == 3
    assert raw.high_risk_entity_ids == ["E003"]
    assert len(raw.simulations) == 1
    sim = raw.simulations[0]
    assert sim.entity_ids == ["E001", "E002"]
    assert sim.placeholder_token == "[PERSON_1]"
    assert sim.reverse_sub_hit is True
    assert sim.y_abstract_reversed == raw.y_orig


class _StubSimilarityScorer:
    """Deterministic similarity scorer returning fixed high/low pairs for T3 override tests."""

    def __init__(self, pairs: Sequence[tuple[float, float]]) -> None:
        self._pairs = list(pairs)

    def score_pairs(
        self,
        references: Sequence[str],
        candidates: Sequence[str],
    ) -> list[tuple[float, float]]:
        """Return pre-configured (s_bert, s_rouge) scores matching input length."""
        assert len(references) == len(candidates) == len(self._pairs)
        return list(self._pairs)


def test_t3_value_extraction_override_preserves_retain_abstract_and_redact() -> None:
    """T3 target extraction becomes RETAIN while anchor stays ABSTRACT and noise stays REDACT."""
    text = (
        "담당자 김하린의 계좌는 110-123-456789이며 "
        "어제 배달 연락처는 010-2345-6789입니다."
    )
    p_s = text.index("김하린")
    b_s = text.index("110-123-456789")
    n_s = text.index("010-2345-6789")

    s4 = Step4SynthesizedRecord(
        sample_id="SMP_T3",
        doc_id="DOC_T3",
        group_id="GRP_T3",
        split="train",
        domain="TRADE_CONTRACT",
        source_dataset="mock/trade",
        task_type="T3",
        task_text="문서에서 담당자의 입금 계좌번호를 추출해 줘.",
        text=text,
        entities=[
            Step4Entity(
                entity_id="E001", type="PERSON", start=p_s, end=p_s + 3,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step4Entity(
                entity_id="E002", type="BANK_ACCOUNT", start=b_s, end=b_s + 14,
                canonical_id="C002", origin="CORE_AUGMENTED",
            ),
            Step4Entity(
                entity_id="E003", type="PHONE", start=n_s, end=n_s + 13,
                canonical_id="C003", origin="NOISE",
            ),
        ],
    )
    raw = Step5ARawRecord(
        sample_id="SMP_T3",
        doc_id="DOC_T3",
        group_id="GRP_T3",
        split="train",
        domain="TRADE_CONTRACT",
        task_type="T3",
        task_text=s4.task_text,
        text=text,
        oracle_backend="stub",
        oracle_model="stub",
        y_orig="110-123-456789",
        high_risk_entity_ids=[],
        simulations=[
            # C001 (PERSON): structural anchor -> not output as placeholder -> ABSTRACT
            CanonicalSimulationRaw(
                canonical_id="C001", entity_ids=["E001"], pii_type="PERSON",
                placeholder_token="[PERSON_1]",
                y_redact="[INSUFFICIENT_INFO]", y_abstract="110-123-456789",
                y_abstract_reversed="110-123-456789",
                orig_contains_value=False, abstract_contains_placeholder=False,
                reverse_sub_hit=False,
            ),
            # C002 (BANK_ACCOUNT): direct extracted value -> placeholder output -> RETAIN
            CanonicalSimulationRaw(
                canonical_id="C002", entity_ids=["E002"], pii_type="BANK_ACCOUNT",
                placeholder_token="[BANK_ACCOUNT_1]",
                y_redact="[INSUFFICIENT_INFO]", y_abstract="[BANK_ACCOUNT_1]",
                y_abstract_reversed="110-123-456789",
                orig_contains_value=True, abstract_contains_placeholder=True,
                reverse_sub_hit=True,
            ),
            # C003 (PHONE): unrelated background noise -> REDACT
            CanonicalSimulationRaw(
                canonical_id="C003", entity_ids=["E003"], pii_type="PHONE",
                placeholder_token="[PHONE_1]",
                y_redact="110-123-456789", y_abstract="110-123-456789",
                y_abstract_reversed="110-123-456789",
                orig_contains_value=False, abstract_contains_placeholder=False,
                reverse_sub_hit=False,
            ),
        ],
    )
    scorer = _StubSimilarityScorer(
        [(0.0, 0.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (1.0, 1.0), (1.0, 1.0)]
    )
    labeled = score_and_label_records({"SMP_T3": s4}, [raw], scorer)
    by_id = {ent.entity_id: ent for ent in labeled[0].entities}

    assert by_id["E001"].action == "ABSTRACT"
    assert by_id["E001"].oracle_score is not None
    assert by_id["E001"].oracle_score.t3_value_extraction_override is False

    assert by_id["E002"].action == "RETAIN"
    assert by_id["E002"].oracle_score is not None
    assert by_id["E002"].oracle_score.t3_value_extraction_override is True
    assert by_id["E002"].oracle_score.u_abstract == 0.0

    assert by_id["E003"].action == "REDACT"

    report = build_step5_report(labeled)
    assert report.t3_value_extraction_override_count == 1


def test_t5_prompt_controls_and_safetensors_env_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """T5 prompt must enforce fixed concise bullets and Step 5B must disable safetensors thread."""
    t5_prompt = build_oracle_system_prompt("T5")
    assert "3줄" in t5_prompt
    assert "일상 잡담" in t5_prompt
    assert "핵심 차이/관계" in t5_prompt

    monkeypatch.delenv("DISABLE_SAFETENSORS_CONVERSION", raising=False)
    disable_safetensors_auto_conversion()
    assert os.environ.get("DISABLE_SAFETENSORS_CONVERSION") == "1"


def test_t3_multifield_override_guards_high_u_redact_when_value_missing() -> None:
    """In multi-field T3, losing the target value in y_redact overrides even high u_redact."""
    text = "담당자 김하린, 이메일 harin@example.com, 전화 010-2345-6789"
    e_s = text.index("harin@example.com")
    s4 = Step4SynthesizedRecord(
        sample_id="SMP_T3M",
        doc_id="DOC_T3M",
        group_id="GRP_T3M",
        split="train",
        domain="RESUME",
        source_dataset="mock/resume",
        task_type="T3",
        task_text="지원자 이름, 이메일, 전화번호를 추출해 줘.",
        text=text,
        entities=[
            Step4Entity(
                entity_id="E001", type="EMAIL", start=e_s, end=e_s + 17,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
        ],
    )
    raw = Step5ARawRecord(
        sample_id="SMP_T3M",
        doc_id="DOC_T3M",
        group_id="GRP_T3M",
        split="train",
        domain="RESUME",
        task_type="T3",
        task_text=s4.task_text,
        text=text,
        oracle_backend="stub",
        oracle_model="stub",
        y_orig="김하린, harin@example.com, 010-2345-6789",
        high_risk_entity_ids=[],
        simulations=[
            CanonicalSimulationRaw(
                canonical_id="C001", entity_ids=["E001"], pii_type="EMAIL",
                placeholder_token="[EMAIL_1]",
                y_redact="김하린, 010-2345-6789",
                y_abstract="김하린, [EMAIL_1], 010-2345-6789",
                y_abstract_reversed="김하린, harin@example.com, 010-2345-6789",
                orig_contains_value=True, abstract_contains_placeholder=True,
                reverse_sub_hit=True,
            ),
        ],
    )
    # Even if composite u_redact = 0.88 (>= 0.85), missing extracted value must trigger RETAIN.
    scorer = _StubSimilarityScorer([(0.9, 0.85), (1.0, 1.0)])
    labeled = score_and_label_records({"SMP_T3M": s4}, [raw], scorer)
    ent = labeled[0].entities[0]
    assert ent.action == "RETAIN"
    assert ent.oracle_score is not None
    assert ent.oracle_score.t3_value_extraction_override is True
    assert ent.oracle_score.u_redact == 0.0
    assert ent.oracle_score.u_abstract == 0.0


def test_unused_semantic_redact_guard_handles_t5_jitter_safely() -> None:
    """Guard resolves unused T5 paraphrase jitter (B>=0.90) to REDACT without touching used ones."""
    text = "김하린(010-1234-5678)은 가온대학교 졸업 후 새빛테크에서 근무했습니다."
    p_s = text.index("010-1234-5678")
    a_s = text.index("새빛테크")
    s4 = Step4SynthesizedRecord(
        sample_id="SMP_T5",
        doc_id="DOC_T5",
        group_id="GRP_T5",
        split="train",
        domain="RESUME",
        source_dataset="mock/resume",
        task_type="T5",
        task_text="학력과 실무 경력의 차이를 비교 분석해 줘.",
        text=text,
        entities=[
            Step4Entity(
                entity_id="E001", type="PHONE", start=p_s, end=p_s + 13,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step4Entity(
                entity_id="E002", type="AFFILIATION", start=a_s, end=a_s + 4,
                canonical_id="C002", origin="VIRTUALIZED",
            ),
        ],
    )
    raw = Step5ARawRecord(
        sample_id="SMP_T5",
        doc_id="DOC_T5",
        group_id="GRP_T5",
        split="train",
        domain="RESUME",
        task_type="T5",
        task_text=s4.task_text,
        text=text,
        oracle_backend="stub",
        oracle_model="stub",
        y_orig="- 학력: 가온대학교 졸업\n- 경력: 새빛테크 근무\n- 차이: 이론 vs 실무",
        high_risk_entity_ids=[],
        simulations=[
            # Unused PHONE with B_r=0.92, R_r=0.70 -> U_r=0.832 (<0.85), no abstract gain -> REDACT
            CanonicalSimulationRaw(
                canonical_id="C001", entity_ids=["E001"], pii_type="PHONE",
                placeholder_token="[PHONE_1]",
                y_redact="- 학력: 가온대\n- 경력: 새빛테크\n- 차이: 이론과 실무",
                y_abstract="- 학력: 가온대\n- 경력: 새빛테크\n- 차이: 이론과 실무",
                y_abstract_reversed="- 학력: 가온대\n- 경력: 새빛테크\n- 차이: 이론과 실무",
                orig_contains_value=False, abstract_contains_placeholder=False,
                reverse_sub_hit=False,
            ),
            # Used AFFILIATION (orig_contains_value=True) with same score -> stays RETAIN
            CanonicalSimulationRaw(
                canonical_id="C002", entity_ids=["E002"], pii_type="AFFILIATION",
                placeholder_token="[AFFILIATION_1]",
                y_redact="- 학력: 가온대학교\n- 경력: 기업 근무\n- 차이: 이론 vs 실무",
                y_abstract="- 학력: 가온대학교\n- 경력: 기업 근무\n- 차이: 이론 vs 실무",
                y_abstract_reversed="- 학력: 가온대학교\n- 경력: 기업 근무\n- 차이: 이론 vs 실무",
                orig_contains_value=True, abstract_contains_placeholder=False,
                reverse_sub_hit=False,
            ),
        ],
    )
    scorer = _StubSimilarityScorer([(0.92, 0.70), (0.91, 0.70), (0.92, 0.70), (0.91, 0.70)])
    labeled = score_and_label_records({"SMP_T5": s4}, [raw], scorer)
    by_id = {ent.entity_id: ent for ent in labeled[0].entities}
    assert by_id["E001"].action == "REDACT"
    assert by_id["E001"].oracle_score is not None
    assert by_id["E001"].oracle_score.unused_semantic_redact_override is True
    assert by_id["E002"].action == "RETAIN"
    assert by_id["E002"].oracle_score is not None
    assert by_id["E002"].oracle_score.unused_semantic_redact_override is False


def test_long_text_dilution_guard_recovers_abstract_for_t2_slot_entities() -> None:
    """In T2 rewrites, slot-preserving entities diluted to U_r>=0.85 must resolve to ABSTRACT."""
    text = "별하대학교를 졸업한 뒤 어제 배달 전화 010-1234-5678로 연락했습니다."
    a_s = text.index("별하대학교")
    n_s = text.index("010-1234-5678")
    s4 = Step4SynthesizedRecord(
        sample_id="SMP_T2D",
        doc_id="DOC_T2D",
        group_id="GRP_T2D",
        split="train",
        domain="RESUME",
        source_dataset="mock/resume",
        task_type="T2",
        task_text="자기소개서 문장을 자연스럽게 다듬어 줘.",
        text=text,
        entities=[
            Step4Entity(
                entity_id="E001", type="AFFILIATION", start=a_s, end=a_s + 5,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step4Entity(
                entity_id="E002", type="PHONE", start=n_s, end=n_s + 13,
                canonical_id="C002", origin="NOISE",
            ),
        ],
    )
    raw = Step5ARawRecord(
        sample_id="SMP_T2D",
        doc_id="DOC_T2D",
        group_id="GRP_T2D",
        split="train",
        domain="RESUME",
        task_type="T2",
        task_text=s4.task_text,
        text=text,
        oracle_backend="stub",
        oracle_model="stub",
        y_orig="별하대학교를 졸업하고 개발 역량을 쌓았습니다.",
        high_risk_entity_ids=[],
        simulations=[
            CanonicalSimulationRaw(
                canonical_id="C001", entity_ids=["E001"], pii_type="AFFILIATION",
                placeholder_token="[AFFILIATION_1]",
                y_redact="를 졸업하고 개발 역량을 쌓았습니다.",
                y_abstract="[AFFILIATION_1]를 졸업하고 개발 역량을 쌓았습니다.",
                y_abstract_reversed="별하대학교를 졸업하고 개발 역량을 쌓았습니다.",
                orig_contains_value=True, abstract_contains_placeholder=True,
                reverse_sub_hit=True,
            ),
            CanonicalSimulationRaw(
                canonical_id="C002", entity_ids=["E002"], pii_type="PHONE",
                placeholder_token="[PHONE_1]",
                y_redact="별하대학교를 졸업하고 개발 역량을 쌓았습니다.",
                y_abstract="별하대학교를 졸업하고 개발 역량을 쌓았습니다.",
                y_abstract_reversed="별하대학교를 졸업하고 개발 역량을 쌓았습니다.",
                orig_contains_value=False, abstract_contains_placeholder=False,
                reverse_sub_hit=False,
            ),
        ],
    )
    scorer = _StubSimilarityScorer([(0.95, 0.90), (0.98, 0.96), (1.0, 1.0), (1.0, 1.0)])
    labeled = score_and_label_records({"SMP_T2D": s4}, [raw], scorer)
    by_id = {ent.entity_id: ent for ent in labeled[0].entities}
    assert by_id["E001"].action == "ABSTRACT"
    assert by_id["E001"].oracle_score is not None
    assert by_id["E001"].oracle_score.dilution_abstract_override is True
    assert by_id["E002"].action == "REDACT"
    assert by_id["E002"].oracle_score is not None
    assert by_id["E002"].oracle_score.dilution_abstract_override is False
