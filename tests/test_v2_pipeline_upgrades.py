"""Unit tests verifying v2 dataset pipeline upgrades (Step 2 through Step 6)."""

from __future__ import annotations

from collections.abc import Sequence

from dataset_pipeline.schemas import (
    CanonicalSimulationRaw,
    InjectedNoise,
    NoisePII,
    Step3DocumentRecord,
    Step3Entity,
    Step4Entity,
    Step4SynthesizedRecord,
    Step5ARawRecord,
    Step5LabeledEntity,
    Step6JudgedRecord,
)
from dataset_pipeline.step2_ner_detect import (
    _RawNERSpan,
    detect_known_real_org_candidates,
    is_valid_ner_span,
    map_and_filter_ner_spans,
)
from dataset_pipeline.step4_task_synth import fuse_step3_with_noise
from dataset_pipeline.step5a_oracle_gen import format_abstract_placeholder
from dataset_pipeline.step5b_oracle_score import score_and_label_records
from dataset_pipeline.step6_judge_split import classify_judge_validation, flatten_for_classifier
from dataset_pipeline.virtual_pii_gen import VirtualPIIGenerator


def test_step2_filters_non_pii_certs_expands_truncated_and_catches_real_orgs() -> None:
    """Step 2 must drop non-PII certs, fix truncated school spans, and catch real orgs."""
    text = (
        "자격증: 정보처리기사, 정보처리기능, SQLD, 토익 / "
        "학력: OO고등학교 졸업, KAIST 전산학부 / 경력: 네이버와 카카오에서 현대적 파이프라인 개발"
    )
    # Non-PII certs must be rejected even if NER labels them AFFILIATION
    for bad in ("정보처리기사", "정보처리기능", "정보처리", "SQLD", "토익"):
        s = text.index(bad)
        assert is_valid_ner_span("AFFILIATION", text, s, s + len(bad)) is False

    # Truncated NER span 'OO고등' right before '학교' must expand to 'OO고등학교'
    s_school = text.index("OO고등")
    raw = [_RawNERSpan("AFFILIATION", s_school, s_school + 4, 0.92)]
    active, _ = map_and_filter_ner_spans(text, raw)
    assert len(active) == 1
    assert text[active[0].start : active[0].end] == "OO고등학교"

    # Supplemental known real org detector catches 네이버/카카오/KAIST without false positives
    known = detect_known_real_org_candidates(text)
    found = {text[c.start : c.end] for c in known}
    assert {"네이버", "카카오", "KAIST"}.issubset(found)
    assert "현대" not in found  # '현대적' must not match
    assert "라인" not in found  # '파이프라인' must not match


def test_virtual_pii_gen_preserves_departments_abbreviations_and_short_corps() -> None:
    """VirtualPIIGenerator must preserve 학과/학부/전공, univ/highschool abbrs, and short corps."""
    gen = VirtualPIIGenerator(seed=42)
    assert gen.generate("AFFILIATION", "컴퓨터공학과").endswith("학과")
    assert gen.generate("AFFILIATION", "소프트웨어학부").endswith("학부")
    assert gen.generate("AFFILIATION", "인공지능전공").endswith("전공")
    assert gen.generate("AFFILIATION", "서울대").endswith("대")
    assert gen.generate("AFFILIATION", "대치고").endswith("고")
    assert gen.generate("AFFILIATION", "KAIST").isascii()

    short_corp = gen.generate("AFFILIATION", "네이버")
    assert 2 <= len(short_corp) <= 4 and not short_corp.endswith("대학교")


def test_step4_middle_fusion_and_zero_bridge_offset_integrity() -> None:
    """MIDDLE noise placement with empty bridge preserves exact slices for all entities."""
    text = "첫째 줄 지원자 김하린입니다.\n둘째 줄 한결대학교 졸업생입니다."
    p_s, u_s = text.index("김하린"), text.index("한결대학교")
    noise_text = "택배 연락처는 010-2345-6789 번호로 남겼습니다."
    n_s = noise_text.index("010-2345-6789")
    rec = Step3DocumentRecord(
        doc_id="DOC_MID",
        group_id="GRP_MID",
        split="train",
        domain="RESUME",
        source_dataset="mock",
        text=text,
        entities=[
            Step3Entity(
                entity_id="E001", type="PERSON", start=p_s, end=p_s + 3,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step3Entity(
                entity_id="E002", type="AFFILIATION", start=u_s, end=u_s + 5,
                canonical_id="C002", origin="VIRTUALIZED",
            ),
        ],
        injected_noise=InjectedNoise(
            noise_id="N1",
            pii_noise=NoisePII(
                entity_id="E003", type="PHONE", value="010-2345-6789",
                start_in_noise=n_s, end_in_noise=n_s + 13,
            ),
            background_noise=noise_text,
        ),
    )
    fused, ents = fuse_step3_with_noise(rec, noise_position="MIDDLE", noise_bridge="")
    assert [fused[e.start : e.end] for e in ents] == ["김하린", "010-2345-6789", "한결대학교"]


def test_step5a_hinted_placeholders_and_step5b_t1_person_no_retain() -> None:
    """Step 5A emits gateway-aligned hints; Step 5B forbids RETAIN on T1 PERSON."""
    base = (
        "신한은행 계좌 110-123-456789, 경기도 수원시 영통구, "
        "1998년 5월 14일, 한결대학교 소프트웨어학부, 가온."
    )
    f = format_abstract_placeholder
    assert f("AFFILIATION", 1, "한결대학교", base, 0, 5) == "[AFFILIATION_1:대학교]"
    assert f("AFFILIATION", 2, "소프트웨어학부", base, 0, 7) == "[AFFILIATION_2:학과]"
    assert f("AFFILIATION", 3, "가온", base, 0, 2) == "[AFFILIATION_3:기업]"
    assert f("ADDRESS", 1, "경기도 수원시 영통구", base, 0, 11) == "[ADDRESS_1:경기도 수원시]"
    assert f("DATE_OF_BIRTH", 1, "1998년 5월 14일", base, 0, 12) == "[DATE_OF_BIRTH_1:1998년생]"
    acc_s = base.index("110-123-456789")
    assert f("BANK_ACCOUNT", 1, "110-123-456789", base, acc_s, acc_s + 14) == (
        "[BANK_ACCOUNT_1:신한은행]"
    )
    assert f("PERSON", 1, "김하린", base, 0, 3) == "[PERSON_1]"

    class _LowScorer:
        def score_pairs(
            self, refs: Sequence[str], cands: Sequence[str]
        ) -> list[tuple[float, float]]:
            del refs, cands
            return [(0.4, 0.3), (0.6, 0.5)]

    s4 = Step4SynthesizedRecord(
        sample_id="SMP_T1",
        doc_id="D_T1",
        group_id="G_T1",
        split="train",
        domain="RESUME",
        source_dataset="mock",
        task_type="T1",
        task_text="핵심 경력을 요약해 주세요.",
        text="지원자 김하린은 백엔드 개발자입니다.",
        entities=[
            Step4Entity(
                entity_id="E001", type="PERSON", start=4, end=7,
                canonical_id="C001", origin="VIRTUALIZED",
            )
        ],
    )
    raw = Step5ARawRecord(
        sample_id="SMP_T1",
        doc_id="D_T1",
        group_id="G_T1",
        split="train",
        domain="RESUME",
        task_type="T1",
        task_text=s4.task_text,
        text=s4.text,
        oracle_backend="stub",
        oracle_model="stub",
        y_orig="김하린은 백엔드 개발자입니다.",
        high_risk_entity_ids=[],
        simulations=[
            CanonicalSimulationRaw(
                canonical_id="C001",
                entity_ids=["E001"],
                pii_type="PERSON",
                placeholder_token="[PERSON_1]",
                y_redact="백엔드 개발자입니다.",
                y_abstract="[PERSON_1]은 백엔드 개발자입니다.",
                y_abstract_reversed="김하린은 백엔드 개발자입니다.",
                orig_contains_value=True,
                abstract_contains_placeholder=True,
                reverse_sub_hit=True,
            )
        ],
    )
    labeled = score_and_label_records({"SMP_T1": s4}, [raw], _LowScorer())
    assert labeled[0].entities[0].action != "RETAIN"


def test_step6_strict_rubric_4_and_empty_forced_strip() -> None:
    """Step 6 must isolate labeling==3 as EDGE_CASE and strip high-risk 5 types as empty string."""
    val_3 = classify_judge_validation(3, 5, 5, "일부 라벨 미흡.", all_entities_retain=False)
    assert val_3.status == "EDGE_CASE"
    val_12 = classify_judge_validation(4, 4, 4, "무난함.", all_entities_retain=False)
    assert val_12.status == "EDGE_CASE"
    val_13 = classify_judge_validation(4, 5, 4, "양호함.", all_entities_retain=False)
    assert val_13.status == "PASS"

    text = "주민번호 980514-1234567 확인 후 김하린 지원서입니다."
    rrn_s, per_s = text.index("980514-1234567"), text.index("김하린")
    rec = Step6JudgedRecord(
        sample_id="SMP_FL",
        doc_id="D_FL",
        group_id="G_FL",
        split="train",
        domain="RESUME",
        task_type="T1",
        task_text="요약해 주세요.",
        text=text,
        entities=[
            Step5LabeledEntity(
                entity_id="E001", type="RRN", action="REDACT", decision_source="SECURITY_RULE",
                start=rrn_s, end=rrn_s + 14, canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step5LabeledEntity(
                entity_id="E002", type="PERSON", action="REDACT", decision_source="TASK_AWARE",
                start=per_s, end=per_s + 3, canonical_id="C002", origin="VIRTUALIZED",
            ),
        ],
        validation=val_13,
    )
    flat = flatten_for_classifier([rec])
    win = flat[0].context_window
    assert "[MASKED_HIGH_RISK]" not in win
    assert "980514-1234567" not in win
    assert win[flat[0].target_start_in_window : flat[0].target_end_in_window] == "김하린"


def test_pilot_edge_case_patches_truncated_suffix_placeholder_org_and_labeled_person() -> None:
    """Verify the 3 pilot edge-case patches without false positives on tech terms."""
    from dataset_pipeline.noise_pool import _hangul_topic_particle
    from dataset_pipeline.regex_detector import detect_regex_candidates

    # 1. Truncated '등학교' / '과' / '부' expansion without capturing particles/compound words
    text1 = "대치고등학교 졸업, 컴퓨터공학과 전공, 대학부터 구글과 협업, 공학과정 수료"
    raw = [
        _RawNERSpan("AFFILIATION", text1.index("대치고"), text1.index("대치고") + 3, 0.92),
        _RawNERSpan("AFFILIATION", text1.index("컴퓨터공학"), text1.index("컴퓨터공학") + 5, 0.92),
        _RawNERSpan("AFFILIATION", text1.index("구글"), text1.index("구글") + 2, 0.92),
    ]
    active, _ = map_and_filter_ner_spans(text1, raw)
    extracted = [text1[c.start : c.end] for c in active]
    assert "대치고등학교" in extracted
    assert "컴퓨터공학과" in extracted
    assert "구글" in extracted and "구글과" not in extracted

    # 2. Synthetic placeholder orgs caught; generic tech phrases (AI 솔루션, IT 기업) ignored
    text2 = (
        "- **ABC 회사 (2020.08 - 2021.12)**\n"
        "- XYZ 테크, A사, ABC Corp, YY대학교에서 AI 솔루션 및 IT 기업 프로젝트 수행"
    )
    reg2 = detect_regex_candidates(text2)
    affils = {text2[c.start : c.end] for c in reg2 if c.pii_type == "AFFILIATION"}
    assert {"ABC 회사", "XYZ 테크", "A사", "ABC Corp", "YY대학교"}.issubset(affils)
    assert "AI 솔루션" not in affils
    assert "IT 기업" not in affils

    # 3. Labeled header '이름: 고사과' caught; sentinel '미기재' ignored
    text3 = "**[이력서]**\n- 이름: 고사과\n- 성명: 바다코끼리\n- 이름: 미기재\n"
    reg3 = detect_regex_candidates(text3)
    persons = {text3[c.start : c.end] for c in reg3 if c.pii_type == "PERSON"}
    assert persons == {"고사과", "바다코끼리"}

    # 4. Korean topic particle helper
    assert _hangul_topic_particle("가전 소품 택배") == "는"
    assert _hangul_topic_particle("배달 음식") == "은"


def test_five_doc_pilot_fundamental_patches() -> None:
    """Verify generalized KO+EN orgs, T3 noise guard, Judge ABSTRACT spec, and inst hints."""
    from dataset_pipeline.regex_detector import detect_regex_candidates
    from dataset_pipeline.step2_ner_detect import (
        detect_following_department_candidates,
        detect_glued_ko_en_org_candidates,
    )
    from dataset_pipeline.step6_judge_split import _build_judge_user_prompt

    # 1. Generalized glued KO+EN orgs (including UNSEEN '두나무Dunamu' / '메타Meta') + no tech FP
    text1 = (
        "경력 네이버NAVER 2015년 4월 / 카카오Kakao 2012년 3월 / "
        "두나무Dunamu 2021년 5월 / 메타Meta 2020년 1월 / "
        "자연어 처리NLP 2020년 / 플랫폼PC 2019년 / 네이버API 개발"
    )
    known = detect_known_real_org_candidates(text1)
    glued = detect_glued_ko_en_org_candidates(text1)
    found = {text1[c.start : c.end] for c in [*known, *glued]}
    assert {"네이버NAVER", "카카오Kakao", "두나무Dunamu", "메타Meta"}.issubset(found)
    assert "처리NLP" not in found and "플랫폼PC" not in found
    assert "네이버API" not in found and "네이버" in found

    # NER extension on unseen glued org ('비바리퍼블리카' + 'Toss')
    t_ner = "비바리퍼블리카Toss 개발자"
    active, _ = map_and_filter_ner_spans(t_ner, [_RawNERSpan("AFFILIATION", 0, 7, 0.90)])
    assert t_ner[active[0].start : active[0].end] == "비바리퍼블리카Toss"
    # Career year-month rejected as DOB
    assert is_valid_ner_span("DATE_OF_BIRTH", "2012년 3월 입사", 0, 8) is False

    # 2. Double-suffix 'ABC 테크 회사', 'DEF 사업팀', and univ-following '디자인학과'
    text2 = "XX대학교 디자인학과 졸업 / ABC 테크 회사 / DEF 사업팀"
    reg2 = detect_regex_candidates(text2)
    depts = detect_following_department_candidates(text2, reg2)
    found2 = {text2[c.start : c.end] for c in [*reg2, *depts]}
    assert {"XX대학교", "디자인학과", "ABC 테크 회사", "DEF 사업팀"}.issubset(found2)

    # 3. '한국과학기술원' / '한국과학기술원KAIST' virtualization + hint + DOB year preservation
    gen = VirtualPIIGenerator(seed=42)
    assert gen.generate("AFFILIATION", "한국과학기술원").endswith("과학기술원")
    assert gen.generate("AFFILIATION", "한국과학기술원KAIST").endswith("과학기술원")
    assert format_abstract_placeholder("AFFILIATION", 1, "바른과학기술원", "", 0, 7) == (
        "[AFFILIATION_1:대학교]"
    )
    virt_dob = gen.generate("DATE_OF_BIRTH", "2002년 5월 14일")
    assert virt_dob.startswith("2002년 ") and virt_dob != "2002년 5월 14일"

    # 4. Step 5B T3 formatting normalization & NOISE zero-causal-effect guard
    class _LowScorer:
        def score_pairs(
            self, refs: Sequence[str], cands: Sequence[str]
        ) -> list[tuple[float, float]]:
            del refs, cands
            return [(0.75, 0.70), (0.75, 0.70)]

    s4 = Step4SynthesizedRecord(
        sample_id="SMP_T3N", doc_id="D_T3", group_id="G_T3", split="train",
        domain="RESUME", source_dataset="mock", task_type="T3",
        task_text="근무 회사를 추출해 줘.",
        text="네이버NAVER 근무. 환불 계좌 110-123-456789.",
        entities=[
            Step4Entity(
                entity_id="E001", type="BANK_ACCOUNT", start=19, end=33,
                canonical_id="C001", origin="NOISE",
            )
        ],
    )
    raw = Step5ARawRecord(
        sample_id="SMP_T3N", doc_id="D_T3", group_id="G_T3", split="train",
        domain="RESUME", task_type="T3", task_text=s4.task_text, text=s4.text,
        oracle_backend="stub", oracle_model="stub", y_orig="- 네이버NAVER",
        high_risk_entity_ids=[],
        simulations=[
            CanonicalSimulationRaw(
                canonical_id="C001", entity_ids=["E001"], pii_type="BANK_ACCOUNT",
                placeholder_token="[BANK_ACCOUNT_1]",
                y_redact="- 네이버(NAVER)", y_abstract="- 네이버(NAVER)",
                y_abstract_reversed="- 네이버(NAVER)",
                orig_contains_value=False, abstract_contains_placeholder=False,
                reverse_sub_hit=False,
            )
        ],
    )
    labeled = score_and_label_records({"SMP_T3N": s4}, [raw], _LowScorer())
    assert labeled[0].entities[0].action == "REDACT"

    # 5. Judge user prompt includes ABSTRACT placeholder token hint
    rec_dob = labeled[0].model_copy(
        update={
            "task_type": "T4",
            "text": "생년월일: 1994년 4월 13일",
            "entities": [
                Step5LabeledEntity(
                    entity_id="E001", type="DATE_OF_BIRTH", action="ABSTRACT",
                    decision_source="TASK_AWARE", start=6, end=18,
                    canonical_id="C001", origin="VIRTUALIZED",
                )
            ],
        }
    )
    assert "[DATE_OF_BIRTH_1:1994년생]" in _build_judge_user_prompt(rec_dob)


def test_round2_pilot_fixes_bare_majors_english_corps_and_t5_recovery() -> None:
    """Verify bare-major virtualization, generalized English corps, and T5 ABSTRACT recovery."""
    from dataset_pipeline.regex_detector import detect_regex_candidates

    # 1. Bare major names ('컴퓨터공학', '전산학') preserve major subtype & ':학과' hint
    gen = VirtualPIIGenerator(seed=42)
    assert gen.generate("AFFILIATION", "컴퓨터공학").endswith("공학")
    assert gen.generate("AFFILIATION", "전산학").endswith("학")
    assert format_abstract_placeholder("AFFILIATION", 1, "전자공학", "", 0, 4) == (
        "[AFFILIATION_1:학과]"
    )
    assert format_abstract_placeholder("AFFILIATION", 2, "전산학", "", 0, 3) == (
        "[AFFILIATION_2:학과]"
    )

    # 2. Generalized English corporate designators without false positives on GCP/South Korea/NN
    en_text = (
        "관리 Samsung Electronics / Software Engineer LG Electronics / "
        "Naver Cloud Platform / Apple Inc / Meta Platforms Inc / SK Telecom / "
        "AWS Google Cloud Platform / Seoul South Korea / Neural Networks"
    )
    en_affils = {
        en_text[c.start : c.end]
        for c in detect_regex_candidates(en_text)
        if c.pii_type == "AFFILIATION"
    }
    assert {
        "Samsung Electronics",
        "LG Electronics",
        "Naver Cloud Platform",
        "Apple Inc",
        "Meta Platforms Inc",
        "SK Telecom",
    }.issubset(en_affils)
    assert "Google Cloud Platform" not in en_affils
    assert "South Korea" not in en_affils
    assert "Neural Networks" not in en_affils

    # 3. T5 ABSTRACT paraphrase recovery preserves true RETAIN (INSUFFICIENT_INFO / low BERT)
    class _T5Scorer:
        def score_pairs(
            self, refs: Sequence[str], cands: Sequence[str]
        ) -> list[tuple[float, float]]:
            del refs, cands
            # Sim 1 (으뜸대학교): semantic preserved (0.87) with ROUGE jitter -> ABSTRACT
            # Sim 2 (데이터사이언스학과): redact INSUFFICIENT_INFO & low abstract BERT -> RETAIN
            return [(0.87, 0.53), (0.87, 0.53), (0.68, 0.04), (0.84, 0.44)]

    s4 = Step4SynthesizedRecord(
        sample_id="SMP_T5R", doc_id="D_T5", group_id="G_T5", split="train",
        domain="RESUME", source_dataset="mock", task_type="T5",
        task_text="전공과 실무 경험을 비교해 줘.",
        text="으뜸대학교 데이터사이언스학과 졸업 후 웹 개발.",
        entities=[
            Step4Entity(
                entity_id="E001", type="AFFILIATION", start=0, end=5,
                canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step4Entity(
                entity_id="E002", type="AFFILIATION", start=6, end=15,
                canonical_id="C002", origin="VIRTUALIZED",
            ),
        ],
    )
    raw = Step5ARawRecord(
        sample_id="SMP_T5R", doc_id="D_T5", group_id="G_T5", split="train",
        domain="RESUME", task_type="T5", task_text=s4.task_text, text=s4.text,
        oracle_backend="stub", oracle_model="stub",
        y_orig="- 으뜸대학교 데이터사이언스학과\n- 웹 개발\n- 차이",
        high_risk_entity_ids=[],
        simulations=[
            CanonicalSimulationRaw(
                canonical_id="C001", entity_ids=["E001"], pii_type="AFFILIATION",
                placeholder_token="[AFFILIATION_1:대학교]",
                y_redact="- 데이터사이언스학과\n- 웹 개발\n- 차이점 요약",
                y_abstract="- [AFFILIATION_1:대학교] 데이터사이언스학과\n- 웹 개발\n- 차이점 요약",
                y_abstract_reversed="- 으뜸대학교 데이터사이언스학과\n- 웹 개발\n- 차이점 요약",
                orig_contains_value=True, abstract_contains_placeholder=True,
                reverse_sub_hit=True,
            ),
            CanonicalSimulationRaw(
                canonical_id="C002", entity_ids=["E002"], pii_type="AFFILIATION",
                placeholder_token="[AFFILIATION_2:학과]",
                y_redact="[INSUFFICIENT_INFO]",
                y_abstract="- 으뜸대학교 [AFFILIATION_2:학과] (미확인)\n- 웹 개발\n- 차이",
                y_abstract_reversed="- 으뜸대학교 데이터사이언스학과 (미확인)\n- 웹 개발\n- 차이",
                orig_contains_value=True, abstract_contains_placeholder=True,
                reverse_sub_hit=True,
            ),
        ],
    )
    labeled = score_and_label_records({"SMP_T5R": s4}, [raw], _T5Scorer())
    actions = {e.entity_id: e.action for e in labeled[0].entities}
    assert actions == {"E001": "ABSTRACT", "E002": "RETAIN"}
