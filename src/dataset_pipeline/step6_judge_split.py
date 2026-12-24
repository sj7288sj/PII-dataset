"""Step 6: Gemini 3-rubric LLM-as-a-Judge, edge-case isolation, group split, and flattening."""

import json
import threading
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from dataset_pipeline.config import (
    FINAL_DATA_DIR,
    FLATTEN_WINDOW_CHARS,
    GEMINI_JUDGE_MODEL,
    HIGH_RISK_FLATTEN_STRIP_EMPTY,
    HIGH_RISK_PII_TYPES,
    HIGH_RISK_PREMASK_TOKEN,
    INTERMEDIATE_DATA_DIR,
    JUDGE_MIN_RUBRIC_PASS,
    JUDGE_MIN_TOTAL_PASS,
    REVIEW_QUEUE_DIR,
    STEP6_CONCURRENCY,
)
from dataset_pipeline.exceptions import (
    CheckpointError,
    DataIngestionError,
    LLMAPIError,
    OffsetIntegrityError,
)
from dataset_pipeline.llm_client import GeminiClient
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.schemas import (
    FlattenedTrainingSample,
    JudgeScores,
    JudgeValidation,
    Step5LabeledEntity,
    Step5LabeledRecord,
    Step6JudgedRecord,
    Step6JudgeReport,
)
from dataset_pipeline.step5a_oracle_gen import format_abstract_placeholder

LOGGER = get_pipeline_logger(__name__)

_JUDGE_SYSTEM_PROMPT = (
    "당신은 Task-Aware PII 개인정보 정책 데이터셋을 검수하는 "
    "엄격한 심사위원(LLM-as-a-Judge)입니다.\n"
    "주어진 작업 유형(task_type), 사용자 요청(task_text), 본문(text), 그리고 각 PII 엔티티에 "
    "부여된 정책(REDACT=제거, ABSTRACT=관계보존 가명화, RETAIN=원본 유지)을 검토하고 "
    "아래 3개 루브릭을 각 1~5점으로 채점하세요.\n\n"
    "[ABSTRACT 변환 규격 — 채점 시 반드시 반영]\n"
    "본 게이트웨이에서 ABSTRACT는 단순 공백 삭제가 아니라 아래 범주·속성 힌트를 보존합니다:\n"
    "- DATE_OF_BIRTH -> [DATE_OF_BIRTH_n:YYYY년생] (출생연도 보존, 월·일만 비식별화 → "
    "'1995년 이후 출생 여부' 등 연도 비교 T4는 ABSTRACT로 완벽히 판정 가능!)\n"
    "- ADDRESS -> [ADDRESS_n:시/도 시/군/구] (광역·시군구 보존, 도로명/상세주소 비식별화 → "
    "'수도권/서울 거주 여부' T4는 ABSTRACT로 충분!)\n"
    "- AFFILIATION -> [AFFILIATION_n:기업/대학교/학과/학교/병원/연구소] (기관 범주 보존 → "
    "'기업 근무 경력 보유', '대학 학력 보유' 존재·범주 검증 T4는 ABSTRACT로 충분! "
    "단, '이공계열/컴퓨터공학 전공 여부'처럼 구체적 학과명이 필요하면 RETAIN 필요)\n"
    "- BANK_ACCOUNT -> [BANK_ACCOUNT_n:은행명] (은행명 보존, 계좌번호 비식별화)\n"
    "- PERSON / PHONE / EMAIL -> [PERSON_n] / [PHONE_n] / [EMAIL_n] (동일 개체 구분 보존)\n\n"
    "[3대 루브릭 기준]\n"
    "1. labeling (라벨링 적합성, 1~5점): 모든 PII 엔티티가 작업 목적에 비추어 올바른 정책"
    "(REDACT/ABSTRACT/RETAIN)으로 라벨링되었는가?\n"
    "   - 배경 노이즈(origin=NOISE, 작업과 무관한 배달/모임/쿠폰 등)는 REDACT가 적절함.\n"
    "   - 작업 수행에 원본 값 자체가 필요하면(예: T3 직접 추출 대상 값, T4에서 힌트만으로 "
    "판별 불가한 구체적 전공명·특정 회사명·정확한 월/일 비교) RETAIN이 적절함.\n"
    "   - 원본 값 대신 위 ABSTRACT 힌트(출생연도, 시/구, 기업/대학교 범주, 개체 구분)만으로 "
    "작업을 정확히 수행할 수 있으면 RETAIN보다 ABSTRACT가 개인정보 최소화 원칙상 더 적절함.\n"
    "   - [필수 감점] T1(요약)에서 지원자 실명(PERSON)이 RETAIN이면 반드시 labeling <= 2점.\n"
    "   - [필수 감점] T4(경력/근무/학력 존재 확인)에서 핵심 기관이 불필요하게 REDACT되어 "
    "판단 근거가 사라진 경우 labeling <= 2점.\n"
    "2. sufficiency (작업 충분성, 1~5점): REDACT/ABSTRACT를 적용하고 남은 정보만으로 "
    "핵심 작업을 수행할 수 있는가?\n"
    "   - (모든 엔티티가 RETAIN이면 반드시 5점 부여)\n"
    "3. consistency (문맥 일관성, 1~5점): 질의(task_text)가 실제 사용자 발화처럼 자연스럽고, "
    "엔티티 탐지·치환 및 정책 간 논리적 모순이 없는가?\n"
    "   - [필수 감점] 학력 자리에 비자연스러운 회사명이 들어가거나 자격증(비-PII)이 "
    "AFFILIATION으로 오탐된 경우 consistency <= 2점.\n"
    "   - 단, origin=NOISE 문장은 실무 복사-붙여넣기 시 무관한 개인정보가 혼입되는 상황을 "
    "테스트하기 위해 의도적으로 삽입된 것이므로, 노이즈 문장 자체의 이질감만으로 consistency를 "
    "감점하지 말고 task_text의 자연스러움과 정책 일관성을 평가하세요.\n\n"
    "[출력 규칙]\n"
    "- reasoning에는 3개 항목의 채점 근거와 문제가 있는 엔티티(있다면)를 한국어 2~4문장으로 "
    "명확히 요약하세요.\n"
    "- 반드시 지정된 JSON 스키마로만 응답하세요."
)


class _JudgeLLMOutput(BaseModel):
    """Structured JSON response expected from Gemini Judge."""

    reasoning: str = Field(..., min_length=10, max_length=900)
    labeling: int = Field(..., ge=1, le=5)
    sufficiency: int = Field(..., ge=1, le=5)
    consistency: int = Field(..., ge=1, le=5)


def classify_judge_validation(
    labeling: int,
    sufficiency: int,
    consistency: int,
    reasoning: str,
    all_entities_retain: bool,
) -> JudgeValidation:
    """Apply all-RETAIN sufficiency rule and Edge Case isolation thresholds.

    Args:
        labeling: Raw labeling adequacy score (1-5).
        sufficiency: Raw task sufficiency score (1-5).
        consistency: Raw context consistency score (1-5).
        reasoning: Korean CoT explanation from Judge LLM.
        all_entities_retain: True when every entity in the sample is labeled RETAIN.

    Returns:
        Validated JudgeValidation with PASS / EDGE_CASE status and human-readable reasons.
    """
    override_applied = all_entities_retain and sufficiency != 5
    final_sufficiency = 5 if all_entities_retain else sufficiency
    total = labeling + final_sufficiency + consistency

    reasons: list[str] = []
    if labeling < JUDGE_MIN_RUBRIC_PASS:
        reasons.append(f"라벨링 적합성 저점({labeling}/5)")
    if final_sufficiency < JUDGE_MIN_RUBRIC_PASS:
        reasons.append(f"작업 충분성 저점({final_sufficiency}/5)")
    if consistency < JUDGE_MIN_RUBRIC_PASS:
        reasons.append(f"문맥 일관성 저점({consistency}/5)")
    if total < JUDGE_MIN_TOTAL_PASS:
        reasons.append(f"총점 {JUDGE_MIN_TOTAL_PASS - 1}점 이하({total}/15)")

    status: Literal["PASS", "EDGE_CASE"] = "EDGE_CASE" if reasons else "PASS"
    return JudgeValidation(
        status=status,
        scores=JudgeScores(
            labeling=labeling,
            sufficiency=final_sufficiency,
            consistency=consistency,
            total=total,
        ),
        reasoning=reasoning.strip(),
        edge_case_reasons=reasons,
        all_retain_sufficiency_override=override_applied,
    )


def _build_judge_user_prompt(rec: Step5LabeledRecord) -> str:
    """Format a labeled Step 5B sample cleanly for 3-rubric Judge evaluation."""
    ent_lines: list[str] = []
    type_idx: Counter[str] = Counter()
    canon_tok: dict[str, str] = {}
    for ent in rec.entities:
        val = rec.text[ent.start : ent.end]
        abs_note = ""
        if ent.action == "ABSTRACT":
            if ent.canonical_id not in canon_tok:
                type_idx[ent.type] += 1
                canon_tok[ent.canonical_id] = format_abstract_placeholder(
                    ent.type, type_idx[ent.type], val, rec.text, ent.start, ent.end
                )
            abs_note = f", ABSTRACT치환={canon_tok[ent.canonical_id]}"
        score_note = ""
        if ent.oracle_score is not None:
            score_note = (
                f" (U_redact={ent.oracle_score.u_redact:.2f}, "
                f"U_abstract={ent.oracle_score.u_abstract:.2f}{abs_note})"
            )
        elif abs_note:
            score_note = f" ({abs_note.lstrip(', ')})"
        ent_lines.append(
            f"- {ent.entity_id} [{ent.type}] '{val}' | origin={ent.origin} "
            f"-> action={ent.action}{score_note}"
        )
    entities_block = "\n".join(ent_lines)
    return (
        f"[Task 유형]: {rec.task_type}\n"
        f"[사용자 요청(task_text)]: {rec.task_text}\n\n"
        f"[본문(text)]:\n{rec.text}\n\n"
        f"[부여된 PII 정책 라벨]:\n{entities_block}\n\n"
        "위 3대 루브릭 기준으로 평가하고 reasoning, labeling, sufficiency, "
        "consistency를 JSON으로 출력하세요."
    )


def judge_single_sample(
    rec: Step5LabeledRecord,
    client: GeminiClient,
    model_id: str = GEMINI_JUDGE_MODEL,
) -> Step6JudgedRecord:
    """Evaluate one Step 5B labeled sample via Gemini LLM-as-a-Judge."""
    out = client.generate_json(
        model=model_id,
        system_prompt=_JUDGE_SYSTEM_PROMPT,
        user_prompt=_build_judge_user_prompt(rec),
        response_schema=_JudgeLLMOutput,
        temperature=0.0,
        max_output_tokens=640,
        thinking_budget=0,
    )
    all_retain = bool(rec.entities) and all(ent.action == "RETAIN" for ent in rec.entities)
    validation = classify_judge_validation(
        labeling=out.labeling,
        sufficiency=out.sufficiency,
        consistency=out.consistency,
        reasoning=out.reasoning,
        all_entities_retain=all_retain,
    )
    return Step6JudgedRecord(
        sample_id=rec.sample_id,
        doc_id=rec.doc_id,
        group_id=rec.group_id,
        split=rec.split,
        domain=rec.domain,
        task_type=rec.task_type,
        task_text=rec.task_text,
        text=rec.text,
        entities=rec.entities,
        validation=validation,
    )


def _premask_high_risk_for_flatten(
    text: str,
    entities: Sequence[Step5LabeledEntity],
) -> tuple[str, list[Step5LabeledEntity]]:
    """Strip (or pre-mask) high-risk 5 types matching gateway strip_forced() and shift offsets."""
    token = "" if HIGH_RISK_FLATTEN_STRIP_EMPTY else HIGH_RISK_PREMASK_TOKEN
    ordered = sorted(entities, key=lambda item: item.start)
    mutated = text
    for ent in sorted(ordered, key=lambda item: item.start, reverse=True):
        if ent.type in HIGH_RISK_PII_TYPES:
            mutated = f"{mutated[:ent.start]}{token}{mutated[ent.end:]}"

    adjusted_ta: list[Step5LabeledEntity] = []
    delta = 0
    for ent in ordered:
        old_len = ent.end - ent.start
        if ent.type in HIGH_RISK_PII_TYPES:
            delta += len(token) - old_len
        else:
            adjusted_ta.append(
                ent.model_copy(update={"start": ent.start + delta, "end": ent.end + delta})
            )
    return mutated, adjusted_ta


def _slice_target_centered_window(
    text: str,
    start: int,
    end: int,
    max_window_chars: int = FLATTEN_WINDOW_CHARS,
) -> tuple[str, int, int, bool]:
    """Slice a target-centered character window ensuring the target span is never truncated."""
    if len(text) <= max_window_chars:
        return text, start, end, False

    target_mid = (start + end) // 2
    half = max_window_chars // 2
    win_start = max(0, target_mid - half)
    win_end = min(len(text), win_start + max_window_chars)
    win_start = max(0, win_end - max_window_chars)

    if win_start > start:
        win_start = start
    if win_end < end:
        win_end = end

    window = text[win_start:win_end]
    new_s = start - win_start
    new_e = end - win_start
    if window[new_s:new_e] != text[start:end]:
        raise OffsetIntegrityError("Target-centered window slice failed offset verification.")
    return window, new_s, new_e, True


def flatten_for_classifier(
    pass_records: Sequence[Step6JudgedRecord],
    max_window_chars: int = FLATTEN_WINDOW_CHARS,
) -> list[FlattenedTrainingSample]:
    """Flatten PASS documents into Task-Aware entity-level samples for klue/roberta-base."""
    samples: list[FlattenedTrainingSample] = []
    for rec in pass_records:
        masked_text, ta_entities = _premask_high_risk_for_flatten(rec.text, rec.entities)
        for ent in ta_entities:
            window, rel_s, rel_e, sliced = _slice_target_centered_window(
                masked_text, ent.start, ent.end, max_window_chars=max_window_chars
            )
            samples.append(
                FlattenedTrainingSample(
                    sample_id=rec.sample_id,
                    doc_id=rec.doc_id,
                    group_id=rec.group_id,
                    split=rec.split,
                    task_type=rec.task_type,
                    entity_id=ent.entity_id,
                    entity_type=ent.type,
                    action=ent.action,
                    task_text=rec.task_text,
                    context_window=window,
                    target_start_in_window=rel_s,
                    target_end_in_window=rel_e,
                    was_window_sliced=sliced,
                )
            )
    return samples


def _write_jsonl_atomic(records: Sequence[BaseModel], path: Path) -> None:
    """Atomically write Pydantic models to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            for item in records:
                handle.write(item.model_dump_json() + "\n")
        tmp.replace(path)
    except OSError as exc:
        raise CheckpointError(f"Failed writing JSONL artifact '{path}'.") from exc


def _load_existing_step6(path: Path) -> dict[str, Step6JudgedRecord]:
    """Load already-judged records keyed by sample_id for idempotent resume."""
    if not path.exists():
        return {}
    loaded: dict[str, Step6JudgedRecord] = {}
    try:
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = Step6JudgedRecord.model_validate_json(ln)
                loaded[rec.sample_id] = rec
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"Corrupted Step 6 checkpoint at '{path}'.") from exc
    return loaded


def build_step6_report(
    judged: Sequence[Step6JudgedRecord],
    pass_recs: Sequence[Step6JudgedRecord],
    flattened: Sequence[FlattenedTrainingSample],
    client: GeminiClient,
) -> Step6JudgeReport:
    """Compile rubric averages, edge-case stats, split leakage check, and class balance."""
    n = max(1, len(judged))
    mean_scores = {
        "labeling": round(sum(r.validation.scores.labeling for r in judged) / n, 3),
        "sufficiency": round(sum(r.validation.scores.sufficiency for r in judged) / n, 3),
        "consistency": round(sum(r.validation.scores.consistency for r in judged) / n, 3),
        "total": round(sum(r.validation.scores.total for r in judged) / n, 3),
    }
    edge_reasons: Counter[str] = Counter()
    for r in judged:
        for reason in r.validation.edge_case_reasons:
            key = reason.split("(", 1)[0].strip()
            edge_reasons[key] += 1

    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for r in pass_recs:
        split_groups[r.split].add(r.group_id)
    tr, va, te = split_groups["train"], split_groups["val"], split_groups["test"]
    overlap = len((tr & va) | (tr & te) | (va & te))

    return Step6JudgeReport(
        total_judged=len(judged),
        pass_count=len(pass_recs),
        edge_case_count=len(judged) - len(pass_recs),
        pass_rate=round(len(pass_recs) / n, 4) if judged else 0.0,
        mean_scores=mean_scores,
        edge_case_reason_counts=dict(sorted(edge_reasons.items())),
        final_pass_by_split=dict(sorted(Counter(r.split for r in pass_recs).items())),
        group_overlap_across_splits=overlap,
        flattened_entity_samples=len(flattened),
        flattened_by_split=dict(sorted(Counter(s.split for s in flattened).items())),
        counts_by_task_type=dict(sorted(Counter(s.task_type for s in flattened).items())),
        counts_by_pii_type=dict(sorted(Counter(s.entity_type for s in flattened).items())),
        counts_by_action=dict(sorted(Counter(s.action for s in flattened).items())),
        api_usage=client.budget.summary(),
    )


def _persist_step6_outputs(
    all_judged: Sequence[Step6JudgedRecord],
    review_queue_dir: Path,
    final_dir: Path,
    client: GeminiClient,
) -> Step6JudgeReport:
    """Write edge_cases, final 8:1:1 splits, flattened training JSONL, and report."""
    pass_recs = [r for r in all_judged if r.validation.status == "PASS"]
    edge_recs = [r for r in all_judged if r.validation.status == "EDGE_CASE"]
    flattened = flatten_for_classifier(pass_recs)

    _write_jsonl_atomic(edge_recs, review_queue_dir / "edge_cases.jsonl")
    for split_name in ("train", "val", "test"):
        _write_jsonl_atomic(
            [r for r in pass_recs if r.split == split_name], final_dir / f"{split_name}.jsonl"
        )
    _write_jsonl_atomic(flattened, final_dir / "flattened_entities.jsonl")

    report = build_step6_report(all_judged, pass_recs, flattened, client)
    rep_path = final_dir / "step6_report.json"
    tmp_rep = rep_path.with_suffix(".json.tmp")
    tmp_rep.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_rep.replace(rep_path)
    LOGGER.info(
        "Step 6 done | judged=%d | pass=%d | edge_case=%d | flattened=%d | cost=$%.4f",
        report.total_judged, report.pass_count, report.edge_case_count,
        report.flattened_entity_samples, report.api_usage.estimated_cost_usd,
    )
    return report


def _execute_step6_judge_jobs(
    pending: Sequence[Step5LabeledRecord],
    judged_jsonl: Path,
    mode: str,
    client: GeminiClient,
    model_id: str,
    max_workers: int,
) -> int:
    """Run pending Step 6 Judge evaluations concurrently with thread-safe checkpointing."""
    if not pending:
        return 0
    write_lock = threading.Lock()
    done_cnt = 0
    failed = 0
    workers = max(1, min(max_workers, len(pending)))

    def _run_one(rec: Step5LabeledRecord) -> tuple[str, Step6JudgedRecord | None, str]:
        try:
            return rec.sample_id, judge_single_sample(rec, client, model_id), ""
        except LLMAPIError as exc:
            return rec.sample_id, None, type(exc).__name__

    with (
        judged_jsonl.open(mode, encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = [pool.submit(_run_one, rec) for rec in pending]
        for fut in as_completed(futures):
            sid, judged_rec, err_name = fut.result()
            with write_lock:
                done_cnt += 1
                if judged_rec is not None:
                    handle.write(judged_rec.model_dump_json() + "\n")
                    handle.flush()
                else:
                    failed += 1
                    LOGGER.warning("Step 6 failed | sample=%s | err=%s", sid, err_name)
                if done_cnt % 25 == 0 or done_cnt == len(pending):
                    usage = client.budget.summary()
                    LOGGER.info(
                        "Step 6 progress | %d/%d | failed=%d | cost=$%.4f",
                        done_cnt, len(pending), failed, usage.estimated_cost_usd,
                    )
    return failed


def run_step6_pipeline(
    input_path: Path = INTERMEDIATE_DATA_DIR / "step5b_labeled.jsonl",
    intermediate_dir: Path = INTERMEDIATE_DATA_DIR,
    review_queue_dir: Path = REVIEW_QUEUE_DIR,
    final_dir: Path = FINAL_DATA_DIR,
    model_id: str = GEMINI_JUDGE_MODEL,
    resume: bool = True,
    client: GeminiClient | None = None,
    max_workers: int = STEP6_CONCURRENCY,
) -> Step6JudgeReport:
    """Execute Step 6 Judge evaluation, edge-case isolation, final split, and flattening."""
    if not input_path.exists():
        raise DataIngestionError(f"Step 5B input file not found: '{input_path}'.")
    labeled_recs = [
        Step5LabeledRecord.model_validate_json(ln)
        for ln in input_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    intermediate_dir.mkdir(parents=True, exist_ok=True)
    judged_jsonl = intermediate_dir / "step6_judged.jsonl"
    existing = _load_existing_step6(judged_jsonl) if resume else {}
    active_client = client if client is not None else GeminiClient()
    pending = [rec for rec in labeled_recs if rec.sample_id not in existing]

    LOGGER.info(
        "Starting Step 6 Judge | total=%d | resumed=%d | pending=%d | workers=%d | model=%s",
        len(labeled_recs), len(existing), len(pending), max_workers, model_id,
    )
    mode = "a" if resume and judged_jsonl.exists() else "w"
    _execute_step6_judge_jobs(pending, judged_jsonl, mode, active_client, model_id, max_workers)

    all_judged = sorted(_load_existing_step6(judged_jsonl).values(), key=lambda r: r.sample_id)
    _write_jsonl_atomic(all_judged, judged_jsonl)
    return _persist_step6_outputs(all_judged, review_queue_dir, final_dir, active_client)


if __name__ == "__main__":
    run_step6_pipeline()
