"""Step 4: Gemini Flash implicit H2AI task synthesis with strict PII/offset verification."""

import json
import random
import re
import threading
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from dataset_pipeline.config import (
    GEMINI_SYNTH_MODEL,
    INTERMEDIATE_DATA_DIR,
    PILOT_SAMPLE_COUNT,
    RANDOM_SEED,
    STEP4_CONCURRENCY,
    STEP4_MAX_RETRIES,
    TASK_AWARE_PII_TYPES,
    TASK_TYPES,
)
from dataset_pipeline.exceptions import (
    CheckpointError,
    DataIngestionError,
    LLMAPIError,
    OffsetIntegrityError,
    PipelineValidationError,
)
from dataset_pipeline.llm_client import GeminiClient
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.regex_detector import detect_regex_candidates
from dataset_pipeline.schemas import (
    Step3DocumentRecord,
    Step4Entity,
    Step4SynthesisReport,
    Step4SynthesizedRecord,
    TaskType,
)

LOGGER = get_pipeline_logger(__name__)

_TASK_GUIDANCE: dict[str, str] = {
    "T1": (
        "요약(T1): 본문에 기재된 지원자의 전체적인 학력 수준·직무 경력·핵심 기술 역량을 "
        "1~2문장으로 간결하게 요약하도록 요청하라. 지원자 이름이나 연락처 나열, 특정 세부 전공명 "
        "단독 추출, 배경 노이즈 요약은 요청하지 마라."
    ),
    "T2": (
        "교정·재작성(T2): 원문의 내용과 문장 순서를 유지하면서 어색한 한국어 표현·맞춤법·어투만 "
        "전문적이고 자연스럽게 다듬어 달라고 요청하라. "
        "(새로운 공문서 양식·문서번호·영문 이메일 헤더를 창작하라는 요청은 금지)"
    ),
    "T3": (
        "정보 추출(T3): 본문에 실제로 명시된 핵심 개인정보 항목 중 1~2개만 지정해(예: 소속기관, "
        "급여/정산 계좌번호, 생년월일, 연락처, 이메일, 주소 중 1~2개) 정확한 값을 추출해 달라고 "
        "요청하라. 한 번에 3개 이상 과다 추출하거나 배경 노이즈 항목을 요청하지 마라."
    ),
    "T4": (
        "조건 검증(T4): 본문에 명시된 정보만 보고 참/거짓을 객관적·명확하게 판정할 수 있는 "
        "단일 조건을 검증해 달라고 요청하라. 특히 본문에 회사·대학·학과·지역·출생연도가 있다면 "
        "'기업 근무/인턴 경력을 보유했는지', '대학/전공 학력을 보유했는지', '수도권(서울·경기) "
        "거주 지역인지', '1995년 이후 출생인지', '이메일·계좌가 기재되어 있는지' 등 "
        "존재·범주·형식 조건을 골고루 생성하라. 모호한 주관적 조건은 금지한다."
    ),
    "T5": (
        "비교·관계 분석(T5): 본문에 실제로 구체적 내용이 명시된 2개 대상/항목(예: 초·중·고 학력과 "
        "대학교 전공, 대학 전공과 실무 경력, 이전 직장과 현재 직장, 두 프로젝트/활동 경험 등) "
        "간의 역할·책임 또는 핵심 차이를 비교 분석해 달라고 요청하라. 본문에 없는 경력을 "
        "임의로 가정하지 마라."
    ),
}

_SYNTH_SYSTEM_PROMPT = (
    "당신은 한국어 개인정보 보안 데이터셋 구축을 위한 사용자 질의(H2AI Prompt) 합성 전문가입니다.\n"
    "주어진 본문(text)과 배경 노이즈 문장(background_noise)을 보고, 실제 사용자가 AI 챗봇에게 "
    "보낼 법한 자연스럽고 암묵적인 작업 요청(task_text)을 1문장으로 생성하세요.\n\n"
    "[필수 준수 규칙]\n"
    "1. task_text에는 본문이나 노이즈에 등장하는 어떤 개인정보 값(이름, 전화번호, 이메일, "
    "주소, 계좌번호, 생년월일, 학교/회사명 등)도 절대 직접 언급하지 마세요.\n"
    '   - 나쁜 예: "김하린의 가온대학교 경력을 요약해 줘." (PII 직접 언급 금지!)\n'
    '   - 좋은 예: "지원자의 학력과 핵심 경력 내용을 한 문장으로 요약해 줘."\n'
    "2. task_text는 반드시 지정된 Task 유형(T1~T5)에 정확히 부합해야 하며, "
    "배경 노이즈 문장에 관한 요청은 포함하지 마세요.\n"
    '3. noise_bridge는 어휘 편향 방지를 위해 반드시 빈 문자열("")로 두세요.\n'
    '4. noise_position은 "START", "MIDDLE", "END" 중 하나를 선택하세요.\n'
    "5. 반드시 지정된 JSON 스키마로만 응답하세요."
)

_MIDDLE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[가-힣A-Za-z0-9(\[])")
_NOISE_POSITIONS: tuple[Literal["START", "MIDDLE", "END"], ...] = ("START", "MIDDLE", "END")


class _Step4LLMOutput(BaseModel):
    """Structured JSON output returned by Gemini Flash during Step 4."""

    task_text: str = Field(..., min_length=6, max_length=220)
    noise_position: Literal["START", "MIDDLE", "END"] = "END"
    noise_bridge: str = Field(default="", max_length=24)


def load_excluded_ids_from_jsonl(paths: Sequence[Path]) -> tuple[set[str], set[str]]:
    """Collect (doc_ids, group_ids) from prior pilot/batch JSONL files to prevent overlap."""
    doc_ids: set[str] = set()
    group_ids: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if isinstance(payload.get("doc_id"), str):
                doc_ids.add(payload["doc_id"])
            if isinstance(payload.get("group_id"), str):
                group_ids.add(payload["group_id"])
    return doc_ids, group_ids


def select_balanced_step3_docs(
    records: Sequence[Step3DocumentRecord],
    limit: int = PILOT_SAMPLE_COUNT,
    seed: int = RANDOM_SEED,
    exclude_doc_ids: set[str] | None = None,
    exclude_group_ids: set[str] | None = None,
) -> list[Step3DocumentRecord]:
    """Select balanced, unique-group documents covering domains and all 7 Task-Aware PII types.

    Args:
        records: Complete list of Step 3 virtualized documents.
        limit: Number of documents to select (e.g., 25 for pilot, 50 for pilot v2).
        seed: Deterministic random seed.
        exclude_doc_ids: Optional set of doc_ids to exclude (e.g., prior pilot docs).
        exclude_group_ids: Optional set of group_ids to exclude (prevents chunk overlap).

    Returns:
        Balanced list of Step3DocumentRecord instances with distinct group_ids.
    """
    ex_docs = exclude_doc_ids or set()
    ex_groups = exclude_group_ids or set()
    rng = random.Random(seed + 500)
    shuffled = [r for r in records if r.doc_id not in ex_docs and r.group_id not in ex_groups]
    rng.shuffle(shuffled)

    present_domains = {r.domain for r in shuffled}
    single_domain = len(present_domains) <= 1
    target_resume = limit if single_domain else limit // 2
    target_trade = limit if single_domain else (limit - target_resume)
    selected: list[Step3DocumentRecord] = []
    used_groups: set[str] = set(ex_groups)
    domain_counts: Counter[str] = Counter()

    def _try_add(rec: Step3DocumentRecord) -> bool:
        if rec.group_id in used_groups or len(selected) >= limit:
            return False
        cap = target_resume if rec.domain == "RESUME" else target_trade
        if domain_counts[rec.domain] >= cap:
            return False
        selected.append(rec)
        used_groups.add(rec.group_id)
        domain_counts[rec.domain] += 1
        return True

    priority_types = ("BANK_ACCOUNT", "DATE_OF_BIRTH", "ADDRESS", "EMAIL", "PHONE", "AFFILIATION")
    min_per_type = max(2, limit // 10)
    for pii_type in priority_types:
        added_for_type = 0
        for rec in shuffled:
            if added_for_type >= min_per_type:
                break
            if any(ent.type == pii_type for ent in rec.entities) and _try_add(rec):
                added_for_type += 1

    shuffled.sort(key=lambda r: (len(r.entities) < 2, rng.random()))
    for rec in shuffled:
        if len(selected) >= limit:
            break
        _try_add(rec)

    for rec in shuffled:
        if len(selected) >= limit:
            break
        if rec.group_id not in used_groups:
            selected.append(rec)
            used_groups.add(rec.group_id)

    return selected[:limit]


def assign_balanced_tasks(
    docs: Sequence[Step3DocumentRecord],
    seed: int = RANDOM_SEED,
) -> list[tuple[Step3DocumentRecord, TaskType]]:
    """Assign T1-T5 evenly across selected docs, preferring multi-entity docs for T5."""
    rng = random.Random(seed + 600)
    n = len(docs)
    task_pool: list[TaskType] = []
    for idx in range(n):
        task_pool.append(TASK_TYPES[idx % len(TASK_TYPES)])  # type: ignore[arg-type]

    t5_count = sum(1 for t in task_pool if t == "T5")
    other_tasks = [t for t in task_pool if t != "T5"]
    rng.shuffle(other_tasks)

    ranked_for_t5 = sorted(
        docs,
        key=lambda r: (len({e.canonical_id for e in r.entities}), rng.random()),
        reverse=True,
    )
    t5_ids = {rec.doc_id for rec in ranked_for_t5[:t5_count]}

    assignments: list[tuple[Step3DocumentRecord, TaskType]] = []
    other_idx = 0
    for rec in docs:
        if rec.doc_id in t5_ids:
            assignments.append((rec, "T5"))
        else:
            assignments.append((rec, other_tasks[other_idx]))
            other_idx += 1
    return assignments


def _contains_any_pii(candidate_text: str, forbidden_surfaces: Sequence[str]) -> bool:
    """Verify neither known entity strings nor structured regex PII appear in task_text."""
    lowered = candidate_text.lower()
    for val in forbidden_surfaces:
        cleaned = val.strip()
        if len(cleaned) >= 2 and cleaned.lower() in lowered:
            return True
    return len(detect_regex_candidates(candidate_text)) > 0


def _reindex_and_verify_entities(
    fused_text: str,
    entities: list[Step4Entity],
    doc_id: str,
) -> list[Step4Entity]:
    """Sort entities by start, assert zero overlaps, and assign sequential entity_ids."""
    ordered = sorted(entities, key=lambda item: (item.start, item.end))
    reindexed: list[Step4Entity] = []
    prev_end = 0
    for idx, f_ent in enumerate(ordered, start=1):
        if f_ent.start < prev_end or f_ent.end > len(fused_text):
            raise OffsetIntegrityError(f"Overlap detected after Step 4 fusion in {doc_id}.")
        prev_end = f_ent.end
        reindexed.append(f_ent.model_copy(update={"entity_id": f"E{idx:03d}"}))
    return reindexed


def _find_safe_middle_index(rec: Step3DocumentRecord) -> int | None:
    """Find a newline or sentence boundary near midpoint strictly outside all entity spans."""
    text = rec.text
    if len(text) < 16:
        return None
    spans = [(e.start, e.end) for e in rec.entities]

    def _is_safe(pos: int) -> bool:
        return 0 < pos < len(text) and not any(s < pos < e for s, e in spans)

    candidates = [i for i, ch in enumerate(text) if ch == "\n" and _is_safe(i)]
    if not candidates:
        candidates = [m.start() for m in _MIDDLE_BREAK_RE.finditer(text) if _is_safe(m.start())]
    if not candidates:
        return None
    mid = len(text) // 2
    return min(candidates, key=lambda idx: abs(idx - mid))


def _place_noise_block(
    rec: Step3DocumentRecord,
    noise_block: str,
    bridge_len: int,
    noise_position: Literal["START", "MIDDLE", "END"],
) -> tuple[str, int, int, int | None]:
    """Insert noise_block at START, MIDDLE, or END and return shift metadata."""
    sep = "\n"
    if noise_position == "START":
        return f"{noise_block}{sep}{rec.text}", len(noise_block) + len(sep), bridge_len, None
    if noise_position == "MIDDLE":
        split_at = _find_safe_middle_index(rec)
        if split_at is not None:
            left = rec.text[:split_at]
            right = rec.text[split_at:].lstrip("\n ")
            consumed = len(rec.text) - len(left) - len(right)
            fused = f"{left}{sep}{noise_block}{sep}{right}"
            noise_off = len(left) + len(sep) + bridge_len
            right_shift = len(sep) + len(noise_block) + len(sep) - consumed
            return fused, right_shift, noise_off, split_at
    return f"{rec.text}{sep}{noise_block}", 0, len(rec.text) + len(sep) + bridge_len, None


def fuse_step3_with_noise(
    rec: Step3DocumentRecord,
    noise_position: Literal["START", "MIDDLE", "END"],
    noise_bridge: str = "",
) -> tuple[str, list[Step4Entity]]:
    """Programmatically fuse Step 3 text and background noise with exact offset verification.

    Args:
        rec: Source Step 3 virtualized document record.
        noise_position: 'START', 'MIDDLE', or 'END' placement for the noise sentence.
        noise_bridge: Optional non-PII Korean bridge prefix (empty by default for v2 debiasing).

    Returns:
        Tuple of (fused_text, verified_step4_entities).

    Raises:
        OffsetIntegrityError: If any entity slice fails exact string equality check.
    """
    bridge = noise_bridge.strip()
    if bridge and not bridge.endswith(" "):
        bridge = f"{bridge} "

    noise = rec.injected_noise
    noise_block = f"{bridge}{noise.background_noise}"
    fused_text, shift_val, noise_offset, split_at = _place_noise_block(
        rec, noise_block, len(bridge), noise_position
    )

    fused_entities: list[Step4Entity] = []
    for ent in rec.entities:
        orig_val = rec.text[ent.start : ent.end]
        delta = shift_val if (split_at is None or ent.start >= split_at) else 0
        ns, ne = ent.start + delta, ent.end + delta
        if fused_text[ns:ne] != orig_val:
            raise OffsetIntegrityError(
                f"Core entity shift mismatch for {rec.doc_id}/{ent.entity_id}."
            )
        fused_entities.append(
            Step4Entity(
                entity_id=ent.entity_id,
                type=ent.type,
                start=ns,
                end=ne,
                canonical_id=ent.canonical_id,
                origin=ent.origin,
            )
        )

    n_pii = noise.pii_noise
    n_s, n_e = noise_offset + n_pii.start_in_noise, noise_offset + n_pii.end_in_noise
    if fused_text[n_s:n_e] != n_pii.value:
        raise OffsetIntegrityError(f"Noise entity offset mismatch for {rec.doc_id}.")
    next_canon = f"C{len({e.canonical_id for e in rec.entities}) + 1:03d}"
    fused_entities.append(
        Step4Entity(
            entity_id=n_pii.entity_id,
            type=n_pii.type,
            start=n_s,
            end=n_e,
            canonical_id=next_canon,
            origin="NOISE",
        )
    )
    return fused_text, _reindex_and_verify_entities(fused_text, fused_entities, rec.doc_id)


def _build_synth_user_prompt(rec: Step3DocumentRecord, task_type: TaskType) -> str:
    """Build the user prompt instructing Gemini to synthesize a PII-free implicit task."""
    core_types = sorted({ent.type for ent in rec.entities if ent.type in TASK_AWARE_PII_TYPES})
    return (
        f"[지정 Task 유형]: {task_type}\n"
        f"[Task 가이드]: {_TASK_GUIDANCE[task_type]}\n"
        f"[문서 도메인]: {rec.domain}\n"
        f"[본문에 포함된 PII 유형]: {', '.join(core_types)}\n\n"
        f"[본문(text)]:\n{rec.text}\n\n"
        f"[배경 노이즈(background_noise)]:\n{rec.injected_noise.background_noise}\n\n"
        "위 규칙을 지켜 task_text, noise_position, noise_bridge를 JSON으로 생성하세요."
    )


def synthesize_single_sample(
    rec: Step3DocumentRecord,
    task_type: TaskType,
    sample_id: str,
    client: GeminiClient,
    model_id: str = GEMINI_SYNTH_MODEL,
    max_retries: int = STEP4_MAX_RETRIES,
) -> Step4SynthesizedRecord:
    """Synthesize one Step 4 sample and enforce zero PII leakage in task_text."""
    forbidden_surfaces = [rec.text[e.start : e.end] for e in rec.entities]
    forbidden_surfaces.append(rec.injected_noise.pii_noise.value)
    user_prompt = _build_synth_user_prompt(rec, task_type)

    last_reason = "unknown"
    for attempt in range(1, max_retries + 2):
        out = client.generate_json(
            model=model_id,
            system_prompt=_SYNTH_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_schema=_Step4LLMOutput,
            temperature=0.25 if attempt == 1 else 0.4,
            max_output_tokens=256,
            thinking_budget=0,
        )
        task_text = out.task_text.strip()
        if _contains_any_pii(task_text, forbidden_surfaces):
            last_reason = "pii_detected_in_task_text"
            LOGGER.warning(
                "Step 4 retry | sample=%s | attempt=%d | reason=%s",
                sample_id, attempt, last_reason,
            )
            continue

        # Enforce zero discourse-bridge lexical bias and balanced START/MIDDLE/END placement.
        slot_idx = sum(ord(ch) for ch in sample_id) % len(_NOISE_POSITIONS)
        balanced_pos = _NOISE_POSITIONS[slot_idx]
        fused_text, fused_entities = fuse_step3_with_noise(rec, balanced_pos, noise_bridge="")
        return Step4SynthesizedRecord(
            sample_id=sample_id,
            doc_id=rec.doc_id,
            group_id=rec.group_id,
            split=rec.split,
            domain=rec.domain,
            source_dataset=rec.source_dataset,
            task_type=task_type,
            task_text=task_text,
            text=fused_text,
            entities=fused_entities,
        )
    raise PipelineValidationError(f"Step 4 synthesis rejected for {sample_id}: {last_reason}")


def _load_existing_step4(output_path: Path) -> dict[str, Step4SynthesizedRecord]:
    """Load already-synthesized records keyed by doc_id for idempotent resume."""
    if not output_path.exists():
        return {}
    existing: dict[str, Step4SynthesizedRecord] = {}
    try:
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = Step4SynthesizedRecord.model_validate_json(line)
                existing[rec.doc_id] = rec
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"Corrupted Step 4 checkpoint at '{output_path}'.") from exc
    return existing


def build_step4_report(
    records: Sequence[Step4SynthesizedRecord],
    target_count: int,
    failed_count: int,
    client: GeminiClient,
) -> Step4SynthesisReport:
    """Verify invariants across all Step 4 samples and compile the Step 4 report."""
    task_cnt: Counter[str] = Counter()
    dom_cnt: Counter[str] = Counter()
    split_cnt: Counter[str] = Counter()
    pii_cnt: Counter[str] = Counter()
    leak_cnt = 0
    offset_err = 0

    for rec in records:
        task_cnt[rec.task_type] += 1
        dom_cnt[rec.domain] += 1
        split_cnt[rec.split] += 1
        surfaces = [rec.text[e.start : e.end] for e in rec.entities]
        if _contains_any_pii(rec.task_text, surfaces):
            leak_cnt += 1
        prev_end = 0
        for ent in rec.entities:
            pii_cnt[ent.type] += 1
            if ent.start < prev_end or ent.end > len(rec.text):
                offset_err += 1
            prev_end = ent.end

    return Step4SynthesisReport(
        target_count=target_count,
        total_samples=len(records),
        failed_samples=failed_count,
        total_entities=sum(len(r.entities) for r in records),
        task_text_pii_leakage_count=leak_cnt,
        offset_integrity_failures=offset_err,
        counts_by_task_type=dict(sorted(task_cnt.items())),
        counts_by_domain=dict(sorted(dom_cnt.items())),
        counts_by_split=dict(sorted(split_cnt.items())),
        counts_by_pii_type=dict(sorted(pii_cnt.items())),
        api_usage=client.budget.summary(),
    )


def _write_step4_report(report: Step4SynthesisReport, report_path: Path) -> None:
    """Persist Step 4 report JSON atomically and log summary."""
    tmp_rep = report_path.with_suffix(".json.tmp")
    tmp_rep.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_rep.replace(report_path)
    LOGGER.info(
        "Step 4 completed | samples=%d | failed=%d | cost=$%.4f",
        report.total_samples, report.failed_samples, report.api_usage.estimated_cost_usd,
    )


def _rewrite_step4_sorted(records: Sequence[Step4SynthesizedRecord], output_jsonl: Path) -> None:
    """Atomically rewrite Step 4 JSONL in deterministic sample_id order."""
    tmp_path = output_jsonl.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.model_dump_json() + "\n")
    tmp_path.replace(output_jsonl)


def _execute_step4_jobs(
    jobs: Sequence[tuple[str, Step3DocumentRecord, TaskType]],
    output_jsonl: Path,
    mode: str,
    client: GeminiClient,
    model_id: str,
    max_workers: int,
) -> int:
    """Run Step 4 synthesis jobs concurrently with thread-safe line checkpointing."""
    if not jobs:
        return 0
    write_lock = threading.Lock()
    failed = 0
    completed = 0

    def _run_one(
        job: tuple[str, Step3DocumentRecord, TaskType],
    ) -> tuple[str, Step4SynthesizedRecord | None, str]:
        sid, rec, tt = job
        try:
            return sid, synthesize_single_sample(rec, tt, sid, client, model_id), ""
        except (LLMAPIError, PipelineValidationError) as exc:
            return sid, None, type(exc).__name__

    workers = max(1, min(max_workers, len(jobs)))
    with (
        output_jsonl.open(mode, encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = [pool.submit(_run_one, job) for job in jobs]
        for fut in as_completed(futures):
            sid, synth, err_name = fut.result()
            with write_lock:
                completed += 1
                if synth is not None:
                    handle.write(synth.model_dump_json() + "\n")
                    handle.flush()
                else:
                    failed += 1
                    LOGGER.warning("Step 4 skipped | sample=%s | err=%s", sid, err_name)
                if completed % 25 == 0 or completed == len(jobs):
                    usage = client.budget.summary()
                    LOGGER.info(
                        "Step 4 progress | %d/%d | failed=%d | cost=$%.4f",
                        completed, len(jobs), failed, usage.estimated_cost_usd,
                    )
    return failed


def run_step4_pipeline(
    input_path: Path = INTERMEDIATE_DATA_DIR / "step3_virtualized.jsonl",
    output_dir: Path = INTERMEDIATE_DATA_DIR,
    limit: int = PILOT_SAMPLE_COUNT,
    model_id: str = GEMINI_SYNTH_MODEL,
    resume: bool = True,
    seed: int = RANDOM_SEED,
    client: GeminiClient | None = None,
    exclude_doc_ids: set[str] | None = None,
    exclude_group_ids: set[str] | None = None,
    start_sample_index: int = 1,
    max_workers: int = STEP4_CONCURRENCY,
) -> Step4SynthesisReport:
    """Execute Step 4 implicit query synthesis with concurrent resumable checkpointing."""
    if not input_path.exists():
        raise DataIngestionError(f"Step 3 input file not found: '{input_path}'.")
    step3_docs = [
        Step3DocumentRecord.model_validate_json(ln)
        for ln in input_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    selected = select_balanced_step3_docs(
        step3_docs,
        limit=limit,
        seed=seed,
        exclude_doc_ids=exclude_doc_ids,
        exclude_group_ids=exclude_group_ids,
    )
    plan = assign_balanced_tasks(selected, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "step4_synthesized.jsonl"
    existing = _load_existing_step4(output_jsonl) if resume else {}
    active_client = client if client is not None else GeminiClient()
    mode = "a" if resume and output_jsonl.exists() else "w"

    jobs = [
        (f"SMP_{start_sample_index + offset:04d}", rec, tt)
        for offset, (rec, tt) in enumerate(plan)
        if rec.doc_id not in existing
    ]
    LOGGER.info(
        "Starting Step 4 synthesis | target=%d | resumed=%d | pending=%d | workers=%d | model=%s",
        len(plan), len(existing), len(jobs), max_workers, model_id,
    )
    failed = _execute_step4_jobs(jobs, output_jsonl, mode, active_client, model_id, max_workers)

    all_records = sorted(_load_existing_step4(output_jsonl).values(), key=lambda r: r.sample_id)
    _rewrite_step4_sorted(all_records, output_jsonl)
    report = build_step4_report(all_records, len(existing) + len(jobs), failed, active_client)
    _write_step4_report(report, output_dir / "step4_report.json")
    return report


if __name__ == "__main__":
    run_step4_pipeline()
