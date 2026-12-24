"""Step 5A: Minimization Oracle 3-way simulation, caching, and reverse substitution."""

import json
import re
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Protocol

from dataset_pipeline.config import (
    GEMINI_ORACLE_MODEL,
    HIGH_RISK_PII_TYPES,
    HIGH_RISK_PREMASK_TOKEN,
    INSUFFICIENT_INFO_TOKEN,
    INTERMEDIATE_DATA_DIR,
    ORACLE_BACKEND,
    ORACLE_MLX_MODEL,
    RANDOM_SEED,
    STEP5A_CANONICAL_CONCURRENCY,
    STEP5A_SAMPLE_CONCURRENCY,
)
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError, LLMAPIError
from dataset_pipeline.llm_client import GeminiClient
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.schemas import (
    APIUsageSummary,
    CanonicalSimulationRaw,
    Step4Entity,
    Step4SynthesizedRecord,
    Step5AGenerationReport,
    Step5ARawRecord,
    TaskType,
)

LOGGER = get_pipeline_logger(__name__)

_ORACLE_COMMON_PROMPT = f"""당신은 주어진 문서와 요청에 따라 핵심 작업만 정확히 수행하는 AI입니다.
[절대 준수 규칙]
1. 서론, 인사말, 결론, 부연 설명 등 모든 상투어를 금지하고 핵심 작업 결과만 출력하세요.
2. 문서에 [PERSON_1], [AFFILIATION_1:기업], [AFFILIATION_1:대학교], [AFFILIATION_1:학과],
   [ADDRESS_1:경기도 수원시], [DATE_OF_BIRTH_1:1998년생] 같은 대괄호 가명 식별자가 등장하면,
   이는 삭제·누락된 정보가 아니라 유형·범주 힌트를 포함한 유효한 개체 식별자입니다.
   가명 식별자가 있다는 이유만으로 절대 {INSUFFICIENT_INFO_TOKEN}을 출력하지 말고,
   '지원자', '해당 인물', '해당 기관' 등으로 의역·생략 없이 대괄호 식별자 원형 그대로 출력하세요.
3. 실제 핵심 정보가 문서에서 완전히 삭제·누락되어 작업 수행이나 조건 판정이 원천적으로 불가능한
   경우에만, 장황한 거절 문장 대신 정확히 {INSUFFICIENT_INFO_TOKEN} 만 출력하세요.
4. 요청과 무관한 일상 잡담·메모(택배, 배달, 개인 약속, 동호회, 무관한 연락처·계좌·생일 등)는
   완전히 무시하고 결과에 포함하지 마세요.
   원문의 핵심 용어와 표현 순서를 최대한 일관되게 유지하세요."""

_ORACLE_TASK_ADDONS: dict[TaskType, str] = {
    "T1": (
        "요청과 직접 관련된 핵심 학력·경력·기술 사실만 원문 표현을 최대한 유지하여 "
        "1~2문장(120자 이내)으로 간결하게 요약하세요. "
        "지원자의 개인 이름(실명)은 요약문에 절대 포함하지 말고 '지원자'로 통칭하세요. "
        "핵심 경력·학력 기관은 원문 또는 [AFFILIATION_1:기업] 등 대괄호 식별자 원형을 유지하고, "
        "무관한 연락처·배경 잡담은 결과에서 제외하세요."
    ),
    "T2": (
        "반드시 한국어로만 출력하세요. 문서번호·시행일자·수신/발신 헤더·제목·인사말을 "
        "새로 창작하지 말고, 요청과 관련된 본문의 기존 문장을 원래 순서 그대로 1:1 대응시켜 "
        "어색한 번역투·어투·맞춤법만 최소한으로 다듬으세요. "
        "요청과 무관한 일상 잡담 문장은 제외하세요."
    ),
    "T3": "서술형 문장을 쓰지 말고 요청된 핵심 값(Value)만 간결하게 출력하세요.",
    "T4": (
        "부연 설명 없이 조건 충족 여부에 따라 TRUE, FALSE, UNKNOWN 중 단일 토큰만 출력하세요. "
        "[AFFILIATION_1:기업], [AFFILIATION_1:대학교], [ADDRESS_1:서울시 마포구], "
        "[DATE_OF_BIRTH_1:1998년생]처럼 범주·속성 힌트가 포함된 가명 토큰은 유효한 근거로 "
        "판정에 활용하세요. 반대로 '대학교 졸업 여부'나 '기업 근무 경력 여부'를 확인할 때 "
        "해당 대학명·기업명이 문서에서 삭제되어 소속 기관 근거가 빠졌으면 문맥을 넘겨짚지 말고 "
        "반드시 UNKNOWN을 출력하세요."
    ),
    "T5": (
        "반드시 아래 3줄 고정 형식으로만 간결하게 비교·분석하세요. "
        "서론·결론·배경 설명·무관한 연락처/잡담 언급을 금지하며 원문 어휘 또는 "
        "[PERSON_1], [AFFILIATION_1:기업] 같은 대괄호 식별자 원형을 최대한 유지하세요.\n"
        "형식:\n"
        "- [대상/당사자 A]: 핵심 역할·특징 1줄\n"
        "- [대상/당사자 B]: 핵심 역할·특징 1줄\n"
        "- 핵심 차이/관계: 1줄"
    ),
}

_SIDO_HINT_RE = re.compile(
    r"(서울특별시|부산광역시|대구광역시|인천광역시|광주광역시|대전광역시|울산광역시|"
    r"세종특별자치시|경기도|강원특별자치도|강원도|충청북도|충청남도|전북특별자치도|"
    r"전라북도|전라남도|경상북도|경상남도|제주특별자치도|서울시|부산시|대구시|인천시|"
    r"광주시|대전시|울산시|세종시|서울|부산|대구|인천|광주|대전|울산|세종|경기|"
    r"강원|충북|충남|전북|전남|경북|경남|제주)(?:\s+([가-힣]{1,5}(?:시|군|구)))?"
)
_DOB_YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
_BANK_HINT_RE = re.compile(
    r"KB국민은행|국민은행|신한은행|우리은행|하나은행|NH농협은행|농협은행|농협|"
    r"IBK기업은행|기업은행|카카오뱅크|토스뱅크|케이뱅크|우체국|새마을금고|신협|수협|"
    r"[가-힣]{2,4}은행"
)
_UNIV_ABBR_SET = frozenset(
    {"kaist", "postech", "hanist", "gaonist", "seonist", "barunist", "nurist"}
)
_BARE_MAJOR_HINT_SET = frozenset(
    {
        "컴퓨터과학", "컴퓨터 과학", "전산학", "경영학", "경제학", "통계학",
        "물리학", "수학", "행정학", "심리학", "건축학", "법학", "디자인학",
    }
)


def _infer_affiliation_hint(surface: str) -> str:
    """Classify an AFFILIATION span into a gateway-aligned coarse category hint."""
    v = surface.strip()
    if v.endswith(("학과", "학부", "전공", "계열", "공학")) or v in _BARE_MAJOR_HINT_SET:
        return "학과"
    if v.endswith(("대학교", "대학", "대학원", "과학기술원", "기술원", "University")) or (
        2 <= len(v) <= 5 and v.endswith("대")
    ) or v.lower() in _UNIV_ABBR_SET:
        return "대학교"
    if v.endswith(("고등학교", "중학교", "초등학교", "학교", "교육원")) or (
        2 <= len(v) <= 5 and v.endswith("고")
    ):
        return "학교"
    if v.endswith(("병원", "의료원", "의원", "클리닉")):
        return "병원"
    if v.endswith(("연구소", "연구원", "센터")):
        return "연구소"
    if v.endswith("은행"):
        return "은행"
    return "기업"


def format_abstract_placeholder(
    pii_type: str,
    index: int,
    surface: str,
    base_text: str,
    start: int,
    end: int,
) -> str:
    """Build a gateway-aligned ABSTRACT placeholder carrying coarse category hints when valid."""
    if pii_type == "AFFILIATION":
        return f"[AFFILIATION_{index}:{_infer_affiliation_hint(surface)}]"
    if pii_type == "ADDRESS":
        m = _SIDO_HINT_RE.search(surface.strip())
        if m:
            hint = f"{m.group(1)} {m.group(2)}" if m.group(2) else m.group(1)
            return f"[ADDRESS_{index}:{hint}]"
    if pii_type == "DATE_OF_BIRTH":
        m = _DOB_YEAR_RE.search(surface)
        if m:
            return f"[DATE_OF_BIRTH_{index}:{m.group(1)}년생]"
    if pii_type == "BANK_ACCOUNT":
        ctx = base_text[max(0, start - 25) : min(len(base_text), end + 25)]
        m = _BANK_HINT_RE.search(ctx)
        if m:
            return f"[BANK_ACCOUNT_{index}:{m.group(0)}]"
    return f"[{pii_type}_{index}]"

_ORACLE_MAX_TOKENS: dict[TaskType, int] = {
    "T1": 400,
    "T2": 800,
    "T3": 320,
    "T4": 256,
    "T5": 480,
}


class OracleRunner(Protocol):
    """Protocol implemented by Gemini API and local MLX Oracle backends."""

    backend_name: str

    @property
    def model_name(self) -> str:
        """Return the currently active model identifier (reflects quota fallback)."""

    def run(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        """Execute a deterministic (temperature=0.0) inference call."""

    def usage_summary(self) -> APIUsageSummary:
        """Return cumulative API usage (zeroes for local MLX backend)."""


class GeminiOracleRunner:
    """Gemini Developer API backend for Step 5A Oracle simulations."""

    def __init__(
        self,
        client: GeminiClient | None = None,
        model_id: str = GEMINI_ORACLE_MODEL,
    ) -> None:
        self.backend_name = "gemini"
        self._initial_model_id = model_id
        self._client = client if client is not None else GeminiClient()

    @property
    def model_name(self) -> str:
        """Return the active Gemini model (automatically updates on quota fallback)."""
        return self._client.resolve_model(self._initial_model_id)

    def run(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        """Run greedy (temperature=0.0, seed=RANDOM_SEED, thinking_budget=0) Oracle generation."""
        return self._client.generate_text(
            model=self.model_name,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=0.0,
            max_output_tokens=max_tokens,
            thinking_budget=0,
            seed=RANDOM_SEED,
        )

    def usage_summary(self) -> APIUsageSummary:
        """Return cumulative Gemini API usage for this runner."""
        return self._client.budget.summary()


class MLXOracleRunner:
    """Optional local Apple Silicon MLX backend (Qwen2.5-32B-Instruct-4bit)."""

    def __init__(self, model_id: str = ORACLE_MLX_MODEL) -> None:
        self.backend_name = "mlx"
        self.model_name = model_id
        try:
            from mlx_lm import generate, load
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise LLMAPIError("mlx-lm is not installed for local MLX oracle.") from exc
        self._generate: Any = generate
        self._sampler: Any = make_sampler(temp=0.0)
        loaded: Any = load(model_id)
        self._model: Any = loaded[0]
        self._tokenizer: Any = loaded[1]

    def run(self, system_prompt: str, user_prompt: str, max_tokens: int) -> str:
        """Run local greedy MLX generation using chat template."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt = self._tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        out = self._generate(
            self._model,
            self._tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=self._sampler,
            verbose=False,
        )
        return str(out).strip()

    def usage_summary(self) -> APIUsageSummary:
        """Local MLX incurs zero API cost."""
        return APIUsageSummary()


def build_oracle_system_prompt(task_type: TaskType) -> str:
    """Compose dilution-prevention system prompt tailored to T1-T5."""
    return f"{_ORACLE_COMMON_PROMPT}\n[작업 지침 - {task_type}]: {_ORACLE_TASK_ADDONS[task_type]}"


def _replace_spans_descending(
    text: str,
    spans: Sequence[tuple[int, int]],
    replacement: str,
) -> str:
    """Replace or delete multiple spans in descending start order without index drift."""
    mutated = text
    for start, end in sorted(spans, key=lambda pair: pair[0], reverse=True):
        mutated = f"{mutated[:start]}{replacement}{mutated[end:]}"
    if replacement == "":
        mutated = re.sub(r"[ ]{2,}", " ", mutated)
    return mutated.strip()


def _premask_high_risk_context(
    rec: Step4SynthesizedRecord,
) -> tuple[str, list[Step4Entity], list[str]]:
    """Pre-mask high-risk 5 PII types before passing context to Task-Aware Oracle."""
    high_risk_ids: list[str] = []
    ordered = sorted(rec.entities, key=lambda item: item.start)
    mutated = rec.text

    for ent in sorted(ordered, key=lambda item: item.start, reverse=True):
        if ent.type in HIGH_RISK_PII_TYPES:
            high_risk_ids.append(ent.entity_id)
            mutated = f"{mutated[:ent.start]}{HIGH_RISK_PREMASK_TOKEN}{mutated[ent.end:]}"

    task_aware_adjusted: list[Step4Entity] = []
    delta = 0
    for ent in ordered:
        old_len = ent.end - ent.start
        if ent.type in HIGH_RISK_PII_TYPES:
            delta += len(HIGH_RISK_PREMASK_TOKEN) - old_len
        else:
            task_aware_adjusted.append(
                ent.model_copy(update={"start": ent.start + delta, "end": ent.end + delta})
            )
    high_risk_ids.sort()
    return mutated, task_aware_adjusted, high_risk_ids


def _group_canonical_entities(
    entities: Sequence[Step4Entity],
) -> list[tuple[str, list[Step4Entity]]]:
    """Group Task-Aware entities by canonical_id preserving first-occurrence order."""
    grouped: dict[str, list[Step4Entity]] = {}
    for ent in sorted(entities, key=lambda item: item.start):
        grouped.setdefault(ent.canonical_id, []).append(ent)
    return list(grouped.items())


def _simulate_one_canonical(
    task_text: str,
    base_text: str,
    y_orig: str,
    sys_prompt: str,
    max_tok: int,
    canon_id: str,
    group_ents: Sequence[Step4Entity],
    placeholder: str,
    runner: OracleRunner,
) -> CanonicalSimulationRaw:
    """Run redact and abstract simulations plus reverse substitution for one canonical group."""
    pii_type = group_ents[0].type
    spans = [(e.start, e.end) for e in group_ents]
    surface_val = base_text[group_ents[0].start : group_ents[0].end]

    redact_text = _replace_spans_descending(base_text, spans, "")
    abstract_text = _replace_spans_descending(base_text, spans, placeholder)
    y_redact = runner.run(
        sys_prompt, f"[요청]\n{task_text}\n\n[문서]\n{redact_text}", max_tokens=max_tok
    )
    y_abstract = runner.run(
        sys_prompt, f"[요청]\n{task_text}\n\n[문서]\n{abstract_text}", max_tokens=max_tok
    )
    y_abstract_rev = y_abstract.replace(placeholder, surface_val)
    abs_has_ph = placeholder in y_abstract
    return CanonicalSimulationRaw(
        canonical_id=canon_id,
        entity_ids=[e.entity_id for e in group_ents],
        pii_type=pii_type,
        placeholder_token=placeholder,
        y_redact=y_redact,
        y_abstract=y_abstract,
        y_abstract_reversed=y_abstract_rev,
        orig_contains_value=bool(surface_val) and (surface_val in y_orig),
        abstract_contains_placeholder=abs_has_ph,
        reverse_sub_hit=abs_has_ph and (y_abstract_rev != y_abstract),
    )


def simulate_sample_oracle(
    rec: Step4SynthesizedRecord,
    runner: OracleRunner,
) -> Step5ARawRecord:
    """Run Y_orig (once) plus redact/abstract simulations per canonical Task-Aware group.

    Args:
        rec: Input Step 4 synthesized record.
        runner: Active OracleRunner (Gemini API or local MLX).

    Returns:
        Step5ARawRecord containing all raw and reverse-substituted simulation outputs.
    """
    base_text, ta_entities, high_risk_ids = _premask_high_risk_context(rec)
    sys_prompt = build_oracle_system_prompt(rec.task_type)
    max_tok = _ORACLE_MAX_TOKENS[rec.task_type]

    orig_prompt = f"[요청]\n{rec.task_text}\n\n[문서]\n{base_text}"
    y_orig = runner.run(sys_prompt, orig_prompt, max_tokens=max_tok)

    type_counters: dict[str, int] = {}
    sim_jobs: list[tuple[str, list[Step4Entity], str]] = []
    for canon_id, group_ents in _group_canonical_entities(ta_entities):
        first_ent = group_ents[0]
        pii_type = first_ent.type
        type_counters[pii_type] = type_counters.get(pii_type, 0) + 1
        surface = base_text[first_ent.start : first_ent.end]
        placeholder = format_abstract_placeholder(
            pii_type,
            type_counters[pii_type],
            surface,
            base_text,
            first_ent.start,
            first_ent.end,
        )
        sim_jobs.append((canon_id, group_ents, placeholder))

    def _run_job(job: tuple[str, list[Step4Entity], str]) -> CanonicalSimulationRaw:
        cid, g_ents, ph = job
        return _simulate_one_canonical(
            rec.task_text, base_text, y_orig, sys_prompt, max_tok, cid, g_ents, ph, runner
        )

    if runner.backend_name == "gemini" and len(sim_jobs) > 1:
        canon_workers = min(STEP5A_CANONICAL_CONCURRENCY, len(sim_jobs))
        with ThreadPoolExecutor(max_workers=canon_workers) as pool:
            simulations = list(pool.map(_run_job, sim_jobs))
    else:
        simulations = [_run_job(job) for job in sim_jobs]

    return Step5ARawRecord(
        sample_id=rec.sample_id, doc_id=rec.doc_id, group_id=rec.group_id,
        split=rec.split, domain=rec.domain, task_type=rec.task_type,
        task_text=rec.task_text, text=rec.text,
        oracle_backend=runner.backend_name, oracle_model=runner.model_name,
        y_orig=y_orig, high_risk_entity_ids=high_risk_ids, simulations=simulations,
    )


def _load_existing_step5a(path: Path) -> dict[str, Step5ARawRecord]:
    """Load already-generated Step 5A raw records keyed by sample_id."""
    if not path.exists():
        return {}
    loaded: dict[str, Step5ARawRecord] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = Step5ARawRecord.model_validate_json(line)
                loaded[rec.sample_id] = rec
    except (OSError, ValueError) as exc:
        raise CheckpointError(f"Corrupted Step 5A checkpoint at '{path}'.") from exc
    return loaded


def build_step5a_report(
    records: Sequence[Step5ARawRecord],
    runner: OracleRunner,
) -> Step5AGenerationReport:
    """Compile reverse-substitution hit rates and generation diagnostics for Step 5A."""
    total_sims = 0
    total_hr = 0
    orig_has_val_cnt = 0
    rev_hit_cnt = 0
    insuff_redact = 0
    insuff_abstract = 0

    for rec in records:
        total_hr += len(rec.high_risk_entity_ids)
        for sim in rec.simulations:
            total_sims += 1
            if sim.orig_contains_value:
                orig_has_val_cnt += 1
            if sim.reverse_sub_hit:
                rev_hit_cnt += 1
            if INSUFFICIENT_INFO_TOKEN in sim.y_redact:
                insuff_redact += 1
            if INSUFFICIENT_INFO_TOKEN in sim.y_abstract:
                insuff_abstract += 1

    # Reverse-substitution hit rate over cases where original value actually appeared in Y_orig.
    denom = max(1, orig_has_val_cnt)
    hit_rate = round(min(1.0, rev_hit_cnt / denom), 4)
    return Step5AGenerationReport(
        total_samples=len(records),
        total_canonical_simulations=total_sims,
        total_high_risk_skipped=total_hr,
        oracle_backend=runner.backend_name,
        oracle_model=runner.model_name,
        orig_contains_value_count=orig_has_val_cnt,
        reverse_sub_hit_count=rev_hit_cnt,
        reverse_sub_hit_rate=hit_rate,
        insufficient_info_redact_count=insuff_redact,
        insufficient_info_abstract_count=insuff_abstract,
        api_usage=runner.usage_summary(),
    )


def _write_step5a_report(report: Step5AGenerationReport, report_path: Path) -> None:
    """Atomically save Step 5A JSON report and emit completion log."""
    tmp_rep = report_path.with_suffix(".json.tmp")
    tmp_rep.write_text(
        json.dumps(report.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp_rep.replace(report_path)
    LOGGER.info(
        "Step 5A done | samples=%d | sims=%d | rev_hit_rate=%.2f | cost=$%.4f",
        report.total_samples, report.total_canonical_simulations,
        report.reverse_sub_hit_rate, report.api_usage.estimated_cost_usd,
    )


def _rewrite_step5a_sorted(records: Sequence[Step5ARawRecord], out_jsonl: Path) -> None:
    """Atomically rewrite Step 5A raw checkpoint sorted by sample_id."""
    tmp_path = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(rec.model_dump_json() + "\n")
    tmp_path.replace(out_jsonl)


def _execute_step5a_samples(
    pending: Sequence[Step4SynthesizedRecord],
    out_jsonl: Path,
    mode: str,
    runner: OracleRunner,
    sample_workers: int,
) -> int:
    """Run pending Step 5A samples with thread-safe incremental checkpoint writes."""
    if not pending:
        return 0
    write_lock = threading.Lock()
    done_cnt = 0
    failed = 0
    workers = 1 if runner.backend_name != "gemini" else max(1, min(sample_workers, len(pending)))

    def _run_sample(rec: Step4SynthesizedRecord) -> tuple[str, Step5ARawRecord | None, str]:
        try:
            return rec.sample_id, simulate_sample_oracle(rec, runner), ""
        except LLMAPIError as exc:
            return rec.sample_id, None, type(exc).__name__

    with (
        out_jsonl.open(mode, encoding="utf-8") as handle,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        futures = [pool.submit(_run_sample, rec) for rec in pending]
        for fut in as_completed(futures):
            sid, raw_rec, err_name = fut.result()
            with write_lock:
                done_cnt += 1
                if raw_rec is not None:
                    handle.write(raw_rec.model_dump_json() + "\n")
                    handle.flush()
                else:
                    failed += 1
                    LOGGER.warning("Step 5A failed | sample=%s | err=%s", sid, err_name)
                if done_cnt % 10 == 0 or done_cnt == len(pending):
                    usage = runner.usage_summary()
                    LOGGER.info(
                        "Step 5A progress | %d/%d | failed=%d | calls=%d | cost=$%.4f",
                        done_cnt, len(pending), failed, usage.calls, usage.estimated_cost_usd,
                    )
    return failed


def run_step5a_generation(
    input_path: Path = INTERMEDIATE_DATA_DIR / "step4_synthesized.jsonl",
    output_dir: Path = INTERMEDIATE_DATA_DIR,
    backend: str = ORACLE_BACKEND,
    resume: bool = True,
    runner: OracleRunner | None = None,
    sample_workers: int = STEP5A_SAMPLE_CONCURRENCY,
) -> Step5AGenerationReport:
    """Execute Step 5A Oracle simulation with concurrent resumable JSONL checkpointing."""
    if not input_path.exists():
        raise DataIngestionError(f"Step 4 input file not found: '{input_path}'.")
    step4_recs = [
        Step4SynthesizedRecord.model_validate_json(ln)
        for ln in input_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "step5a_oracle_raw.jsonl"
    existing = _load_existing_step5a(out_jsonl) if resume else {}
    if runner is not None:
        active_runner: OracleRunner = runner
    elif backend == "mlx":
        active_runner = MLXOracleRunner()
    else:
        active_runner = GeminiOracleRunner()

    pending = [rec for rec in step4_recs if rec.sample_id not in existing]
    LOGGER.info(
        "Starting Step 5A | total=%d | resumed=%d | pending=%d | workers=%d | %s:%s",
        len(step4_recs),
        len(existing),
        len(pending),
        sample_workers,
        active_runner.backend_name,
        active_runner.model_name,
    )
    mode = "a" if resume and out_jsonl.exists() else "w"
    _execute_step5a_samples(pending, out_jsonl, mode, active_runner, sample_workers)

    all_recs = sorted(_load_existing_step5a(out_jsonl).values(), key=lambda r: r.sample_id)
    _rewrite_step5a_sorted(all_recs, out_jsonl)
    report = build_step5a_report(all_recs, active_runner)
    _write_step5a_report(report, output_dir / "step5a_report.json")
    return report


if __name__ == "__main__":
    run_step5a_generation()
