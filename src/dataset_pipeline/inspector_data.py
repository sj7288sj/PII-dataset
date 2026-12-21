"""Memory-efficient indexed reader for Step 1-6 JSONL datasets and reports."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dataset_pipeline.config import (
    DATA_DIR,
    FINAL_DATA_DIR,
    INTERMEDIATE_DATA_DIR,
    RAW_DATA_DIR,
    RESOURCES_DATA_DIR,
    REVIEW_QUEUE_DIR,
)
from dataset_pipeline.logging_utils import get_pipeline_logger

LOGGER = get_pipeline_logger(__name__)


@dataclass(frozen=True)
class StepArtifactSpec:
    """File paths and display metadata for a pipeline step artifact."""

    step_key: str
    stage_order: int
    title: str
    description: str
    jsonl_path: Path
    report_path: Path | None = None
    id_field: str = "doc_id"
    extra_jsonl_paths: tuple[Path, ...] = ()


@dataclass(frozen=True)
class IndexedRowMeta:
    """Lightweight in-memory metadata pointer into a JSONL file."""

    record_id: str
    doc_id: str
    group_id: str
    domain: str
    split: str
    source_dataset: str
    entity_count: int
    pii_types: tuple[str, ...]
    has_augmented: bool
    task_type: str
    actions: tuple[str, ...]
    validation_status: str
    byte_offset: int
    byte_length: int
    file_index: int = 0


_STEP_DEFINITIONS: tuple[tuple[str, int, str, str, str, str, str | None, str], ...] = (
    (
        "step1", 1, "Step 1 · 원천 수집·청킹",
        "HF 원천 문서 정제, 시맨틱 청킹 및 group_id 층화 8:1:1 분할",
        "raw", "raw_documents.jsonl", "step1_report.json", "doc_id",
    ),
    (
        "step2", 2, "Step 2 · NER+Regex 탐지",
        "KoPII RoBERTa(20→12종) + Regex + Span Resolver 및 canonical_id 부여",
        "intermediate", "step2_detected.jsonl", "step2_report.json", "doc_id",
    ),
    (
        "step3", 3, "Step 3 · 가상치환·노이즈",
        "Faker 역순 가상 치환, 희소 유형 보강 및 5,000건 배경 노이즈 결합",
        "intermediate", "step3_virtualized.jsonl", "step3_report.json", "doc_id",
    ),
    (
        "noise_pool", 3, "Resource · 배경 노이즈 풀",
        "오프라인 5,000건 일상 배경 노이즈 풀 (7종 Task-Aware 균형)",
        "resources", "background_noise_pool.jsonl", None, "noise_id",
    ),
    (
        "step4", 4, "Step 4 · 암묵적 질의 합성",
        "Gemini Flash 기반 T1~T5 암묵적 H2AI 질의 합성 (task_text PII 배제)",
        "intermediate", "step4_synthesized.jsonl", "step4_report.json", "sample_id",
    ),
    (
        "step5a", 5, "Step 5A · MLX/API 오라클 추론",
        "오라클 3종 시뮬레이션 원시 응답 및 역치환 체크포인트",
        "intermediate", "step5a_oracle_raw.jsonl", "step5a_report.json", "sample_id",
    ),
    (
        "step5b", 5, "Step 5B · 유사도 채점·라벨링",
        "KcELECTRA + kiwipiepy/korouge U 산출 및 REDACT/ABSTRACT/RETAIN 판정",
        "intermediate", "step5b_labeled.jsonl", "step5_report.json", "sample_id",
    ),
    (
        "step6_judged", 6, "Step 6 · Judge 전체 평가",
        "Gemini 3대 루브릭 CoT 평가 전체 결과 (PASS + EDGE_CASE)",
        "intermediate", "step6_judged.jsonl", None, "sample_id",
    ),
    (
        "step6_review", 6, "Step 6 · Edge Case 검수 큐",
        "Gemini Judge 단일 1~2점 또는 총합 ≤10점 인간 검수 대기 큐",
        "review_queue", "edge_cases.jsonl", None, "sample_id",
    ),
    (
        "step6_final", 6, "Step 6 · 최종 확정 데이터셋",
        "인간 검수·편향 보정 반영 최종 학습 데이터셋 (Train/Val/Test)",
        "final", "train.jsonl", "step6_report.json", "sample_id",
    ),
    (
        "step6_flattened", 6, "Step 6 · 학습용 전개(Flattened)",
        "klue/roberta-base 3-Class 파인튜닝용 엔티티 단위 전개 데이터",
        "final", "flattened_entities.jsonl", None, "sample_id",
    ),
)


def default_step_specs(base_data_dir: Path = DATA_DIR) -> tuple[StepArtifactSpec, ...]:
    """Build default Step 1 through Step 6 artifact specs relative to base_data_dir.

    Args:
        base_data_dir: Root data directory containing raw, intermediate, resources, etc.

    Returns:
        Ordered tuple of StepArtifactSpec definitions.
    """
    dirs = {
        "raw": base_data_dir / "raw" if base_data_dir != DATA_DIR else RAW_DATA_DIR,
        "resources": (
            base_data_dir / "resources" if base_data_dir != DATA_DIR else RESOURCES_DATA_DIR
        ),
        "intermediate": (
            base_data_dir / "intermediate" if base_data_dir != DATA_DIR else INTERMEDIATE_DATA_DIR
        ),
        "review_queue": (
            base_data_dir / "review_queue" if base_data_dir != DATA_DIR else REVIEW_QUEUE_DIR
        ),
        "final": base_data_dir / "final" if base_data_dir != DATA_DIR else FINAL_DATA_DIR,
    }
    return tuple(
        StepArtifactSpec(
            step_key=key,
            stage_order=order,
            title=title,
            description=desc,
            jsonl_path=dirs[folder] / jsonl_name,
            report_path=(dirs[folder] / report_name) if report_name else None,
            id_field=id_field,
            extra_jsonl_paths=(
                (dirs["final"] / "val.jsonl", dirs["final"] / "test.jsonl")
                if key == "step6_final"
                else ()
            ),
        )
        for key, order, title, desc, folder, jsonl_name, report_name, id_field in _STEP_DEFINITIONS
    )


def _extract_row_meta(
    payload: dict[str, Any],
    id_field: str,
    offset: int,
    length: int,
    file_index: int = 0,
) -> IndexedRowMeta:
    """Extract compact non-text metadata from one parsed JSONL record."""
    rec_id = str(payload.get(id_field) or payload.get("doc_id") or payload.get("sample_id") or "")
    doc_id = str(payload.get("doc_id") or rec_id)
    entities = payload.get("entities")
    ent_list = entities if isinstance(entities, list) else []

    pii_types: set[str] = set()
    actions: set[str] = set()
    has_augmented = False
    for ent in ent_list:
        if not isinstance(ent, dict):
            continue
        if isinstance(ent.get("type"), str):
            pii_types.add(ent["type"])
        if isinstance(ent.get("action"), str):
            actions.add(ent["action"])
        if ent.get("origin") == "CORE_AUGMENTED":
            has_augmented = True

    if isinstance(payload.get("pii_type"), str):
        pii_types.add(payload["pii_type"])

    val_obj = payload.get("validation")
    val_status = str(val_obj.get("status", "")) if isinstance(val_obj, dict) else ""

    return IndexedRowMeta(
        record_id=rec_id,
        doc_id=doc_id,
        group_id=str(payload.get("group_id", "")),
        domain=str(payload.get("domain", "")),
        split=str(payload.get("split", "")),
        source_dataset=str(payload.get("source_dataset", "")),
        entity_count=len(ent_list),
        pii_types=tuple(sorted(pii_types)),
        has_augmented=has_augmented,
        task_type=str(payload.get("task_type", "")),
        actions=tuple(sorted(actions)),
        validation_status=val_status,
        byte_offset=offset,
        byte_length=length,
        file_index=file_index,
    )


def _collect_field_paths(obj: Any, prefix: str, out: dict[str, set[str]]) -> None:
    """Recursively collect JSON field paths and observed Python/JSON value types."""
    if isinstance(obj, dict):
        for key, val in obj.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            _collect_field_paths(val, path, out)
    elif isinstance(obj, list):
        out.setdefault(prefix, set()).add("array")
        if obj:
            _collect_field_paths(obj[0], f"{prefix}[]", out)
    else:
        type_name = "null" if obj is None else type(obj).__name__
        out.setdefault(prefix, set()).add(type_name)


class JsonlStepIndex:
    """Byte-offset index for fast random access and filtering over a single JSONL step."""

    def __init__(self, spec: StepArtifactSpec) -> None:
        self.spec = spec
        all_paths = (spec.jsonl_path, *spec.extra_jsonl_paths)
        self._paths: tuple[Path, ...] = tuple(p for p in all_paths if p.exists())
        self.available: bool = len(self._paths) > 0
        self.file_size_bytes: int = sum(p.stat().st_size for p in self._paths)
        self.rows: list[IndexedRowMeta] = []
        self.by_record_id: dict[str, IndexedRowMeta] = {}
        self.by_doc_id: dict[str, list[IndexedRowMeta]] = {}
        self.by_group_id: dict[str, list[IndexedRowMeta]] = {}
        self.report: dict[str, Any] | None = self._load_report()
        self.field_schema: list[dict[str, Any]] = []
        if self.available:
            self._build_index()

    def _load_report(self) -> dict[str, Any] | None:
        """Load companion step report JSON if present."""
        if self.spec.report_path is None or not self.spec.report_path.exists():
            return None
        try:
            data = json.loads(self.spec.report_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            LOGGER.warning("Failed to load report JSON for step=%s", self.spec.step_key)
            return None

    def _index_single_file(
        self,
        file_idx: int,
        path: Path,
        field_types: dict[str, set[str]],
        field_presence: Counter[str],
        sampled_count: int,
    ) -> int:
        """Scan one JSONL file's byte offsets and update schema coverage counters."""
        with path.open("rb") as handle:
            while True:
                offset = handle.tell()
                raw_line = handle.readline()
                if not raw_line:
                    break
                stripped = raw_line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped.decode("utf-8"))
                meta = _extract_row_meta(
                    payload, self.spec.id_field, offset, len(raw_line), file_index=file_idx
                )
                self.rows.append(meta)
                self.by_record_id[meta.record_id] = meta
                self.by_doc_id.setdefault(meta.doc_id, []).append(meta)
                if meta.group_id:
                    self.by_group_id.setdefault(meta.group_id, []).append(meta)
                if sampled_count < 200:
                    row_paths: dict[str, set[str]] = {}
                    _collect_field_paths(payload, "", row_paths)
                    for fpath, types in row_paths.items():
                        field_types.setdefault(fpath, set()).update(types)
                        field_presence[fpath] += 1
                    sampled_count += 1
        return sampled_count

    def _build_index(self) -> None:
        """Scan all step JSONL files once and summarize JSON field structure."""
        field_types: dict[str, set[str]] = {}
        field_presence: Counter[str] = Counter()
        sampled = 0
        for file_idx, path in enumerate(self._paths):
            sampled = self._index_single_file(file_idx, path, field_types, field_presence, sampled)
        if len(self._paths) > 1:
            self.rows.sort(key=lambda r: r.record_id)
        denom = max(1, sampled)
        self.field_schema = [
            {
                "path": path,
                "types": sorted(types),
                "presence_pct": round(100.0 * field_presence[path] / denom, 1),
            }
            for path, types in sorted(field_types.items())
        ]

    def read_record(self, meta: IndexedRowMeta) -> dict[str, Any]:
        """Read and parse a single JSONL record via byte-offset seek."""
        with self._paths[meta.file_index].open("rb") as handle:
            handle.seek(meta.byte_offset)
            raw_line = handle.read(meta.byte_length)
        parsed = json.loads(raw_line.decode("utf-8"))
        return parsed if isinstance(parsed, dict) else {}


class PipelineCatalog:
    """Unified catalog spanning Step 1 through Step 6 artifacts for the web inspector."""

    def __init__(self, base_data_dir: Path = DATA_DIR) -> None:
        self._base_data_dir = base_data_dir
        self._indexes: dict[str, JsonlStepIndex] = {}
        self.reload()

    def reload(self) -> dict[str, Any]:
        """Re-scan data directories to pick up newly generated Step 4-6 files."""
        specs = default_step_specs(self._base_data_dir)
        self._indexes = {spec.step_key: JsonlStepIndex(spec) for spec in specs}
        avail = [k for k, idx in self._indexes.items() if idx.available]
        LOGGER.info("Inspector catalog loaded | available_steps=%s", ",".join(avail))
        return self.get_overview()

    def get_overview(self) -> dict[str, Any]:
        """Return availability, counts, file sizes, and reports for all pipeline steps."""
        steps_summary: list[dict[str, Any]] = []
        for idx in self._indexes.values():
            steps_summary.append(
                {
                    "step_key": idx.spec.step_key,
                    "stage_order": idx.spec.stage_order,
                    "title": idx.spec.title,
                    "description": idx.spec.description,
                    "available": idx.available,
                    "record_count": len(idx.rows),
                    "file_size_mb": round(idx.file_size_bytes / 1_000_000, 2),
                    "jsonl_relpath": idx.spec.jsonl_path.name,
                    "report": idx.report,
                }
            )
        return {"steps": steps_summary}

    @staticmethod
    def _matches_filters(
        row: IndexedRowMeta,
        domain: str,
        split: str,
        pii_type: str,
        task_type: str,
        action: str,
        q_lower: str,
        only_with_pii: bool,
        only_augmented: bool,
        status: str = "",
    ) -> bool:
        """Evaluate whether a row satisfies all active UI query filters."""
        if (domain and row.domain != domain) or (split and row.split != split):
            return False
        if pii_type and pii_type not in row.pii_types:
            return False
        if task_type and row.task_type != task_type:
            return False
        if status and row.validation_status != status:
            return False
        if (action and action not in row.actions) or (only_with_pii and row.entity_count == 0):
            return False
        if only_augmented and not row.has_augmented:
            return False
        if q_lower:
            haystack = f"{row.record_id} {row.doc_id} {row.group_id}".lower()
            return q_lower in haystack
        return True

    def list_records(
        self,
        step_key: str,
        page: int = 1,
        page_size: int = 25,
        domain: str = "",
        split: str = "",
        pii_type: str = "",
        task_type: str = "",
        action: str = "",
        query: str = "",
        only_with_pii: bool = False,
        only_augmented: bool = False,
        status: str = "",
    ) -> dict[str, Any]:
        """Return paginated, filtered metadata rows for the requested step."""
        idx = self._indexes.get(step_key)
        if idx is None or not idx.available:
            return {"step_key": step_key, "available": False, "total": 0, "items": []}

        q_lower = query.strip().lower()
        filtered = [
            row
            for row in idx.rows
            if self._matches_filters(
                row, domain, split, pii_type, task_type, action,
                q_lower, only_with_pii, only_augmented, status,
            )
        ]
        safe_page = max(1, page)
        safe_size = max(1, min(100, page_size))
        start = (safe_page - 1) * safe_size
        page_rows = filtered[start : start + safe_size]

        return {
            "step_key": step_key,
            "available": True,
            "total": len(filtered),
            "page": safe_page,
            "page_size": safe_size,
            "items": [
                {
                    "record_id": r.record_id, "doc_id": r.doc_id, "group_id": r.group_id,
                    "domain": r.domain, "split": r.split, "entity_count": r.entity_count,
                    "pii_types": list(r.pii_types), "has_augmented": r.has_augmented,
                    "task_type": r.task_type, "actions": list(r.actions),
                    "validation_status": r.validation_status,
                }
                for r in page_rows
            ],
        }

    def get_document_evolution(self, doc_id: str) -> dict[str, Any]:
        """Collect all available Step 1-6 records and Step 2->3 entity diffs for doc_id."""
        stages: dict[str, Any] = {}
        group_id = ""
        for step_key in ("step1", "step2", "step3"):
            idx = self._indexes.get(step_key)
            if idx and idx.available and doc_id in idx.by_record_id:
                rec = idx.read_record(idx.by_record_id[doc_id])
                stages[step_key] = rec
                if not group_id and isinstance(rec.get("group_id"), str):
                    group_id = rec["group_id"]

        for step_key in (
            "step4", "step5a", "step5b", "step6_judged",
            "step6_review", "step6_final", "step6_flattened",
        ):
            idx = self._indexes.get(step_key)
            if not idx or not idx.available:
                stages[step_key] = None
                continue
            matches = idx.by_doc_id.get(doc_id) or (
                idx.by_group_id.get(group_id, []) if group_id else []
            )
            stages[step_key] = [idx.read_record(m) for m in matches[:10]] if matches else None

        entity_diffs = _build_step2_to_step3_diffs(stages.get("step2"), stages.get("step3"))
        return {
            "doc_id": doc_id,
            "group_id": group_id,
            "stages": stages,
            "step2_to_step3_diffs": entity_diffs,
        }

    def get_field_explorer(
        self,
        step_key: str,
        page: int = 1,
        page_size: int = 10,
    ) -> dict[str, Any]:
        """Return inferred JSON field schema and paginated raw records for a step."""
        idx = self._indexes.get(step_key)
        if idx is None or not idx.available:
            return {
                "step_key": step_key, "available": False, "fields": [], "records": [], "total": 0
            }

        safe_page = max(1, page)
        safe_size = max(1, min(50, page_size))
        start = (safe_page - 1) * safe_size
        page_metas = idx.rows[start : start + safe_size]
        records = [idx.read_record(meta) for meta in page_metas]

        return {
            "step_key": step_key,
            "available": True,
            "total": len(idx.rows),
            "page": safe_page,
            "page_size": safe_size,
            "fields": idx.field_schema,
            "records": records,
        }


def _build_step2_to_step3_diffs(
    step2_rec: dict[str, Any] | None,
    step3_rec: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Pair Step 2 detected entities with Step 3 virtualized/augmented entities."""
    if not step3_rec:
        return []
    s2_text = str(step2_rec.get("raw_text", "")) if step2_rec else ""
    s2_by_id: dict[str, dict[str, Any]] = {}
    if step2_rec and isinstance(step2_rec.get("entities"), list):
        for ent in step2_rec["entities"]:
            if isinstance(ent, dict) and isinstance(ent.get("entity_id"), str):
                s2_by_id[ent["entity_id"]] = ent

    s3_text = str(step3_rec.get("text", ""))
    diffs: list[dict[str, Any]] = []
    for ent in step3_rec.get("entities", []):
        if not isinstance(ent, dict):
            continue
        eid = str(ent.get("entity_id", ""))
        s3_start, s3_end = int(ent.get("start", 0)), int(ent.get("end", 0))
        s3_val = s3_text[s3_start:s3_end]
        s2_ent = s2_by_id.get(eid)
        s2_val = ""
        method = "AUGMENTED"
        if s2_ent:
            s2_val = s2_text[int(s2_ent["start"]) : int(s2_ent["end"])]
            method = str(s2_ent.get("detection_method", ""))

        diffs.append(
            {
                "entity_id": eid,
                "canonical_id": str(ent.get("canonical_id", "")),
                "type": str(ent.get("type", "")),
                "origin": str(ent.get("origin", "VIRTUALIZED")),
                "detection_method": method,
                "before_value": s2_val,
                "after_value": s3_val,
                "step3_span": [s3_start, s3_end],
            }
        )
    return diffs
