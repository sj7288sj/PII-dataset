"""Export a lightweight, GitHub Pages-ready static web inspector bundle for pilot datasets."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dataset_pipeline.config import DATA_DIR, PROJECT_ROOT
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError
from dataset_pipeline.inspector_data import PipelineCatalog
from dataset_pipeline.inspector_server import STATIC_HTML_PATH
from dataset_pipeline.logging_utils import get_pipeline_logger

LOGGER = get_pipeline_logger(__name__)

STATIC_MARKER = "<!-- STATIC_DATA_SCRIPT -->"
DEFAULT_DOCS_DIR: Path = PROJECT_ROOT / "docs"
_RAW_PUBLIC_EXCLUDED_STEPS: frozenset[str] = frozenset({"step1", "step2", "noise_pool"})
_STEP_ORDER_FOR_EXPORT: tuple[str, ...] = (
    "step1",
    "step2",
    "step3",
    "step4",
    "step5a",
    "step5b",
    "step6_judged",
    "step6_review",
    "step6_final",
    "step6_flattened",
)


def _collect_target_doc_ids(catalog: PipelineCatalog, anchor_step: str = "step4") -> list[str]:
    """Collect ordered unique doc_ids belonging to the active pilot/batch slice."""
    listing = catalog.list_records(anchor_step, page=1, page_size=100)
    if not listing.get("available") or listing.get("total", 0) == 0:
        raise DataIngestionError(
            f"Anchor step '{anchor_step}' has no records to export into static bundle."
        )
    doc_ids: list[str] = []
    seen: set[str] = set()
    total = int(listing["total"])
    total_pages = (total + 99) // 100
    for page in range(1, total_pages + 1):
        page_data = listing if page == 1 else catalog.list_records(
            anchor_step, page=page, page_size=100
        )
        for item in page_data.get("items", []):
            did = str(item.get("doc_id", ""))
            if did and did not in seen:
                seen.add(did)
                doc_ids.append(did)
    return doc_ids


def _filter_list_rows(
    catalog: PipelineCatalog,
    step_key: str,
    target_doc_set: set[str],
) -> list[dict[str, Any]]:
    """Collect lightweight list metadata rows restricted to target_doc_set."""
    first = catalog.list_records(step_key, page=1, page_size=100)
    if not first.get("available"):
        return []
    total = int(first["total"])
    total_pages = (total + 99) // 100
    matched: list[dict[str, Any]] = []
    for page in range(1, total_pages + 1):
        chunk = first if page == 1 else catalog.list_records(step_key, page=page, page_size=100)
        for item in chunk.get("items", []):
            if str(item.get("doc_id", "")) in target_doc_set:
                matched.append(item)
    return matched


def _sanitize_document_evolution(
    evolution: dict[str, Any],
    include_raw_steps: bool,
) -> dict[str, Any]:
    """Optionally omit raw Step 1-2 source texts so public snapshots contain virtual PII only."""
    if include_raw_steps:
        return evolution
    stages = dict(evolution.get("stages", {}))
    stages["step1"] = None
    stages["step2"] = None
    diffs = [
        {**d, "before_value": "(비공개 원천)"}
        for d in evolution.get("step2_to_step3_diffs", [])
    ]
    return {
        "doc_id": evolution["doc_id"],
        "group_id": evolution["group_id"],
        "stages": stages,
        "step2_to_step3_diffs": diffs,
    }


def _build_static_fields_payload(
    catalog: PipelineCatalog,
    step_key: str,
) -> dict[str, Any]:
    """Assemble JSON field schema metadata (records are derived from documents client-side)."""
    explorer = catalog.get_field_explorer(step_key, page=1, page_size=1)
    if not explorer.get("available"):
        return {"available": False, "fields": []}
    return {"available": True, "fields": explorer.get("fields", [])}


def build_static_bundle(
    base_data_dir: Path = DATA_DIR,
    include_raw_steps: bool = False,
    title: str = "2차 파일럿 50건 정적 열람 스냅샷",
) -> dict[str, Any]:
    """Build the self-contained JSON payload powering the static GitHub Pages inspector.

    Args:
        base_data_dir: Root pipeline data directory.
        include_raw_steps: If False (default, safe for public repos), omit Step 1-2 raw texts
            while preserving Step 1-6 aggregate reports and Step 3-6 virtualized PII records.
        title: Human-readable title banner displayed in the static web UI.

    Returns:
        Dictionary ready to serialize into docs/pilot_data.js.
    """
    catalog = PipelineCatalog(base_data_dir=base_data_dir)
    doc_ids = _collect_target_doc_ids(catalog, anchor_step="step4")
    doc_set = set(doc_ids)

    documents: dict[str, dict[str, Any]] = {}
    for doc_id in doc_ids:
        raw_evo = catalog.get_document_evolution(doc_id)
        documents[doc_id] = _sanitize_document_evolution(raw_evo, include_raw_steps)

    lists: dict[str, list[dict[str, Any]]] = {}
    fields: dict[str, dict[str, Any]] = {}
    for step_key in _STEP_ORDER_FOR_EXPORT:
        if not include_raw_steps and step_key in _RAW_PUBLIC_EXCLUDED_STEPS:
            continue
        lists[step_key] = _filter_list_rows(catalog, step_key, doc_set)
        fields[step_key] = _build_static_fields_payload(catalog, step_key)

    overview = catalog.get_overview()
    patched_steps: list[dict[str, Any]] = []
    for st in overview["steps"]:
        key = str(st["step_key"])
        if not include_raw_steps and key in _RAW_PUBLIC_EXCLUDED_STEPS:
            patched_steps.append({**st, "available": False, "record_count": st["record_count"]})
        elif key in lists:
            patched_steps.append({**st, "record_count": len(lists[key])})
        else:
            patched_steps.append(st)

    return {
        "meta": {
            "title": title,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "sample_count": len(doc_ids),
            "public_safe_mode": not include_raw_steps,
            "default_step": (
                "step6_final"
                if lists.get("step6_final")
                else ("step6_judged" if lists.get("step6_judged") else "step4")
            ),
        },
        "overview": {"steps": patched_steps},
        "lists": lists,
        "documents": documents,
        "fields": fields,
    }


def export_static_site(
    output_dir: Path = DEFAULT_DOCS_DIR,
    base_data_dir: Path = DATA_DIR,
    include_raw_steps: bool = False,
    title: str = "2차 파일럿 50건 정적 열람 스냅샷",
) -> dict[str, Any]:
    """Write docs/index.html, docs/pilot_data.js, and docs/.nojekyll for GitHub Pages.

    Args:
        output_dir: Destination directory (default: project_root/docs).
        base_data_dir: Pipeline data root to read artifacts from.
        include_raw_steps: Whether to include Step 1-2 raw texts (default False for public safety).
        title: Display banner title.

    Returns:
        Summary metrics dict (sample_count, data_js_kb, index_html_kb, output_dir).
    """
    if not STATIC_HTML_PATH.exists():
        raise DataIngestionError(f"Inspector template not found: '{STATIC_HTML_PATH}'.")

    bundle = build_static_bundle(
        base_data_dir=base_data_dir,
        include_raw_steps=include_raw_steps,
        title=title,
    )
    html_src = STATIC_HTML_PATH.read_text(encoding="utf-8")
    if STATIC_MARKER not in html_src:
        raise CheckpointError(f"Static injection marker '{STATIC_MARKER}' missing in template.")

    static_html = html_src.replace(
        STATIC_MARKER, '<script src="./pilot_data.js"></script>', 1
    )
    json_payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    # Escape closing script tag sequences safely for inline/external JS loading.
    safe_js = f"window.__STATIC_INSPECTOR_DATA__ = {json_payload.replace('</', '<\\/')};\n"

    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "index.html"
    data_js_path = output_dir / "pilot_data.js"
    nojekyll_path = output_dir / ".nojekyll"
    try:
        index_path.write_text(static_html, encoding="utf-8")
        data_js_path.write_text(safe_js, encoding="utf-8")
        nojekyll_path.write_text("", encoding="utf-8")
    except OSError as exc:
        raise CheckpointError(f"Failed exporting static inspector to '{output_dir}'.") from exc

    summary = {
        "output_dir": str(output_dir),
        "sample_count": bundle["meta"]["sample_count"],
        "public_safe_mode": bundle["meta"]["public_safe_mode"],
        "data_js_kb": round(data_js_path.stat().st_size / 1024, 1),
        "index_html_kb": round(index_path.stat().st_size / 1024, 1),
    }
    LOGGER.info(
        "Static inspector exported | samples=%d | public_safe=%s | data_js=%.1fKB",
        summary["sample_count"],
        summary["public_safe_mode"],
        summary["data_js_kb"],
    )
    return summary


def main() -> None:
    """CLI entrypoint to generate the static GitHub Pages showcase in docs/."""
    parser = argparse.ArgumentParser(description="Export GitHub Pages static dataset inspector")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--include-raw-steps", action="store_true")
    parser.add_argument("--title", default="2차 파일럿 50건 정적 열람 스냅샷")
    args = parser.parse_args()

    export_static_site(
        output_dir=args.output_dir,
        base_data_dir=args.data_dir,
        include_raw_steps=args.include_raw_steps,
        title=args.title,
    )


if __name__ == "__main__":
    main()
