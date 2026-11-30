"""Unit tests for the Step 1-6 localhost dataset inspector backend and HTTP APIs."""

import json
import threading
import urllib.request
from pathlib import Path

from dataset_pipeline.export_static_inspector import export_static_site
from dataset_pipeline.inspector_data import PipelineCatalog
from dataset_pipeline.inspector_server import create_inspector_server


def _seed_mock_pipeline_data(base_dir: Path) -> None:
    """Write synthetic Step 1-4 and Step 6 records to verify end-to-end discovery."""
    (base_dir / "raw").mkdir(parents=True, exist_ok=True)
    (base_dir / "intermediate").mkdir(parents=True, exist_ok=True)
    (base_dir / "resources").mkdir(parents=True, exist_ok=True)
    (base_dir / "final").mkdir(parents=True, exist_ok=True)

    s1 = {
        "doc_id": "DOC_000001",
        "group_id": "GRP_000001",
        "split": "train",
        "domain": "RESUME",
        "source_dataset": "mock/resume",
        "source_column": "resume",
        "chunk_index": 0,
        "total_chunks_in_group": 1,
        "char_length": 27,
        "raw_text": "제 이름은 나무빛이고 XX대학교 재학 중입니다.",
    }
    s2 = {
        "doc_id": "DOC_000001",
        "group_id": "GRP_000001",
        "split": "train",
        "domain": "RESUME",
        "source_dataset": "mock/resume",
        "raw_text": s1["raw_text"],
        "entities": [
            {
                "entity_id": "E001",
                "type": "PERSON",
                "start": 6,
                "end": 9,
                "detection_method": "NER",
                "canonical_id": "C001",
                "confidence": 0.95,
            }
        ],
        "excluded_out_of_scope_counts": {"AGE": 1},
    }
    s3 = {
        "doc_id": "DOC_000001",
        "group_id": "GRP_000001",
        "split": "train",
        "domain": "RESUME",
        "source_dataset": "mock/resume",
        "text": "제 이름은 김하린이고 가온대학교 재학 중입니다.",
        "entities": [
            {
                "entity_id": "E001",
                "type": "PERSON",
                "start": 6,
                "end": 9,
                "canonical_id": "C001",
                "origin": "VIRTUALIZED",
            }
        ],
        "injected_noise": {
            "noise_id": "NOISE_00001",
            "pii_noise": {
                "entity_id": "E002",
                "type": "PHONE",
                "value": "010-2222-3333",
                "start_in_noise": 6,
                "end_in_noise": 19,
            },
            "background_noise": "배달 연락 010-2222-3333 번호입니다.",
        },
    }
    # Simulate future Step 4 and Step 6 outputs to prove forward compatibility.
    s4 = {
        "sample_id": "SMP_0001",
        "doc_id": "DOC_000001",
        "group_id": "GRP_000001",
        "task_type": "T1",
        "task_text": "학교 관련 내용을 한 문장으로 요약해 줘.",
        "text": s3["text"],
        "entities": s3["entities"],
    }
    s6 = {
        "sample_id": "SMP_0001",
        "doc_id": "DOC_000001",
        "group_id": "GRP_000001",
        "task_type": "T1",
        "task_text": s4["task_text"],
        "text": s3["text"],
        "entities": [
            {"entity_id": "E001", "type": "PERSON", "action": "ABSTRACT", "start": 6, "end": 9}
        ],
        "validation": {
            "status": "PASS",
            "scores": {"labeling": 5, "sufficiency": 5, "consistency": 5, "total": 15},
        },
    }

    (base_dir / "raw" / "raw_documents.jsonl").write_text(
        json.dumps(s1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (base_dir / "intermediate" / "step2_detected.jsonl").write_text(
        json.dumps(s2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (base_dir / "intermediate" / "step3_virtualized.jsonl").write_text(
        json.dumps(s3, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (base_dir / "intermediate" / "step4_synthesized.jsonl").write_text(
        json.dumps(s4, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (base_dir / "final" / "train.jsonl").write_text(
        json.dumps(s6, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def test_catalog_tracks_step1_to_step6_evolution_and_diffs(tmp_path: Path) -> None:
    """Catalog must index Steps 1-3, auto-discover Steps 4 & 6, and compute entity diffs."""
    _seed_mock_pipeline_data(tmp_path)
    catalog = PipelineCatalog(base_data_dir=tmp_path)

    overview = catalog.get_overview()
    by_key = {s["step_key"]: s for s in overview["steps"]}
    assert by_key["step1"]["available"] is True
    assert by_key["step2"]["available"] is True
    assert by_key["step3"]["available"] is True
    assert by_key["step4"]["available"] is True
    assert by_key["step5a"]["available"] is False
    assert by_key["step6_final"]["available"] is True

    evo = catalog.get_document_evolution("DOC_000001")
    assert evo["group_id"] == "GRP_000001"
    assert len(evo["step2_to_step3_diffs"]) == 1
    diff = evo["step2_to_step3_diffs"][0]
    assert diff["before_value"] == "나무빛"
    assert diff["after_value"] == "김하린"
    assert evo["stages"]["step4"][0]["task_type"] == "T1"
    assert evo["stages"]["step6_final"][0]["entities"][0]["action"] == "ABSTRACT"

    fields = catalog.get_field_explorer("step3")
    paths = {f["path"] for f in fields["fields"]}
    assert "injected_noise.pii_noise.value" in paths
    assert "entities[].canonical_id" in paths


def test_inspector_http_server_serves_ui_and_json_apis(tmp_path: Path) -> None:
    """Localhost HTTP server must serve HTML UI and JSON endpoints without errors."""
    _seed_mock_pipeline_data(tmp_path)
    server = create_inspector_server(host="127.0.0.1", port=0, base_data_dir=tmp_path)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base_url}/") as resp:
            assert resp.status == 200
            html_body = resp.read().decode("utf-8")
            assert "Task-Aware PII Dataset Inspector" in html_body
            assert 'id="tab-summary"' in html_body

        with urllib.request.urlopen(
            f"{base_url}/api/documents?step=step6_final&status=PASS"
        ) as resp:
            passed = json.loads(resp.read().decode("utf-8"))
            assert passed["total"] == 1

        with urllib.request.urlopen(
            f"{base_url}/api/documents?step=step6_final&status=EDGE_CASE"
        ) as resp:
            edges = json.loads(resp.read().decode("utf-8"))
            assert edges["total"] == 0

        with urllib.request.urlopen(f"{base_url}/api/documents?step=step3&pii_type=PERSON") as resp:
            docs = json.loads(resp.read().decode("utf-8"))
            assert docs["total"] == 1
            assert docs["items"][0]["doc_id"] == "DOC_000001"

        with urllib.request.urlopen(f"{base_url}/api/document/DOC_000001") as resp:
            evo = json.loads(resp.read().decode("utf-8"))
            assert evo["step2_to_step3_diffs"][0]["after_value"] == "김하린"

        req = urllib.request.Request(f"{base_url}/api/reload", method="POST")
        with urllib.request.urlopen(req) as resp:
            reloaded = json.loads(resp.read().decode("utf-8"))
            assert len(reloaded["steps"]) == 11
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_export_static_site_generates_public_safe_github_pages_bundle(tmp_path: Path) -> None:
    """Static export must emit index.html, pilot_data.js, .nojekyll and hide Step 1-2 raw texts."""
    data_dir = tmp_path / "data"
    docs_dir = tmp_path / "docs"
    _seed_mock_pipeline_data(data_dir)

    summary = export_static_site(output_dir=docs_dir, base_data_dir=data_dir)
    assert summary["sample_count"] == 1
    assert summary["public_safe_mode"] is True
    assert (docs_dir / "index.html").exists()
    assert (docs_dir / "pilot_data.js").exists()
    assert (docs_dir / ".nojekyll").exists()

    html = (docs_dir / "index.html").read_text(encoding="utf-8")
    assert '<script src="./pilot_data.js"></script>' in html

    js_raw = (docs_dir / "pilot_data.js").read_text(encoding="utf-8")
    prefix = "window.__STATIC_INSPECTOR_DATA__ = "
    assert js_raw.startswith(prefix)
    payload = json.loads(js_raw[len(prefix) :].rstrip(";\n"))
    assert payload["meta"]["public_safe_mode"] is True
    assert "DOC_000001" in payload["documents"]
    # Step 1-2 raw text ("나무빛") must NOT leak into public-safe bundle
    assert "나무빛" not in js_raw
    assert payload["documents"]["DOC_000001"]["stages"]["step1"] is None
    s3_text = payload["documents"]["DOC_000001"]["stages"]["step3"]["text"]
    assert s3_text.startswith("제 이름은 김하린")
