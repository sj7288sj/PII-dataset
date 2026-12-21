"""Unit tests for deterministic lexical & positional debiasing of finalized datasets."""

from pathlib import Path

from dataset_pipeline.debias_final import debias_final_dataset, debias_single_record
from dataset_pipeline.schemas import (
    FlattenedTrainingSample,
    InjectedNoise,
    JudgeScores,
    JudgeValidation,
    NoisePII,
    Step3DocumentRecord,
    Step5LabeledEntity,
    Step6JudgedRecord,
)


def _sample_record(sample_id: str, doc_id: str) -> tuple[Step6JudgedRecord, str]:
    """Create a realistic finalized resume record with VIRTUALIZED + CORE_AUGMENTED + NOISE."""
    base_l1 = "저는 홍길동이며 대한대학교 컴퓨터공학과를 졸업했습니다."
    base_l2 = "백엔드 API 설계와 데이터 파이프라인 구축을 담당했습니다."
    aug_ln = "급여 이체 계좌는 110-123-456789 입니다."
    bg_noise = "택배 기사님께 부재 시 010-2222-3333 번호로 연락 부탁드린다고 남겼습니다."
    noise_ln = f"참고로 {bg_noise}"
    full_text = "\n".join([base_l1, base_l2, aug_ln, noise_ln])

    e1_s = full_text.index("홍길동")
    e2_s = full_text.index("대한대학교")
    e3_s = full_text.index("110-123-456789")
    e4_s = full_text.index("010-2222-3333")

    rec = Step6JudgedRecord(
        sample_id=sample_id,
        doc_id=doc_id,
        group_id=f"GRP_{doc_id}",
        split="train",
        domain="RESUME",
        task_type="T1",
        task_text="지원자의 주요 학력과 경력을 요약해 주세요.",
        text=full_text,
        entities=[
            Step5LabeledEntity(
                entity_id="E001", type="PERSON", action="REDACT", decision_source="TASK_AWARE",
                start=e1_s, end=e1_s + 3, canonical_id="C001", origin="VIRTUALIZED",
            ),
            Step5LabeledEntity(
                entity_id="E002", type="AFFILIATION", action="RETAIN", decision_source="TASK_AWARE",
                start=e2_s, end=e2_s + 5, canonical_id="C002", origin="VIRTUALIZED",
            ),
            Step5LabeledEntity(
                entity_id="E003", type="BANK_ACCOUNT", action="REDACT",
                decision_source="TASK_AWARE", start=e3_s, end=e3_s + 14,
                canonical_id="C003", origin="CORE_AUGMENTED",
            ),
            Step5LabeledEntity(
                entity_id="E004", type="PHONE", action="REDACT", decision_source="TASK_AWARE",
                start=e4_s, end=e4_s + 13, canonical_id="C004", origin="NOISE",
            ),
        ],
        validation=JudgeValidation(
            status="PASS",
            scores=JudgeScores(labeling=5, sufficiency=5, consistency=5, total=15),
            reasoning="정상 샘플",
        ),
    )
    return rec, bg_noise


def test_debias_single_record_strips_bridge_and_relocates_middle() -> None:
    """Bridge prefix is stripped and NOISE/CORE_AUGMENTED relocate with exact offsets."""
    rec, bg_noise = _sample_record("SMP_0001", "DOC_0001")
    out = debias_single_record(
        rec=rec,
        canonical_bg_noise=bg_noise,
        noise_slot="START",
        aug_slot="MIDDLE",
        noise_first_on_tie=True,
    )
    assert "참고로" not in out.text
    assert out.text.startswith(bg_noise)
    # Check every entity surface & label preserved intact
    surfaces = {(out.text[e.start : e.end], e.type, e.action, e.origin) for e in out.entities}
    assert surfaces == {
        ("010-2222-3333", "PHONE", "REDACT", "NOISE"),
        ("홍길동", "PERSON", "REDACT", "VIRTUALIZED"),
        ("대한대학교", "AFFILIATION", "RETAIN", "VIRTUALIZED"),
        ("110-123-456789", "BANK_ACCOUNT", "REDACT", "CORE_AUGMENTED"),
    }
    # Entities must be sorted by ascending offset and sequentially re-indexed
    assert [e.entity_id for e in out.entities] == ["E001", "E002", "E003", "E004"]
    assert [e.start for e in out.entities] == sorted(e.start for e in out.entities)
    # CORE_AUGMENTED should sit between base_l1 and base_l2
    assert out.text.index("홍길동") < out.text.index("110-123-456789") < out.text.index("백엔드")


def test_debias_final_dataset_balances_slots_and_rebuilds_flattened(tmp_path: Path) -> None:
    """End-to-end debias_final_dataset removes all bridges and balances positions across splits."""
    final_dir = tmp_path / "final"
    final_dir.mkdir(parents=True)
    step3_path = tmp_path / "step3_virtualized.jsonl"

    train_recs: list[Step6JudgedRecord] = []
    step3_recs: list[Step3DocumentRecord] = []
    for idx in range(1, 10):
        rec, bg_noise = _sample_record(f"SMP_{idx:04d}", f"DOC_{idx:04d}")
        train_recs.append(rec)
        s_in = bg_noise.index("010-2222-3333")
        step3_recs.append(
            Step3DocumentRecord(
                doc_id=rec.doc_id,
                group_id=rec.group_id,
                split="train",
                domain="RESUME",
                source_dataset="test",
                text=rec.text.rsplit("\n", 1)[0],
                entities=[],
                injected_noise=InjectedNoise(
                    noise_id=f"N{idx:03d}",
                    pii_noise=NoisePII(
                        entity_id="E004",
                        type="PHONE",
                        value="010-2222-3333",
                        start_in_noise=s_in,
                        end_in_noise=s_in + 13,
                    ),
                    background_noise=bg_noise,
                ),
            )
        )

    step3_path.write_text("\n".join(r.model_dump_json() for r in step3_recs) + "\n", "utf-8")
    (final_dir / "train.jsonl").write_text(
        "\n".join(r.model_dump_json() for r in train_recs) + "\n", "utf-8"
    )
    (final_dir / "val.jsonl").write_text("", "utf-8")
    (final_dir / "test.jsonl").write_text("", "utf-8")

    summary = debias_final_dataset(final_dir=final_dir, step3_path=step3_path, seed=42)
    assert summary["total_docs"] == 9
    assert summary["total_flattened"] == 36
    assert summary["doc_pos_after"]["NOISE"]["end20_pct"] < 50.0
    assert summary["doc_pos_after"]["NOISE"]["start20_pct"] > 20.0

    reloaded = [
        Step6JudgedRecord.model_validate_json(ln)
        for ln in (final_dir / "train.jsonl").read_text("utf-8").splitlines()
        if ln.strip()
    ]
    assert all("참고로" not in r.text for r in reloaded)
    flat = [
        FlattenedTrainingSample.model_validate_json(ln)
        for ln in (final_dir / "flattened_entities.jsonl").read_text("utf-8").splitlines()
        if ln.strip()
    ]
    assert len(flat) == 36
    assert all(
        f.context_window[f.target_start_in_window : f.target_end_in_window].strip()
        for f in flat
    )
