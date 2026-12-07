"""Step 3: Virtual PII reverse substitution, rare-type core augmentation, and noise injection."""

import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from dataset_pipeline.config import (
    INTERMEDIATE_DATA_DIR,
    NOISE_POOL_SIZE,
    RANDOM_SEED,
    RESOURCES_DATA_DIR,
    STEP3_MAX_AUGMENTED_TEXT_CHARS,
    STEP3_RARE_AUGMENT_TARGETS,
)
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError, OffsetIntegrityError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.noise_pool import (
    NoisePoolEntry,
    build_or_load_noise_pool,
    generate_core_augmentation_clause,
)
from dataset_pipeline.schemas import (
    InjectedNoise,
    LengthSummary,
    NoisePII,
    PIIType,
    Step2DocumentRecord,
    Step3DocumentRecord,
    Step3Entity,
    Step3VirtualizationReport,
)
from dataset_pipeline.span_utils import apply_reverse_substitutions
from dataset_pipeline.virtual_pii_gen import VirtualPIIGenerator, is_clean_surface

LOGGER = get_pipeline_logger(__name__)


def _build_canonical_replacements(
    record: Step2DocumentRecord,
    generator: VirtualPIIGenerator,
) -> tuple[dict[str, str], dict[str, str]]:
    """Assign one unique virtual value per canonical_id within a single document.

    Args:
        record: Input Step 2 document record.
        generator: Seeded VirtualPIIGenerator.

    Returns:
        Tuple of (entity_id -> virtual_value, canonical_id -> virtual_value).
    """
    canonical_to_val: dict[str, str] = {}
    entity_to_val: dict[str, str] = {}
    used_values: set[str] = set()

    for ent in sorted(record.entities, key=lambda item: item.start):
        orig_surface = record.raw_text[ent.start : ent.end]
        if ent.canonical_id not in canonical_to_val:
            virtual_val = generator.generate(
                ent.type,
                original_surface=orig_surface,
                forbidden_values=used_values,
            )
            if not is_clean_surface(virtual_val):
                raise OffsetIntegrityError(f"Generated unclean virtual value for {ent.entity_id}.")
            canonical_to_val[ent.canonical_id] = virtual_val
            used_values.add(virtual_val)
        entity_to_val[ent.entity_id] = canonical_to_val[ent.canonical_id]
    return entity_to_val, canonical_to_val


def virtualize_document(
    record: Step2DocumentRecord,
    generator: VirtualPIIGenerator,
) -> tuple[str, list[Step3Entity], set[str]]:
    """Replace all Step 2 entities in reverse start order and verify exact offsets.

    Args:
        record: Input Step 2 document record containing >= 1 entity.
        generator: Seeded VirtualPIIGenerator.

    Returns:
        Tuple of (virtualized_text, step3_entities, used_virtual_values).

    Raises:
        OffsetIntegrityError: If any entity fails post-substitution slice assertion.
    """
    entity_to_val, _ = _build_canonical_replacements(record, generator)
    new_text, updated_base = apply_reverse_substitutions(
        record.raw_text,
        record.entities,
        entity_to_val,
    )

    orig_by_id = {ent.entity_id: ent for ent in record.entities}
    step3_entities: list[Step3Entity] = []
    used_values: set[str] = set()

    for updated in updated_base:
        expected_val = entity_to_val[updated.entity_id]
        actual_val = new_text[updated.start : updated.end]
        if actual_val != expected_val:
            raise OffsetIntegrityError(
                f"Virtualization slice mismatch for doc={record.doc_id} ent={updated.entity_id}."
            )
        used_values.add(expected_val)
        step3_entities.append(
            Step3Entity(
                entity_id=updated.entity_id,
                type=updated.type,
                start=updated.start,
                end=updated.end,
                canonical_id=orig_by_id[updated.entity_id].canonical_id,
                origin="VIRTUALIZED",
            )
        )
    return new_text, step3_entities, used_values


def _select_augmentation_plan(
    records: Sequence[Step2DocumentRecord],
    targets: dict[str, int],
    seed: int,
) -> dict[str, PIIType]:
    """Select eligible doc_ids for rare-type core augmentation stratified across splits.

    Args:
        records: Filtered PII-bearing Step 2 document records.
        targets: Target counts per rare PII type (BANK_ACCOUNT, DATE_OF_BIRTH, ADDRESS).
        seed: Deterministic random seed.

    Returns:
        Mapping from doc_id to the single rare PIIType to augment into its core text.
    """
    rng = random.Random(seed + 300)
    plan: dict[str, PIIType] = {}
    present_domains = {rec.domain for rec in records}
    domain_pref: dict[str, str | None] = {
        "BANK_ACCOUNT": "TRADE_CONTRACT" if "TRADE_CONTRACT" in present_domains else None,
        "DATE_OF_BIRTH": "RESUME" if "RESUME" in present_domains else None,
        "ADDRESS": None,
    }

    for pii_type_str, target_count in targets.items():
        if target_count <= 0:
            continue
        pref_domain = domain_pref.get(pii_type_str)
        eligible: list[str] = []
        for rec in records:
            if rec.doc_id in plan:
                continue
            if pref_domain is not None and rec.domain != pref_domain:
                continue
            if len(rec.raw_text) + 90 > STEP3_MAX_AUGMENTED_TEXT_CHARS:
                continue
            existing_types = {ent.type for ent in rec.entities}
            if pii_type_str in existing_types:
                continue
            eligible.append(rec.doc_id)

        rng.shuffle(eligible)
        for doc_id in eligible[:target_count]:
            plan[doc_id] = pii_type_str  # type: ignore[assignment]
    return plan


def _append_core_augmentation(
    text: str,
    entities: list[Step3Entity],
    used_values: set[str],
    pii_type: PIIType,
    record: Step2DocumentRecord,
    generator: VirtualPIIGenerator,
    rng: random.Random,
) -> tuple[str, list[Step3Entity]]:
    """Append a domain-natural core clause for a rare PII type and record its exact span."""
    clause = generate_core_augmentation_clause(
        pii_type=pii_type,
        domain=record.domain,
        generator=generator,
        rng=rng,
        forbidden_values=used_values,
    )
    separator = "\n"
    clause_offset = len(text) + len(separator)
    augmented_text = f"{text}{separator}{clause.clause_text}"
    start = clause_offset + clause.start_in_clause
    end = clause_offset + clause.end_in_clause

    if augmented_text[start:end] != clause.value:
        raise OffsetIntegrityError(f"Core augmentation offset mismatch in doc={record.doc_id}.")

    next_ent_num = len(entities) + 1
    next_canon_num = len({ent.canonical_id for ent in entities}) + 1
    new_entity = Step3Entity(
        entity_id=f"E{next_ent_num:03d}",
        type=pii_type,
        start=start,
        end=end,
        canonical_id=f"C{next_canon_num:03d}",
        origin="CORE_AUGMENTED",
    )
    used_values.add(clause.value)
    return augmented_text, [*entities, new_entity]


def _pick_collision_free_noise(
    text: str,
    used_values: set[str],
    next_entity_num: int,
    pool: Sequence[NoisePoolEntry],
    cursor: int,
) -> tuple[InjectedNoise, int]:
    """Pick the next balanced offline noise item guaranteed not to collide with text values."""
    pool_len = len(pool)
    for step in range(pool_len):
        idx = (cursor + step) % pool_len
        entry = pool[idx]
        if entry.value in used_values or entry.value in text:
            continue
        noise_pii = NoisePII(
            entity_id=f"E{next_entity_num:03d}",
            type=entry.pii_type,
            value=entry.value,
            start_in_noise=entry.start_in_noise,
            end_in_noise=entry.end_in_noise,
        )
        injected = InjectedNoise(
            noise_id=entry.noise_id,
            pii_noise=noise_pii,
            background_noise=entry.background_noise,
        )
        return injected, (idx + 1) % pool_len
    raise DataIngestionError("Exhausted noise pool without finding a collision-free entry.")


def _compute_length_summary(lengths: Sequence[int]) -> LengthSummary:
    """Compute min/p25/median/p75/p95/max character length quantiles."""
    if not lengths:
        return LengthSummary(
            min_chars=0, p25_chars=0, median_chars=0, p75_chars=0, p95_chars=0, max_chars=0
        )
    ordered = sorted(lengths)
    n = len(ordered)

    def _pct(ratio: float) -> int:
        return ordered[min(n - 1, int(ratio * (n - 1)))]

    return LengthSummary(
        min_chars=ordered[0],
        p25_chars=_pct(0.25),
        median_chars=_pct(0.50),
        p75_chars=_pct(0.75),
        p95_chars=_pct(0.95),
        max_chars=ordered[-1],
    )


def _audit_single_step3_record(rec: Step3DocumentRecord) -> tuple[int, int, int]:
    """Verify non-overlap, canonical consistency, and noise non-collision for one record."""
    offset_err = 0
    canon_err = 0
    prev_end = 0
    canon_surface: dict[str, str] = {}

    for ent in sorted(rec.entities, key=lambda item: (item.start, item.end)):
        if ent.start < prev_end or ent.end > len(rec.text):
            offset_err += 1
        surface = rec.text[ent.start : ent.end]
        if not surface or surface != surface.strip():
            offset_err += 1
        if ent.canonical_id in canon_surface and canon_surface[ent.canonical_id] != surface:
            canon_err += 1
        canon_surface[ent.canonical_id] = surface
        prev_end = ent.end

    noise_val = rec.injected_noise.pii_noise.value
    s = rec.injected_noise.pii_noise.start_in_noise
    e = rec.injected_noise.pii_noise.end_in_noise
    if rec.injected_noise.background_noise[s:e] != noise_val:
        offset_err += 1
    noise_collision = int(noise_val in rec.text)
    return offset_err, canon_err, noise_collision


def _accumulate_report_record(
    rec: Step3DocumentRecord,
    buckets: dict[str, Counter[str]],
    split_groups: dict[str, set[str]],
    totals: Counter[str],
) -> None:
    """Update Step 3 report counters and audit metrics for a single document."""
    buckets["domain"][rec.domain] += 1
    buckets["split"][rec.split] += 1
    split_groups[rec.split].add(rec.group_id)
    buckets["noise_type"][rec.injected_noise.pii_noise.type] += 1

    off_err, can_err, col_err = _audit_single_step3_record(rec)
    totals["offset_err"] += off_err
    totals["canon_err"] += can_err
    totals["noise_col"] += col_err

    seen_core_types: set[str] = set()
    for ent in rec.entities:
        buckets["core_type"][ent.type] += 1
        seen_core_types.add(ent.type)
        if ent.origin == "CORE_AUGMENTED":
            buckets["aug_type"][ent.type] += 1
            totals["aug"] += 1
        else:
            totals["virt"] += 1
    for pii_type in seen_core_types:
        buckets["core_cov"][pii_type] += 1


def build_step3_report(
    records: Sequence[Step3DocumentRecord],
    input_total: int,
    noise_pool_size: int,
) -> Step3VirtualizationReport:
    """Audit all Step 3 records and compile balance & integrity metrics.

    Args:
        records: Complete sequence of emitted Step3DocumentRecord instances.
        input_total: Total Step 2 records inspected prior to filtering.
        noise_pool_size: Size of the offline background noise pool used.

    Returns:
        Validated Step3VirtualizationReport.
    """
    buckets: dict[str, Counter[str]] = {
        key: Counter()
        for key in ("domain", "split", "core_type", "core_cov", "aug_type", "noise_type")
    }
    split_groups: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    totals: Counter[str] = Counter()

    for rec in records:
        _accumulate_report_record(rec, buckets, split_groups, totals)

    tr, va, te = split_groups["train"], split_groups["val"], split_groups["test"]
    overlap = (tr & va) | (tr & te) | (va & te)
    return Step3VirtualizationReport(
        input_step2_documents=input_total,
        skipped_no_pii_documents=input_total - len(records),
        total_output_documents=len(records),
        total_unique_groups=len(tr | va | te),
        group_overlap_across_splits=len(overlap),
        noise_pool_size=noise_pool_size,
        total_core_entities=totals["virt"] + totals["aug"],
        virtualized_entities=totals["virt"],
        core_augmented_entities=totals["aug"],
        total_noise_entities=len(records),
        offset_integrity_failures=totals["offset_err"],
        noise_collision_count=totals["noise_col"],
        canonical_consistency_failures=totals["canon_err"],
        counts_by_domain=dict(sorted(buckets["domain"].items())),
        counts_by_split=dict(sorted(buckets["split"].items())),
        core_counts_by_pii_type=dict(sorted(buckets["core_type"].items())),
        core_doc_coverage_by_pii_type=dict(sorted(buckets["core_cov"].items())),
        augmented_counts_by_pii_type=dict(sorted(buckets["aug_type"].items())),
        noise_counts_by_pii_type=dict(sorted(buckets["noise_type"].items())),
        length_summary=_compute_length_summary([len(rec.text) for rec in records]),
    )


def _save_step3_outputs(
    records: Sequence[Step3DocumentRecord],
    report: Step3VirtualizationReport,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Atomically write step3_virtualized.jsonl and step3_report.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / "step3_virtualized.jsonl"
    report_path = output_dir / "step3_report.json"
    tmp_jsonl = output_dir / "step3_virtualized.jsonl.tmp"
    tmp_report = output_dir / "step3_report.json.tmp"

    try:
        with tmp_jsonl.open("w", encoding="utf-8") as handle:
            for rec in records:
                handle.write(rec.model_dump_json() + "\n")
        tmp_jsonl.replace(jsonl_path)

        payload = json.dumps(report.model_dump(), ensure_ascii=False, indent=2)
        tmp_report.write_text(payload + "\n", encoding="utf-8")
        tmp_report.replace(report_path)
    except OSError as exc:
        raise CheckpointError(f"Failed to persist Step 3 outputs in '{output_dir}'.") from exc
    return jsonl_path, report_path


def _transform_documents(
    pii_docs: Sequence[Step2DocumentRecord],
    aug_plan: dict[str, PIIType],
    pool: Sequence[NoisePoolEntry],
    seed: int,
) -> list[Step3DocumentRecord]:
    """Virtualize, optionally augment, and pair offline noise for all PII-bearing docs."""
    generator = VirtualPIIGenerator(seed=seed)
    aug_rng = random.Random(seed + 400)
    output_records: list[Step3DocumentRecord] = []
    pool_cursor = 0

    for idx, rec in enumerate(pii_docs, start=1):
        text, entities, used_values = virtualize_document(rec, generator)
        if rec.doc_id in aug_plan:
            text, entities = _append_core_augmentation(
                text, entities, used_values, aug_plan[rec.doc_id], rec, generator, aug_rng
            )
        injected_noise, pool_cursor = _pick_collision_free_noise(
            text, used_values, len(entities) + 1, pool, pool_cursor
        )
        output_records.append(
            Step3DocumentRecord(
                doc_id=rec.doc_id, group_id=rec.group_id, split=rec.split,
                domain=rec.domain, source_dataset=rec.source_dataset,
                text=text, entities=entities, injected_noise=injected_noise,
            )
        )
        if idx % 1000 == 0 or idx == len(pii_docs):
            LOGGER.info("Step 3 progress | processed=%d/%d", idx, len(pii_docs))
    return output_records


def run_step3_pipeline(
    input_path: Path = INTERMEDIATE_DATA_DIR / "step2_detected.jsonl",
    output_dir: Path = INTERMEDIATE_DATA_DIR,
    noise_pool_path: Path = RESOURCES_DATA_DIR / "background_noise_pool.jsonl",
    noise_pool_size: int = NOISE_POOL_SIZE,
    rare_augment_targets: dict[str, int] | None = None,
    seed: int = RANDOM_SEED,
) -> Step3VirtualizationReport:
    """Execute Step 3 virtual PII substitution, rare-type augmentation, and noise pairing.

    Args:
        input_path: Path to Step 2 step2_detected.jsonl.
        output_dir: Directory for step3_virtualized.jsonl and step3_report.json.
        noise_pool_path: Path to persistent 5,000-entry offline noise pool JSONL.
        noise_pool_size: Number of unique entries in the offline noise pool.
        rare_augment_targets: Optional override for rare-type core augmentation quotas.
        seed: Deterministic random seed.

    Returns:
        Validated Step3VirtualizationReport.
    """
    if not input_path.exists():
        raise DataIngestionError(f"Step 2 input file not found: '{input_path}'.")
    raw_lines = input_path.read_text(encoding="utf-8").splitlines()
    step2_all = [Step2DocumentRecord.model_validate_json(ln) for ln in raw_lines if ln.strip()]
    pii_docs = [rec for rec in step2_all if rec.entities]

    pool = build_or_load_noise_pool(pool_path=noise_pool_path, size=noise_pool_size, seed=seed)
    targets = STEP3_RARE_AUGMENT_TARGETS if rare_augment_targets is None else rare_augment_targets
    aug_plan = _select_augmentation_plan(pii_docs, targets=targets, seed=seed)

    LOGGER.info(
        "Starting Step 3 | input=%d | pii_docs=%d | planned_aug=%d | noise_pool=%d",
        len(step2_all), len(pii_docs), len(aug_plan), len(pool),
    )
    output_records = _transform_documents(pii_docs, aug_plan, pool, seed=seed)

    report = build_step3_report(output_records, len(step2_all), len(pool))
    has_failure = (
        report.offset_integrity_failures != 0
        or report.canonical_consistency_failures != 0
        or report.noise_collision_count != 0
        or report.group_overlap_across_splits != 0
    )
    if has_failure:
        raise OffsetIntegrityError("Step 3 output failed integrity verification checks.")

    _save_step3_outputs(output_records, report, output_dir=output_dir)
    LOGGER.info(
        "Step 3 completed | docs=%d | core=%d (aug=%d) | noise=%d",
        report.total_output_documents, report.total_core_entities,
        report.core_augmented_entities, report.total_noise_entities,
    )
    return report


if __name__ == "__main__":
    run_step3_pipeline()
