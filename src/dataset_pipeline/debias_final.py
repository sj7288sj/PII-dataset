"""Deterministic lexical & positional debiasing for finalized Step 6 resume datasets."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from dataset_pipeline.config import (
    FINAL_DATA_DIR,
    INTERMEDIATE_DATA_DIR,
    RANDOM_SEED,
    TASK_AWARE_PII_TYPES,
)
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError, OffsetIntegrityError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.schemas import (
    Step3DocumentRecord,
    Step5LabeledEntity,
    Step6JudgedRecord,
    Step6JudgeReport,
)
from dataset_pipeline.step6_judge_split import flatten_for_classifier

LOGGER = get_pipeline_logger(__name__)

SlotPosition = Literal["START", "MIDDLE", "END"]
_SLOTS: tuple[SlotPosition, ...] = ("START", "MIDDLE", "END")
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])\s+(?=[가-힣A-Za-z0-9(\[])")
_BRIDGE_FALLBACK_RE = re.compile(
    r"^(?:참고로|그건\s*그렇고|아\s*그리고|별개로|그\s*외에|그나저나)[,\s]+"
)


class _TextBlock:
    """Self-contained text block paired with local entity offsets."""

    def __init__(self, text: str, entities: list[tuple[Step5LabeledEntity, int, int]]) -> None:
        self.text = text
        self.entities = entities


def _write_jsonl_atomic(records: Sequence[BaseModel], path: Path) -> None:
    """Atomically serialize Pydantic models to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".jsonl.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for item in records:
                handle.write(item.model_dump_json() + "\n")
        tmp_path.replace(path)
    except OSError as exc:
        raise CheckpointError(f"Failed writing JSONL file '{path}'.") from exc


def _load_step3_noise_map(step3_path: Path) -> dict[str, str]:
    """Load exact Step 3 background_noise strings keyed by doc_id."""
    if not step3_path.exists():
        raise DataIngestionError(f"Step 3 file not found: '{step3_path}'.")
    noise_map: dict[str, str] = {}
    for line in step3_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = Step3DocumentRecord.model_validate_json(line)
            noise_map[rec.doc_id] = rec.injected_noise.background_noise
    return noise_map


def _strip_noise_bridge(
    line_text: str,
    local_entities: list[tuple[Step5LabeledEntity, int, int]],
    canonical_bg_noise: str | None,
) -> _TextBlock:
    """Remove Step 4 discourse bridge prefix from a NOISE line with exact offset adjustment."""
    if canonical_bg_noise and canonical_bg_noise in line_text:
        idx = line_text.index(canonical_bg_noise)
        clean_text = canonical_bg_noise
        shift = idx
    else:
        match = _BRIDGE_FALLBACK_RE.match(line_text)
        shift = match.end() if match else 0
        clean_text = line_text[shift:]

    adjusted: list[tuple[Step5LabeledEntity, int, int]] = []
    for ent, rel_s, rel_e in local_entities:
        ns, ne = rel_s - shift, rel_e - shift
        if ns < 0 or ne > len(clean_text) or clean_text[ns:ne] != line_text[rel_s:rel_e]:
            raise OffsetIntegrityError(
                f"Bridge strip shifted entity '{ent.entity_id}' out of bounds."
            )
        adjusted.append((ent, ns, ne))
    return _TextBlock(clean_text, adjusted)


def _extract_document_blocks(
    rec: Step6JudgedRecord,
    canonical_bg_noise: str | None,
) -> tuple[_TextBlock, _TextBlock | None, _TextBlock | None]:
    """Split a finalized document into (base_block, core_augmented_block, noise_block)."""
    lines = rec.text.split("\n")
    base_parts: list[str] = []
    base_ents: list[tuple[Step5LabeledEntity, int, int]] = []
    aug_block: _TextBlock | None = None
    noise_block: _TextBlock | None = None

    cursor = 0
    base_cursor = 0
    for ln in lines:
        ls, le = cursor, cursor + len(ln)
        line_ents = [
            (e, e.start - ls, e.end - ls) for e in rec.entities if ls <= e.start and e.end <= le
        ]
        origins = {e.origin for e, _, _ in line_ents}
        is_noise_line = origins == {"NOISE"} or (
            canonical_bg_noise is not None and canonical_bg_noise in ln and "NOISE" in origins
        )
        is_aug_line = origins == {"CORE_AUGMENTED"}

        if is_noise_line and noise_block is None:
            noise_block = _strip_noise_bridge(ln, line_ents, canonical_bg_noise)
        elif is_aug_line and aug_block is None:
            aug_block = _TextBlock(ln, line_ents)
        else:
            if base_parts:
                base_cursor += 1  # account for '\n' joiner
            for ent, rel_s, rel_e in line_ents:
                base_ents.append((ent, base_cursor + rel_s, base_cursor + rel_e))
            base_parts.append(ln)
            base_cursor += len(ln)
        cursor = le + 1

    return _TextBlock("\n".join(base_parts), base_ents), aug_block, noise_block


def _find_safe_middle_split(base: _TextBlock) -> int | None:
    """Find a newline or sentence boundary near midpoint strictly outside all entity spans."""
    length = len(base.text)
    if length < 60:
        return None
    low, high, mid = int(length * 0.20), int(length * 0.80), length / 2.0

    def _is_outside_entities(pos: int) -> bool:
        return all(pos <= s or pos >= e for _, s, e in base.entities)

    nl_candidates = [
        m.start()
        for m in re.finditer(r"\n", base.text)
        if low <= m.start() <= high and _is_outside_entities(m.start())
    ]
    if nl_candidates:
        return min(nl_candidates, key=lambda p: abs(p - mid))

    sent_candidates = [
        m.start()
        for m in _SENTENCE_BREAK_RE.finditer(base.text)
        if low <= m.start() <= high and _is_outside_entities(m.start())
    ]
    if sent_candidates:
        return min(sent_candidates, key=lambda p: abs(p - mid))
    return None


def _split_base_at(base: _TextBlock, split_pos: int) -> tuple[_TextBlock, _TextBlock]:
    """Split base text cleanly into (left_block, right_block) skipping the delimiter."""
    left_raw = base.text[:split_pos]
    sep_len = 1 if base.text[split_pos : split_pos + 1] in ("\n", " ") else 0
    right_start = split_pos + sep_len
    while right_start < len(base.text) and base.text[right_start] == " ":
        right_start += 1
    right_raw = base.text[right_start:]

    left_ents = [(e, s, en) for e, s, en in base.entities if en <= split_pos]
    right_ents = [
        (e, s - right_start, en - right_start) for e, s, en in base.entities if s >= right_start
    ]
    if len(left_ents) + len(right_ents) != len(base.entities):
        raise OffsetIntegrityError("Middle split intersected an entity span.")
    return _TextBlock(left_raw, left_ents), _TextBlock(right_raw, right_ents)


def _join_blocks(blocks: Sequence[_TextBlock]) -> tuple[str, list[Step5LabeledEntity]]:
    """Join text blocks with newlines, recompute absolute offsets, and sort/reindex entities."""
    parts: list[str] = []
    positioned: list[tuple[int, int, Step5LabeledEntity]] = []
    cursor = 0
    for block in blocks:
        if not block.text:
            continue
        if parts:
            cursor += 1
        for ent, rel_s, rel_e in block.entities:
            positioned.append((cursor + rel_s, cursor + rel_e, ent))
        parts.append(block.text)
        cursor += len(block.text)

    full_text = "\n".join(parts)
    positioned.sort(key=lambda item: (item[0], item[1]))
    rebuilt: list[Step5LabeledEntity] = []
    for idx, (abs_s, abs_e, ent) in enumerate(positioned, start=1):
        rebuilt.append(
            ent.model_copy(update={"entity_id": f"E{idx:03d}", "start": abs_s, "end": abs_e})
        )
    return full_text, rebuilt


def debias_single_record(
    rec: Step6JudgedRecord,
    canonical_bg_noise: str | None,
    noise_slot: SlotPosition,
    aug_slot: SlotPosition,
    noise_first_on_tie: bool,
) -> Step6JudgedRecord:
    """Strip noise bridge and relocate NOISE/CORE_AUGMENTED blocks with exact offset checks."""
    orig_surfaces = Counter(
        (rec.text[e.start : e.end], e.type, e.action, e.origin, e.canonical_id)
        for e in rec.entities
    )
    base, aug_block, noise_block = _extract_document_blocks(rec, canonical_bg_noise)

    need_mid = (noise_block is not None and noise_slot == "MIDDLE") or (
        aug_block is not None and aug_slot == "MIDDLE"
    )
    mid_pos = _find_safe_middle_split(base) if need_mid else None
    eff_noise_slot: SlotPosition = (
        ("START" if noise_first_on_tie else "END")
        if (noise_slot == "MIDDLE" and mid_pos is None)
        else noise_slot
    )
    eff_aug_slot: SlotPosition = (
        ("END" if noise_first_on_tie else "START")
        if (aug_slot == "MIDDLE" and mid_pos is None)
        else aug_slot
    )

    slot_blocks: dict[SlotPosition, list[_TextBlock]] = {"START": [], "MIDDLE": [], "END": []}
    pair: list[tuple[SlotPosition, _TextBlock | None]] = (
        [(eff_noise_slot, noise_block), (eff_aug_slot, aug_block)]
        if noise_first_on_tie
        else [(eff_aug_slot, aug_block), (eff_noise_slot, noise_block)]
    )
    for slot, blk in pair:
        if blk is not None:
            slot_blocks[slot].append(blk)

    ordered: list[_TextBlock] = [*slot_blocks["START"]]
    if mid_pos is not None and slot_blocks["MIDDLE"]:
        left_b, right_b = _split_base_at(base, mid_pos)
        ordered.extend([left_b, *slot_blocks["MIDDLE"], right_b])
    else:
        ordered.append(base)
    ordered.extend(slot_blocks["END"])

    new_text, new_entities = _join_blocks(ordered)
    new_surfaces = Counter(
        (new_text[e.start : e.end], e.type, e.action, e.origin, e.canonical_id)
        for e in new_entities
    )
    if new_surfaces != orig_surfaces:
        raise OffsetIntegrityError(
            f"Entity surface multiset mismatch after debiasing sample '{rec.sample_id}'."
        )
    return rec.model_copy(update={"text": new_text, "entities": new_entities})


def _balanced_slot_schedule(count: int, rng: random.Random) -> list[SlotPosition]:
    """Generate a shuffled schedule balanced equally across START, MIDDLE, and END."""
    slots: list[SlotPosition] = [_SLOTS[i % 3] for i in range(count)]
    rng.shuffle(slots)
    return slots


def _compute_position_metrics(records: Sequence[Step6JudgedRecord]) -> dict[str, dict[str, float]]:
    """Measure start-20% / mid-60% / end-20% document position ratios by entity origin."""
    by_origin: dict[str, list[float]] = defaultdict(list)
    for rec in records:
        doc_len = max(1, len(rec.text))
        for ent in rec.entities:
            by_origin[ent.origin].append(ent.start / doc_len)
    metrics: dict[str, dict[str, float]] = {}
    for orig, vals in sorted(by_origin.items()):
        n = max(1, len(vals))
        metrics[orig] = {
            "count": float(len(vals)),
            "start20_pct": round(sum(1 for v in vals if v <= 0.20) / n * 100, 1),
            "mid60_pct": round(sum(1 for v in vals if 0.20 < v < 0.80) / n * 100, 1),
            "end20_pct": round(sum(1 for v in vals if v >= 0.80) / n * 100, 1),
            "mean_pos": round(sum(vals) / n, 3),
        }
    return metrics


def _debias_split_file(
    split_path: Path,
    noise_map: dict[str, str],
    rng: random.Random,
) -> tuple[list[Step6JudgedRecord], list[Step6JudgedRecord]]:
    """Load, debias, and atomically overwrite one split JSONL file."""
    if not split_path.exists():
        raise DataIngestionError(f"Final split file missing: '{split_path}'.")
    recs = [
        Step6JudgedRecord.model_validate_json(ln)
        for ln in split_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    noise_slots = _balanced_slot_schedule(len(recs), rng)
    aug_slots = _balanced_slot_schedule(len(recs), rng)
    updated = [
        debias_single_record(
            rec=rec,
            canonical_bg_noise=noise_map.get(rec.doc_id),
            noise_slot=noise_slots[idx],
            aug_slot=aug_slots[idx],
            noise_first_on_tie=(idx % 2 == 0),
        )
        for idx, rec in enumerate(recs)
    ]
    _write_jsonl_atomic(updated, split_path)
    return recs, updated


def debias_final_dataset(
    final_dir: Path = FINAL_DATA_DIR,
    step3_path: Path = INTERMEDIATE_DATA_DIR / "step3_virtualized.jsonl",
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Debias finalized train/val/test JSONLs, rebuild flattened_entities, and verify invariants."""
    noise_map = _load_step3_noise_map(step3_path)
    rng = random.Random(seed)
    all_before: list[Step6JudgedRecord] = []
    all_after: list[Step6JudgedRecord] = []

    for split_name in ("train", "val", "test"):
        before, after = _debias_split_file(final_dir / f"{split_name}.jsonl", noise_map, rng)
        all_before.extend(before)
        all_after.extend(after)

    flattened = flatten_for_classifier(sorted(all_after, key=lambda r: r.sample_id))
    _write_jsonl_atomic(flattened, final_dir / "flattened_entities.jsonl")

    report_path = final_dir / "step6_report.json"
    if report_path.exists():
        rep = Step6JudgeReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        if rep.flattened_entity_samples != len(flattened):
            raise CheckpointError(
                f"Flattened count mismatch: {rep.flattened_entity_samples} vs {len(flattened)}."
            )

    pos_before = _compute_position_metrics(all_before)
    pos_after = _compute_position_metrics(all_after)
    LOGGER.info(
        "Final dataset debiased | docs=%d | flattened=%d | noise_end20=%.1f%%->%.1f%%",
        len(all_after),
        len(flattened),
        pos_before.get("NOISE", {}).get("end20_pct", 0.0),
        pos_after.get("NOISE", {}).get("end20_pct", 0.0),
    )
    return {
        "total_docs": len(all_after),
        "total_flattened": len(flattened),
        "doc_pos_before": pos_before,
        "doc_pos_after": pos_after,
        "task_aware_types": len(TASK_AWARE_PII_TYPES),
    }


def main() -> None:
    """CLI entrypoint to run deterministic lexical & positional debiasing on data/final/."""
    parser = argparse.ArgumentParser(description="Debias finalized Step 6 resume dataset")
    parser.add_argument("--final-dir", type=Path, default=FINAL_DATA_DIR)
    parser.add_argument(
        "--step3-path",
        type=Path,
        default=INTERMEDIATE_DATA_DIR / "step3_virtualized.jsonl",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    summary = debias_final_dataset(
        final_dir=args.final_dir,
        step3_path=args.step3_path,
        seed=args.seed,
    )
    LOGGER.info("Debias summary: %s", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
