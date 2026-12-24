"""Step 5B: KcELECTRA-BERTScore + kiwipiepy/korouge scoring and 3-class policy labeling."""

import json
import os
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import torch
from kiwipiepy import Kiwi
from korouge_score import rouge_scorer

from dataset_pipeline.config import (
    BERTSCORE_MODEL,
    BERTSCORE_NUM_LAYERS,
    BERTSCORE_WEIGHT,
    HIGH_RISK_PII_TYPES,
    INSUFFICIENT_INFO_TOKEN,
    INTERMEDIATE_DATA_DIR,
    LONG_TEXT_DILUTION_ABSTRACT_GUARD,
    ROUGEL_WEIGHT,
    T1_PERSON_NO_RETAIN_GUARD,
    T3_VALUE_EXTRACTION_RETAIN_OVERRIDE,
    T4_EXACT_MATCH_OVERRIDE,
    T5_ABSTRACT_BERT_RECOVERY_FLOOR,
    T5_ABSTRACT_PARAPHRASE_GUARD,
    UNUSED_ENTITY_BERT_FLOOR,
    UNUSED_ENTITY_SEMANTIC_REDACT_GUARD,
    UTILITY_DELTA,
    UTILITY_TAU,
)
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.schemas import (
    CanonicalSimulationRaw,
    EntityOracleScore,
    PolicyAction,
    Step4SynthesizedRecord,
    Step5ARawRecord,
    Step5LabeledEntity,
    Step5LabeledRecord,
    Step5ScoringReport,
)

LOGGER = get_pipeline_logger(__name__)
_T4_TOKEN_RE = re.compile(r"\b(TRUE|FALSE|UNKNOWN)\b", re.IGNORECASE)
_T3_PUNCT_NORM_RE = re.compile(r"[\s()\[\]{}\-•·.,:]+")


def disable_safetensors_auto_conversion() -> None:
    """Prevent transformers 5.x non-daemon safetensors conversion thread from hanging exit."""
    os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")


disable_safetensors_auto_conversion()


class SimilarityScorer(Protocol):
    """Protocol for computing (S_BERT, S_ROUGE-L) pairs over response strings."""

    def score_pairs(
        self,
        references: Sequence[str],
        candidates: Sequence[str],
    ) -> list[tuple[float, float]]:
        """Return (s_bert_f1, s_rouge_l_f1) for each (reference, candidate) pair."""


def compute_composite_utility(s_bert: float, s_rouge: float) -> float:
    """Compute weighted composite task utility U = 0.6 * S_BERT + 0.4 * S_ROUGE-L.

    Args:
        s_bert: KcELECTRA-BERTScore F1 in [0.0, 1.0].
        s_rouge: kiwipiepy + korouge ROUGE-L F1 in [0.0, 1.0].

    Returns:
        Clamped composite utility score in [0.0, 1.0].
    """
    weighted_bert = BERTSCORE_WEIGHT * s_bert
    weighted_rouge = ROUGEL_WEIGHT * s_rouge
    raw_utility = weighted_bert + weighted_rouge
    return round(max(0.0, min(1.0, raw_utility)), 4)


def decide_policy_action(
    u_redact: float,
    u_abstract: float,
    tau: float = UTILITY_TAU,
    delta: float = UTILITY_DELTA,
) -> PolicyAction:
    """Determine REDACT / ABSTRACT / RETAIN with RETAIN-safe edge-case priority.

    Ensures double-failure cases (u_redact < tau and u_abstract < tau) are always
    labeled RETAIN even when (u_abstract - u_redact) < delta.

    Args:
        u_redact: Task utility retention after entity deletion.
        u_abstract: Task utility retention after pseudonymization + reverse substitution.
        tau: Acceptable utility retention threshold (default 0.85).
        delta: Minimum meaningful improvement over redaction (default 0.05).

    Returns:
        PolicyAction ('REDACT', 'ABSTRACT', or 'RETAIN').
    """
    redact_preserves_utility = u_redact >= tau
    if redact_preserves_utility:
        return "REDACT"

    abstract_recovers_utility = u_abstract >= tau
    if abstract_recovers_utility:
        improvement = round(u_abstract - u_redact, 6)
        if improvement < delta:
            return "REDACT"
        return "ABSTRACT"

    return "RETAIN"


def _normalize_t4_token(response: str) -> str:
    """Extract canonical T4 decision token (TRUE / FALSE / UNKNOWN / INSUFFICIENT)."""
    stripped = response.strip()
    if INSUFFICIENT_INFO_TOKEN in stripped:
        return INSUFFICIENT_INFO_TOKEN
    match = _T4_TOKEN_RE.search(stripped)
    if match:
        return match.group(1).upper()
    return stripped.upper()


def _adjust_utility_for_special_cases(
    task_type: str,
    y_orig: str,
    y_mod: str,
    s_bert: float,
    s_rouge: float,
    t4_exact_override: bool,
) -> tuple[float, bool]:
    """Compute final utility applying exact-match, INSUFFICIENT_INFO, and T4 guards."""
    orig_clean = y_orig.strip()
    mod_clean = y_mod.strip()

    if orig_clean == mod_clean and orig_clean:
        return 1.0, False

    if (
        task_type == "T3"
        and orig_clean
        and mod_clean
        and _T3_PUNCT_NORM_RE.sub("", orig_clean) == _T3_PUNCT_NORM_RE.sub("", mod_clean)
    ):
        return 1.0, False

    orig_insuff = INSUFFICIENT_INFO_TOKEN in orig_clean
    mod_insuff = INSUFFICIENT_INFO_TOKEN in mod_clean
    if orig_insuff != mod_insuff:
        return 0.0, False

    if t4_exact_override and task_type == "T4":
        exact_equal = _normalize_t4_token(orig_clean) == _normalize_t4_token(mod_clean)
        return (1.0 if exact_equal else 0.0), True

    return compute_composite_utility(s_bert, s_rouge), False


def _apply_t3_value_extraction_override(
    task_type: str,
    sim: CanonicalSimulationRaw,
    surface_value: str,
    u_redact: float,
    u_abstract: float,
    t3_override: bool,
) -> tuple[float, float, bool]:
    """Disallow reverse substitution when T3 directly extracts an entity's raw value."""
    if not t3_override or task_type != "T3" or not sim.abstract_contains_placeholder:
        return u_redact, u_abstract, False

    redact_lost_value = bool(surface_value) and (surface_value not in sim.y_redact)
    extracted_in_orig = sim.orig_contains_value and redact_lost_value
    if not extracted_in_orig and u_redact >= UTILITY_TAU:
        return u_redact, u_abstract, False

    adjusted_u_redact = 0.0 if (extracted_in_orig and u_redact >= UTILITY_TAU) else u_redact
    return adjusted_u_redact, 0.0, True


def _is_unused_paraphrase_drift(
    task_type: str,
    y_orig: str,
    sim: CanonicalSimulationRaw,
    s_bert_redact: float,
    guard_enabled: bool,
    is_noise: bool = False,
) -> bool:
    """Detect benign phrasing/format jitter on entities unused in both Y_orig and Y_abstract."""
    if not guard_enabled:
        return False
    if sim.orig_contains_value or sim.abstract_contains_placeholder:
        return False
    if INSUFFICIENT_INFO_TOKEN in y_orig or INSUFFICIENT_INFO_TOKEN in sim.y_redact:
        return False
    if is_noise and sim.y_redact.strip() == sim.y_abstract_reversed.strip():
        return True
    if task_type not in ("T1", "T2", "T5"):
        return False
    return s_bert_redact >= UNUSED_ENTITY_BERT_FLOOR


def _is_long_text_dilution_abstract(
    task_type: str,
    sim: CanonicalSimulationRaw,
    surface_value: str,
    u_redact: float,
    u_abstract: float,
    guard_enabled: bool,
) -> bool:
    """Prevent long-output dilution from masking slot-preserving T1/T2 entities as REDACT."""
    if not guard_enabled or task_type not in ("T1", "T2"):
        return False
    if task_type == "T1" and sim.pii_type == "PERSON":
        return False
    if not (sim.orig_contains_value and sim.abstract_contains_placeholder):
        return False
    redact_lost_value = bool(surface_value) and (surface_value not in sim.y_redact)
    is_t1_rev = task_type == "T1" and sim.reverse_sub_hit
    min_abstract = (UTILITY_TAU - 0.05) if is_t1_rev else UTILITY_TAU
    return redact_lost_value and u_redact >= UTILITY_TAU and u_abstract >= min_abstract


def _apply_t1_person_no_retain_guard(
    task_type: str,
    sim: CanonicalSimulationRaw,
    action: PolicyAction,
    u_redact: float,
    u_abstract: float,
    guard_enabled: bool,
) -> PolicyAction:
    """Prevent personal names in T1 summary from ever receiving RETAIN."""
    if not guard_enabled or task_type != "T1" or sim.pii_type != "PERSON" or action != "RETAIN":
        return action
    if sim.abstract_contains_placeholder or (u_abstract - u_redact) >= UTILITY_DELTA:
        return "ABSTRACT"
    return "REDACT"


def _apply_t5_abstract_paraphrase_guard(
    task_type: str,
    sim: CanonicalSimulationRaw,
    action: PolicyAction,
    s_bert_redact: float,
    s_bert_abstract: float,
    guard_enabled: bool,
) -> PolicyAction:
    """Recover T5 ABSTRACT when reverse-sub succeeds semantically despite ROUGE-L jitter."""
    if not guard_enabled or task_type != "T5" or action != "RETAIN":
        return action
    has_rev = sim.orig_contains_value and sim.abstract_contains_placeholder and sim.reverse_sub_hit
    if not has_rev:
        return action
    if INSUFFICIENT_INFO_TOKEN in sim.y_abstract or INSUFFICIENT_INFO_TOKEN in sim.y_redact:
        return action
    semantic_preserved = (
        s_bert_abstract >= T5_ABSTRACT_BERT_RECOVERY_FLOOR
        and s_bert_abstract >= s_bert_redact - 0.01
    )
    return "ABSTRACT" if semantic_preserved else action


class KoreanUtilityScorer:
    """Batched KcELECTRA-BERTScore + kiwipiepy morphological korouge-score evaluator."""

    def __init__(
        self,
        bert_model: str = BERTSCORE_MODEL,
        num_layers: int = BERTSCORE_NUM_LAYERS,
    ) -> None:
        disable_safetensors_auto_conversion()
        from bert_score import BERTScorer

        self._device = "mps" if torch.backends.mps.is_available() else "cpu"
        LOGGER.info(
            "Loading Step 5B scorers | bert=%s | device=%s", bert_model, self._device
        )
        self._kiwi = Kiwi()
        self._rouge = rouge_scorer.RougeScorer(["rougeL"])
        self._bert = BERTScorer(
            model_type=bert_model,
            num_layers=num_layers,
            lang="ko",
            rescale_with_baseline=False,
            device=self._device,
        )

    def _morph_tokenize(self, text: str) -> str:
        """Segment Korean text into space-delimited morphemes via kiwipiepy."""
        stripped = text.strip()
        if not stripped:
            return ""
        tokens = [tok.form for tok in self._kiwi.tokenize(stripped)]
        return " ".join(tokens)

    def score_pairs(
        self,
        references: Sequence[str],
        candidates: Sequence[str],
    ) -> list[tuple[float, float]]:
        """Score all (reference, candidate) pairs in one batched KcELECTRA forward pass."""
        if not references:
            return []

        safe_refs = [r.strip() or "없음" for r in references]
        safe_cands = [c.strip() or "없음" for c in candidates]
        _, _, f1_tensor = self._bert.score(safe_cands, safe_refs, batch_size=32, verbose=False)
        bert_f1s: list[float] = [float(val) for val in f1_tensor.tolist()]

        results: list[tuple[float, float]] = []
        for ref, cand, b_score in zip(references, candidates, bert_f1s, strict=True):
            if not ref.strip() or not cand.strip():
                r_score = 1.0 if ref.strip() == cand.strip() else 0.0
                b_clamped = 1.0 if ref.strip() == cand.strip() else 0.0
            else:
                m_ref = self._morph_tokenize(ref)
                m_cand = self._morph_tokenize(cand)
                r_score = float(self._rouge.score(m_ref, m_cand)["rougeL"].fmeasure)
                b_clamped = max(0.0, min(1.0, b_score))
            results.append((round(b_clamped, 4), round(max(0.0, min(1.0, r_score)), 4)))
        return results


def _resolve_canonical_decisions(
    s4: Step4SynthesizedRecord,
    raw_rec: Step5ARawRecord,
    score_lookup: dict[tuple[str, str, str], tuple[float, float]],
    t4_exact_override: bool,
    t3_value_extraction_override: bool,
    unused_semantic_guard: bool = UNUSED_ENTITY_SEMANTIC_REDACT_GUARD,
    dilution_abstract_guard: bool = LONG_TEXT_DILUTION_ABSTRACT_GUARD,
) -> dict[str, tuple[PolicyAction, EntityOracleScore]]:
    """Compute final utility scores and 3-class decisions per canonical group."""
    canon_surface: dict[str, str] = {}
    canon_is_noise: dict[str, bool] = {}
    for ent in s4.entities:
        canon_surface.setdefault(ent.canonical_id, s4.text[ent.start : ent.end])
        canon_is_noise[ent.canonical_id] = (
            canon_is_noise.get(ent.canonical_id, True) and ent.origin == "NOISE"
        )

    decisions: dict[str, tuple[PolicyAction, EntityOracleScore]] = {}
    for sim in raw_rec.simulations:
        sb_r, sr_r = score_lookup[(raw_rec.sample_id, sim.canonical_id, "redact")]
        sb_a, sr_a = score_lookup[(raw_rec.sample_id, sim.canonical_id, "abstract")]
        u_r, ov_r = _adjust_utility_for_special_cases(
            raw_rec.task_type, raw_rec.y_orig, sim.y_redact, sb_r, sr_r, t4_exact_override
        )
        u_a, ov_a = _adjust_utility_for_special_cases(
            raw_rec.task_type, raw_rec.y_orig, sim.y_abstract_reversed,
            sb_a, sr_a, t4_exact_override,
        )
        surface = canon_surface.get(sim.canonical_id, "")
        u_r, u_a, t3_ov = _apply_t3_value_extraction_override(
            raw_rec.task_type, sim, surface, u_r, u_a, t3_value_extraction_override,
        )
        base_action = decide_policy_action(u_r, u_a)
        unused_ov = base_action != "REDACT" and _is_unused_paraphrase_drift(
            raw_rec.task_type,
            raw_rec.y_orig,
            sim,
            sb_r,
            unused_semantic_guard,
            is_noise=canon_is_noise.get(sim.canonical_id, False),
        )
        dilution_ov = base_action == "REDACT" and _is_long_text_dilution_abstract(
            raw_rec.task_type, sim, surface, u_r, u_a, dilution_abstract_guard
        )
        action: PolicyAction = (
            "REDACT" if unused_ov else ("ABSTRACT" if dilution_ov else base_action)
        )
        action = _apply_t1_person_no_retain_guard(
            raw_rec.task_type, sim, action, u_r, u_a, T1_PERSON_NO_RETAIN_GUARD
        )
        action = _apply_t5_abstract_paraphrase_guard(
            raw_rec.task_type, sim, action, sb_r, sb_a, T5_ABSTRACT_PARAPHRASE_GUARD
        )
        decisions[sim.canonical_id] = (
            action,
            EntityOracleScore(
                u_redact=u_r, u_abstract=u_a,
                s_bert_redact=sb_r, s_rouge_redact=sr_r,
                s_bert_abstract=sb_a, s_rouge_abstract=sr_a,
                reverse_sub_hit=sim.reverse_sub_hit,
                t3_value_extraction_override=t3_ov,
                t4_exact_override=ov_r or ov_a,
                unused_semantic_redact_override=unused_ov,
                dilution_abstract_override=dilution_ov,
            ),
        )
    return decisions


def _build_labeled_record_for_sample(
    s4: Step4SynthesizedRecord,
    raw_rec: Step5ARawRecord,
    score_lookup: dict[tuple[str, str, str], tuple[float, float]],
    t4_exact_override: bool,
    t3_value_extraction_override: bool,
) -> Step5LabeledRecord:
    """Resolve canonical scores and assign per-entity actions for one sample."""
    canon_decision = _resolve_canonical_decisions(
        s4, raw_rec, score_lookup, t4_exact_override, t3_value_extraction_override
    )
    labeled_ents: list[Step5LabeledEntity] = []
    for ent in s4.entities:
        if ent.type in HIGH_RISK_PII_TYPES:
            labeled_ents.append(
                Step5LabeledEntity(
                    entity_id=ent.entity_id, type=ent.type, action="REDACT",
                    decision_source="SECURITY_RULE", start=ent.start, end=ent.end,
                    canonical_id=ent.canonical_id, origin=ent.origin, oracle_score=None,
                )
            )
        else:
            act, score_obj = canon_decision[ent.canonical_id]
            labeled_ents.append(
                Step5LabeledEntity(
                    entity_id=ent.entity_id, type=ent.type, action=act,
                    decision_source="TASK_AWARE", start=ent.start, end=ent.end,
                    canonical_id=ent.canonical_id, origin=ent.origin, oracle_score=score_obj,
                )
            )
    return Step5LabeledRecord(
        sample_id=s4.sample_id, doc_id=s4.doc_id, group_id=s4.group_id,
        split=s4.split, domain=s4.domain, task_type=s4.task_type,
        task_text=s4.task_text, text=s4.text, entities=labeled_ents,
    )


def score_and_label_records(
    step4_by_id: dict[str, Step4SynthesizedRecord],
    step5a_records: Sequence[Step5ARawRecord],
    scorer: SimilarityScorer,
    t4_exact_override: bool = T4_EXACT_MATCH_OVERRIDE,
    t3_value_extraction_override: bool = T3_VALUE_EXTRACTION_RETAIN_OVERRIDE,
) -> list[Step5LabeledRecord]:
    """Compute batched scores for all Step 5A simulations and emit labeled Step 5B records."""
    refs: list[str] = []
    cands: list[str] = []
    pair_keys: list[tuple[str, str, str]] = []

    for rec in step5a_records:
        for sim in rec.simulations:
            refs.append(rec.y_orig)
            cands.append(sim.y_redact)
            pair_keys.append((rec.sample_id, sim.canonical_id, "redact"))
            refs.append(rec.y_orig)
            cands.append(sim.y_abstract_reversed)
            pair_keys.append((rec.sample_id, sim.canonical_id, "abstract"))

    raw_scores = scorer.score_pairs(refs, cands)
    score_lookup: dict[tuple[str, str, str], tuple[float, float]] = dict(
        zip(pair_keys, raw_scores, strict=True)
    )
    return [
        _build_labeled_record_for_sample(
            step4_by_id[raw_rec.sample_id],
            raw_rec,
            score_lookup,
            t4_exact_override,
            t3_value_extraction_override,
        )
        for raw_rec in step5a_records
    ]


def build_step5_report(records: Sequence[Step5LabeledRecord]) -> Step5ScoringReport:
    """Summarize 3-class policy distributions and score diagnostics across Step 5B."""
    action_cnt: Counter[str] = Counter()
    task_action: dict[str, Counter[str]] = {}
    pii_action: dict[str, Counter[str]] = {}
    u_redacts: list[float] = []
    u_abstracts: list[float] = []
    hr_cnt = ta_cnt = t3_ov = t4_ov = unused_ov = dil_ov = rev_hits = 0

    for rec in records:
        for ent in rec.entities:
            action_cnt[ent.action] += 1
            task_action.setdefault(rec.task_type, Counter())[ent.action] += 1
            pii_action.setdefault(ent.type, Counter())[ent.action] += 1
            if ent.decision_source == "SECURITY_RULE":
                hr_cnt += 1
                continue
            ta_cnt += 1
            if ent.oracle_score is not None:
                u_redacts.append(ent.oracle_score.u_redact)
                u_abstracts.append(ent.oracle_score.u_abstract)
                t3_ov += int(ent.oracle_score.t3_value_extraction_override)
                t4_ov += int(ent.oracle_score.t4_exact_override)
                unused_ov += int(ent.oracle_score.unused_semantic_redact_override)
                dil_ov += int(ent.oracle_score.dilution_abstract_override)
                rev_hits += int(ent.oracle_score.reverse_sub_hit)

    return Step5ScoringReport(
        total_samples=len(records),
        total_entities=hr_cnt + ta_cnt,
        high_risk_entities=hr_cnt,
        task_aware_entities=ta_cnt,
        counts_by_action=dict(sorted(action_cnt.items())),
        counts_by_task_and_action={
            k: dict(sorted(v.items())) for k, v in sorted(task_action.items())
        },
        counts_by_pii_and_action={
            k: dict(sorted(v.items())) for k, v in sorted(pii_action.items())
        },
        t3_value_extraction_override_count=t3_ov,
        t4_exact_override_count=t4_ov,
        unused_semantic_redact_override_count=unused_ov,
        dilution_abstract_override_count=dil_ov,
        mean_u_redact=round(sum(u_redacts) / max(1, len(u_redacts)), 4),
        mean_u_abstract=round(sum(u_abstracts) / max(1, len(u_abstracts)), 4),
        reverse_sub_hit_rate=round(rev_hits / max(1, ta_cnt), 4),
    )


def run_step5b_scoring(
    step4_path: Path = INTERMEDIATE_DATA_DIR / "step4_synthesized.jsonl",
    step5a_path: Path = INTERMEDIATE_DATA_DIR / "step5a_oracle_raw.jsonl",
    output_dir: Path = INTERMEDIATE_DATA_DIR,
    scorer: SimilarityScorer | None = None,
    t4_exact_override: bool = T4_EXACT_MATCH_OVERRIDE,
    t3_value_extraction_override: bool = T3_VALUE_EXTRACTION_RETAIN_OVERRIDE,
) -> Step5ScoringReport:
    """Execute Step 5B scoring & policy labeling from Step 5A raw checkpoints."""
    if not step4_path.exists() or not step5a_path.exists():
        raise DataIngestionError("Step 4 or Step 5A checkpoint is missing for Step 5B.")

    step4_by_id = {
        rec.sample_id: rec
        for ln in step4_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
        for rec in (Step4SynthesizedRecord.model_validate_json(ln),)
    }
    step5a_recs = [
        Step5ARawRecord.model_validate_json(ln)
        for ln in step5a_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    active_scorer = scorer if scorer is not None else KoreanUtilityScorer()
    labeled = score_and_label_records(
        step4_by_id,
        step5a_recs,
        active_scorer,
        t4_exact_override=t4_exact_override,
        t3_value_extraction_override=t3_value_extraction_override,
    )
    report = build_step5_report(labeled)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = output_dir / "step5b_labeled.jsonl"
    report_path = output_dir / "step5_report.json"
    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")
    tmp_rep = report_path.with_suffix(".json.tmp")
    try:
        with tmp_jsonl.open("w", encoding="utf-8") as handle:
            for rec in labeled:
                handle.write(rec.model_dump_json() + "\n")
        tmp_jsonl.replace(out_jsonl)
        tmp_rep.write_text(
            json.dumps(report.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        tmp_rep.replace(report_path)
    except OSError as exc:
        raise CheckpointError(f"Failed saving Step 5B outputs in '{output_dir}'.") from exc

    LOGGER.info(
        "Step 5B done | samples=%d | actions=%s | mean_u_r=%.3f | mean_u_a=%.3f",
        report.total_samples, report.counts_by_action, report.mean_u_redact, report.mean_u_abstract,
    )
    return report


if __name__ == "__main__":
    run_step5b_scoring()
