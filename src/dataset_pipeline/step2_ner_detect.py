"""Step 2: Local KoPII RoBERTa Base + Regex PII detection, filtering, and profiling."""

import json
import re
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from dataset_pipeline.config import (
    HIGH_RISK_PII_TYPES,
    INTERMEDIATE_DATA_DIR,
    KOPII_LABEL_MAP,
    KOPII_NER_MODEL,
    NER_BATCH_SIZE,
    NER_MAX_LENGTH,
    NER_MIN_CONFIDENCE,
    NER_STRIDE,
    RAW_DATA_DIR,
    TASK_AWARE_PII_TYPES,
)
from dataset_pipeline.exceptions import CheckpointError, DataIngestionError, OffsetIntegrityError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.regex_detector import detect_regex_candidates
from dataset_pipeline.schemas import (
    PIIType,
    RawDocumentRecord,
    Step2DetectionReport,
    Step2DocumentRecord,
)
from dataset_pipeline.span_utils import (
    CandidateSpan,
    assert_no_overlaps,
    build_detected_entities,
    resolve_overlapping_spans,
)

LOGGER = get_pipeline_logger(__name__)

_EDGE_STRIP_CHARS = ' \t\n\r"\'`()[]{}<>,;:'
_CORP_DOT_SUFFIXES = ("Co.", "Ltd.", "Inc.", "Corp.")
_RARE_COVERAGE_THRESHOLD_RATIO = 0.05
_HONORIFIC_FOLLOW_RE = re.compile(
    r"^\s*(?:님|씨|과장|팀장|부장|대리|차장|대표|이사|매니저|담당자|"
    r"선임|책임|수석|교수|사원|주임|실장|관세사)"
)
_PASSPORT_VALID_RE = re.compile(r"^[A-Za-z](?:\d{7,8}|\d{3}[A-Za-z]\d{4})$")
_ALL_CAPS_CODE_RE = re.compile(r"^[A-Z0-9._/-]+$")
_HAS_ALPHA_RE = re.compile(r"[가-힣A-Za-z]")

# Non-PII certification/exam terms frequently false-positived as AFFILIATION by KoPII NER
_NON_PII_CERT_EXACT: frozenset[str] = frozenset(
    {
        "정보처리",
        "정보처리기능",
        "정보처리기사",
        "정보처리기술",
        "정보처리기능사",
        "정보처리산업기사",
        "정보보안기사",
        "정보통신기사",
        "빅데이터분석기사",
        "컴퓨터활용능력",
        "워드프로세서",
        "한국사능력검정",
        "데이터분석준전문가",
        "sqld",
        "sqlp",
        "adsp",
        "adp",
        "toeic",
        "토익",
        "opic",
        "오픽",
        "toefl",
        "ielts",
        "aws",
        "cka",
    }
)
_NON_PII_GENERIC_ORG: frozenset[str] = frozenset(
    {"학과", "학부", "전공", "학교", "대학", "대학교", "회사", "기업", "처리", "기관", "팀", "부서"}
)
_NON_PII_CERT_SUFFIX_RE = re.compile(r"(?:기사|산업기사|기능사|기술사|자격증|면허증|검정)$")
_NON_PII_CERT_FOLLOW_RE = re.compile(r"^(?:기사|산업기사|기능사|기술사)")
_TRUNCATED_AFF_FOLLOW_RE = re.compile(
    r"^(?:대학교|대학원|고등학교|중학교|초등학교|등학교|학교|학과|학부|전공)"
)
_NON_DEPT_HAK_SUFFIXES: tuple[str, ...] = (
    "대학", "입학", "유학", "휴학", "복학", "방학", "장학",
)
# Technical acronyms/terms that must never be absorbed as an attached English org alias
_NON_ORG_EN_ALIASES: frozenset[str] = frozenset(
    {
        "API", "SDK", "CLI", "SQL", "AWS", "GCP", "URL", "URI", "PDF", "CSV", "LLM", "RAG",
        "NLP", "NLU", "NLG", "CNN", "RNN", "UI", "UX", "OS", "DB", "IT", "AI", "ML", "DL",
        "QA", "CI", "CD", "CICD", "JS", "TS", "CSS", "HTML", "HTTP", "JSON", "XML", "ERP",
        "CRM", "POS", "PC", "IoT", "AR", "VR", "MR", "GPU", "CPU", "SOC", "QMS", "IDS",
        "TDD", "RTOS", "JIRA", "DApp", "DApps", "Agile", "Scrum", "Database", "Python",
        "Java", "React", "Docker", "Linux", "Git", "NeurIPS",
    }
)
_NON_ORG_KO_HEADS: frozenset[str] = frozenset(
    {
        "처리", "개발", "애자일", "사물인터넷", "애플리케이션", "배포", "통합배포", "도구",
        "체제", "운영체제", "시스템", "이해", "현실", "증강현실", "가상현실", "경험",
        "인터페이스", "서비스", "플랫폼", "인공지능", "센터", "생성", "관리자", "정글",
        "게임", "학회", "기술", "프레임워크", "라이브러리", "언어", "엔진", "모델",
    }
)
_ATTACHED_EN_ALIAS_RE = re.compile(r"^([A-Z][A-Za-z]{1,18})")
_DOB_VALID_STRUCTURE_RE = re.compile(
    r"(?:년생|\d{1,2}일|\d{2,4}[./-]\d{1,2}[./-]\d{1,2}|\d{6,8})"
)
_FOLLOWING_DEPT_RE = re.compile(
    r"^[ \t]+([가-힣]{2,10}(?:학과|학부|전공))"
    r"(?:(?![가-힣A-Za-z0-9])|"
    r"(?=(?:에서|으로|으로부터|부터|까지|처럼|보다|이랑|은|는|이|가|을|를|의|에|로|와|과|도|만|랑)"
    r"(?![가-힣A-Za-z0-9])))"
)
_GLUED_KO_EN_ORG_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])([가-힣]{2,10})([A-Z][A-Za-z]{1,18})"
    r"(?=\s+(?:(?:19|20)\d{2}[년./-]|학사|석사|박사|졸업|재학|서울|대전|판교|성남|부산|"
    r"인턴|매니저|엔지니어|개발자|연구원|사원|대리|과장|팀장|"
    r"Senior|Junior|Lead|Staff|Mobile|Backend|Frontend|Software|Data))"
)

# Boundary-safe supplemental dictionary for major real companies/universities missed by NER.
# Allows Korean particles directly following the organization name while blocking compound words.
_KR_PARTICLE_LOOKAHEAD = (
    r"(?:(?![가-힣A-Za-z0-9])|"
    r"(?=(?:에서|으로|으로부터|부터|까지|처럼|보다|이랑|은|는|이|가|을|를|의|에|로|와|과|도|만|랑)"
    r"(?![가-힣A-Za-z0-9])))"
)
_KNOWN_REAL_ORG_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])("
    r"네이버|카카오뱅크|카카오페이|카카오엔터테인먼트|카카오모빌리티|카카오|"
    r"삼성전자|삼성SDS|삼성물산|삼성전기|삼성바이오로직스|"
    r"LG전자|LGCNS|LG화학|LG유플러스|LG에너지솔루션|"
    r"SK하이닉스|SK텔레콤|SK이노베이션|SKC&C|"
    r"현대자동차|현대모비스|현대오토에버|현대중공업|"
    r"쿠팡|토스뱅크|토스페이먼츠|토스|배달의민족|우아한형제들|당근마켓|야놀자|"
    r"크래프톤|넥슨|넷마블|엔씨소프트|라인플러스|네이버라인|"
    r"구글코리아|구글|마이크로소프트|아마존웹서비스|아마존|엔비디아|애플코리아|"
    r"포스코|한화시스템|한화|롯데정보통신|CJ올리브네트웍스|"
    r"KAIST|카이스트|POSTECH|포스텍|"
    r"서울대학교|서울대|연세대학교|연세대|고려대학교|고려대|성균관대학교|성균관대|"
    r"한양대학교|한양대|중앙대학교|중앙대|경희대학교|경희대|서강대학교|서강대|"
    r"숭실대학교|숭실대|인하대학교|인하대|부산대학교|경북대학교"
    r")([A-Z][A-Za-z]{1,18})?" + _KR_PARTICLE_LOOKAHEAD
)
_KNOWN_ORG_BAD_FOLLOW_RE = re.compile(r"^(?:적|식|동|구|시|군|면|읍|리)")


def _is_non_pii_affiliation(surface: str, text: str, end: int) -> bool:
    """Return True if an AFFILIATION candidate is actually a non-PII cert or generic word."""
    cleaned = surface.strip()
    lowered = cleaned.lower()
    if cleaned in _NON_PII_GENERIC_ORG or lowered in _NON_PII_CERT_EXACT:
        return True
    if _NON_PII_CERT_SUFFIX_RE.search(cleaned):
        return True
    return _NON_PII_CERT_FOLLOW_RE.match(text[end : end + 6]) is not None


def _extend_attached_en_alias(text: str, start: int, end: int) -> tuple[int, int]:
    """Attach a glued uppercase-starting English org alias (e.g. '카카오' + 'Kakao')."""
    surface = text[start:end]
    if not surface or surface.isascii() or "\n" in surface:
        return start, end
    en_match = _ATTACHED_EN_ALIAS_RE.match(text[end : end + 20])
    if en_match is None or en_match.group(1) in _NON_ORG_EN_ALIASES:
        return start, end
    new_end = end + en_match.end()
    after = text[new_end : new_end + 1]
    if after and after.isascii() and after.isalnum():
        return start, end
    return start, new_end


def _extend_truncated_affiliation(text: str, start: int, end: int) -> tuple[int, int]:
    """Expand partial NER spans truncated right before school/dept suffixes or English aliases."""
    surface = text[start:end]
    if not surface or "\n" in surface:
        return start, end
    complete_suffixes = ("대학교", "대학원", "학교", "학과", "학부", "전공")
    if not surface.endswith(complete_suffixes):
        tail = text[end : end + 6]
        match = _TRUNCATED_AFF_FOLLOW_RE.match(tail)
        if match is not None:
            end += match.end()
        elif surface.endswith("대") and tail.startswith("학원"):
            end += 2
        elif (
            len(surface) >= 3
            and surface.endswith("학")
            and not surface.endswith(_NON_DEPT_HAK_SUFFIXES)
        ):
            is_gwa = tail.startswith("과") and not tail.startswith(("과목", "과정", "과제"))
            is_bu = tail.startswith("부") and not tail.startswith(("부터", "부분", "부문"))
            if is_gwa or is_bu:
                end += 1
    return _extend_attached_en_alias(text, start, end)


def detect_known_real_org_candidates(text: str) -> list[CandidateSpan]:
    """Detect well-known real orgs (with any glued English alias) missed by KoPII NER."""
    candidates: list[CandidateSpan] = []
    for match in _KNOWN_REAL_ORG_RE.finditer(text):
        alias = match.group(2)
        if alias and alias in _NON_ORG_EN_ALIASES:
            start, end = match.start(1), match.end(1)
        else:
            start, end = match.start(), match.end()
        if _KNOWN_ORG_BAD_FOLLOW_RE.match(text[end : end + 2]):
            continue
        candidates.append(
            CandidateSpan(
                pii_type="AFFILIATION",
                start=start,
                end=end,
                source="REGEX",
                score=0.90,
                is_structured_regex=False,
            )
        )
    return candidates


def detect_glued_ko_en_org_candidates(text: str) -> list[CandidateSpan]:
    """Detect unseen glued Korean+English org headers (e.g. '메타Meta 2021년') structurally."""
    candidates: list[CandidateSpan] = []
    for match in _GLUED_KO_EN_ORG_RE.finditer(text):
        ko_part, en_part = match.group(1), match.group(2)
        if ko_part in _NON_ORG_KO_HEADS or en_part in _NON_ORG_EN_ALIASES:
            continue
        candidates.append(
            CandidateSpan(
                pii_type="AFFILIATION",
                start=match.start(),
                end=match.end(),
                source="REGEX",
                score=0.88,
                is_structured_regex=False,
            )
        )
    return candidates


def detect_following_department_candidates(
    text: str,
    existing_candidates: Sequence[CandidateSpan],
) -> list[CandidateSpan]:
    """Capture academic departments (e.g. '디자인학과') immediately following a university span."""
    univ_suffixes = ("대학교", "대학", "대학원", "과학기술원")
    added: list[CandidateSpan] = []
    for cand in existing_candidates:
        if cand.pii_type != "AFFILIATION":
            continue
        surface = re.sub(r"[A-Z][A-Za-z]{1,18}$", "", text[cand.start : cand.end])
        if not surface.endswith(univ_suffixes):
            continue
        match = _FOLLOWING_DEPT_RE.match(text[cand.end : cand.end + 20])
        if match is None:
            continue
        dept_start = cand.end + match.start(1)
        dept_end = cand.end + match.end(1)
        added.append(
            CandidateSpan(
                pii_type="AFFILIATION",
                start=dept_start,
                end=dept_end,
                source="REGEX",
                score=0.88,
                is_structured_regex=False,
            )
        )
    return added


def _count_digit_or_mask(surface: str) -> int:
    """Count numeric digits and standard masking symbols inside a candidate span."""
    return len(re.sub(r"[^0-9*XO○]", "", surface))


def is_valid_ner_span(
    pii_type: PIIType,
    text: str,
    start: int,
    end: int,
) -> bool:
    """Apply strict type-specific structural sanity checks to suppress NER hallucinations.

    Args:
        pii_type: Mapped 12-class PII type.
        text: Backing raw document text.
        start: Inclusive start character index.
        end: Exclusive end character index.

    Returns:
        True if the span passes structural sanity validation for pii_type.
    """
    surface = text[start:end]
    if not surface or "\n" in surface:
        return False

    if pii_type in ("RRN", "FOREIGNER_ID"):
        return _count_digit_or_mask(surface) == 13
    if pii_type == "CARD_NUMBER":
        return 13 <= _count_digit_or_mask(surface) <= 19
    if pii_type == "PASSPORT":
        return _PASSPORT_VALID_RE.fullmatch(surface) is not None
    if pii_type == "DRIVER_LICENSE":
        return _count_digit_or_mask(surface) >= 10
    if pii_type == "EMAIL":
        return "@" in surface and "." in surface.split("@", 1)[-1]
    if pii_type == "PHONE":
        return _count_digit_or_mask(surface) >= 8
    if pii_type == "BANK_ACCOUNT":
        digit_cnt = _count_digit_or_mask(surface)
        return 10 <= digit_cnt <= 16 and not re.match(r"^(?:19|20)\d{2}-", surface)
    if pii_type == "DATE_OF_BIRTH":
        return _DOB_VALID_STRUCTURE_RE.search(surface) is not None
    if pii_type == "AFFILIATION":
        if len(surface) < 2 or _HAS_ALPHA_RE.search(surface) is None:
            return False
        return not _is_non_pii_affiliation(surface, text, end)
    if pii_type == "ADDRESS":
        return len(surface) >= 2 and _HAS_ALPHA_RE.search(surface) is not None
    if pii_type == "PERSON":
        if not _HAS_ALPHA_RE.search(surface) or _ALL_CAPS_CODE_RE.fullmatch(surface):
            return False
        if len(surface) == 1:
            return _HONORIFIC_FOLLOW_RE.match(text[end : end + 8]) is not None
        return True
    return True


@dataclass(frozen=True)
class _RawNERSpan:
    """Intermediate BIO-decoded span prior to KOPII_LABEL_MAP filtering."""

    raw_label: str
    start: int
    end: int
    score: float


def _refine_ner_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim stray edge punctuation and Markdown bold markers from an NER span.

    Args:
        text: Backing raw text.
        start: Raw inclusive start index.
        end: Raw exclusive end index.

    Returns:
        Refined (start, end) pair within valid string bounds.
    """
    s = max(0, min(start, len(text)))
    e = max(s, min(end, len(text)))
    while s < e and text[s] in _EDGE_STRIP_CHARS:
        s += 1
    while e > s and text[e - 1] in _EDGE_STRIP_CHARS:
        e -= 1
    if text[s:e].startswith("**"):
        s += 2
    if text[s:e].endswith("**"):
        e -= 2
    if e > s and text[e - 1] == "." and not text[s:e].endswith(_CORP_DOT_SUFFIXES):
        e -= 1
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def decode_bio_spans(
    offsets: Sequence[tuple[int, int]],
    labels: Sequence[str],
    probs: Sequence[float],
    text: str = "",
) -> list[_RawNERSpan]:
    """Decode token-level BIO tags and probabilities into character spans.

    Args:
        offsets: Token character offset pairs (start, end) from fast tokenizer.
        labels: Predicted BIO label string per token.
        probs: Softmax probability for the predicted label per token.
        text: Optional backing text used to prevent bridging across newlines.

    Returns:
        List of decoded _RawNERSpan instances.
    """
    spans: list[_RawNERSpan] = []
    cur_label: str | None = None
    cur_start = 0
    cur_end = 0
    cur_scores: list[float] = []

    def _flush() -> None:
        nonlocal cur_label, cur_scores
        if cur_label is not None and cur_end > cur_start and cur_scores:
            mean_score = sum(cur_scores) / len(cur_scores)
            spans.append(_RawNERSpan(cur_label, cur_start, cur_end, mean_score))
        cur_label = None
        cur_scores = []

    for (tok_start, tok_end), tag, prob in zip(offsets, labels, probs, strict=True):
        if tok_start == tok_end or tag == "O" or "-" not in tag:
            _flush()
            continue

        prefix, entity_type = tag.split("-", 1)
        crosses_newline = bool(text) and "\n" in text[cur_end:tok_start]
        is_continuation = (
            prefix == "I"
            and cur_label == entity_type
            and tok_start <= cur_end + 1
            and not crosses_newline
        )
        if is_continuation:
            cur_end = max(cur_end, tok_end)
            cur_scores.append(prob)
        else:
            _flush()
            cur_label = entity_type
            cur_start = tok_start
            cur_end = tok_end
            cur_scores = [prob]

    _flush()
    return spans


def map_and_filter_ner_spans(
    text: str,
    raw_spans: Sequence[_RawNERSpan],
    min_confidence: float = NER_MIN_CONFIDENCE,
) -> tuple[list[CandidateSpan], dict[str, int]]:
    """Map 20-class KoPII spans into 12 active PII types and exclude out-of-scope 8 types.

    Args:
        text: Backing raw text.
        raw_spans: Decoded BIO spans with raw KoPII labels.
        min_confidence: Minimum mean token probability to accept an NER span.

    Returns:
        Tuple of (active_candidates, excluded_out_of_scope_counts).
    """
    dedup_best: dict[tuple[PIIType, int, int], float] = {}
    excluded_counts: Counter[str] = Counter()

    for span in raw_spans:
        if span.score < min_confidence:
            continue
        mapped = KOPII_LABEL_MAP.get(span.raw_label)
        if mapped is None:
            if span.raw_label in KOPII_LABEL_MAP:
                excluded_counts[span.raw_label] += 1
            continue

        start, end = _refine_ner_bounds(text, span.start, span.end)
        pii_type = cast(PIIType, mapped)
        if pii_type == "AFFILIATION" and start < end:
            start, end = _extend_truncated_affiliation(text, start, end)
        if start >= end or not is_valid_ner_span(pii_type, text, start, end):
            continue
        key = (pii_type, start, end)
        prev = dedup_best.get(key, -1.0)
        if span.score > prev:
            dedup_best[key] = span.score

    candidates = [
        CandidateSpan(
            pii_type=pii_type,
            start=start,
            end=end,
            source="NER",
            score=score,
            is_structured_regex=False,
        )
        for (pii_type, start, end), score in dedup_best.items()
    ]
    return candidates, dict(sorted(excluded_counts.items()))


class KoPIINERDetector:
    """Batched token-classification wrapper for seongyeon1/ko-pii-ner-roberta-base."""

    def __init__(
        self,
        model_id: str = KOPII_NER_MODEL,
        max_length: int = NER_MAX_LENGTH,
        stride: int = NER_STRIDE,
        min_confidence: float = NER_MIN_CONFIDENCE,
    ) -> None:
        self._model_id = model_id
        self._max_length = max_length
        self._stride = stride
        self._min_confidence = min_confidence
        self._device = "mps" if torch.backends.mps.is_available() else "cpu"

        LOGGER.info("Loading KoPII NER model | model=%s | device=%s", model_id, self._device)
        try:
            self._tokenizer: Any = AutoTokenizer.from_pretrained(model_id, use_fast=True)
            self._model: Any = AutoModelForTokenClassification.from_pretrained(model_id)
            self._model.to(self._device)
            self._model.eval()
        except (OSError, ValueError, RuntimeError) as exc:
            raise DataIngestionError(f"Failed to load NER model '{model_id}'.") from exc

        raw_id2label: dict[int | str, str] = self._model.config.id2label
        self._id2label: dict[int, str] = {int(k): str(v) for k, v in raw_id2label.items()}

    def predict_batch(
        self,
        texts: Sequence[str],
    ) -> list[tuple[list[CandidateSpan], dict[str, int]]]:
        """Run batched sliding-window NER inference and return mapped candidates per text.

        Args:
            texts: Batch of raw document strings.

        Returns:
            List of (ner_candidates, excluded_counts) aligned with input texts.
        """
        if not texts:
            return []

        encoded = self._tokenizer(
            list(texts),
            return_offsets_mapping=True,
            return_overflowing_tokens=True,
            max_length=self._max_length,
            stride=self._stride,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        sample_mapping: list[int] = encoded.pop("overflow_to_sample_mapping").tolist()
        offset_mappings: list[list[list[int]]] = encoded.pop("offset_mapping").tolist()
        model_inputs = {k: v.to(self._device) for k, v in encoded.items()}

        with torch.inference_mode():
            logits = self._model(**model_inputs).logits
            probs = torch.softmax(logits, dim=-1)
            max_probs, pred_ids = torch.max(probs, dim=-1)

        pred_ids_cpu: list[list[int]] = pred_ids.cpu().tolist()
        max_probs_cpu: list[list[float]] = max_probs.cpu().tolist()

        per_doc_raw: list[list[_RawNERSpan]] = [[] for _ in texts]
        for win_idx, doc_idx in enumerate(sample_mapping):
            win_offsets = [(pair[0], pair[1]) for pair in offset_mappings[win_idx]]
            win_labels = [self._id2label[idx] for idx in pred_ids_cpu[win_idx]]
            win_scores = max_probs_cpu[win_idx]
            per_doc_raw[doc_idx].extend(
                decode_bio_spans(win_offsets, win_labels, win_scores, text=texts[doc_idx])
            )

        return [
            map_and_filter_ner_spans(text, raw_spans, min_confidence=self._min_confidence)
            for text, raw_spans in zip(texts, per_doc_raw, strict=True)
        ]


def build_step2_record(
    raw_record: RawDocumentRecord,
    ner_candidates: Sequence[CandidateSpan],
    excluded_counts: dict[str, int],
) -> Step2DocumentRecord:
    """Combine NER and Regex candidates, resolve overlaps, and create Step2DocumentRecord.

    Args:
        raw_record: Input document from Step 1.
        ner_candidates: Active 12-class NER candidates.
        excluded_counts: Counts of excluded out-of-scope KoPII labels.

    Returns:
        Validated Step2DocumentRecord with zero overlapping spans.
    """
    regex_candidates = detect_regex_candidates(raw_record.raw_text)
    known_org_candidates = detect_known_real_org_candidates(raw_record.raw_text)
    glued_org_candidates = detect_glued_ko_en_org_candidates(raw_record.raw_text)
    base_candidates = [
        *regex_candidates,
        *known_org_candidates,
        *glued_org_candidates,
        *ner_candidates,
    ]
    dept_candidates = detect_following_department_candidates(
        raw_record.raw_text, base_candidates
    )
    merged_candidates = [*base_candidates, *dept_candidates]
    resolved = resolve_overlapping_spans(merged_candidates, raw_record.raw_text)
    entities = build_detected_entities(raw_record.raw_text, resolved)

    return Step2DocumentRecord(
        doc_id=raw_record.doc_id,
        group_id=raw_record.group_id,
        split=raw_record.split,
        domain=raw_record.domain,
        source_dataset=raw_record.source_dataset,
        raw_text=raw_record.raw_text,
        entities=entities,
        excluded_out_of_scope_counts=excluded_counts,
    )


def _load_step1_records(input_path: Path) -> list[RawDocumentRecord]:
    """Load and validate all Step 1 JSONL records."""
    if not input_path.exists():
        raise DataIngestionError(f"Step 1 input file not found: '{input_path}'.")
    try:
        lines = input_path.read_text(encoding="utf-8").splitlines()
        return [RawDocumentRecord.model_validate_json(line) for line in lines if line.strip()]
    except (OSError, ValueError) as exc:
        raise DataIngestionError(f"Failed to read Step 1 records from '{input_path}'.") from exc


def _load_completed_doc_ids(output_path: Path) -> set[str]:
    """Read already-checkpointed doc_ids to support idempotent resumption."""
    if not output_path.exists():
        return set()
    completed: set[str] = set()
    try:
        with output_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                doc_id = payload.get("doc_id")
                if isinstance(doc_id, str):
                    completed.add(doc_id)
    except (OSError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"Corrupted Step 2 checkpoint at '{output_path}'.") from exc
    return completed


def _validate_and_count_record(
    rec: Step2DocumentRecord,
    type_counts: Counter[str],
    doc_cov: Counter[str],
    method_counts: Counter[str],
    domain_type_counts: dict[str, Counter[str]],
    excluded_totals: Counter[str],
) -> tuple[int, int, int, int, bool, bool]:
    """Validate span integrity for one record and accumulate report counters."""
    overlap_err = 0
    bound_err = 0
    try:
        assert_no_overlaps(rec.entities, len(rec.raw_text))
    except OffsetIntegrityError:
        overlap_err += 1
        for ent in rec.entities:
            if ent.start < 0 or ent.end > len(rec.raw_text) or ent.start >= ent.end:
                bound_err += 1

    high_risk_cnt = 0
    task_aware_cnt = 0
    seen_types: set[str] = set()
    for ent in rec.entities:
        type_counts[ent.type] += 1
        method_counts[ent.detection_method] += 1
        domain_type_counts[rec.domain][ent.type] += 1
        seen_types.add(ent.type)
        if ent.type in HIGH_RISK_PII_TYPES:
            high_risk_cnt += 1
        elif ent.type in TASK_AWARE_PII_TYPES:
            task_aware_cnt += 1

    for pii_type in seen_types:
        doc_cov[pii_type] += 1
    for excl_label, cnt in rec.excluded_out_of_scope_counts.items():
        excluded_totals[excl_label] += cnt

    return (
        overlap_err,
        bound_err,
        high_risk_cnt,
        task_aware_cnt,
        bool(rec.entities),
        task_aware_cnt > 0,
    )


def build_step2_report(records: Sequence[Step2DocumentRecord]) -> Step2DetectionReport:
    """Audit all Step 2 records and build the 7-type Task-Aware profiling report.

    Args:
        records: Complete list of Step2DocumentRecord instances.

    Returns:
        Validated Step2DetectionReport.
    """
    type_counts: Counter[str] = Counter()
    doc_cov: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()
    domain_type_counts: dict[str, Counter[str]] = {"RESUME": Counter(), "TRADE_CONTRACT": Counter()}
    excluded_totals: Counter[str] = Counter()

    totals = Counter[str]()
    for rec in records:
        ov_err, bd_err, hr_cnt, ta_cnt, has_any, has_ta = _validate_and_count_record(
            rec, type_counts, doc_cov, method_counts, domain_type_counts, excluded_totals
        )
        totals["overlap_err"] += ov_err
        totals["bound_err"] += bd_err
        totals["high_risk"] += hr_cnt
        totals["task_aware"] += ta_cnt
        totals["entities"] += len(rec.entities)
        totals["docs_any"] += int(has_any)
        totals["docs_ta"] += int(has_ta)

    total_docs = len(records)
    rare_cutoff = max(1, int(total_docs * _RARE_COVERAGE_THRESHOLD_RATIO))
    rare_types = sorted(
        pii_type for pii_type in TASK_AWARE_PII_TYPES if doc_cov[pii_type] < rare_cutoff
    )

    return Step2DetectionReport(
        total_documents=total_docs,
        documents_with_any_pii=totals["docs_any"],
        documents_with_task_aware_pii=totals["docs_ta"],
        documents_without_pii=total_docs - totals["docs_any"],
        total_entities=totals["entities"],
        total_high_risk_entities=totals["high_risk"],
        total_task_aware_entities=totals["task_aware"],
        overlap_violations=totals["overlap_err"],
        offset_bound_violations=totals["bound_err"],
        counts_by_pii_type=dict(sorted(type_counts.items())),
        doc_coverage_by_pii_type=dict(sorted(doc_cov.items())),
        counts_by_detection_method=dict(sorted(method_counts.items())),
        counts_by_domain_and_type={
            dom: dict(sorted(cnts.items())) for dom, cnts in sorted(domain_type_counts.items())
        },
        excluded_out_of_scope_totals=dict(sorted(excluded_totals.items())),
        rare_task_aware_types_for_step3=rare_types,
    )


def _write_report_atomic(report: Step2DetectionReport, report_path: Path) -> None:
    """Persist Step 2 JSON profiling report atomically."""
    tmp_path = report_path.with_suffix(".json.tmp")
    try:
        payload = json.dumps(report.model_dump(), ensure_ascii=False, indent=2)
        tmp_path.write_text(payload + "\n", encoding="utf-8")
        tmp_path.replace(report_path)
    except OSError as exc:
        raise CheckpointError(f"Failed to write Step 2 report to '{report_path}'.") from exc


def _process_pending_batches(
    pending: Sequence[RawDocumentRecord],
    output_jsonl: Path,
    batch_size: int,
    resume: bool,
    detector: KoPIINERDetector | None,
) -> None:
    """Run batched NER + Regex inference over pending records and flush checkpoints."""
    active_detector = detector if detector is not None else KoPIINERDetector()
    mode = "a" if resume and output_jsonl.exists() else "w"
    start_time = time.monotonic()
    processed = 0

    try:
        with output_jsonl.open(mode, encoding="utf-8") as handle:
            for offset in range(0, len(pending), batch_size):
                batch = pending[offset : offset + batch_size]
                ner_results = active_detector.predict_batch([rec.raw_text for rec in batch])
                for raw_rec, (ner_cands, excl_counts) in zip(batch, ner_results, strict=True):
                    step2_rec = build_step2_record(raw_rec, ner_cands, excl_counts)
                    handle.write(step2_rec.model_dump_json() + "\n")
                handle.flush()
                processed += len(batch)
                if processed % 512 < batch_size or processed == len(pending):
                    elapsed = time.monotonic() - start_time
                    LOGGER.info(
                        "Step 2 progress | processed=%d/%d | elapsed=%.1fs",
                        processed,
                        len(pending),
                        elapsed,
                    )
    except OSError as exc:
        raise CheckpointError(f"Failed writing Step 2 checkpoint '{output_jsonl}'.") from exc


def run_step2_pipeline(
    input_path: Path = RAW_DATA_DIR / "raw_documents.jsonl",
    output_dir: Path = INTERMEDIATE_DATA_DIR,
    batch_size: int = NER_BATCH_SIZE,
    resume: bool = True,
    detector: KoPIINERDetector | None = None,
) -> Step2DetectionReport:
    """Execute Step 2 NER + Regex detection across all Step 1 documents with checkpointing.

    Args:
        input_path: Path to Step 1 raw_documents.jsonl.
        output_dir: Directory for step2_detected.jsonl and step2_report.json.
        batch_size: Inference batch size for KoPII RoBERTa Base.
        resume: Skip doc_ids already persisted in step2_detected.jsonl.
        detector: Optional pre-initialized KoPIINERDetector (for testing/injection).

    Returns:
        Final Step2DetectionReport covering all processed records.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_jsonl = output_dir / "step2_detected.jsonl"
    report_path = output_dir / "step2_report.json"

    raw_records = _load_step1_records(input_path)
    completed_ids = _load_completed_doc_ids(output_jsonl) if resume else set()
    pending = [rec for rec in raw_records if rec.doc_id not in completed_ids]

    LOGGER.info(
        "Starting Step 2 detection | total=%d | resumed=%d | pending=%d | batch_size=%d",
        len(raw_records),
        len(completed_ids),
        len(pending),
        batch_size,
    )

    if pending:
        _process_pending_batches(pending, output_jsonl, batch_size, resume, detector)

    all_lines = output_jsonl.read_text(encoding="utf-8").splitlines()
    all_records = [Step2DocumentRecord.model_validate_json(ln) for ln in all_lines if ln.strip()]
    report = build_step2_report(all_records)
    if report.overlap_violations != 0 or report.offset_bound_violations != 0:
        raise OffsetIntegrityError(
            "Step 2 output failed zero-overlap / offset-bounds verification."
        )

    _write_report_atomic(report, report_path)
    LOGGER.info(
        "Step 2 completed | docs=%d | entities=%d | high_risk=%d | task_aware=%d | rare=%s",
        report.total_documents,
        report.total_entities,
        report.total_high_risk_entities,
        report.total_task_aware_entities,
        ",".join(report.rare_task_aware_types_for_step3) or "none",
    )
    return report


if __name__ == "__main__":
    run_step2_pipeline()
