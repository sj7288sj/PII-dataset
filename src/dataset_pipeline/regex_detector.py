"""High-precision Korean structured PII and partial-masking regex detector (Step 2)."""

import re
from collections.abc import Sequence

from dataset_pipeline.schemas import PIIType
from dataset_pipeline.span_utils import CandidateSpan

# Markdown bold (**...**) ranges are tracked so '**' is never misread as PII masking.
_MD_BOLD_RE = re.compile(r"\*\*[^*\n]{1,60}\*\*")

# High-risk 5 types (SECURITY_RULE)
_RRN_RE = re.compile(
    r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[-\s]?[1-4](?:\d{6}|[*X]{6})(?!\d)"
)
_FOREIGNER_ID_RE = re.compile(
    r"(?<!\d)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])[-\s]?[5-8](?:\d{6}|[*X]{6})(?!\d)"
)
_PASSPORT_RE = re.compile(
    r"(?<![A-Za-z0-9])[MSRDG](?:\d{8}|\d{3}[A-Z]\d{4})(?![A-Za-z0-9])"
)
_PASSPORT_CTX_RE = re.compile(r"(?:여권|passport)", re.IGNORECASE)
_DRIVER_LICENSE_RE = re.compile(
    r"(?<!\d)(?:1[1-9]|2[0-8]|서울|부산|대구|인천|광주|대전|울산|경기|강원|충북|충남|"
    r"전북|전남|경북|경남|제주)[-\s]?\d{2}[-\s]?\d{6}[-\s]?\d{2}(?!\d)"
)
_CARD_NUMBER_RE = re.compile(
    r"(?<!\d)(?:4\d{3}|5[1-5]\d{2}|3[47]\d{2}|6\d{3}|9\d{3})"
    r"[-\s]\d{4}[-\s](?:\d{4}|[*X]{4})[-\s](?:\d{4}|[*X]{4})(?!\d)"
)

# Task-Aware structured types
_MOBILE_PHONE_RE = re.compile(
    r"(?<!\d)01[016789][-\s.]?(?:\d{3,4}|[*XO]{3,4})[-\s.]?(?:\d{4}|[*XO]{4})(?!\d)"
)
_LANDLINE_PHONE_RE = re.compile(
    r"(?<!\d)(?:02|0[3-6][1-5]|070)[-\s.](?:\d{3,4}|[*XO]{3,4})[-\s.](?:\d{4}|[*XO]{4})(?!\d)"
)
_INTL_KR_PHONE_RE = re.compile(
    r"\+82[-\s.]?(?:10|2|[3-6][1-5])[-\s.]?\d{3,4}[-\s.]?\d{4}(?!\d)"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._*+-]+@[A-Za-z0-9.*-]+\.[A-Za-z]{2,}(?![A-Za-z0-9])"
)

# Context-gated BANK_ACCOUNT and DATE_OF_BIRTH
_BANK_ACCOUNT_RE = re.compile(
    r"(?<!\d)(?:\d{2,6}-\d{2,6}-\d{2,7}(?:-\d{1,3})?|\d{3,6}\s\d{2,6}\s\d{3,7})(?!\d)"
)
_BANK_CTX_RE = re.compile(
    r"(?:계좌|은행|입금|송금|예금주|account|bank|iban|국민|신한|우리|하나|농협|기업은행|"
    r"카카오뱅크|토스뱅크|제일은행|우체국|수협|새마을)",
    re.IGNORECASE,
)
_NON_BANK_PREFIX_RE = re.compile(
    r"(?:선적|송장|주문|운송장|통관|화물|계약|관리|문서|발주|사업자|신고|invoice|b/l|ref|po|hs)"
    r"\s*(?:번호|no\.?|#)?\s*[:：]?\s*$",
    re.IGNORECASE,
)
_DOB_RE = re.compile(
    r"(?<!\d)(?:(?:19[4-9]\d|20[01]\d)[년./-]\s*(?:1[0-2]|0?[1-9])[월./-]\s*"
    r"(?:3[01]|[12]\d|0?[1-9])(?:일)?|(?:19[4-9]\d|20[01]\d)년생)(?!\d)"
)
_DOB_CTX_RE = re.compile(r"(?:생년월일|출생|생일|태어나|태생|dob|birth)", re.IGNORECASE)

# Korean-particle-aware boundary: allows particles ('에서', '의', '와'...) while blocking compounds
_KR_PARTICLE_LOOKAHEAD = (
    r"(?:(?![가-힣A-Za-z0-9])|"
    r"(?=(?:에서|으로|으로부터|부터|까지|처럼|보다|이랑|은|는|이|가|을|를|의|에|로|와|과|도|만|랑)"
    r"(?![가-힣A-Za-z0-9])))"
)

# Partial-masking & synthetic-placeholder boosters
# (e.g. XX대학교, OO중학교, ABC 테크 회사, DEF 사업팀, A사, ABC Corp, 홍*동, OO시 XX구)
_MASKED_AFFIL_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])"
    r"(?:[XO○□△]{2,4}|AA|BB|CC|DD|YY|ZZ|XY|ABC|DEF|GHI|XYZ|[가-힣]{1,2}[XO○]{2,3})\s?"
    r"(?:(?:테크|솔루션|소프트|컴퍼니|시스템즈)(?:\s?(?:회사|기업))?|"
    r"대학교|대학원|대학|고등학교|중학교|초등학교|기업|회사|그룹|은행|병원|"
    r"연구소|센터|전자|물산|무역|상사|증권|카드|보험|건설|제약|화학|"
    r"사업팀|사업부|개발팀|연구팀|본부)" + _KR_PARTICLE_LOOKAHEAD
)
_SINGLE_LETTER_AFFIL_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])[A-DXYZ](?:\s?(?:회사|기업|대학교|대학)|사)" + _KR_PARTICLE_LOOKAHEAD
)
_PLACEHOLDER_EN_CORP_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])(?:ABC|DEF|GHI|XYZ|XX|YY|ZZ|OO)\s+"
    r"(?:Corp\.?|Inc\.?|Ltd\.?|Co\.?)" + _KR_PARTICLE_LOOKAHEAD
)
_ENGLISH_CORP_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:[A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,2}\s+"
    r"(?:Electronics|Technologies|Technology|Telecom|Enterprise|Entertainment|"
    r"Mobility|Payments|Motors?|Semiconductor|Biosciences|Holdings|Industries|"
    r"Logistics|Commerce|Studios|Corp\.?|Inc\.?|Ltd\.?|LLC)|"
    r"Naver\s+Cloud\s+Platform|"
    r"(?:Google|Microsoft|Apple|Amazon|Meta)\s+Korea)"
    + _KR_PARTICLE_LOOKAHEAD
)
_EN_CORP_STOP_PREFIXES: frozenset[str] = frozenset(
    {
        "Senior", "Junior", "Lead", "Staff", "Principal", "Software", "Backend",
        "Frontend", "Mobile", "Cloud", "Data", "Systems", "System", "Engineer",
        "Developer", "Manager", "Intern", "Director", "Architect", "Analyst",
        "Scientist", "Consultant", "Designer", "Location", "Company", "Experience",
        "Education", "Skills", "AWS", "Azure", "GCP", "Python", "Java", "React",
        "Docker", "Linux", "Git", "SQL", "ARVR", "ML", "NLP", "SDK", "API", "GPU", "CPU",
    }
)
_MASKED_CORP_PREFIX_RE = re.compile(
    r"(?:\(주\)|주식회사)\s*[XO○□△]{2,4}[가-힣]{0,4}" + _KR_PARTICLE_LOOKAHEAD
)
_LABELED_PERSON_RE = re.compile(
    r"(?:^|[\n\r])[\s*\-•·]*(?:\*\*)?(?:이름|성명)(?:\*\*)?\s*[:：]\s*"
    r"([가-힣]{2,6}(?:\s+[가-힣]{1,3})?)"
    r"(?=\s*(?:$|\n|\r|[,()\[\]|/])|\s+(?:연락처|전화번호|이메일|생년월일|주소|학력|나이|성별))"
)
_NON_NAME_LABELED_VALUES: frozenset[str] = frozenset(
    {
        "미기재", "비공개", "미입력", "없음", "해당없음", "해당 없음",
        "지원자", "작성자", "신청자", "생략", "익명", "기재안함", "입력", "이름", "성명",
    }
)
_MASKED_PERSON_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9*])"
    r"[김이박최정강조윤장임한오서신권황안송전홍유고문양손배백허남심노하곽성차주우구민나진지엄채원천방공현함변]"
    r"(?:\*[가-힣]|[○OX]{1,2}[가-힣]?|\*{1,2})(?![가-힣*])"
)
_MASKED_ADDR_RE = re.compile(
    r"(?<![가-힣A-Za-z0-9])[XO○]{2,3}(?:특별시|광역시|특별자치시|도|시)"
    r"(?:\s+[XO○가-힣]{1,6}(?:시|군|구))?(?:\s+[XO○가-힣]{1,6}(?:동|읍|면|로|길))?"
)

_UNCONDITIONAL_RULES: tuple[tuple[PIIType, re.Pattern[str]], ...] = (
    ("RRN", _RRN_RE),
    ("FOREIGNER_ID", _FOREIGNER_ID_RE),
    ("DRIVER_LICENSE", _DRIVER_LICENSE_RE),
    ("CARD_NUMBER", _CARD_NUMBER_RE),
    ("EMAIL", _EMAIL_RE),
    ("PHONE", _MOBILE_PHONE_RE),
    ("PHONE", _LANDLINE_PHONE_RE),
    ("PHONE", _INTL_KR_PHONE_RE),
    ("AFFILIATION", _MASKED_AFFIL_RE),
    ("AFFILIATION", _SINGLE_LETTER_AFFIL_RE),
    ("AFFILIATION", _PLACEHOLDER_EN_CORP_RE),
    ("AFFILIATION", _MASKED_CORP_PREFIX_RE),
    ("ADDRESS", _MASKED_ADDR_RE),
)


def _find_markdown_asterisk_positions(text: str) -> set[int]:
    """Identify character indices belonging to Markdown '**' delimiters."""
    positions: set[int] = set()
    for match in _MD_BOLD_RE.finditer(text):
        start, end = match.start(), match.end()
        positions.update((start, start + 1, end - 2, end - 1))
    return positions


def _has_context_window(
    text: str,
    start: int,
    end: int,
    ctx_pattern: re.Pattern[str],
    window: int = 30,
) -> bool:
    """Check whether a contextual cue appears within the same clause/line near the span."""
    left_slice = text[max(0, start - window) : start]
    for sep in ("\n", ". ", "! ", "? "):
        pos = left_slice.rfind(sep)
        if pos != -1:
            left_slice = left_slice[pos + len(sep) :]

    right_slice = text[end : min(len(text), end + window)]
    for sep in ("\n", ". ", "! ", "? "):
        pos = right_slice.find(sep)
        if pos != -1:
            right_slice = right_slice[:pos]

    return ctx_pattern.search(f"{left_slice} {right_slice}") is not None


def _is_plausible_bank_account(text: str, start: int, value: str) -> bool:
    """Reject phone numbers, year-prefixed references, and explicit trade/invoice codes."""
    digits = re.sub(r"\D", "", value)
    if not (10 <= len(digits) <= 16):
        return False
    if digits.startswith(("010", "011", "016", "017", "018", "019", "02")):
        return False
    if re.match(r"^(?:19|20)\d{2}-", value):
        return False
    prefix_window = text[max(0, start - 20) : start]
    return _NON_BANK_PREFIX_RE.search(prefix_window) is None


def _emit_context_gated_candidates(
    text: str,
    pii_type: PIIType,
    pattern: re.Pattern[str],
    ctx_pattern: re.Pattern[str],
    window: int = 30,
    extra_filter: bool = False,
) -> list[CandidateSpan]:
    """Emit CandidateSpans only when a required contextual keyword is nearby."""
    found: list[CandidateSpan] = []
    for match in pattern.finditer(text):
        start, end = match.start(), match.end()
        if extra_filter and not _is_plausible_bank_account(text, start, match.group(0)):
            continue
        if _has_context_window(text, start, end, ctx_pattern, window=window):
            found.append(
                CandidateSpan(
                    pii_type=pii_type,
                    start=start,
                    end=end,
                    source="REGEX",
                    score=1.0,
                    is_structured_regex=True,
                )
            )
    return found


def _emit_masked_person_candidates(
    text: str,
    md_asterisk_pos: set[int],
) -> list[CandidateSpan]:
    """Detect partial-masked Korean names while skipping Markdown bold asterisks."""
    found: list[CandidateSpan] = []
    for match in _MASKED_PERSON_RE.finditer(text):
        start, end = match.start(), match.end()
        touches_md = any(idx in md_asterisk_pos for idx in range(start, end))
        if touches_md:
            continue
        found.append(
            CandidateSpan(
                pii_type="PERSON",
                start=start,
                end=end,
                source="REGEX",
                score=0.95,
                is_structured_regex=True,
            )
        )
    return found


def _emit_english_corp_candidates(text: str) -> list[CandidateSpan]:
    """Detect English corporate names ending in standard legal/industry designators."""
    found: list[CandidateSpan] = []
    for match in _ENGLISH_CORP_RE.finditer(text):
        start, end = match.start(), match.end()
        span_text = text[start:end]
        tokens = span_text.split()
        while len(tokens) >= 3 and tokens[0] in _EN_CORP_STOP_PREFIXES:
            lead = tokens.pop(0)
            start = text.find(tokens[0], start + len(lead))
        if len(tokens) < 2 or tokens[0] in _EN_CORP_STOP_PREFIXES:
            continue
        found.append(
            CandidateSpan(
                pii_type="AFFILIATION",
                start=start,
                end=end,
                source="REGEX",
                score=0.90,
                is_structured_regex=False,
            )
        )
    return found


def _emit_labeled_person_candidates(text: str) -> list[CandidateSpan]:
    """Detect explicit '이름: ...' / '성명: ...' header fields missed by NER on quirky names."""
    found: list[CandidateSpan] = []
    for match in _LABELED_PERSON_RE.finditer(text):
        value = match.group(1).strip()
        if not value or value in _NON_NAME_LABELED_VALUES:
            continue
        found.append(
            CandidateSpan(
                pii_type="PERSON",
                start=match.start(1),
                end=match.end(1),
                source="REGEX",
                score=0.92,
                is_structured_regex=False,
            )
        )
    return found


def detect_regex_candidates(text: str) -> list[CandidateSpan]:
    """Run all structured and partial-masking PII regex rules on a text string.

    Args:
        text: Cleaned raw document text.

    Returns:
        List of Regex-derived CandidateSpan instances (may still contain overlaps
        before Span Resolver runs).
    """
    candidates: list[CandidateSpan] = []
    md_asterisks = _find_markdown_asterisk_positions(text)

    for pii_type, pattern in _UNCONDITIONAL_RULES:
        for match in pattern.finditer(text):
            candidates.append(
                CandidateSpan(
                    pii_type=pii_type,
                    start=match.start(),
                    end=match.end(),
                    source="REGEX",
                    score=1.0,
                    is_structured_regex=True,
                )
            )

    candidates.extend(
        _emit_context_gated_candidates(text, "PASSPORT", _PASSPORT_RE, _PASSPORT_CTX_RE, window=25)
    )
    candidates.extend(
        _emit_context_gated_candidates(
            text, "BANK_ACCOUNT", _BANK_ACCOUNT_RE, _BANK_CTX_RE, window=35, extra_filter=True
        )
    )
    candidates.extend(
        _emit_context_gated_candidates(text, "DATE_OF_BIRTH", _DOB_RE, _DOB_CTX_RE, window=25)
    )
    candidates.extend(_emit_masked_person_candidates(text, md_asterisks))
    candidates.extend(_emit_labeled_person_candidates(text))
    candidates.extend(_emit_english_corp_candidates(text))
    return candidates


def list_supported_regex_types() -> Sequence[PIIType]:
    """Return all PII types covered by the regex detector."""
    return (
        "RRN",
        "FOREIGNER_ID",
        "PASSPORT",
        "DRIVER_LICENSE",
        "CARD_NUMBER",
        "PERSON",
        "PHONE",
        "EMAIL",
        "ADDRESS",
        "BANK_ACCOUNT",
        "DATE_OF_BIRTH",
        "AFFILIATION",
    )
