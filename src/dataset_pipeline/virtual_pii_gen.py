"""Subtype-aware synthetic Korean/English PII generator backed by Faker."""

import random
import re
from collections.abc import Set

from faker import Faker

from dataset_pipeline.config import RANDOM_SEED
from dataset_pipeline.schemas import PIIType

_KR_SURNAMES: tuple[str, ...] = (
    "김", "이", "박", "최", "정", "강", "조", "윤", "장", "임",
    "한", "오", "서", "신", "권", "황", "안", "송", "유", "홍",
    "문", "양", "손", "배", "백", "허", "남", "심", "노", "하",
)

_ORG_PREFIXES: tuple[str, ...] = (
    "가온", "한빛", "청람", "서연", "누리", "다온", "바른", "새빛", "푸른", "솔빛",
    "아람", "미르", "해솔", "별하", "도담", "마루", "나래", "하늘", "윤슬", "보람",
    "여울", "은하", "예담", "소망", "초록", "산들", "온누리", "드림", "빛나", "세움",
    "이룸", "미래", "동행", "참빛", "열린", "맑은", "고운", "늘봄", "한결", "으뜸",
)

_CORP_SUFFIXES: tuple[str, ...] = (
    "솔루션", "테크놀로지", "시스템즈", "무역", "물산", "로지스틱스", "상사",
    "바이오", "네트웍스", "인더스트리", "전자", "컨설팅", "데이터", "엔지니어링",
    "커머스", "인터내셔널", "모빌리티", "소재", "정밀", "홀딩스",
)

_EN_ORG_FIRST: tuple[str, ...] = (
    "Apex", "BluePeak", "Crestline", "Northstar", "Harborview", "Summit",
    "Pacific", "Vanguard", "Silverline", "Meridian", "Brightwave", "Clearwater",
    "Eastgate", "Oakridge", "Keystone", "Bridgeport", "Redwood", "Stratos",
)

_EN_ORG_SECOND: tuple[str, ...] = (
    "Trading Co., Ltd.", "Logistics Inc.", "Global Corp.", "Industries Ltd.",
    "Solutions Co., Ltd.", "Supply Chain Inc.", "Freight Ltd.", "Exports Co.",
)

_EMAIL_DOMAINS: tuple[str, ...] = (
    "gaonmail.kr", "hanbit-tech.co.kr", "daonworks.kr", "nuricloud.co.kr",
    "bluepeak-trade.com", "seoum-logistics.kr", "barunmail.net", "cheongram.ac.kr",
    "solbit-corp.kr", "miru-mail.co.kr",
)

_KR_SHORT_ADDRESSES: tuple[str, ...] = (
    "서울시 마포구", "서울시 서초구", "서울시 송파구", "서울시 성동구", "서울시 영등포구",
    "경기도 성남시 분당구", "경기도 수원시 영통구", "경기도 용인시 수지구",
    "경기도 고양시 일산동구", "부산시 해운대구", "부산시 수영구", "인천시 연수구",
    "대전시 유성구", "대구시 수성구", "광주시 서구", "울산시 남구", "제주시 연동",
)

_KR_ROAD_NAMES: tuple[str, ...] = (
    "가온대로", "한빛로", "청람중앙로", "누리과학로", "다온길",
    "새빛로", "솔빛대로", "마루길", "해솔로", "윤슬중앙길",
    "바른테크로", "여울로", "나래길", "도담대로", "세움산업로",
)

_EN_GIVEN_HANDLES: tuple[str, ...] = (
    "harin", "minsu", "seoyeon", "jihoon", "yujin", "dohyun", "soyeon", "junho",
    "eunji", "taehyun", "hyunwoo", "jiwon", "seungmin", "dayeon", "woojin", "chaewon",
)

_EN_FAMILY_HANDLES: tuple[str, ...] = (
    "kim", "lee", "park", "choi", "jung", "kang", "cho", "yoon",
    "jang", "lim", "han", "oh", "seo", "shin", "kwon", "hwang",
)


class VirtualPIIGenerator:
    """Deterministic generator producing natural virtual Korean and English PII values."""

    def __init__(self, seed: int = RANDOM_SEED) -> None:
        self._rng = random.Random(seed)
        self._ko_faker = Faker("ko_KR")
        self._en_faker = Faker("en_US")
        self._ko_faker.seed_instance(seed)
        self._en_faker.seed_instance(seed + 1)

    def generate(
        self,
        pii_type: PIIType,
        original_surface: str = "",
        forbidden_values: Set[str] | None = None,
    ) -> str:
        """Generate a realistic virtual PII value preserving subtype and format.

        Args:
            pii_type: Target 12-class PII type.
            original_surface: Original detected substring (used only for format/subtype).
            forbidden_values: Optional set of strings that must not be returned.

        Returns:
            Synthetic PII value distinct from original_surface and forbidden_values.
        """
        forbidden = set(forbidden_values) if forbidden_values else set()
        if original_surface:
            forbidden.add(original_surface)

        candidate = ""
        for _ in range(15):
            candidate = self._generate_once(pii_type, original_surface)
            if candidate and candidate not in forbidden:
                return candidate
        return candidate

    def _generate_once(self, pii_type: PIIType, orig: str) -> str:
        """Dispatch single-attempt generation based on PII type."""
        if pii_type == "PERSON":
            return self._gen_person(orig)
        if pii_type == "AFFILIATION":
            return self._gen_affiliation(orig)
        if pii_type == "PHONE":
            return self._gen_phone(orig)
        if pii_type == "EMAIL":
            return self._gen_email()
        if pii_type == "ADDRESS":
            return self._gen_address(orig)
        if pii_type == "DATE_OF_BIRTH":
            return self._gen_dob(orig)
        if pii_type == "BANK_ACCOUNT":
            return self._gen_bank_account()
        return self._gen_high_risk(pii_type)

    def _gen_person(self, orig: str) -> str:
        """Generate Korean or English personal name matching original script and length."""
        stripped = orig.strip()
        if stripped and stripped.isascii():
            if " " not in stripped:
                return str(self._en_faker.first_name())
            return str(self._en_faker.name())
        if len(stripped) == 1:
            return self._rng.choice(_KR_SURNAMES)
        return str(self._ko_faker.name())

    def _gen_affiliation(self, orig: str) -> str:
        """Generate subtype-preserving school, university, bank, hospital, or company."""
        stripped = orig.strip()
        prefix = self._rng.choice(_ORG_PREFIXES)
        if stripped.endswith("대학원"):
            return f"{prefix}대학교 대학원"
        if stripped.endswith("대학교"):
            return f"{prefix}대학교"
        if stripped.endswith("대학"):
            return f"{prefix}대학"
        if stripped.endswith(("고등학교", "중학교", "초등학교")):
            for tier in ("고등학교", "중학교", "초등학교"):
                if stripped.endswith(tier):
                    return f"{prefix}{tier}"
        if stripped.endswith("은행"):
            return f"{prefix}은행"
        if stripped.endswith(("병원", "의료원")):
            return f"{prefix}병원"
        if stripped.endswith(("연구소", "센터", "연구원")):
            return f"{prefix}연구소"
        if stripped and stripped.isascii():
            return f"{self._rng.choice(_EN_ORG_FIRST)} {self._rng.choice(_EN_ORG_SECOND)}"

        corp = f"{prefix}{self._rng.choice(_CORP_SUFFIXES)}"
        if stripped.startswith("(주)"):
            return f"(주){corp}"
        if stripped.startswith("주식회사"):
            return f"주식회사 {corp}"
        return corp

    def _gen_phone(self, orig: str) -> str:
        """Generate synthetic Korean phone number preserving mobile/landline/intl style."""
        mid = self._rng.randint(2000, 9899)
        tail = self._rng.randint(1000, 9999)
        stripped = orig.strip()
        if stripped.startswith("+82"):
            return f"+82-10-{mid}-{tail}"
        if stripped.startswith(("02", "031", "032", "051", "042", "070")):
            area = self._rng.choice(("02", "031", "051", "042", "070"))
            mid_short = self._rng.randint(200, 989)
            return f"{area}-{mid_short}-{tail}"
        if "-" not in stripped and " " in stripped:
            return f"010 {mid} {tail}"
        return f"010-{mid}-{tail}"

    def _gen_email(self) -> str:
        """Generate a synthetic non-real email address."""
        given = self._rng.choice(_EN_GIVEN_HANDLES)
        family = self._rng.choice(_EN_FAMILY_HANDLES)
        num = self._rng.randint(10, 999)
        domain = self._rng.choice(_EMAIL_DOMAINS)
        sep = self._rng.choice((".", "_", ""))
        return f"{given}{sep}{family}{num}@{domain}"

    def _gen_address(self, orig: str) -> str:
        """Generate short city/district or full road-name address matching granularity."""
        city_dist = self._rng.choice(_KR_SHORT_ADDRESSES)
        if orig and len(orig.strip()) <= 8:
            return city_dist
        road = self._rng.choice(_KR_ROAD_NAMES)
        building = self._rng.randint(12, 380)
        return f"{city_dist} {road} {building}"

    def _gen_dob(self, orig: str) -> str:
        """Generate synthetic birth date preserving Korean or delimited format."""
        year = self._rng.randint(1984, 2004)
        month = self._rng.randint(1, 12)
        day = self._rng.randint(1, 28)
        stripped = orig.strip()
        if stripped.endswith("년생"):
            return f"{year}년생"
        if "." in stripped:
            return f"{year}.{month:02d}.{day:02d}"
        if "-" in stripped:
            return f"{year}-{month:02d}-{day:02d}"
        if "/" in stripped:
            return f"{year}/{month:02d}/{day:02d}"
        return f"{year}년 {month}월 {day}일"

    def _gen_bank_account(self) -> str:
        """Generate synthetic Korean bank account number."""
        style = self._rng.randint(0, 2)
        if style == 0:
            return f"110-{self._rng.randint(100, 999)}-{self._rng.randint(100000, 999999)}"
        if style == 1:
            return (
                f"302-{self._rng.randint(1000, 9999)}-"
                f"{self._rng.randint(1000, 9999)}-{self._rng.randint(10, 99)}"
            )
        return f"1002-{self._rng.randint(100, 999)}-{self._rng.randint(100000, 999999)}"

    def _gen_high_risk(self, pii_type: PIIType) -> str:
        """Generate syntactically valid dummy high-risk identifiers for SECURITY_RULE testing."""
        if pii_type == "CARD_NUMBER":
            return (
                f"4532-{self._rng.randint(1000, 9999)}-"
                f"{self._rng.randint(1000, 9999)}-{self._rng.randint(1000, 9999)}"
            )
        if pii_type == "DRIVER_LICENSE":
            return (
                f"11-{self._rng.randint(15, 25)}-"
                f"{self._rng.randint(100000, 999999)}-{self._rng.randint(10, 99)}"
            )
        if pii_type == "PASSPORT":
            return f"M{self._rng.randint(10000000, 99999999)}"
        yy = self._rng.randint(85, 99)
        mm = self._rng.randint(1, 12)
        dd = self._rng.randint(1, 28)
        gender_choices = (5, 6) if pii_type == "FOREIGNER_ID" else (1, 2)
        gender = self._rng.choice(gender_choices)
        return f"{yy:02d}{mm:02d}{dd:02d}-{gender}{self._rng.randint(100000, 999999)}"

    def pick_virtual_bank_name(self) -> str:
        """Return a fictional Korean bank name for settlement clauses."""
        return f"{self._rng.choice(_ORG_PREFIXES)}은행"


def is_clean_surface(value: str) -> bool:
    """Verify generated virtual PII has no accidental newlines or untrimmed edges."""
    if not value or "\n" in value or value != value.strip():
        return False
    return re.search(r" {2,}", value) is None
