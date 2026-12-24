"""Offline 5,000-entry background noise pool and rare-type domain core augmentation."""

import json
import random
from collections.abc import Set
from dataclasses import dataclass
from pathlib import Path

from dataset_pipeline.config import NOISE_POOL_SIZE, RANDOM_SEED, RESOURCES_DATA_DIR
from dataset_pipeline.exceptions import CheckpointError, OffsetIntegrityError
from dataset_pipeline.logging_utils import get_pipeline_logger
from dataset_pipeline.schemas import DomainType, PIIType
from dataset_pipeline.virtual_pii_gen import VirtualPIIGenerator

LOGGER = get_pipeline_logger(__name__)

_TIME_CUES: tuple[str, ...] = (
    "어제 저녁", "지난 주말", "오늘 오전", "방금 전", "이번 토요일",
    "지난 화요일", "어제 점심", "이번 주 금요일", "내일 오후", "그저께",
)
_DELIVERY_ITEMS: tuple[str, ...] = (
    "배달 음식", "생수 택배", "도서 주문 건", "세탁물 수거", "식료품 배송",
    "생활용품 택배", "커피 원두 주문", "반려동물 사료 배송", "가전 소품 택배",
)
_HOBBY_ACTIVITIES: tuple[str, ...] = (
    "배드민턴 동호회", "주말 등산 모임", "독서 소모임", "러닝 크루", "사진 동아리",
    "수영 강습반", "필라테스 그룹", "보드게임 모임", "자전거 동호회",
)
_MEETING_REASONS: tuple[str, ...] = (
    "저녁 식사", "커피 한잔", "영화 관람", "집들이", "생일 파티",
    "주말 브런치", "전시회 관람", "야구 경기 관람",
)

_NOISE_TEMPLATES: dict[PIIType, tuple[str, ...]] = {
    "PHONE": (
        "{time} {item} 연락처는 {val} 번호로 남겼습니다.",
        "주차장 이동 요청 시 {val} 번호로 전화해 달라고 메모해 두었습니다.",
        "{time} 치과 예약 확인 문자가 {val} 번호로 도착했습니다.",
        "{hobby} 운영진 연락처는 {val}로 저장해 두었습니다.",
        "택배 기사님께 부재 시 {val} 번호로 연락 부탁드린다고 남겼습니다.",
        "{time} 미용실 예약 변경을 {val} 번호로 문의했습니다.",
    ),
    "ADDRESS": (
        "{time} 주문한 {item} 배송지는 {val} 주소로 지정했습니다.",
        "이번 주말 {meeting} 모임 장소는 {val} 근처 카페입니다.",
        "{hobby} 정기 모임은 매주 토요일 {val} 인근 체육관에서 열립니다.",
        "중고 서적 직거래를 {val} 앞 편의점에서 진행하기로 했습니다.",
        "{time} 세탁물 방문 수거 주소를 {val} 위치로 등록해 두었습니다.",
        "지인에게 {val}에 있는 맛집을 추천받았습니다.",
    ),
    "PERSON": (
        "{time} 친구 {val}님과 함께 {meeting} 약속을 잡았습니다.",
        "{hobby}에서 새로 알게 된 {val}님이 사진을 공유해 주셨습니다.",
        "부재중 {item}{item_topic} 옆집 {val}님이 대신 받아 주셨습니다.",
        "이번 주말 {meeting} 일정은 {val}님과 조율 중입니다.",
        "{time} 동창 {val}님에게 안부 연락이 왔습니다.",
        "헬스장 담당 트레이너 {val} 선생님과 운동 일정을 변경했습니다.",
    ),
    "EMAIL": (
        "개인 뉴스레터와 쇼핑 영수증은 {val} 메일로 받고 있습니다.",
        "{time} 예매한 공연 모바일 티켓이 {val} 메일로 발송되었습니다.",
        "{hobby} 월간 일정표는 {val} 주소로 공유받기로 했습니다.",
        "개인 클라우드 사진 백업 알림이 {val} 계정으로 들어왔습니다.",
        "{item} 교환 안내 메일이 {val} 주소로 도착해 확인했습니다.",
        "도서관 대출 반납 예정 안내를 {val} 메일로 설정해 두었습니다.",
    ),
    "BANK_ACCOUNT": (
        "{hobby} 이번 달 회비는 총무 계좌({val})로 이체했습니다.",
        "{time} 중고거래 대금은 판매자 계좌({val})로 송금했습니다.",
        "{meeting} 식사비 더치페이 정산은 계좌 {val}에 보냈습니다.",
        "공동구매 취소 환불 계좌로 개인 계좌({val})를 등록했습니다.",
        "동창회 모임 회비 납부 계좌가 {val} 번호로 변경되었습니다.",
        "{time} 주차 정기권 비용을 계좌 {val}에 이체했습니다.",
    ),
    "DATE_OF_BIRTH": (
        "가족 중 동생 생일이 {val}이라 {time} 선물을 미리 주문했습니다.",
        "카페 멤버십 생일 쿠폰 기준일이 {val}로 등록되어 있습니다.",
        "오랜 친구 생일이 {val}이어서 이번 주말 {meeting} 일정을 잡았습니다.",
        "개인 다이어리에 {val} 출생 지인의 생일 일정을 메모해 두었습니다.",
        "동호회 생일 축하 공지에 {val} 생일자 명단이 올라왔습니다.",
        "헬스장 회원카드 본인 확인용 생년월일이 {val}로 기재되어 있습니다.",
    ),
    "AFFILIATION": (
        "퇴근 후에는 매주 {val}에서 열리는 {hobby}에 참여하고 있습니다.",
        "{time} {val} 문화센터에서 주관한 원데이 클래스에 다녀왔습니다.",
        "주말마다 {val} 소속 봉사단 활동으로 유기견 보호소를 방문합니다.",
        "동네 지인들과 {val} 앞 도서관에서 주말 독서 모임을 합니다.",
        "건강 관리를 위해 최근 {val} 스포츠센터에 새로 등록했습니다.",
        "{time} {val} 동문회 공지 문자를 받았습니다.",
    ),
}

_TRADE_BANK_TEMPLATES: tuple[str, ...] = (
    "대금 결제는 {bank} 계좌({val})로 선적 완료 후 7영업일 이내 송금 부탁드립니다.",
    "수입 관세 및 운임 정산은 {bank} {val} 계좌로 입금해 주시기 바랍니다.",
    "인보이스 잔금 송금 계좌는 {bank} {val}이며 입금 후 송금증 회신 바랍니다.",
    "계약 보증금 및 통관 수수료 정산 계좌는 {bank}({val})로 지정되어 있습니다.",
    "물품 대금 정산 시 당사 지정 계좌인 {bank} {val} 계좌로 이체 부탁드립니다.",
    "선적 서류 확인 후 결제 금액을 {bank} 계좌({val})로 입금 처리해 주십시오.",
)

_RESUME_BANK_TEMPLATES: tuple[str, ...] = (
    "최종 합격 및 입사 확정 시 급여 수령 계좌는 {bank}({val})로 등록 예정입니다.",
    "면접비 및 채용 전형 교통비 정산 계좌는 {bank} {val} 번호로 신청했습니다.",
    "인턴십 활동비 및 연구 장려금 수령 계좌로 {bank} 계좌({val})를 사용하고 있습니다.",
    "입사 후 급여 이체 및 복리후생비 지급 계좌는 {bank} {val}로 기재합니다.",
    "채용 전형 면접비 지급 요청 계좌는 {bank}({val})이며 본인 명의입니다.",
    "프리랜서 프로젝트 정산 및 급여 수령 계좌는 {bank} {val} 계좌를 이용 중입니다.",
)

_RESUME_DOB_TEMPLATES: tuple[str, ...] = (
    "지원자 기본 인적사항은 생년월일 {val}이며, 채용 공고의 필수 자격 요건을 충족합니다.",
    "저는 {val} 출생으로, 대학 전공 과정과 실무 프로젝트를 통해 직무 역량을 쌓아 왔습니다.",
    "인적사항 요약: 생년월일 {val}, 즉시 근무 가능하며 협업 중심의 업무 방식을 지향합니다.",
    "생년월일 {val} 기준으로 관련 직무 경력과 자격 요건을 성실히 준비해 왔습니다.",
    "기본 정보상 생년월일은 {val}이며, 꾸준한 학습을 통해 최신 기술 변화에 대응하고 있습니다.",
    "출생일 {val}로, 학업과 현장 경험을 병행하며 문제 해결 능력을 길러 왔습니다.",
)

_RESUME_ADDR_TEMPLATES: tuple[str, ...] = (
    "현재 거주지는 {val}이며, 출퇴근 및 현장 근무에 무리가 없습니다.",
    "현 주소는 {val}로, 주 5일 오피스 출근 및 외근 일정 소화가 가능합니다.",
    "거주 지역은 {val}이며, 필요 시 출장 및 파견 근무에도 적극 협조할 수 있습니다.",
)

_TRADE_ADDR_TEMPLATES: tuple[str, ...] = (
    "최종 물품 인도 및 검수 주소는 {val} 물류창고로 지정 부탁드립니다.",
    "원본 선적 서류 및 세금계산서 우편 수령지는 {val} 사무실입니다.",
    "화물 통관 완료 후 내륙 운송 도착지는 {val} 사업장으로 배차 바랍니다.",
)


@dataclass(frozen=True)
class NoisePoolEntry:
    """Single offline background noise sentence with exact PII offset."""

    noise_id: str
    pii_type: PIIType
    value: str
    start_in_noise: int
    end_in_noise: int
    background_noise: str


@dataclass(frozen=True)
class CoreAugmentClause:
    """Domain-natural core clause injecting a scarce Task-Aware PII type."""

    pii_type: PIIType
    value: str
    start_in_clause: int
    end_in_clause: int
    clause_text: str


def _hangul_topic_particle(phrase: str) -> str:
    """Return Korean topic particle ('은' or '는') matching the last syllable's coda."""
    trimmed = phrase.strip()
    if not trimmed:
        return "은"
    code = ord(trimmed[-1])
    if 0xAC00 <= code <= 0xD7A3:
        return "은" if (code - 0xAC00) % 28 != 0 else "는"
    return "은"


def _render_single_slot(template: str, pii_value: str, **extras: str) -> tuple[str, int, int]:
    """Render a template containing '{val}' and return exact (text, start, end) of pii_value."""
    marker = "__PII_SLOT_MARKER__"
    rendered = template.format(val=marker, **extras)
    start = rendered.index(marker)
    final_text = rendered.replace(marker, pii_value, 1)
    end = start + len(pii_value)
    if final_text[start:end] != pii_value:
        raise OffsetIntegrityError("Rendered slot offset mismatch.")
    return final_text, start, end


def generate_background_noise_pool(
    size: int = NOISE_POOL_SIZE,
    seed: int = RANDOM_SEED,
) -> list[NoisePoolEntry]:
    """Generate a balanced offline pool of everyday Korean background noise sentences.

    Args:
        size: Number of unique noise entries to generate (default 5,000).
        seed: Deterministic random seed.

    Returns:
        List of validated NoisePoolEntry instances balanced across all 7 Task-Aware types.
    """
    rng = random.Random(seed + 100)
    gen = VirtualPIIGenerator(seed=seed + 200)
    pii_types: tuple[PIIType, ...] = (
        "PHONE", "ADDRESS", "PERSON", "EMAIL", "BANK_ACCOUNT", "DATE_OF_BIRTH", "AFFILIATION"
    )
    entries: list[NoisePoolEntry] = []
    seen_sentences: set[str] = set()

    idx = 0
    while len(entries) < size:
        pii_type = pii_types[idx % len(pii_types)]
        idx += 1
        template = rng.choice(_NOISE_TEMPLATES[pii_type])
        orig_hint = ""
        if pii_type == "AFFILIATION":
            orig_hint = "가온대학교"
        elif pii_type == "ADDRESS":
            orig_hint = "서울특별시 서초구 반포대로 142"
        pii_val = gen.generate(pii_type, original_surface=orig_hint)
        item = rng.choice(_DELIVERY_ITEMS)
        text, start, end = _render_single_slot(
            template,
            pii_val,
            time=rng.choice(_TIME_CUES),
            item=item,
            item_topic=_hangul_topic_particle(item),
            hobby=rng.choice(_HOBBY_ACTIVITIES),
            meeting=rng.choice(_MEETING_REASONS),
        )
        if text in seen_sentences:
            continue
        seen_sentences.add(text)
        entries.append(
            NoisePoolEntry(
                noise_id=f"NOISE_{len(entries) + 1:05d}",
                pii_type=pii_type,
                value=pii_val,
                start_in_noise=start,
                end_in_noise=end,
                background_noise=text,
            )
        )
    return entries


def build_or_load_noise_pool(
    pool_path: Path = RESOURCES_DATA_DIR / "background_noise_pool.jsonl",
    size: int = NOISE_POOL_SIZE,
    seed: int = RANDOM_SEED,
) -> list[NoisePoolEntry]:
    """Load existing offline noise pool or build and persist a fresh 5,000-entry pool.

    Args:
        pool_path: JSONL file path for the offline noise pool.
        size: Desired pool size when generating.
        seed: Random seed for reproducible generation.

    Returns:
        List of NoisePoolEntry records.
    """
    if pool_path.exists():
        try:
            lines = pool_path.read_text(encoding="utf-8").splitlines()
            loaded = [NoisePoolEntry(**json.loads(line)) for line in lines if line.strip()]
            if len(loaded) >= size:
                return loaded
        except (OSError, json.JSONDecodeError, TypeError) as exc:
            raise CheckpointError(f"Failed to load noise pool at '{pool_path}'.") from exc

    pool_path.parent.mkdir(parents=True, exist_ok=True)
    entries = generate_background_noise_pool(size=size, seed=seed)
    tmp_path = pool_path.with_suffix(".jsonl.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            for item in entries:
                handle.write(json.dumps(item.__dict__, ensure_ascii=False) + "\n")
        tmp_path.replace(pool_path)
    except OSError as exc:
        raise CheckpointError(f"Failed to persist noise pool at '{pool_path}'.") from exc

    LOGGER.info("Offline background noise pool built | size=%d", len(entries))
    return entries


def generate_core_augmentation_clause(
    pii_type: PIIType,
    domain: DomainType,
    generator: VirtualPIIGenerator,
    rng: random.Random,
    forbidden_values: Set[str],
) -> CoreAugmentClause:
    """Create a domain-natural core sentence inserting a rare Task-Aware PII entity.

    Args:
        pii_type: Scarce PII type to inject ('BANK_ACCOUNT', 'DATE_OF_BIRTH', or 'ADDRESS').
        domain: Target document domain ('RESUME' or 'TRADE_CONTRACT').
        generator: VirtualPIIGenerator instance.
        rng: Deterministic RNG for template selection.
        forbidden_values: Existing entity values in the document to avoid collisions.

    Returns:
        Validated CoreAugmentClause with exact offsets inside clause_text.
    """
    if pii_type == "BANK_ACCOUNT":
        bank_templates = _RESUME_BANK_TEMPLATES if domain == "RESUME" else _TRADE_BANK_TEMPLATES
        template = rng.choice(bank_templates)
        val = generator.generate("BANK_ACCOUNT", forbidden_values=forbidden_values)
        clause, s, e = _render_single_slot(template, val, bank=generator.pick_virtual_bank_name())
    elif pii_type == "DATE_OF_BIRTH":
        template = rng.choice(_RESUME_DOB_TEMPLATES)
        dob_hint = "1995년 5월 14일"
        val = generator.generate("DATE_OF_BIRTH", dob_hint, forbidden_values=forbidden_values)
        clause, s, e = _render_single_slot(template, val)
    else:
        templates = _RESUME_ADDR_TEMPLATES if domain == "RESUME" else _TRADE_ADDR_TEMPLATES
        template = rng.choice(templates)
        addr_hint = "서울특별시 서초구 반포대로 142"
        val = generator.generate("ADDRESS", addr_hint, forbidden_values=forbidden_values)
        clause, s, e = _render_single_slot(template, val)
    return CoreAugmentClause(pii_type, val, s, e, clause)
