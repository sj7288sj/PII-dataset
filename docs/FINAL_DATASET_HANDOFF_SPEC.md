# 최종 데이터셋 간략 명세서 (게이트웨이 연동용)

> **대상:** PII 입력·탐지 파이프라인(`pii-gateway`) ↔ 정책 분류기(`klue/roberta-base`) 연동 담당자  
> **도메인:** 한국어 이력서·자기소개서 (`RESUME` 100%, 가상 치환 Faker PII 전용)  
> **규모:** 최종 확정 `955`문서 / `5,621` 학습 엔티티 (`group_id` 기준 8:1:1 분할, 분할 간 누수 0건)

---

## 1. 최종 산출물 파일 목록 (`data/final/`)

| 파일 | 행 수 | 크기 | 용도 |
| :--- | ---: | ---: | :--- |
| `flattened_entities.jsonl` | **5,621** | 6.63 MB | **`klue/roberta-base` 파인튜닝 직접 입력 파일** (엔티티 1건 = 1행, `train 4,434 / val 632 / test 555`) |
| `train.jsonl` | 756 | 3.36 MB | 문서 단위 최종 학습셋 (`PASS + 인간 검수 KEEP`) |
| `val.jsonl` | 104 | 0.47 MB | 문서 단위 최종 검증셋 |
| `test.jsonl` | 95 | 0.42 MB | 문서 단위 최종 테스트셋 |
| `step6_report.json` | - | 1.0 KB | 최종 분포·분할·무결성 요약 리포트 |

---

## 2. 핵심 스키마 구조

### 2.1. 모델 학습용 전개 파일 (`flattened_entities.jsonl`)
한 문서에 포함된 **Task-Aware 대상 7종 PII**를 출현(span) 단위로 전개한 JSONL입니다.

```json
{
  "sample_id": "SMP_0001",
  "doc_id": "DOC_000001",
  "group_id": "GRP_000001",
  "split": "train",
  "task_type": "T3",
  "entity_id": "E001",
  "entity_type": "PHONE",
  "action": "RETAIN",
  "task_text": "지원자의 핵심 경력과 연락 가능 수단을 정리해 주세요.",
  "context_window": "...타겟 PII 중심 최대 420자 문맥 (가상값: 010-0000-0000)...",
  "target_start_in_window": 28,
  "target_end_in_window": 41,
  "was_window_sliced": true
}
```

| 필드 | 타입 | 설명 |
| :--- | :--- | :--- |
| `split` | `train \| val \| test` | `group_id` 단위 층화 분할 |
| `task_type` | `T1 \| T2 \| T3 \| T4 \| T5` | 요약 / 교정·재작성 / 정보 추출 / 조건 검증 / 비교·관계 분석 |
| `entity_type` | 7종 (`PIIType`) | `PERSON`, `PHONE`, `EMAIL`, `ADDRESS`, `BANK_ACCOUNT`, `DATE_OF_BIRTH`, `AFFILIATION` |
| `action` | 3-Class (`PolicyAction`) | **`REDACT`** (65.3%) / **`ABSTRACT`** (13.0%) / **`RETAIN`** (21.7%) |
| `task_text` | `str` | 사용자 작업 요청 문장 (학습셋 내 PII 미포함) |
| `context_window` | `str` | 타겟 엔티티 중심 최대 **420자** 본문 슬라이스 (`task_text + context_window` 최대 512자) |
| `target_start_in_window`, `target_end_in_window` | `int` | `context_window` 기준 타겟 PII의 문자 오프셋 `[start:end]` |
| `was_window_sliced` | `bool` | 원문이 420자를 초과해 슬라이싱되었는지 여부 |

### 2.2. 문서 단위 파일 (`train.jsonl` / `val.jsonl` / `test.jsonl`)
원문 전체와 엔티티 목록, Judge 검증 결과를 포함합니다.

- 주요 필드: `sample_id`, `doc_id`, `group_id`, `split`, `domain`, `task_type`, `task_text`, `text`, `entities[]`, `validation`
- `entities[]` 원소: `entity_id`, `type`, `action`, `decision_source` (`TASK_AWARE` | `SECURITY_RULE`), `start`, `end`, `canonical_id`, `origin` (`VIRTUALIZED` | `CORE_AUGMENTED` | `NOISE`), `oracle_score`

---

## 3. 탐지 파이프라인(`pii-gateway`) ↔ 분류기 연결 규약

| 항목 | 현재 데이터셋 / 학습 모델 규약 | 게이트웨이 연동 시 맞출 사항 |
| :--- | :--- | :--- |
| **분류 대상 PII (7종)** | `PERSON`, `PHONE`, `EMAIL`, `ADDRESS`, `BANK_ACCOUNT`, `DATE_OF_BIRTH`, `AFFILIATION` | 고위험 5종(`RRN`, `FOREIGNER_ID`, `PASSPORT`, `DRIVER_LICENSE`, `CARD_NUMBER`)은 `SECURITY_RULE` 즉시 `REDACT` 처리 후 모델 입력에서 제외 |
| **출력 라벨 (3-Class)** | `REDACT` · `ABSTRACT` · `RETAIN` | `gateway.schema.Action` Enum과 1:1 일치 |
| **고위험 사전 마스킹 토큰** | 데이터셋 생성 시 `[MASKED_HIGH_RISK]` 사용 | 파인튜닝 전처리에서 `pii-gateway` `masked_full_text()`와 동일한 **`[REDACTED]`** 로 통일 예정 |
| **모델 입력 구성** | `(task_text, context_window)` + 타겟 구간 `[start:end]` | 추론 시에도 타겟 엔티티 중심 **420자 윈도우** 및 동일 위치 마커(`[E]`~`[/E]`) 적용 필요 |
| **판단 단위 매핑** | 엔티티 출현(`entity_id`) 단위 예측 | `TaskAwarePolicy.decide()`는 `ValueGroup`(`vg_id`) 단위 반환 → 동일 그룹 내 다중 출현 시 집계 규칙(예: 확률 평균 또는 보수적 우선순위 `REDACT > ABSTRACT > RETAIN`) 합의 필요 |
