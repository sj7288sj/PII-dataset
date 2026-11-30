# Project Context: Task-Aware Multimodal PII Gateway

이 문서는 AGIdle 팀(최동하, 이승준)의 캡스톤 디자인 프로젝트 **Task-Aware Multimodal PII Gateway**의 전역 개발 컨텍스트 및 코딩 규칙을 정의한다. Antigravity 에이전트는 이 워크스페이스에서 코드를 설계·작성·리뷰할 때 아래의 설계 원칙과 제약 사항을 최우선으로 준수해야 한다.

> **상세 데이터셋 구축 명세 참조:** `@DATASET_PIPELINE_SPEC.md`

---

## 1. 프로젝트 핵심 목표 및 문제 의식
- **배경:** 사용자가 생성형 AI(외부 LLM)에 텍스트·이미지·PDF를 입력할 때 민감한 개인정보(PII)가 의도치 않게 유출될 위험이 크다. 그러나 모든 PII를 일괄 제거(All-REDACT)하면 작업 수행에 필요한 핵심 정보·참조 관계가 손실되어 AI 응답 품질(Task Utility)이 급락한다.
- **해결책:** 사용자와 외부 LLM 사이에 위치하는 독립 보안 게이트웨이를 구축한다. 개인정보의 위험도와 사용자의 작업 목적(Task) 및 문맥(Context)을 함께 분석하여, 개별 PII 엔티티마다 **`REDACT`(제거) / `ABSTRACT`(관계 보존 가명화·일반화) / `RETAIN`(원본 유지)** 3단계 정책을 동적으로 결정하고 원본 포맷(Text/Image/PDF)에 물리적으로 변환 적용한다.
- **외부 전송 통제 범위:** 본 프로젝트는 외부 LLM 전송 허용 여부를 결정하는 별도 정책 기능을 구현 범위에서 제외한다. `RETAIN`은 "작업 수행에 원본 값이 필요하다"는 의미이며, 최종 결과는 변환된 입력물 및 검증 상태 리포트를 사용자에게 제공하는 범위로 한정한다.

---

## 2. 아키텍처 핵심 구분 (절대 혼동 금지)
에이전트는 **실시간 게이트웨이 추론 파이프라인**과 **오프라인 학습 데이터셋 구축 파이프라인**을 철저히 구분해야 한다.

1. **실시간 게이트웨이 추론 (Runtime Inference):**
   - 반복적인 LLM 시뮬레이션(Oracle)을 **절대 실행하지 않는다.**
   - 흐름: `Input Processor (UTL 생성)` $\rightarrow$ `PII Detection Engine (Regex + KoPII RoBERTa Base)` $\rightarrow$ 고위험 5종 즉시 `REDACT` 분리 $\rightarrow$ Task-Aware 7종만 **파인튜닝된 `klue/roberta-base` 3-Class 분류기**로 추론 $\rightarrow$ `Transformation Engine (원본 변환 및 잔존 검증)`.
2. **오프라인 데이터셋 구축 (Current Phase — Dataset Pipeline):**
   - 순정 `klue/roberta-base`에 3-Class 분류 헤드(`AutoModelForSequenceClassification`, `num_labels=3`)를 부착해 파인튜닝하기 위한 자체 한국어 정책 데이터셋을 구축하는 단계이다.
   - `KoPII RoBERTa Base`(탐지용, 추가 학습 없음)와 `klue/roberta-base`(정책 분류용, 직접 파인튜닝)는 기반 아키텍처는 같으나 **역할과 Head가 완전히 다른 별개 모델 인스턴스**이다.

---

## 3. 개인정보(12종) 및 대표 Task(5종) 정의

### 3.1. 보호 대상 개인정보 12종
- **강제 REDACT 대상 5종 (`decision_source: "SECURITY_RULE"`):**
  - `RRN`(주민등록번호), `FOREIGNER_ID`(외국인등록번호), `PASSPORT`(여권번호), `DRIVER_LICENSE`(운전면허번호), `CARD_NUMBER`(카드번호)
  - 작업 목적과 무관하게 즉시 `REDACT` 확정. **오라클 탐색 및 Task-Aware 분류 모델 학습 대상에서 제외**하며, 문맥 전달 시 사전 마스킹한다.
- **Task-Aware 판단 대상 7종 (`decision_source: "TASK_AWARE"`):**
  - `PERSON`(개인 이름), `PHONE`(전화번호), `EMAIL`(이메일 주소), `ADDRESS`(주소), `BANK_ACCOUNT`(금융 계좌번호), `DATE_OF_BIRTH`(생년월일), `AFFILIATION`(소속기관)
  - 참고: `AFFILIATION`에 대해 별도의 '개인정보 여부 분류기'를 두지 않으며, 일반 기관명처럼 보호가 불필요한 경우 Task-Aware 모델이 문맥상 `RETAIN`으로 예측하도록 설계한다.
- **탐지 모델 출력(20종) 대비 범위 외 8종 처리 원칙:**
  - `seongyeon1/ko-pii-ner-roberta-base`가 출력하는 20종 라벨 중 위 12종에 해당하지 않는 나머지 8종(`AGE`, `BIZ_REG_NUM`, `IP_ADDRESS`, `PLATE_NUM`, `POSITION`, `SENSITIVE_ATTR`, `URL_PERSONAL`, `USER_ID`)은 프로젝트 간소화를 위해 **현재 데이터셋 라벨링 및 학습 대상에서 반드시 제외**한다.
  - 단, 추후 기능 확장을 고려해 과도한 추상화 없이 `config.py`의 단일 라벨 매핑 테이블(`KOPII_LABEL_MAP`, 미사용 8종은 `None` 매핑) 수준의 최소 확장 여지(흔적기관)만 유지한다.

### 3.2. 대표 Task 유형 5종
| 코드 | 유형 | 정의 및 주요 평가 기준 |
| :--- | :--- | :--- |
| `T1` | 요약 | 원문 핵심 정보 압축 (핵심 사실 보존) |
| `T2` | 교정·재작성 | 원문 의미 유지하며 표현·문장 구조 수정 (원문 의미 보존) |
| `T3` | 정보 추출 | 문서에 명시된 특정 정보·항목 반환 (정답 필드 일치) |
| `T4` | 조건 검증 | 특정 형식·조건 충족 여부 판정 (조건 판단 정확도) |
| `T5` | 비교·관계 분석 | 복수 대상의 공통점·차이·의무 관계 분석 (대상 구분 및 관계 정확성) |

---

## 4. 핵심 데이터 구조 (4대 표준 스키마)
백엔드 데이터 구조는 일반 `dict` 남용을 피하고 Pydantic v2 `BaseModel`로 엄격히 관리한다.

1. **`Request`**: `task_text`, `inputs` (실시간 게이트웨이에서는 Task 문장 내 PII도 보호 대상. 단, **1차 오프라인 데이터셋 구축 단계에서는 오프셋 안정성을 위해 `task_text` 내 PII를 배제**하고 본문 `text` 내 PII만 통제한다)
2. **`UnifiedTextLayer (UTL)`**: `full_text`, `sources` (`source_id`, `source_type`, `source_role`), `segments` (`start`, `end`, `source_id`, `locations`)
3. **`PIIEntity`**: `entity_id`, `type`, `start`, `end`, `detection_method` (`REGEX` | `NER` | `HYBRID`) — 원본 문자열과 좌표를 중복 저장하지 않음
4. **`TaskAwareDecision`**: `entity_id`, `action` (`REDACT` | `ABSTRACT` | `RETAIN`), `decision_source` (`SECURITY_RULE` | `TASK_AWARE`)

---

## 5. 필수 코딩 스타일 및 보안 규칙 (팀 표준)
- **Python 3.11+ / PEP 8 & Google Style:**
  - 공백 4칸 들여쓰기, 한 줄 최대 100자, `snake_case`(함수/변수), `PascalCase`(클래스), `UPPER_SNAKE_CASE`(상수).
  - 와일드카드 임포트(`from module import *`) 금지. 표준 / 서드파티 / 내부 모듈 3단 그룹 정렬.
  - 함수 본문 길이는 **50줄 이내** 유지, 모든 함수에 **Python 3.11+ Type Hints** 및 **Google Style Docstring** 작성.
  - 복잡한 수식(예: ROUGE-L F1, Utility $U$ 판정 조건)은 반드시 의미 있는 중간 변수로 분할 작성.
- **TypeScript 5.x / React 18 (프론트엔드 작업 시):**
  - 공백 2칸 들여쓰기, 작은따옴표(`'`) 기본(JSX 속성은 큰따옴표 `"`), `var` 및 `any` 사용 금지, `switch` 대신 `Record<K, V>` 객체 매핑 권장.
- **예외 처리:** 포괄적 `except Exception: pass` 절대 금지. 원인별 예외 분리 포획 및 `raise CustomError(...) from e` 체이닝 필수.
- **보안 로깅 (PII Zero-Leakage — 최우선 규칙):**
  - `print()` 및 `console.log()` 사용 금지, 표준 `logging` 모듈만 사용.
  - **주민등록번호, 이름, 연락처 등 원본 PII 평문 및 `full_text`를 로그에 절대 출력하지 않는다.** 반드시 `entity_id`, `type`, `(start, end)` 메타데이터만 기록한다.
- **문자열 오프셋 치환 무결성:**
  - 한 텍스트 내 다수의 PII 구간(`start`, `end`)을 치환/삭제할 때는 인덱스 밀림을 방지하기 위해 **반드시 `start` 기준 내림차순(역순)으로 치환**하고, 치환 후 모든 엔티티의 `start`, `end`를 재계산·검증한다.
  - NER과 Regex가 겹치는 구간은 반드시 Span 병합기에서 충돌 해결 후 중첩 0건을 보장한다.
- **오라클 시뮬레이션 일관성 (데이터셋 구축 시):**
  - 동일 개체가 한 문서에 여러 번 등장할 경우 오라클은 해당 개체의 **모든 출현 구간을 일괄 제거/가명화**하여 평가한다.
  - `korouge-score` 채점 시 한국어 형태소 분석(`kiwipiepy`)을 선행하며, MLX 추론(5A)과 채점(5B)을 분리해 실행한다. 세부 구현 기준은 `@DATASET_PIPELINE_SPEC.md`를 따른다.
- **상수 및 설정 분리:** 임계값($\tau = 0.85$, $\delta = 0.05$), 가중치($0.6$, $0.4$), 모델명, `KOPII_LABEL_MAP` 및 API 키는 하드코딩하지 않고 설정 모듈(`config.py`) 및 `.env`로 분리한다.