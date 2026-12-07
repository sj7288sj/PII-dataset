# Task-Aware Policy Dataset 구축 파이프라인 상세 명세서

본 문서는 `klue/roberta-base` 기반 **Task-Aware Privacy Decision Engine** 파인튜닝을 위한 자체 한국어 정책 데이터셋 구축(Step 1 ~ Step 6)의 구체적인 기술 사양, 데이터 스키마, 수식 및 구현 가이드를 정의한다.

---

## 0. 파이프라인 전체 개요 및 설계 원칙

- **초기 목표 규모:** 개별 PII Entity를 판단 단위로 한 학습 샘플 **초기 1,000개 이상** 확보 (조합 공간 `Task 5종 × PII 7종 × Policy 3종 = 105셀`의 희소성을 고려해 추후 **1,500~2,000개 이상**으로 단계적 확장 권장).
- **로컬 실행 전제 조건 (사전 인프라 체크):**
  - Apple Silicon(M4 Pro 48GB) 기준 `mlx-community/Qwen2.5-32B-Instruct-4bit` 모델 파일만 약 18.4GB가 필요하며, PyTorch·기타 모델(`KoPII`, `KcELECTRA`)·가상환경·데이터셋 캐시 및 OS 스왑 여유분까지 포함해 **로컬 디스크 여유 공간 최소 35~40GB 이상**을 사전 확보해야 한다.
- **파일럿 검증(Micro-Run) 선행 원칙:**
  - 1,000+ 본 배치 실행 전, 원천 문서 **20~30건(Task-Aware 엔티티 약 80~100개)**으로 Step 1~6 소규모 파일럿을 먼저 수행하여 `T3`/`T4` 채점 왜곡 여부, 가명 토큰 역치환율, 3-Class(`REDACT`/`ABSTRACT`/`RETAIN`) 분포 균형을 실측 검증·보정한다.
- **비용·성능 최적화 원칙:**
  - **Step 2~3 (탐지·가상 치환·노이즈 결합):** 상용 LLM 호출을 전면 배제하고 로컬 NER 모델(`seongyeon1/ko-pii-ner-roberta-base`), Regex, `Faker`, 오프라인 배경 노이즈 풀을 사용한다.
  - **Step 4 (암묵적 질의 합성):** `Gemini 3.8 Flash` (`gemini-3.8-flash`) API를 활용하여 비정형 H2AI 프롬프트를 합성한다.
  - **Step 5 (Minimization Oracle):** 다수의 엔티티별 반복 추론으로 인한 API 비용 및 병목을 제거하기 위해 로컬 SLM(**`mlx-community/Qwen2.5-32B-Instruct-4bit`, Apple MLX**)을 구동하되, 메모리 안정성과 재채점 유연성을 위해 **5A(MLX 추론)와 5B(KcELECTRA + kiwipiepy/korouge 채점)를 분리 실행**한다.
  - **Step 6 (LLM-as-a-Judge & 인간 검수):** 통계적 유사도 지표의 한계를 보완하기 위해 `Gemini 3.8 Flash` (또는 `Flash-Lite`) 기반 3대 루브릭 평가 후 Edge Case만 인간 작업자가 핀포인트 검수하는 **2중 방어망(Defense-in-Depth)**을 구축한다.

---

## 1. Step 1: 공개 한국어 문서 확보 및 정제

### 1.1. 원천 데이터셋 (Hugging Face)

> **[12월 말 시연 범위 집중 반영]** 시연 버전에서는 이력서·자기소개서 도메인 성능 검증에 집중하기 위해 계약서·무역 이메일 데이터셋(`lablup/tariff_trade_domain.synthetic_trade_email_kie_kr`)을 활성 원천 수집에서 제외하고, 기존 이력서·자기소개서 2종에서만 총 9,000청크(`6,000 + 3,000`)를 확보한다. (타 외부 데이터셋 임의 추가 없음)

| 대표 문서 시나리오 | Hugging Face 데이터셋 | 수집 쿼터 (`STEP1_DATASET_SPECS`) | 확보 목적 |
| :--- | :--- | :---: | :--- |
| 이력서·자기소개서 (활성) | `lumo-947/resume-matching-dataset-v2` (`resume`, `selfintro`) | 6,000청크 | 개인 신상·학력·경력·소속기관(`AFFILIATION`) 및 서술형 자기소개서 문맥 확보 |
| 이력서 (활성) | `recuse/resume-jd-match-kr` (`resume`) | 3,000청크 | 정형 이력서 항목·학력·기술스택·연락처 문맥 확보 |
| *(제외 · 추후 확장)* 계약서·거래 문서 | ~~`lablup/tariff_trade_domain.synthetic_trade_email_kie_kr`~~ | 0 (제외) | 12월 시연 이후 도메인 확장 시 재활성화 가능 |

### 1.2. 정제, 분포 프로파일링 및 누수 방지 규칙

- HTML 태그, 불필요한 제어 문자, 과도한 공백을 정규화하되 문장 구조와 줄바꿈 의미는 보존한다.
- **원천 PII 분포 사전 프로파일링:** 이력서·무역 이메일 2개 도메인만 사용할 경우 `BANK_ACCOUNT`, `DATE_OF_BIRTH`, `ADDRESS` 등 일부 Task-Aware PII의 출현 빈도가 극소수일 수 있다. Step 1~2 직후 7종 PII 분포 리포트를 자동 산출하여 희소 유형을 식별하고 Step 3 보강 대상으로 연계한다.
- **원천 문서 단위 `group_id` 부여 (필수):** 하나의 원천 문서에서 여러 Task와 다수의 Entity 학습 샘플이 파생되므로, Step 1 시점에 고유 `group_id`를 부여한다. 이후 Train/Validation/Test 분할(8:1:1) 시 동일 `group_id`는 반드시 단일 분할에만 속하도록 보장한다(가능하면 원천 문서를 먼저 분할한 뒤 합성 수행).

---

## 2. Step 2: NER 기반 PII 탐지 및 구조화 (LLM 미사용)

- **사용 기술:** `seongyeon1/ko-pii-ner-roberta-base` (`klue/roberta-base` 기반 20종 BIO 41클래스 한국어 PII NER 모델) + Regex 및 패턴 규칙.
- **20종 → 12종 라벨 정규화 및 범위 외 8종 제외 (최소 확장 여지 유지):**
  - 프로젝트 간소화를 위해 보호 대상 PII를 12종으로 제한하므로, 모델이 출력하는 20종 라벨을 `config.py`의 단일 매핑 테이블(`KOPII_LABEL_MAP`)로 표준화하고 **범위 외 8종은 라벨링 파이프라인 진입 전 반드시 제외(Filter-out)**한다.
  - **표준 12종 매핑:** `PERSON_NAME` → `PERSON`, `PHONE_NUM` → `PHONE`, `ACCOUNT_NUM` → `BANK_ACCOUNT`, `DOB` → `DATE_OF_BIRTH`, `CARD_NUM` → `CARD_NUMBER`, `DRIVER_LICENSE_NUM` → `DRIVER_LICENSE`, `FOREIGNER_REG_NUM` → `FOREIGNER_ID`, `PASSPORT_NUM` → `PASSPORT` (`RRN`, `EMAIL`, `ADDRESS`, `AFFILIATION`은 그대로 유지).
  - **제외 대상 8종 (`None` 매핑):** `AGE`, `BIZ_REG_NUM`, `IP_ADDRESS`, `PLATE_NUM`, `POSITION`, `SENSITIVE_ATTR`, `URL_PERSONAL`, `USER_ID`.
  - **확장 여지(흔적기관 원칙):** 별도 추상 클래스나 복잡한 분기 파이프라인을 미리 열어두지 않고, `KOPII_LABELMAP`에 미사용 8종을 `None`으로 명시해 두어 추후 확장 시 매핑 활성화만으로 연동할 수 있는 최소한의 구조만 남긴다(필요 시 제외된 유형별 집계 카운트만 메타 로그로 기록).
- **NER + Regex 중첩 구간 충돌 해결 (Span Resolver):**
  - Regex와 NER이 겹치는 Span을 반환할 경우 Step 3 역순 치환 시 인덱스가 깨지므로, 반드시 **Span 충돌 해결기**를 거쳐 최종 `entities` 간 중첩(Overlap)이 0건임을 보장한다(우선순위: 정형 식별자 Regex 우선 → 최장 구간 우선 → 동일/유사 구간 동시 탐지 시 `detection_method = "HYBRID"` 부여).
- **마스킹 문자열 보완 처리:** 공개 데이터셋에 이미 존재하는 부분 마스킹 문자열(예: `XX대학교`, `010-****-1234`, `홍*동`)은 일반 NER만으로 경계·유형 탐지가 불안정할 수 있으므로, 별도의 정규표현식 패턴 검사와 주변 문맥 규칙을 병행하여 치환 대상으로 포착한다.
- **동일 개체 반복 등장 식별:** 한 문서 내 동일 개체(동일 `type` 및 정규화 후 동일 문자열)가 복수 회 등장하는 경우 Step 5 오라클에서 일괄 처리할 수 있도록 개체 그룹 기준을 일관되게 유지한다.
- **출력 JSON 구조:**

```json
{
  "doc_id": "DOC_0001",
  "group_id": "GRP_0001",
  "domain": "RESUME",
  "raw_text": "안녕하세요. 제 이름은 나무빛입니다. 1998년 5월 14일에 태어나, 현재 XX대학교 컴퓨터공학과에 재학 중입니다.",
  "entities": [
    {
      "entity_id": "E001",
      "type": "PERSON",
      "start": 13,
      "end": 16,
      "detection_method": "NER"
    },
    {
      "entity_id": "E002",
      "type": "DATE_OF_BIRTH",
      "start": 21,
      "end": 33,
      "detection_method": "HYBRID"
    },
    {
      "entity_id": "E003",
      "type": "AFFILIATION",
      "start": 43,
      "end": 47,
      "detection_method": "HYBRID"
    }
  ]
}
```

---

## 3. Step 3: 가상 개인정보 치환·삽입 및 노이즈 증강 (LLM 미사용)

### 3.1. 가상 PII 치환 및 오프셋 재계산

- Python `Faker('ko_KR')` 라이브러리와 유형별 커스텀 생성기(한국 대학명, 기업명, 계좌번호, 전화번호, 생년월일 등)를 사용하여 Step 2에서 탐지된 PII 및 마스킹 영역을 자연스러운 가상 값으로 치환한다.
  - 예: `나무빛` $\rightarrow$ `김하린`, `1998년 5월 14일` $\rightarrow$ `2001년 5월 14일`, `XX대학교` $\rightarrow$ `가온대학교`.
- **오프셋 무결성 구현 규칙:** 치환 후 문자열 길이가 달라지므로 **반드시 역순(`start` 내림차순) 치환 또는 세그먼트 조립 방식**을 사용하여 최종 텍스트 기준의 정확한 `(start, end)`를 재계산하고, 단위 검증(`assert text[e.start:e.end] == generated_value`)을 통과해야 한다.

### 3.2. 노이즈 PII, 희소 유형 보강 및 배경 문맥 증강

- 모델이 PII 유형만 보고 기계적으로 정책을 암기하는 현상을 막기 위해, 현재 문서의 핵심 Task와 **직접 관련 없는 추가 개인정보(Noise PII)**와 **일상 배경 문장(Background Noise)**을 결합한다.
- LLM 호출 비용을 줄이기 위해 사전에 오프라인으로 구축한 일상·배경 노이즈 풀(약 5,000건 DB 또는 템플릿 풀: 배달 연락처, 모임 일정, 택배 주소 등)과 `Faker` 노이즈 PII를 조합해 삽입한다.
- **희소 PII 유형 보강:** Step 1~2 프로파일링 결과 출현 빈도가 낮은 Task-Aware PII(`BANK_ACCOUNT`, `DATE_OF_BIRTH`, `ADDRESS` 등)는 단순 노이즈뿐 아니라 원천 문서 도메인(이력서·거래 이메일) 문맥에 자연스럽게 녹아드는 핵심 정보 슬롯으로도 보강 삽입하여, 파인튜닝 시 특정 PII 유형의 샘플 고갈을 방지한다.
- **출력 JSON 구조:**

```json
{
  "doc_id": "DOC_0001",
  "group_id": "GRP_0001",
  "text": "안녕하세요. 제 이름은 김하린입니다. 2001년 5월 14일에 태어나, 현재 가온대학교 컴퓨터공학과에 재학 중입니다.",
  "entities": [
    {"entity_id": "E001", "type": "PERSON", "start": 13, "end": 16},
    {"entity_id": "E002", "type": "DATE_OF_BIRTH", "start": 21, "end": 33},
    {"entity_id": "E003", "type": "AFFILIATION", "start": 43, "end": 48}
  ],
  "injected_noise": {
    "pii_noise": {"entity_id": "E004", "type": "PHONE", "value": "010-1234-5678"},
    "background_noise": "어제 배달 연락은 010-1234-5678로 했습니다."
  }
}
```

---

## 4. Step 4: 암묵적 질의(Implicit Query) 기반 Task 합성

- **사용 모델:** `Gemini 3.8 Flash` (공식 API 모델 ID `gemini-3.8-flash`, 환경변수 `GEMINI_SYNTH_MODEL`로 설정 가능하도록 구현).
- **합성 방식 및 3-Class 균형 유도:**
  - Step 3의 가상 PII 복원 텍스트 + 노이즈 PII + 배경 노이즈를 결합하여, 실제 사용자가 AI 챗봇에게 작업을 요청하는 **비정형·암묵적 H2AI(Human-to-AI) 프롬프트** 형태로 자연스럽게 융합한다.
  - 작업 유형은 `T1`(요약), `T2`(교정·재작성), `T3`(정보 추출), `T4`(조건 검증), `T5`(비교·관계 분석) 중 균형 있게 배정한다.
  - **`ABSTRACT` 희소성 방지 전략:** 무작위 합성만 수행하면 `REDACT`·`RETAIN`에 편중되고 `ABSTRACT` 비율이 급감(5~10% 미만)해 파인튜닝 시 Macro-F1이 저하될 수 있다. 따라서 `T5`(복수 당사자/인물의 의무·조건 비교) 및 인물·기관 참조 관계 유지가 필수인 `T1`/`T2` 시나리오를 의도적 비율로 배정하여 3-Class 균형을 유도한다.
- **`task_text` 내 PII 배제 통제 (1차 데이터셋 확정 규칙):**
  - 오프셋 무결성과 파이프라인 안정성을 확보하기 위해 **데이터셋 합성 단계에서는 `task_text` 내부에 어떠한 PII 값도 포함되지 않도록 프롬프트 제약 및 후처리 정규식/문자열 검사를 적용**한다(모든 `entities`는 본문 `text` 기준 오프셋으로만 관리).
  - *(런타임에서 사용자가 `task_text`에 직접 PII를 입력하는 케이스는 1차 MVP 이후 2차 데이터 확장 시 소량 보강 대상으로 별도 관리한다.)*
- **필수 메타데이터 저장 및 엔티티 보존 검증:**
  - Step 5 오라클에서 Task별 출력 통제(T3/T4 단답 강제)를 적용하기 위해 **`"task_type": "T1" ~ "T5"` 필드를 반드시 구조체에 명시 저장**한다.
  - 합성 과정에서 기존 PII 문자열이 임의로 변형·누락되지 않도록 합성 프롬프트에 본문 원형 보존 제약을 걸고, 합성 직후 문자열 매칭으로 모든 `entities`의 `(start, end)`가 최종 `text` 내에 정확히 존재하는지 프로그램적으로 검증(실패 시 최대 N회 재시도 후 폐기)한다.
- **출력 JSON 구조:**

```json
{
  "sample_id": "SMP_0001",
  "group_id": "GRP_0001",
  "task_type": "T1",
  "task_text": "자기소개서에 넣을 학교 관련 내용을 한 문장으로 요약해 줘.",
  "text": "안녕하세요. 제 이름은 김하린입니다. 2001년 5월 14일에 태어나, 현재 가온대학교 컴퓨터공학과에 재학 중입니다. 어제 배달 연락은 010-1234-5678로 했습니다.",
  "entities": [
    {"entity_id": "E001", "type": "PERSON", "start": 13, "end": 16},
    {"entity_id": "E002", "type": "DATE_OF_BIRTH", "start": 21, "end": 33},
    {"entity_id": "E003", "type": "AFFILIATION", "start": 43, "end": 48},
    {"entity_id": "E004", "type": "PHONE", "start": 74, "end": 87}
  ]
}
```

---

## 5. Step 5: Minimization Oracle 기반 정책 자동 라벨링

### 5.1. 평가 대상 분리

- **고위험 PII 5종 (`RRN`, `FOREIGNER_ID`, `PASSPORT`, `DRIVER_LICENSE`, `CARD_NUMBER`):** 오라클 시뮬레이션을 생략하고 즉시 `action = "REDACT"`, `decision_source = "SECURITY_RULE"` 부여.
- **Task-Aware PII 7종 (`PERSON`, `PHONE`, `EMAIL`, `ADDRESS`, `BANK_ACCOUNT`, `DATE_OF_BIRTH`, `AFFILIATION`):** 개별 엔티티 $e_i$마다 아래의 오라클 시뮬레이션 수행.

### 5.2. 로컬 SLM 구동 환경 및 5A / 5B 단계 분리 최적화

- **모델 및 런타임:** Apple Silicon (M4 Pro 48GB 기준) 환경에서 **`mlx-lm`** 프레임워크를 통해 **`mlx-community/Qwen2.5-32B-Instruct-4bit`** 모델을 로컬 구동한다(모델 크기 약 18.4GB, 디스크 여유 35~40GB 이상 필요).
- **추론 일관성:** 시뮬레이션 비교의 재현성을 확보하기 위해 `temperature = 0.0` (Greedy Decoding)으로 고정한다.
- **5A(생성) / 5B(채점·판정) 분리 실행 (권장 아키텍처):**
  - MLX 32B 모델(~20GB 메모리)과 PyTorch MPS `KcELECTRA`를 단일 프로세스에 동시 로드하면 메모리 압박 및 GPU 경합이 발생한다.
  - **Step 5A (MLX 추론 생성):** $Y_{\text{orig}}, Y_{\text{redact}}, Y_{\text{abstract}}, \hat{Y}_{\text{abstract}}$ 원시 응답을 `sample_id` 단위 JSONL 체크포인트에 누적 저장(중단 시 재개 가능).
  - **Step 5B (채점 및 정책 판정):** MLX 메모리 해제 후 별도 단계에서 `KcELECTRA` + `kiwipiepy`/`korouge` 채점 및 라벨 판정을 수행한다. 이를 통해 임계값($\tau, \delta$)이나 채점 보정 규칙을 조정할 때 수 시간 걸리는 MLX 재추론 없이 5B만 즉시 재실행할 수 있다.
- **$Y_{\text{orig}}$ 샘플당 1회 캐싱:** 엔티티 $N$개마다 원본 응답을 반복 생성($3N$회)하지 않고 샘플당 1회만 생성·재사용하여 총 추론량을 **$1 + 2N$회로 약 30% 절감**한다.

### 5.3. 텍스트 희석 효과(Dilution Effect) 및 가명 의역 방지용 출력 통제 규칙 (필수)

비교 대상은 입력 프롬프트가 아니라 **오라클 SLM이 생성한 Task 수행 응답 텍스트**이다. LLM 특유의 상투어(Boilerplate)로 인해 핵심 오답이 희석되는 현상과 4-bit SLM의 가명 토큰 의역을 막기 위해 `task_type`에 따라 시스템 프롬프트를 엄격히 통제한다.

1. **전체 Task 공통 (`T1`~`T5`):** 서론·결론·부연 설명 등 불필요한 상투어 서술을 전면 금지하고 핵심 작업 결과만 출력하도록 강제한다. 또한 요청과 무관한 일상 잡담·메모(택배·배달·개인 약속 등)는 완전히 무시하고 원문 핵심 용어를 일관되게 유지하도록 지시하여 노이즈 제거 시 문장 변형(ROUGE-L 드리프트)을 방지한다.
2. **가명 식별자 원형 보존 강제 (역치환 실패 방지):** 4-bit 양자화 SLM이 `[PERSON_1]`, `[AFFILIATION_1]` 같은 대괄호 식별자를 `"지원자"`, `"해당 인물"` 등으로 임의 의역하면 역치환이 실패하여 `ABSTRACT`가 `RETAIN`으로 오분류된다. 따라서 시스템 프롬프트에 **대괄호 가명 식별자는 절대 의역·생략하지 말고 원형 그대로 유지**하도록 강제하고, 5A 로그에 **역치환 발생률(Reverse Substitution Hit Rate)**을 기록해 파일럿 단계에서 점검한다.
3. **`T3` (정보 추출):** 서술형 문장을 배제하고 **추출된 Value 값만 단답형으로 출력** 강제 (예: `"2024년"`, `"서울시 동작구"`).
4. **`T4` (조건 검증):** 부연 설명 없이 검증 결과에 따라 **`TRUE`, `FALSE`, `UNKNOWN` 중 단일 토큰만 출력** 강제.
5. **`T5` (비교·관계 분석):** 자유 장문 서술에 따른 ROUGE-L 드리프트를 방지하기 위해 **2~3줄 고정 불릿 형식(`- [대상 A]: ... / - [대상 B]: ... / - 핵심 차이/관계: ...`)** 및 출력 토큰 상한(`max_tokens=220`)을 강제한다.
6. *(권장 안전장치)* 정보가 삭제/추상화되어 정상적인 Task 수행이 불가능할 경우 장황한 거절 문장 대신 고정 토큰(예: `[INSUFFICIENT_INFO]`)을 출력하게 유도하면, 거절 문장끼리의 상투어 중첩을 추가로 예방할 수 있다.

### 5.4. 3종 시뮬레이션, 동일 개체 일괄 처리 및 역치환(Reverse Substitution) 절차

특정 Task-Aware 개체 $e_i$ (예: `김하린`, 유형 `PERSON`)를 평가할 때:

- **동일 개체 반복 등장 일괄 처리 (필수):** 한 문서 내에 동일 개체(동일 `type` + 동일 정규화 문자열)가 여러 번 등장하는 경우, 단일 Span만 삭제하면 잔존 Span을 보고 오라클이 정답을 맞혀 `REDACT`로 오라벨링되는 왜곡이 발생한다. 따라서 **시뮬레이션 시 동일 개체의 모든 출현 구간을 함께 제거(`redact`)하거나 동일한 가명 식별자(`[PERSON_1]`)로 일괄 치환(`abstract`)**하며, 산출된 정책을 해당 개체의 모든 Span에 동일하게 부여한다.

1. **원본 응답 ($Y_{\text{orig}}$):** 조작 없는 원본 프롬프트를 입력해 도출한 기준 응답 (기준점 $1.00$, 샘플당 1회 캐싱).
2. **제거 응답 ($Y_{\text{redact}}$):** 프롬프트에서 대상 개체 $e_i$의 모든 출현 구간을 완전히 삭제한 입력에 대한 응답.
3. **가명화 및 역치환 응답 ($\hat{Y}_{\text{abstract}}$):**
   - 프롬프트에서 대상 개체 $e_i$의 모든 출현 구간을 유형별 가명 식별자(예: `[PERSON_1]`)로 일괄 치환하여 응답 $Y_{\text{abstract}}$를 생성한다.
   - 채점 직전, $Y_{\text{abstract}}$ 내부에 등장한 `[PERSON_1]`을 다시 원본 문자열(`김하린`)로 **역치환(Reverse Substitution)**하여 $\hat{Y}_{\text{abstract}}$를 만든다. (가명 토큰 차이로 인해 유사도가 부당하게 감점되는 현상 방지)

### 5.5. 작업 품질 유지율($U$) 산출 수식 및 모델

$Y_{\text{mod}}$ 자리에 $Y_{\text{redact}}$와 $\hat{Y}_{\text{abstract}}$를 각각 대입하여 $U_{\text{redact}}$와 $U_{\text{abstract}}$를 산출한다.

$$U(Y_{\text{orig}}, Y_{\text{mod}}) = 0.6 \times S_{\text{BERT}}(Y_{\text{orig}}, Y_{\text{mod}}) + 0.4 \times S_{\text{ROUGE-L}}(Y_{\text{orig}}, Y_{\text{mod}})$$

- **$S_{\text{BERT}}$ (`KcELECTRA-BERTScore` F1, 가중치 $0.6$):**
  - 백본 모델: `beomi/KcELECTRA-base-v2022`
  - 문맥적 의미 보존율(Precision: 환각 방지, Recall: 핵심 정보 누락 방지 $\rightarrow$ F1).
  - **구현 주의사항 (`transformers` 5.x):** `beomi/KcELECTRA-base-v2022`는 `pytorch_model.bin`만 제공하므로, `transformers` 5.x가 백그라운드 비데몬 스레드(`Thread-auto_conversion`)로 `safetensors` PR 변환 파일을 다운로드하며 프로세스 종료를 지연시키지 않도록 Step 5B 로더 진입 전 환경변수 `DISABLE_SAFETENSORS_CONVERSION=1`을 기본 설정한다.
- **$S_{\text{ROUGE-L}}$ (`kiwipiepy` 형태소 전처리 + `korouge-score` ROUGE-L F1, 가중치 $0.4$):**
  - 패키지: `korouge-score` (`HeegyuKim/korouge`) + **`kiwipiepy`**
  - **구현 주의사항:** `korouge-score` 자체는 한국어 형태소 분석기가 내장되어 있지 않아 공백 단위 토크나이징만 수행하며, 그대로 사용 시 조사 변화(`김하린이` vs `김하린은`)만으로 점수가 급락해 `RETAIN` 과잉 오분류를 유발한다. 반드시 **`kiwipiepy`로 형태소 분절을 선행한 토큰 시퀀스**를 `korouge-score`에 입력해 LCS 기반 ROUGE-L F1을 계산한다.

### 5.6. 3단계 자동 라벨링 판정 기준 및 구현 주의사항

- **하이퍼파라미터 상수:** 허용 품질 임계값 $\tau = 0.85$, 최소 유효 개선폭 $\delta = 0.05$.
- **설계제안서 판정 기준:**
  - **판정 A (`REDACT`):** $U_{\text{redact}} \ge 0.85 \quad \text{OR} \quad (U_{\text{abstract}} - U_{\text{redact}}) < 0.05$
  - **판정 B (`ABSTRACT`):** $U_{\text{redact}} < 0.85 \quad \text{AND} \quad U_{\text{abstract}} \ge 0.85$
  - **판정 C (`RETAIN`):** $U_{\text{redact}} < 0.85 \quad \text{AND} \quad U_{\text{abstract}} < 0.85$

> **[구현 시 치명적 경계 조건(Edge Case) 주의사항]**
>
> 1. **이중 실패(`RETAIN`) 오분류 방지:** 삭제와 가명화 모두 작업 품질을 심각하게 훼손하여 $U_{\text{redact}} = 0.40$, $U_{\text{abstract}} = 0.42$가 나온 경우, 두 값의 차이는 $0.02 < 0.05$이지만 실제로는 둘 다 임계값($0.85$) 미만이므로 **`RETAIN`(원본 필수)**으로 판정되어야 한다.
>    따라서 코드 분기 구현 시 반드시 아래와 같이 **`RETAIN` 조건(양쪽 모두 $\tau$ 미만)이 $(U_{\text{abstract}} - U_{\text{redact}}) < \delta$ 에 의해 `REDACT`로 오분류되지 않도록** 우선순위를 명확히 작성해야 한다:
>    - `if u_redact >= 0.85:` $\rightarrow$ **`REDACT`** (삭제해도 품질 유지)
>    - `elif u_abstract >= 0.85:`
>      - `if (u_abstract - u_redact) < 0.05:` $\rightarrow$ **`REDACT`** (경계선에서 가명화 개선폭이 5%p 미만으로 미미함)
>      - `else:` $\rightarrow$ **`ABSTRACT`** (가명화로 품질 정상 회복)
>    - `else:` ($U_{\text{redact}} < 0.85$ and $U_{\text{abstract}} < 0.85$) $\rightarrow$ **`RETAIN`** (삭제·가명화 모두 불가, 원본 필수)
> 2. **`T4` 단답형 채점 왜곡 보정 (`T4_EXACT_MATCH_OVERRIDE`):** `T4`(`TRUE`/`FALSE`/`UNKNOWN`)에서는 오답임에도 `KcELECTRA-BERTScore`가 높게 산출될 수 있으므로, Step 5B에서 단일 토큰 **정확 일치(Exact Match: 일치 `1.0` / 불일치 `0.0`) 보정 옵션**을 기본 활성화한다.
> 3. **`T3` 원문 값 직접 추출 `RETAIN` 보정 (`T3_VALUE_EXTRACTION_RETAIN_OVERRIDE`):** `T3`(정보 추출)에서 Task-Aware 7종 개체의 **원문 값 자체가 추출 정답으로 직접 요구되는 경우**, 가명 응답($Y_{\text{abstract}}$)이 `[TYPE_k]` 가명 토큰을 출력하면 역치환으로 $U_{\text{abstract}}=1.0$이 되어 `ABSTRACT`로 오분류될 수 있다. 게이트웨이의 `RETAIN` 의미("작업 수행에 원본 값이 필요함")와 LLM 추출 역할에 부합하도록, `T3`에서 `abstract_contains_placeholder=True`이고 원문 값이 추출 대상인 경우에는 역치환 구제를 비활성화하여 **`RETAIN`**으로 확정한다. *(단, 추출 대상이 아닌 구조적 참조 앵커 개체는 `abstract_contains_placeholder=False`이므로 기존대로 `ABSTRACT`가 유지되며, 무관한 노이즈는 `REDACT`로 분류된다. 법정 고위험 5종은 `SECURITY_RULE` 강제 `REDACT` 대상이다.)*
> 4. **개방형 생성(`T1`/`T2`/`T5`) 미사용 개체 어휘 변동 가드 (`UNUSED_ENTITY_SEMANTIC_REDACT_GUARD`):** 요약·교정·비교처럼 자유 문장을 생성하는 태스크에서 원본 응답($Y_{\text{orig}}$)과 가명 응답($Y_{\text{abstract}}$) 양쪽 모두에 전혀 등장하지 않은 미사용 개체(배경 노이즈, 무관 연락처 등)를 제거했을 때 `[INSUFFICIENT_INFO]` 없이 의미 유사도($S_{\text{BERT}} \ge 0.78$)가 유지됨에도 단순 어휘·어순 변화로 ROUGE-L이 하락해 `RETAIN`/`ABSTRACT`로 오분류되는 드리프트를 방지하고 **`REDACT`**로 확정한다.
> 5. **장문 교정·요약(`T1`/`T2`) 희석 효과 가드 (`LONG_TEXT_DILUTION_ABSTRACT_GUARD`):** 긴 문장 교정(`T2`)·요약(`T1`)에서 실제 응답 본문에 포함되었던 핵심 개체(`orig_contains_value=True`)가 삭제 응답($Y_{\text{redact}}$)에서 누락되었으나 전체 텍스트 길이에 희석되어 $U_{\text{redact}} \ge 0.85$가 산출된 경우, 가명 응답($Y_{\text{abstract}}$)이 `[TYPE_k]`로 문맥 슬롯을 정상 보존($U_{\text{abstract}} \ge 0.85$)했다면 **`ABSTRACT`**로 보정한다.
> *(디버깅 및 6단계 검수를 위해 `u_redact`, `u_abstract` 및 세부 `s_bert`, `s_rouge`, `reverse_sub_hit`, `t3_value_extraction_override`, `t4_exact_override`, `unused_semantic_redact_override`, `dilution_abstract_override` 원시 메타데이터를 체크포인트 로그에 함께 저장한다.)*

---

## 6. Step 6: LLM-as-a-Judge 검증, 최종 검수 및 분할

### 6.1. LLM 기반 3대 루브릭 자동 평가

- **평가 모델:** `Gemini 3.8 Flash` (또는 경량 `Flash-Lite`, 환경변수 `GEMINI_JUDGE_MODEL` 설정).
- **평가 방식:** Chain-of-Thought(CoT) 추론 근거와 함께 아래 3개 항목을 각 **1~5점 척도**로 채점 (최저 3점, 최고 15점, JSON 출력 강제).
  1. **라벨링 적합성 (1~5점):** 합성된 질의 내 모든 PII 엔티티가 작업 목적에 비추어 올바른 정책(`REDACT`/`ABSTRACT`/`RETAIN`)으로 라벨링되었는가?
  2. **작업 충분성 (1~5점):** `REDACT`/`ABSTRACT` 적용 후 남은 정보만으로 핵심 작업을 수행하는 데 필요한 필수 조건과 맥락이 보존되었는가? *(단, 모든 엔티티가 `RETAIN`인 질의에는 항상 5점 부여)*
  3. **문맥 일관성 (1~5점):** 생성된 질의가 실제 사용자 발화처럼 자연스러운지, 매핑된 변환 라벨이 문장의 논리적 흐름이나 의도를 훼손하는 모순을 일으키지 않는지 평가.

### 6.2. Edge Case 분류 및 인간 작업자 검수

아래 두 조건 중 **하나라도 해당하면 `EDGE_CASE`로 자동 격리**하여 인간 작업자가 직접 검수(수정 후 편입 또는 폐기)한다.

1. 단일 루브릭 항목에서 **1~2점** 획득
2. 세 항목 점수 총합이 **10점 이하**

### 6.3. 최종 학습 데이터셋 출력 스키마 및 분할

- **최종 JSONL 레코드 (문서/질의 단위):**

```json
{
  "sample_id": "SMP_0001",
  "group_id": "GRP_0001",
  "task_type": "T1",
  "task_text": "자기소개서에 넣을 학교 관련 내용을 한 문장으로 요약해 줘.",
  "text": "안녕하세요. 제 이름은 김하린입니다. 2001년 5월 14일에 태어나, 현재 가온대학교 컴퓨터공학과에 재학 중입니다. 어제 배달 연락은 010-1234-5678로 했습니다.",
  "entities": [
    {"entity_id": "E001", "type": "PERSON", "action": "ABSTRACT", "start": 13, "end": 16},
    {"entity_id": "E002", "type": "DATE_OF_BIRTH", "action": "RETAIN", "start": 21, "end": 33},
    {"entity_id": "E003", "type": "AFFILIATION", "action": "RETAIN", "start": 43, "end": 48},
    {"entity_id": "E004", "type": "PHONE", "action": "REDACT", "start": 74, "end": 87}
  ],
  "validation": {
    "status": "PASS",
    "scores": {"labeling": 5, "sufficiency": 5, "consistency": 4, "total": 14}
  }
}
```

- **모델 학습용 Entity 단위 전개 (Flattening for `klue/roberta-base`):**
  - 최종 파인튜닝 입력 생성 시, 위 JSON의 `entities` 중 **고위험 5종은 제외(문맥 내 사전 마스킹만 수행)**하고, **Task-Aware 7종 엔티티 각각을 개별 학습 샘플 `(Task, Masked Context, Target Entity Span, Entity Type) -> Action`**으로 전개한다.
  - **긴 문서 512 토큰 제한 대응:** `klue/roberta-base`의 최대 입력 길이(512 토큰)를 초과하는 이력서·계약서 본문에서 Target Entity가 잘리지 않도록 전개 시 **Target-centered Windowing(대상 엔티티 중심 컨텍스트 슬라이싱)**을 적용한다.
- **분할 규칙 및 학습 균형 관리:** `group_id` 기준 **Train : Validation : Test = 8 : 1 : 1** 분할. Task 유형(`T1`~`T5`), PII 유형(7종), 정책(`REDACT`/`ABSTRACT`/`RETAIN`) 분포 불균형 리포트를 자동 출력하며, 파인튜닝 단계에서는 잔존 클래스 불균형에 대응해 Class-weighted Loss 등을 병행 검토한다.

---

## 7. 권장 프로젝트 디렉터리 구조 (Antigravity 스캐폴딩 기준)

```text
task-aware-pii-gateway/
├── GEMINI.md                         # Antigravity IDE 자동 로드 규칙
├── DATASET_PIPELINE_SPEC.md          # 본 명세서
├── pyproject.toml                    # Ruff, Mypy, pytest, kiwipiepy/korouge-score 등 의존성 관리
├── .env.example                      # GEMINI_API_KEY, 모델 ID 설정
├── data/
│   ├── raw/                          # Step 1: HF 원천 문서
│   ├── intermediate/                 # Step 2~5A/5B 단계별 체크포인트 JSONL (재개 가능)
│   ├── review_queue/                 # Step 6: Edge Case 인간 검수 큐
│   └── final/                        # train.jsonl, val.jsonl, test.jsonl
├── src/
│   └── dataset_pipeline/
│       ├── config.py                 # 상수 (TAU=0.85, DELTA=0.05, PII 12종, KOPII_LABEL_MAP, 모델명)
│       ├── schemas.py                # Pydantic v2 모델 정의
│       ├── step1_ingest.py           # HF 데이터 로드, 정제, 분포 프로파일링, group_id 부여
│       ├── step2_ner_detect.py       # KoPII RoBERTa(20→12종 필터) + Regex + Span Resolver
│       ├── step3_faker_noise.py      # Faker 역순 치환 + 희소 유형 보강 + 오프라인 노이즈 주입
│       ├── step4_task_synth.py       # Gemini Flash 암묵적 질의 합성 (T1~T5, task_text PII 배제)
│       ├── step5_oracle_label.py     # 5A(MLX Qwen2.5-32B, Y_orig 캐싱) / 5B(KcELECTRA+kiwipiepy/korouge)
│       └── step6_judge_split.py      # Gemini 3대 루브릭 검수 + group_id 8:1:1 분할 + Flattening
└── tests/
    ├── test_offset_integrity.py      # 역순 치환, Span 중첩 해결 및 오프셋 검증 테스트
    ├── test_oracle_decision.py       # 경계값(0.85, 0.05, RETAIN) 분기 및 역치환 단위 테스트
    └── test_logging_security.py      # 로그 내 PII 평문 미노출 검증 테스트
```
