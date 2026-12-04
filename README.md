# CODA · MARCH 챗봇 (chatbot/)

수완뉴스(swn.kr) 서버의 AI 리포터 CODA(Clever Office Desking Assistant)와
KBO 야구 예측 엔진 MARCH, 그리고 이 둘을 외부에 여는 REST API의 소스 폴더다.

CODA의 원칙은 "근거 없이 지어내지 않는다"이다. 답변은 학습한 문장 코퍼스에서 찾은 원문을
고르고 엮어 만들며, 근거를 찾지 못하면 찾지 못했다고 답한다. 신경망 자유 생성 경로는 기본으로
꺼져 있다(창작 모드만 예외이며, 결과에 '창작' 표시가 붙는다).

운영 상세, 함정, 변경 이력은 `/home/robots/www/CLAUDE.md`를 정본으로 한다.
이 문서의 파일 경로는 `chatbot/` 폴더 기준이다.


## 1. 구성

| 서비스 | 파일 | 포트 | 도메인 | 실행 |
|---|---|---|---|---|
| CODA 화면 | `coda.py` | 8503 | coda.swn.kr | pm2 `coda` (Streamlit) |
| CODA API | `coda_api.py` | 8510 | coda-api.swn.kr | pm2 `coda-api` (tornado) |
| MARCH 화면 | `March_ai_engine.py` | 8502 | march.swn.kr | pm2 `march-ai-engine` (Streamlit) |

- 앞단은 nginx 리버스 프록시와 `*.swn.kr` 와일드카드 인증서이고, DNS는 Cloudflare를 경유한다.
- 로그인은 워드프레스 OAuth2(`wp_oauth.py`)로 한다. 세션은 디스크(`data/oauth_sessions/`)와 쿠키로 유지된다.


## 2. 기술 기반

### 2.1 실행 환경

| 항목 | 값 |
|---|---|
| 인터프리터 | `/home/robots/www/modules/venv` (Python 3.10.12) — `.venv`는 쓰지 않는다 |
| 화면 | Streamlit 1.56.0 |
| API 서버 | tornado 6.5.5 (streamlit 의존성을 재사용, 별도 웹 프레임워크 설치 없음) |
| 딥러닝 | TensorFlow 2.21.0, torch 2.11.0 + torchvision 0.26.0 (고정 — 2.12.x는 TF와 함께 로드 시 세그폴트) |
| 추론 | onnxruntime 1.23.2 (CPU) |
| 임베딩 | sentence-transformers 5.3.0, 모델 `jhgan/ko-sbert-nli` (768차원) |
| 형태소 분석 | KoNLPy Okt(JVM), kiwipiepy(Kiwi) |
| OCR | EasyOCR 1.7.2 — 시스템 `/usr/bin/python3`(torch 2.10)의 상주 프로세스로 분리 실행 |
| 로컬 LLM | LM Studio(OpenAI 호환, 127.0.0.1:1234), Ollama 폴백 — 에이전트·칼럼 스튜디오 전용 |
| 하드웨어 | CPU 전용(GPU 없음), 서버 TZ Asia/Seoul |

### 2.2 데이터 자산

`/home/robots/www/data/swnews_model_data/`

| 파일 | 내용 |
|---|---|
| `sbert_corpus.pickle` | 학습 문장 코퍼스(리스트). 뉴스·공공데이터·문학·논문·잡담 질문 등 |
| `sbert_embeddings.pickle` | 위 문장의 SBERT 임베딩. `corpus[i]`와 `embeddings[i]`는 항상 같은 순서·같은 개수 |
| `chitchat_qa.json` | 잡담 질문 → 답변 목록(추출형 답변용) |
| `ingest_queue.jsonl`, `ingest_meta.json` | 주입 대기 문장, 마지막 반영·제거 기록 |
| `swnews_model.keras` / `.onnx`, `tokenizer.pickle` | 단어단위 LSTM+Attention 언어모델(생성 경로, 기본 비활성) |
| `reranker/coda-rerank-current` | 자체 학습 교차 인코더(심볼릭 링크) |
| `user_data/<회원키>/` | 일반 회원별 대화방·취재 수첩 |

### 2.3 답변 파이프라인

질문 하나는 아래 순서로 처리된다(`coda.py` 채팅 처리부, `coda_api.do_chat`).

1. 입력 해석: 음성 표식, 첨부 파일, 카메라 사진 표식을 떼어 낸다.
2. 말투 판별: 종결어미와 서술어로 존대/반말을 가리고 호칭과 답변 어미를 맞춘다(`detect_speech_level`).
3. 대화 맥락: 앞 질문을 가리키는 질문이면 직전 질문의 주제어를 붙여 검색어를 다시 쓴다(`nlp/context`).
4. 경로 선택: 정적 FAQ → 연동 앱(경제 지표, 무역보험 등) → 음악/웹 검색 → 코드 조립 → 창작 →
   뉴스 근거 브리핑 → 잡담 추출형 → 인사 → 근거 없음 안내.
5. 검색(하이브리드):
   - SBERT 코사인 검색(원문 + 정규화 질의 + 한/영 표기 변형을 함께 인코딩해 문장별 최고점)
   - BM25(조사 제거 토큰)와 RRF로 순서 결합, 반환 점수는 SBERT 코사인 그대로
   - 상위 10개를 교차 인코더로 재순위, 바꿔 말한 질문은 bge-reranker-v2-m3 혼합
   - 거의 같은 문장(글자 3-그램 포함도 0.8 이상) 접기
6. 답변 조립: 찾은 원문 문장을 핵심 문장과 근거 목록으로 엮는다(생성 없음).
   임계값은 근거 채택 0.30, 뉴스 브리핑 0.60, 잡담 추출 0.75(코사인).
7. 흐름도: 각 단계를 화면에 실시간으로 그리고, 답변 뒤에는 한 줄로 접는다(`core/trace`).

### 2.4 학습 자료 주입

언어모델을 다시 학습하지 않고, 검색 자료(문장과 임베딩)에 바로 더한다.

- 경로: 정제(HTML 제거, 문단 경계 보존) → 문장 분리 → 위생 필터(1인칭·표 잔재·초장문 등) →
  띄어쓰기 복원 → 중복 제거 → 스테이징 → 반영 시 신규 문장만 인코딩.
- 자동 유입:
  - swn.kr: 워드프레스 플러그인 `sw-coda-ingest`
  - maru.or.kr: 그누보드 플러그인
- 대량 자료는 밖에서 임베딩을 계산해 `/v1/ingest/precomputed`로 붙인다.
- 매일 00:00 야간 정제: `coda_nightly_retrain.sh`가 pm2 밖에서 6코어 스로틀로 실행한다.
- CODA 화면은 디스크 코퍼스가 바뀌면 다음 화면 갱신 때 자동으로 다시 읽는다.


## 3. 폴더 구조

```
chatbot/
├── coda.py                   CODA Streamlit 화면 + 엔진 본체(단계적으로 coda_engine/로 분리 중)
├── coda_api.py               REST API (tornado)
├── March_ai_engine.py        MARCH 화면
├── march_engine.py           MARCH 추론(Streamlit 비의존, CODA가 import)
├── march_pitcher.py          MARCH 투수 예측
├── wp_oauth.py               워드프레스 OAuth2 로그인·세션·계정 위젯(공용)
├── coda_engine/              엔진 패키지
│   ├── paths.py              chatbot/, www/ 기준 경로
│   ├── core/                 코어 엔진
│   │   ├── ingest.py         주입·반영·제거·precomputed
│   │   ├── quality.py        코퍼스 위생 필터, 띄어쓰기 복원
│   │   ├── llm.py            LM Studio / Ollama 호출
│   │   ├── trace.py          추론 흐름도
│   │   ├── retrieval/
│   │   │   ├── lexical.py    BM25, RRF
│   │   │   └── rerank.py     교차 인코더 재순위
│   │   └── generative/
│   │       └── creative.py   창작 모드, 대화 습관 기억
│   ├── nlp/                  자연어 처리
│   │   ├── josa.py           조사 받침 교정
│   │   └── context.py        앞 대화 이어받기
│   ├── ocr/                  글자·이미지
│   │   ├── client.py         OCR 작업 프로세스 통신
│   │   ├── worker.py         EasyOCR 상주 프로세스(시스템 python3)
│   │   ├── pill.py           알약 사진 대조(e약은요)
│   │   └── vision/clip.py    CLIP 제로샷 이미지 인식
│   └── speech/               음성(예정: 음성 위젯 JS·HTML 이동)
├── coda_apps.py              연동 앱 프레임워크(앱스토어)
├── ecos_indicators.py 외     연동 앱(한국은행, 무역보험, 기아, 유튜브 등)
├── code_learner.py           modules/ 코드 학습 → 파이썬 스크립트 조립
├── code_recipes/             시험 통과 표준 레시피
├── *_ingest.py               자료 변환·주입 스크립트(공공데이터, 논문, 트렌드, 마르크스 원문)
├── standalone/voice/         음성 비서 JS 모듈 원본
├── webview_native/           안드로이드 웹뷰 앱 음성 브리지
├── eval/                     평가 하네스와 골드셋
├── reranker_train/           교차 인코더 학습 스크립트
└── source_data/              주입한 자료의 원본(영문 파일명, 원래 이름은 manifest.tsv)
```

최상위의 `rerank.py`, `image_ocr.py`, `josa_corrector.py` 같은 옛 파일 이름은 `coda_engine` 안의
모듈을 그대로 가리키는 호환 파일이다. 기존 import, 크론, `python <파일>.py` 실행이 그대로 동작한다.


## 4. 사용법

### 4.1 화면

- https://coda.swn.kr 에 접속해 수완뉴스 계정으로 로그인한다.
- 입력창 위 드롭다운에서 엔진(CODA, MARCH, 둘 다, Apollon-AI)을 고르고 질문한다.
- 입력창 왼쪽 `＋` 메뉴: 요약하기, 보도자료로 기사 작성, 파이썬 스크립트 작성,
  안드로이드 앱 만들기, 웹 검색.
- 마이크 버튼: 음성 비서. 웨이크워드 '코다', 카메라 사진 인식과 글자 읽기를 지원한다.
- 왼쪽 아래 톱니: 설정 모달(챗봇 설정, 대화 습관 기억, 정보). 학습 현황 모니터와
  엔진·학습 설정은 관리자에게만 보인다.

### 4.2 API

인증은 `Authorization: Bearer <키>`로 한다. 키는 `data/swnews_model_data/.coda_api_key`에 있다.

```bash
K=$(cat /home/robots/www/data/swnews_model_data/.coda_api_key)

# 대화 (history를 주면 앞 대화를 이어받는다)
curl -s -X POST http://127.0.0.1:8510/v1/chat \
  -H "Authorization: Bearer $K" -H "Content-Type: application/json" \
  -d '{"message":"그거 어디서 발급받아?","history":[{"role":"user","content":"청소년증이 뭐야"}]}'

# 의미 검색
curl -s -X POST http://127.0.0.1:8510/v1/search -H "Authorization: Bearer $K" \
  -H "Content-Type: application/json" -d '{"query":"청년 일자리 사업","top_k":5}'

# 학습 자료 주입(반영까지)
curl -s -X POST http://127.0.0.1:8510/v1/ingest -H "Authorization: Bearer $K" \
  -H "Content-Type: application/json" \
  -d '{"items":[{"id":"ex-1","title":"제목","content":"<p>본문</p>"}],"source":"example","flush":true}'
```

엔드포인트 목록과 응답 형식은 `chatbot/CODA_API_SPEC.md`에 있고, 워드프레스 연동은
`chatbot/CODA_API_WORDPRESS.md`에 있다.

### 4.3 운영

```bash
cd /home/robots/www/chatbot
PY=/home/robots/www/modules/venv/bin/python

$PY -m py_compile coda.py                          # 문법 검증(학습 중에도 안전)
pm2 restart coda coda-api && pm2 save              # 반영 — 학습 진행 중이 아닐 때만
python3 eval/coda_eval.py run                      # 평가 하네스(기준선 대비 회귀 확인)
$PY eval/register_cases.py                         # 말투 변환 사례 시험
$PY eval/dialogue_context_cases.py                 # 대화 맥락 사례 시험
```

주의:
- `coda`는 `--server.fileWatcherType none`으로 실행한다. 코드 수정은 재시작해야 반영된다.
- 화면에서 시작한 학습이 진행 중일 때 coda를 재시작하면 학습이 사라진다
  (진행 상황은 `train_progress.json`).
- 학습 중에는 TF를 로드하는 import·시험을 하지 말고 `py_compile`만 쓴다.
- 반영(flush)은 신규 문장을 인코딩하는 동안 coda-api의 다른 요청을 막는다.
  대량 주입은 `precomputed` 방식을 쓴다.
