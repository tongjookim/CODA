"""교차 인코더 재순위(CPU). 하이브리드 검색이 고른 상위 후보를 (질의, 문장) 쌍으로 다시 채점해 순서를 다듬는다.

모델: 자체 학습 체크포인트(data/swnews_model_data/reranker/coda-rerank-current → 버전 디렉터리) — 기준 모델 cross-encoder/mmarco-mMiniLMv2-L12-H384-v1(118M)을
      코퍼스 제목·키워드 질의로 bge-reranker-v2-m3 증류 + 잡담 라벨로 파인튜닝한 것. 없으면 기준 모델로 폴백.
평가 하네스 프로토타입(435질의)에서 bge-reranker-v2-m3(568M, 20쌍 3.7초)보다 빠르고 정확도는 같거나 높았다.
  env CODA_RERANK_MODEL 로 교체 가능. 실패·미설치·지연 시 호출측이 하이브리드 순서로 폴백한다.
반환 점수는 재순위에만 쓴다(임계값 판정에 쓰는 SBERT 코사인과 섞지 않는다).

바꿔 말한 질문 전용 채점기(score_para, 2026-10-22): 질의 낱말이 정답 문장에 없는 질문은 위 모델(어휘 일치 쪽으로 증류)보다
bge-reranker-v2-m3 가 의미를 더 잘 가린다(보류 셋 R@1 72→94). 느려서(10쌍 약 2.4초) 호출측이 그런 질문에만 쓴다.
  env CODA_PARA_RERANK_MODEL 로 교체, "off" 면 끈다.
"""
import os
import threading
from collections import OrderedDict

_BASE_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
_LOCAL_CURRENT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
                              "..", "data", "swnews_model_data",
                              "reranker", "coda-rerank-current")
# 우선순위: env CODA_RERANK_MODEL > 자체 학습 체크포인트(심볼릭 링크 coda-rerank-current) > 공개 기준 모델
MODEL_NAME = os.environ.get("CODA_RERANK_MODEL") or (
    os.path.realpath(_LOCAL_CURRENT) if os.path.isfile(os.path.join(_LOCAL_CURRENT, "config.json")) else _BASE_MODEL)


class _Scorer:
    """교차 인코더 하나(지연 로드·LRU 캐시·순차 실행)."""

    def __init__(self, name, max_length, tag):
        self.name, self.max_length, self.tag = name, max_length, tag
        self.lock = threading.Lock()
        self.model = None
        self.failed = not name
        self.started = False
        self.cache = OrderedDict()          # (query, doc) -> score, LRU

    def load(self):
        if self.model is not None or self.failed:
            return self.model
        with self.lock:
            if self.model is None and not self.failed:
                try:
                    from sentence_transformers import CrossEncoder
                    self.model = CrossEncoder(self.name, max_length=self.max_length, device="cpu")
                except Exception as e:                   # 모델 없음/네트워크 없음 → 재순위만 꺼진다
                    self.failed = True
                    print(f"[{self.tag}] 모델 로드 실패({self.name}): {e}")
        return self.model

    def warmup_async(self):
        if self.model is None and not self.failed and not self.started:
            self.started = True
            threading.Thread(target=self.load, daemon=True, name=f"{self.tag}-warmup").start()

    def score(self, query, docs, load=True):
        m = self.model if self.model is not None else (self.load() if load and not self.failed else None)
        if m is None or not docs:
            return None
        out = [None] * len(docs)
        todo, todo_i = [], []
        for i, d in enumerate(docs):
            v = self.cache.get((query, d))
            if v is None:
                todo.append((query, d))
                todo_i.append(i)
            else:
                out[i] = v
        if todo:
            with self.lock:                              # 동시 호출이 CPU를 다투지 않게 순차화
                preds = m.predict(todo, batch_size=16, show_progress_bar=False)
            for i, p in zip(todo_i, preds):
                out[i] = float(p)
                self.cache[(query, docs[i])] = out[i]
            while len(self.cache) > _CACHE_MAX:
                self.cache.popitem(last=False)
        return out


_CACHE_MAX = 4096
_main = _Scorer(MODEL_NAME, 192, "rerank")
_para_env = os.environ.get("CODA_PARA_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
PARA_MODEL_NAME = "" if _para_env.lower() in ("", "0", "off", "false") else _para_env
_para = _Scorer(PARA_MODEL_NAME, 256, "rerank-para")


def warmup_async():
    """서비스 시작 때 백그라운드로 모델을 올려 첫 질의의 지연을 없앤다(여러 번 불러도 한 번만)."""
    _main.warmup_async()
    _para.warmup_async()


def available():
    return _main.model is not None


def score(query, docs):
    """docs 각각의 관련도 점수 리스트(로짓). 모델이 없으면 None."""
    return _main.score(query, docs)


def score_para(query, docs):
    """바꿔 말한 질문용 채점. 아직 올라오지 않았거나 꺼져 있으면 기다리지 않고 None(호출측이 기존 채점으로)."""
    return _para.score(query, docs, load=False)
