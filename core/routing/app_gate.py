"""연동 앱 라우팅 분류기 — 규칙(match)이 잡은 질문을 학습한 분류기로 한 번 더 거른다.

규칙은 낱말로 넓게 잡는다(재현율). ‘청년 일자리 동향 정리해줘’(뉴스)·‘심리 상담해 줄 수 있어?’(잡담)도
지표 낱말(일자리·심리)이 있어 한국은행 앱으로 넘어갔다. 이 모듈은 규칙이 잡은 질문만 다시 보고,
그 앱이 답해야 할 질문인지(accept) 다른 경로로 보내야 할지(reject)를 가른다(정밀도).

- 특징: 이미 올라와 있는 SBERT(jhgan/ko-sbert-nli) 문장 임베딩(L2 정규화).
- 모델: 앱마다 로지스틱 회귀(scikit-learn, class_weight=balanced). 학습 사례는
  app_gate_examples.json — 수십 개라 기동 때 1초 안쪽으로 학습한다.
- 판단: P(accept) ≥ THRESHOLD(기본 0.5, env CODA_APP_GATE_THRESHOLD)면 앱으로 보낸다.
- 실패하면(인코더 없음·사례 없는 앱·예외) 규칙 결과를 그대로 따른다 — 이전 동작으로 돌아갈 뿐 막지 않는다.
- 끄기: env CODA_APP_GATE=0.

    gate = AppGate(encode=lambda texts: model.encode(texts))
    gate.allow("ecos", "청년 일자리 동향 정리해줘")   → (False, 0.08)
"""
import json
import os
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES_PATH = os.path.join(HERE, "app_gate_examples.json")
HELDOUT_PATH = os.path.join(HERE, "app_gate_heldout.json")
THRESHOLD = float(os.environ.get("CODA_APP_GATE_THRESHOLD", "0.5"))
ENABLED = os.environ.get("CODA_APP_GATE", "1") != "0"


def _normalize(x):
    import numpy as np
    x = np.asarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class AppGate:
    def __init__(self, encode, examples_path=EXAMPLES_PATH, threshold=THRESHOLD):
        self._encode = encode
        self._path = examples_path
        self.threshold = threshold
        self._models = None
        self._lock = threading.Lock()
        self.info = {}

    def _load(self):
        if self._models is not None:
            return self._models
        with self._lock:
            if self._models is not None:
                return self._models
            from sklearn.linear_model import LogisticRegression
            data = json.load(open(self._path, encoding="utf-8"))
            models = {}
            for app_id, ex in data.items():
                if app_id.startswith("_"):
                    continue
                pos, neg = list(ex.get("accept") or []), list(ex.get("reject") or [])
                if len(pos) < 3 or len(neg) < 3:
                    continue
                X = _normalize(self._encode(pos + neg))
                y = [1] * len(pos) + [0] * len(neg)
                clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000)
                clf.fit(X, y)
                models[app_id] = clf
                self.info[app_id] = {"accept": len(pos), "reject": len(neg)}
            self._models = models
            return models

    def score(self, app_id, prompt):
        """P(accept) 또는 None(이 앱 분류기 없음)."""
        clf = self._load().get(app_id)
        if clf is None:
            return None
        X = _normalize(self._encode([str(prompt or "")]))
        return float(clf.predict_proba(X)[0][1])

    def allow(self, app_id, prompt):
        """(보낼지, 점수). 분류기가 없거나 실패하면 (True, None) — 규칙 결과를 따른다."""
        if not ENABLED:
            return True, None
        try:
            p = self.score(app_id, prompt)
        except Exception as e:
            print(f"[app_gate] 판단 실패(규칙 결과 사용): {e}", flush=True)
            return True, None
        if p is None:
            return True, None
        return p >= self.threshold, p


def cross_validate(encode, examples_path=EXAMPLES_PATH):
    """사례 학습셋의 leave-one-out 정확도(앱별)."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    data = json.load(open(examples_path, encoding="utf-8"))
    out = {}
    for app_id, ex in data.items():
        if app_id.startswith("_"):
            continue
        texts = list(ex["accept"]) + list(ex["reject"])
        y = np.array([1] * len(ex["accept"]) + [0] * len(ex["reject"]))
        X = _normalize(encode(texts))
        pred = cross_val_predict(LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000),
                                 X, y, cv=LeaveOneOut())
        wrong = [texts[i] for i in range(len(y)) if pred[i] != y[i]]
        out[app_id] = {"n": len(y), "acc": float((pred == y).mean()), "wrong": wrong}
    return out
