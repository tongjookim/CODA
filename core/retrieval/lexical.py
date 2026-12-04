"""BM25 어휘 검색 + SBERT 결합(하이브리드)용 경량 인덱스.

표준 라이브러리 전용(Okt/JVM·TF·torch 미사용 → 학습·다른 프로세스와 경합 없음, 단위 검증 가능).
SBERT는 희소 고유어·이름·숫자 질의에서 의미가 비슷한 짧은 문장(잡담 등)에 밀려 정답을 놓친다
(평가 하네스 실측: 희소어 3키워드 질의 R@1 37%). BM25는 그 반대 성향이라 결합하면 서로의 약점을 메운다.

토큰: 한글 낱말은 조사를 떼낸 형태 + 앞 2글자 접두(‘청소년증은’·‘청소년증에’ → ‘청소년증’, ‘청소’)
      영문·숫자는 소문자 낱말. 형태소 분석기 없이 굴절 변이를 흡수하는 가벼운 방식이다.
"""
import math
import re
from collections import Counter, defaultdict

_WORD = re.compile(r"[0-9A-Za-z]+|[가-힣]+")
# 긴 조사부터. 떼고 남는 어간이 2글자 이상일 때만 뗀다(‘사과’의 ‘과’ 같은 오절단 방지).
_JOSA = sorted([
    "에서는", "에게는", "으로는", "으로서", "으로써", "이라고", "에서도", "까지는", "부터는", "에서", "에게", "한테",
    "으로", "까지", "부터", "에는", "에도", "와의", "과의", "라고", "이라", "처럼", "보다", "만의", "이며", "에의",
    "이나", "이란", "이다", "이는", "이가", "이를", "은", "는", "이", "가", "을", "를", "의", "에", "도", "로", "와",
    "과", "만", "며", "나", "란",
], key=len, reverse=True)
_STOP = {"그리고", "하지만", "그러나", "또한", "이번", "지난", "대한", "위한", "통해", "따라", "있는", "있다", "했다",
         "한다", "된다", "것이", "것으로", "등을", "등의", "대해", "관련", "위해", "이후", "현재", "라고", "에서"}


def strip_josa(w):
    for j in _JOSA:
        if w.endswith(j) and len(w) - len(j) >= 2:
            return w[: -len(j)]
    return w


def tokenize(text, prefix=True):
    out = []
    for m in _WORD.findall(str(text).lower()):
        if m.isascii():
            if len(m) >= 2:
                out.append(m)
            continue
        w = strip_josa(m)
        if len(w) < 2 or w in _STOP:
            continue
        out.append(w)
        if prefix and len(w) >= 4:
            out.append("^" + w[:2])          # 앞 2글자 접두 — 어미·복합어 변이 흡수(약한 신호)
    return out


class BM25Index:
    """문서 = 코퍼스 문장 한 개. 코퍼스는 append(주입)·삭제(동의 해제)로 바뀌므로 sync()로 맞춘다."""

    def __init__(self, docs, k1=1.2, b=0.6, prefix=False):
        self.k1, self.b, self.prefix = k1, b, prefix
        self.n = 0
        self.post = defaultdict(list)            # term -> [(doc, tf)]
        self.dl = []
        self._sumdl = 0
        self._edge = (None, None)
        self._add(docs, 0)

    def _add(self, docs, start):
        for i in range(start, len(docs)):
            toks = tokenize(docs[i], self.prefix)
            self.dl.append(len(toks))
            self._sumdl += len(toks)
            for t, c in Counter(toks).items():
                self.post[t].append((i, c))
        self.n = len(docs)
        self._edge = (docs[-1], docs[self.n // 2]) if docs else (None, None)

    def sync(self, docs):
        """코퍼스에 맞춘다. 끝에 덧붙기만 했으면 새 문장만 색인(증분).
        반환: 'same' | 'append' | 'rebuild'(자체는 안 바꿈 — 새 인덱스를 만들어 교체할 것)."""
        n = self.n
        if len(docs) == n and docs and (docs[-1], docs[n // 2]) == self._edge:
            return "same"
        # 증분 조건: 기존 문서가 그대로(끝·가운데 문장 일치) 유지되고 뒤에만 늘었다.
        if len(docs) > n > 0 and docs[n - 1] == self._edge[0] and docs[n // 2] == self._edge[1]:
            self._add(docs, n)
            return "append"
        return "rebuild"            # 호출측이 새 인덱스를 만들어 통째로 교체한다(동시 검색 중 반쯤 바뀐 상태 방지)

    def search(self, query, k=50):
        """[(doc_id, bm25점수)] 내림차순."""
        q = Counter(tokenize(query, self.prefix))
        if not q or not self.n:
            return []
        avgdl = self._sumdl / self.n or 1.0
        scores = defaultdict(float)
        for t, qc in q.items():
            p = self.post.get(t)
            if not p:
                continue
            idf = math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            w = 0.35 if t.startswith("^") else 1.0       # 접두 신호는 낮게
            for d, tf in p:
                norm = tf + self.k1 * (1 - self.b + self.b * self.dl[d] / avgdl)
                scores[d] += w * idf * tf * (self.k1 + 1) / norm
        return sorted(scores.items(), key=lambda kv: -kv[1])[:k]

    def lexical_coverage(self, query, doc):
        """질의 낱말(접두 제외)의 idf 합 중 문장 doc 에 실제로 나오는 몫(0~1). 코퍼스에 없는 낱말은 최대 idf.
        BM25 1위 문장으로 재면 '이 질의를 어휘로 찾을 수 있는가'의 지표가 된다 — 바꿔 말한 질문은 0.2~0.4,
        키워드 질의는 대개 1.0(2026-10-22 실측)."""
        toks = set(tokenize(query, False))
        if not toks:
            return 1.0
        dt = set(tokenize(doc, False))
        tot = hit = 0.0
        for t in toks:
            p = self.post.get(t)
            df = len(p) if p else 0
            idf = math.log(1 + (self.n - df + 0.5) / (df + 0.5))
            tot += idf
            if t in dt:
                hit += idf
        return hit / tot if tot else 1.0


def rrf_fuse(rank_lists, weights=None, k=60):
    """Reciprocal Rank Fusion. rank_lists: [[doc_id,...], ...] → {doc_id: 점수}."""
    weights = weights or [1.0] * len(rank_lists)
    out = defaultdict(float)
    for w, lst in zip(weights, rank_lists):
        for r, d in enumerate(lst, 1):
            out[d] += w / (k + r)
    return out
