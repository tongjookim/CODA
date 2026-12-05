"""형태소 분석 — KoNLPy Okt 를 대신하는 Kiwi(kiwipiepy) 어댑터.

엔진 공개(라이선스) 준비로 GPL-3.0 인 KoNLPy 를 걷어 냈다(2026-12-04). kiwipiepy 0.24 는 Apache-2.0 이고 JVM 이 필요 없다
(KoNLPy 의 jpype JVM 은 메모리를 쓰고, TF 와 한 프로세스에서 SIGSEGV 를 낸 적이 있다).

코드 곳곳이 Okt 의 모양에 맞춰져 있어 같은 인터페이스를 흉내 낸다:
  - nouns(text) / pos(text, norm=False, stem=False) / morphs(text)
  - 품사 이름도 Okt 식: Noun · Verb · Adjective · Adverb · Josa · Eomi · PreEomi · Modifier · Exclamation ·
    Number · Alpha · Foreign · Punctuation · Suffix · VerbPrefix · Unknown …
  - Okt 처럼 용언은 어간+어미를 한 토큰으로(원문 그대로, ‘했습니다’ → Verb). stem=True 면 기본형(‘하다’).
  - 서술격 조사(‘이다’·‘입니다’)는 Okt 처럼 Josa.
  - 명사 뒤 접미사(‘선생님’의 ‘님’)는 명사에 붙인다. ‘공부하다’는 Okt 처럼 Noun(공부) + Verb(하다).

    from coda_engine.nlp.morph import Okt     # 기존 `from konlpy.tag import Okt` 자리에 그대로
"""
import threading

from kiwipiepy import Kiwi

_NOUN = {"NNG", "NNP", "NNB", "NR", "NP"}
_PRED_HEAD = {"VV": "Verb", "VX": "Verb", "XSV": "Verb", "VA": "Adjective", "XSA": "Adjective", "VCN": "Adjective"}
_SIMPLE = {
    "MAG": "Adverb", "MAJ": "Adverb", "MM": "Modifier", "IC": "Exclamation",
    "SN": "Number", "SL": "Alpha", "SH": "Foreign",
    "SF": "Punctuation", "SP": "Punctuation", "SS": "Punctuation", "SSO": "Punctuation", "SSC": "Punctuation",
    "SE": "Punctuation", "SO": "Punctuation", "SW": "Punctuation", "SB": "Punctuation",
    "XPN": "VerbPrefix", "XSN": "Suffix", "XSM": "Suffix", "XR": "Noun",
    "W_URL": "URL", "W_EMAIL": "Email", "W_HASHTAG": "Hashtag", "W_MENTION": "ScreenName",
    "W_SERIAL": "Number", "W_EMOJI": "Foreign", "UN": "Unknown", "Z_CODA": "Josa", "Z_SIOT": "Josa",
}

_KIWI = None
_LOCK = threading.Lock()


def _kiwi():
    global _KIWI
    if _KIWI is None:
        with _LOCK:
            if _KIWI is None:
                _KIWI = Kiwi()
    return _KIWI


def _base(tag):
    return tag.split("-")[0]          # VV-R·VA-I 같은 불규칙 표시 떼기


class Okt:
    """konlpy.tag.Okt 와 같은 모양의 결과를 내는 Kiwi 래퍼."""

    def pos(self, phrase, norm=False, stem=False, join=False):
        text = str(phrase or "")
        if not text.strip():
            return []
        toks = _kiwi().tokenize(text)
        groups = []          # [okt_tag, start, end, lemma]
        i, n = 0, len(toks)
        while i < n:
            t = toks[i]
            tag = _base(t.tag)
            s, e = t.start, t.start + t.len
            # 같은 글자를 Kiwi 가 둘로 나눈 경우(‘를’ → 르/NNG + ᆯ/JKO): 앞 덩어리에 합치고, 조사·어미 쪽 태그를 따른다
            if groups and s < groups[-1][2]:
                groups[-1][2] = max(groups[-1][2], e)
                if tag.startswith("J") or tag == "VCP":
                    groups[-1][0] = "Josa"
                elif tag.startswith("E"):
                    groups[-1][0] = "PreEomi" if tag == "EP" else "Eomi"
                i += 1
                continue
            if tag in _PRED_HEAD or tag == "VCP":
                okt_tag = "Josa" if tag == "VCP" else _PRED_HEAD[tag]
                lemma = t.form
                j = i
                # 붙어 있는 보조 용언 어간·선어말·어말 어미를 한 덩어리로
                # (띄어 쓰지 않고 붙은 보조 용언 ‘알려줘’의 ‘주’·‘먹어봐’의 ‘보’도 Okt 처럼 같은 토큰)
                while j + 1 < n and _base(toks[j + 1].tag) in ("EP", "EF", "EC", "ETN", "ETM", "XSV", "XSA", "VX", "VV") \
                        and toks[j + 1].start <= toks[j].start + toks[j].len \
                        and (_base(toks[j + 1].tag) not in ("VX", "VV") or _base(toks[j].tag) == "EC"):
                    j += 1
                    if _base(toks[j].tag) in ("XSV", "XSA"):
                        lemma += toks[j].form
                    e = max(e, toks[j].start + toks[j].len)
                if tag == "VCP" and _base(toks[j].tag) == "EF":
                    okt_tag = "Adjective"        # 문장을 끝내는 서술격(‘…일까’·‘뭘까’·‘…이었어’)은 서술어로 — 말투 판별용
                groups.append([okt_tag, s, e, lemma + "다"])
                i = j + 1
                continue
            if tag in _NOUN:
                j = i
                while j + 1 < n and _base(toks[j + 1].tag) == "XSN" and toks[j + 1].start == toks[j].start + toks[j].len:
                    j += 1
                    e = toks[j].start + toks[j].len
                groups.append(["Noun", s, e, None])
                i = j + 1
                continue
            if tag.startswith("J"):
                okt_tag = "Josa"
            elif tag == "EP":
                okt_tag = "PreEomi"
            elif tag.startswith("E"):
                okt_tag = "Eomi"
            else:
                okt_tag = _SIMPLE.get(tag, "Unknown")
            groups.append([okt_tag, s, e, None])
            i += 1
        out = []
        for okt_tag, s, e, lemma in groups:
            surf = text[s:e]
            if not surf.strip():
                continue
            w = lemma if (stem and lemma and okt_tag in ("Verb", "Adjective")) else surf
            out.append(w + "/" + okt_tag if join else (w, okt_tag))
        return out

    def nouns(self, phrase):
        return [w for w, t in self.pos(phrase) if t == "Noun"]

    def morphs(self, phrase, norm=False, stem=False):
        return [w for w, _ in self.pos(phrase, norm=norm, stem=stem)]

    def phrases(self, phrase):
        return self.nouns(phrase)
