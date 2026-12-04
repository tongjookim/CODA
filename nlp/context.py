#!/usr/bin/env python3
"""앞 대화를 이어받는 질문을 검색어로 다시 쓴다 — 생성 없음(규칙 + Kiwi 형태소).

CODA는 질문 하나하나를 따로 처리해 ‘그거 더 자세히’, ‘거기 인구는?’, ‘작년엔?’ 같은 질문이
무엇을 가리키는지 몰랐다. 이 모듈은 직전 질문(이미 다시 쓴 것이 있으면 그것)의 주제어를
가져와 지시어·생략을 채운다.

    ctx = resolve("작년엔?", history)      # history: [{"role": "user"|"assistant", "content": ...}, ...]
    ctx.query     → "김해시 65세 이상 인구 작년엔?"
    ctx.changed   → True
    ctx.carried   → ["김해시", "65세", "이상", "인구"]
    ctx.reason    → "생략(시점만 바뀜)"

원칙
- 이어받는 질문이 아니면 그대로 둔다(독립 질문을 건드리지 않는 것이 우선).
- 새 낱말을 만들지 않는다: 붙이는 말은 모두 직전 질문(또는 직전 답 첫 줄)에 실제로 있던 말이다.
- 질문에 새 시점·장소가 있으면 직전 질문의 시점·장소는 버린다(‘서울 인구’ → ‘부산은?’ → ‘부산 인구’).
- 표준 라이브러리 + kiwipiepy(없으면 정규식 대체). TF·torch·Streamlit 미사용.
"""
import re
from dataclasses import dataclass, field

try:
    from kiwipiepy import Kiwi
    _KIWI = Kiwi()
except Exception:            # kiwipiepy 없음 → 정규식 대체
    _KIWI = None

# ── 이어받는 질문 신호 ───────────────────────────────────────────────────────
# 지시어(무엇을 가리키는지 앞 대화가 있어야 아는 말). 뒤 조사는 떼고 비교한다.
_ANAPHORA = ["그거", "그것", "이거", "이것", "저거", "저것", "그건", "그게", "그걸", "이건", "이게", "이걸",
             "그곳", "거기", "그 곳", "저기", "그 선수",
             "그 회사", "그 기관", "그 지역", "그 나라", "그 도시", "그 정책", "그 사건", "그 기사",
             "해당", "위 내용", "방금", "앞의", "앞서", "아까"]
_ANAPHORA_RE = re.compile(r"(?<![가-힣])(?:%s)(?:은|는|이|가|을|를|에|에서|의|도|랑|하고|와|과|로|으로|만)?(?![가-힣])"
                          % "|".join(sorted((re.escape(a) for a in _ANAPHORA), key=len, reverse=True)))
_CONT_START_RE = re.compile(r"^(?:그럼|그러면|그렇다면|그리고|또|그래서|근데|그런데|그러니까|그면)(?:\s*[,，]\s*|\s+)")
_MORE_RE = re.compile(r"(?:더\s*자세히|자세히|좀\s*더|더\s*알려|추가로|더\s*있|또\s*뭐|다른\s*건|이어서"
                      r"|구체적으로|예를\s*들|예시)")
_WH_ONLY_RE = re.compile(r"^(?:왜|언제|어디서?|누가|누구|얼마|몇|어떻게|무슨|뭐|뭔데|진짜|정말)"
                         r"(?:야|요|예요|이야|인데|지|죠|였어|였나요|에요|나요|니)?\s*[?？!.]*$")
# 생략형 끝: ‘작년엔?’ ‘부산은?’ ‘2024년도?’
_ELLIPTIC_END_RE = re.compile(r"(?:(?:은|는|엔|에는|에선|에서는)\s*[?？]*|(?:도|이라면|라면|이면|면)\s*[?？]+)\s*$")
# 이어받는 질문은 묻거나 부탁하는 말이다 — ‘방금 너무 울었어’ 같은 혼잣말은 앞 주제를 붙이지 않는다
_ASK_RE = re.compile(r"[?？]\s*$|(?:뭐|무엇|뭔|어디|언제|누구|누가|얼마|몇|왜|어떻게|어떤|무슨|어느)"
                     r"|(?:알려|설명|정리|보여|찾아|요약|말해|써\s*줘|써줘|자세히|비교|어때|어떨까|인가요|나요|니\s*$|냐\s*$)"
                     r"|(?:은|는|엔|에는)\s*$")

# ── 낱말 분류 ───────────────────────────────────────────────────────────────
_REQUEST_WORDS = {"알려", "알려줘", "설명", "정리", "요약", "검색", "기사", "작성", "써줘", "말해", "보여",
                  "궁금", "질문", "내용", "관련", "대해", "대한", "정보", "자료", "부탁", "생각", "얘기", "이야기",
                  "뭐", "무엇", "어떤", "어디", "언제", "누구", "얼마", "몇", "왜", "어떻게", "좀", "더", "자세히",
                  "현황", "동향", "소식", "최근", "요즘", "추가", "다른", "계속", "이어서", "예시", "가지"}
_TIME_RE = re.compile(r"^(?:\d{2,4}년(?:도)?|\d{1,2}월|\d분기|상반기|하반기|올해|작년|지난해|재작년|내년|금년|전년"
                      r"|이번\s*달|지난달|다음\s*달|오늘|어제|내일|이번\s*주|지난주|최근\s*\d+년)$")
_PLACE_SUFFIX_RE = re.compile(r"^[가-힣]{1,8}(?:특별시|광역시|특별자치시|특별자치도|시|군|구|도|읍|면|동)$")
_PLACES = {"서울", "부산", "대구", "인천", "광주", "대전", "울산", "세종", "경기", "강원", "충북", "충남", "전북",
           "전남", "경북", "경남", "제주", "수도권", "지방", "한국", "국내", "해외", "미국", "중국", "일본", "북한",
           "유럽", "영국", "독일", "프랑스", "러시아", "베트남", "인도"}
_NOT_PLACE = {"정도", "제도", "속도", "온도", "강도", "지도", "시도", "용도", "태도", "의도", "각도", "구도",
              "보도", "주도", "기도", "농도", "밀도", "습도", "난이도", "도시", "행동", "활동", "운동", "이동",
              "자동", "공동", "변동", "감동", "충동", "가구", "연구", "요구", "도구", "친구", "출구", "입구",
              "인구", "전시", "당시", "동시", "역시", "표시", "실시", "지시", "무시", "평시", "수시", "임시",
              "학군", "장군", "국군", "공군", "해군", "육군", "측면", "방면", "국면", "장면", "표면", "전면"}


def _is_time(w):
    return bool(_TIME_RE.match(w))


def _is_place(w):
    if w in _PLACES:
        return True
    return bool(_PLACE_SUFFIX_RE.match(w)) and w not in _NOT_PLACE and len(w) >= 2


_PROPER = set()      # content_terms 가 Kiwi 로 고유명사(NNP·외국어)라고 본 낱말


def content_terms(text):
    """내용어(주제어) — 원문 순서, 중복 없음. 명사·고유명사·외국어·숫자+단위(2024년·65세)."""
    text = str(text or "").strip()
    if not text:
        return []
    out = []
    if _KIWI is not None:
        toks = _KIWI.tokenize(text)
        i = 0
        while i < len(toks):
            t = toks[i]
            w, tag = t.form, t.tag
            # 숫자+단위 명사(2024 + 년, 65 + 세)를 붙인다
            if tag == "SN" and i + 1 < len(toks) and toks[i + 1].tag in ("NNB", "NNG") \
                    and toks[i + 1].start == t.start + t.len:
                w = w + toks[i + 1].form
                i += 1
                tag = "NUM"
            # 원문에서 띄어 쓰지 않고 붙은 명사끼리는 하나로(수완뉴스, 청년정책)
            elif tag in ("NNG", "NNP", "SL"):
                j = i
                proper = tag in ("NNP", "SL")
                while j + 1 < len(toks) and toks[j + 1].tag in ("NNG", "NNP", "SL") \
                        and toks[j + 1].start == toks[j].start + toks[j].len:
                    j += 1
                    w = w + toks[j].form
                    proper = proper or toks[j].tag in ("NNP", "SL")
                i = j
                if proper:
                    _PROPER.add(w)
                tag = "NNP" if proper else "NNG"
            if tag == "SL":
                _PROPER.add(w)
            if tag in ("NNG", "NNP", "SL", "NUM") or (tag == "SH"):
                if (len(w) >= 2 or tag in ("SL", "NUM")) and w not in _REQUEST_WORDS:
                    if w not in out:
                        out.append(w)
            i += 1
        return out
    # 대체: 어절 끝 조사를 떼어 내용어로
    for tok in re.findall(r"[가-힣A-Za-z0-9]+", text):
        tok = re.sub(r"(?:은|는|이|가|을|를|에|에서|의|도|와|과|로|으로|만|엔|에는|이야|야|이에요|예요|요)$", "", tok)
        if len(tok) >= 2 and tok not in _REQUEST_WORDS and tok not in out:
            out.append(tok)
    return out


def _strip_anaphora(q):
    q = _CONT_START_RE.sub("", q.strip())
    q = _ANAPHORA_RE.sub(" ", q)
    return re.sub(r"\s+", " ", q).strip()


def is_followup(query, prev_terms=None):
    """이어받는 질문인지와 그 이유. 독립 질문(내용어가 충분)이면 False."""
    q = str(query or "").strip()
    if not q or len(q) > 120:
        return False, ""
    if not _ASK_RE.search(q):
        return False, ""
    terms = content_terms(_strip_anaphora(q))
    new_terms = [t for t in terms if not (_is_time(t) or _is_place(t))]
    if _ANAPHORA_RE.search(q):
        return True, "지시어"
    if _WH_ONLY_RE.match(q):
        return True, "되묻기"
    if _CONT_START_RE.match(q) and len(new_terms) <= 2:
        return True, "이어 묻기"
    if _MORE_RE.search(q) and len(new_terms) == 0:
        return True, "더 자세히"
    if _ELLIPTIC_END_RE.search(q) and len(terms) <= 2 and len(new_terms) <= 1:
        slot = "시점" if any(_is_time(t) for t in terms) else ("장소" if any(_is_place(t) for t in terms) else "대상")
        return True, f"생략({slot}만 바뀜)"
    return False, ""


@dataclass
class Resolved:
    query: str
    original: str
    changed: bool = False
    reason: str = ""
    carried: list = field(default_factory=list)


def _previous_user(history):
    """직전 사용자 질문 — 다시 쓴 질문(resolved)이 있으면 그것(이어지는 질문이 연쇄돼도 주제가 유지됨)."""
    for m in reversed(history or []):
        if m.get("role") == "user":
            c = str(m.get("resolved") or m.get("content") or "")
            if c.startswith("[[CODA-"):           # 사진·파일 표식은 주제로 쓰지 않는다
                return ""
            return c
    return ""


def _previous_answer_head(history):
    for m in reversed(history or []):
        if m.get("role") == "assistant":
            for ln in str(m.get("content") or "").splitlines():
                ln = re.sub(r"[#*_>`\-]+", " ", ln).strip()
                if len(ln) >= 6:
                    return ln
            return ""
    return ""


def _anchor(t):
    """주제가 바뀌어도 남는 말: 장소·시점·고유명사(사람·기관 이름)."""
    return _is_time(t) or _is_place(t) or t in _PROPER


def resolve(query, history, max_carry=6):
    """이어받는 질문이면 직전 질문의 주제어를 붙여 검색어로 다시 쓴다. 아니면 그대로."""
    q = str(query or "").strip()
    res = Resolved(query=q, original=q)
    prev = _previous_user(history)
    if not q or not prev:
        return res
    ok, why = is_followup(q)
    if not ok:
        return res
    prev_terms = content_terms(prev)
    if not prev_terms:                       # 직전 질문에 주제가 없으면 직전 답 첫 줄에서
        prev_terms = content_terms(_previous_answer_head(history))[:2]
    if not prev_terms:
        return res
    body = _strip_anaphora(q)
    cur_terms = content_terms(body)
    cur_has_time = any(_is_time(t) for t in cur_terms)
    cur_has_place = any(_is_place(t) for t in cur_terms)
    # ‘환율은?’처럼 생략형에 새 대상이 오면 주제가 바뀐 것일 수 있다 → 장소·시점·고유명사만 잇는다
    #   (‘김해시 인구’ → ‘면적은?’ = ‘김해시 면적’, ‘기준금리 얼마야’ → ‘환율은?’ = 그대로)
    cur_has_proper = any(t in _PROPER and not (_is_time(t) or _is_place(t)) for t in cur_terms)
    anchors_only = why.startswith("생략(대상")
    carry = []
    for t in prev_terms:
        if anchors_only and not _anchor(t):
            continue
        if t in cur_terms or t in body:
            continue
        if cur_has_time and _is_time(t):
            continue
        if cur_has_place and _is_place(t):
            continue
        if cur_has_proper and t in _PROPER and not (_is_time(t) or _is_place(t)):
            continue                          # ‘삼성전자 주가’ → ‘SK하이닉스는?’: 이름이 바뀌면 옛 이름은 버린다
        carry.append(t)
        if len(carry) >= max_carry:
            break
    if not carry:
        return res
    res.query = (" ".join(carry) + " " + body).strip() if body else " ".join(carry)
    res.changed = res.query != q
    res.reason = why
    res.carried = carry
    return res


if __name__ == "__main__":
    import sys
    h = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        r = resolve(line, h)
        print(f"{line!r:30} → {r.query!r}  [{r.reason}]" if r.changed else f"{line!r:30} (그대로)")
        h.append({"role": "user", "content": line, "resolved": r.query})
        h.append({"role": "assistant", "content": "…"})
