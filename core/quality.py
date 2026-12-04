"""코퍼스 위생(hygiene) — 학습 자료 주입 시점의 문장 필터와 보수적 띄어쓰기 복원.

표준 라이브러리 전용(+선택적 kiwipiepy). TF·torch·Streamlit을 import하지 않아 주입 API·오프라인 감사·단위 검증에서
그대로 쓴다. 기사·브리핑 '사용 시점' 필터(coda.py)와 달리 여기서는 **어떤 용도로도 쓸모없는 잡음**만 코퍼스 밖에 둔다
(합쇼체·의견 문장처럼 브리핑엔 쓸 수 있는 문장은 남기고, 기사 재료 여부는 사용 시점에 가린다).

reject_reason(s)  → 잡음 사유 또는 None
repair_spacing(s) → 붙어 쓴 어절만 고친 문장(문법상 확실한 자리에만 공백을 넣는다)
clean_sentence(s) → (정제 문장 또는 None, 사유)
"""
import re
import threading

# ── 인용부호 ─────────────────────────────────────────────────────────────
_QUOTED_RE = re.compile(r'[“"][^”"]*[”"]|[‘\'][^’\']{6,}[’\']')


def unquoted(s):
    """따옴표 안 발언을 뺀 나머지(문체·화자 판정은 기자 서술에만 해야 한다 — 인용문의 ‘제가’는 정상 기사)."""
    return _QUOTED_RE.sub('', str(s)).strip()


# ── 1인칭 화자·인사(칼럼·블로그·채팅 투) ─────────────────────────────────
# ‘블로그’·‘구독자’는 일반 명사로 기사에도 나오므로 넣지 않는다.
_PERSONAL_RE = re.compile(
    r'(^|\s)(저는|제가|저희|우리는|나는|내가|필자는?|본인은)\s|안녕하세요|여러분|독자\s*(여러분|님)|후보자님')


def is_personal_voice(s):
    return bool(_PERSONAL_RE.search(unquoted(s)))


# ── 표·목록 잔재, 숫자 나열, 초장문, 붙여쓴 덩어리, 사내 문서 ────────────────
_TABLE_RE = re.compile(r'[①②③④⑤⑥⑦⑧⑨⑩]|→')
_NUMRUN_RE = re.compile(r'(\d+(?:\.\d+)?\s+){3,}')
_GLUED_RE = re.compile(r'[가-힣]{28,}')                # 공백 없이 28자 이상 이어진 한글 = PDF 추출 잔재
# 기사 작성 '업무' 자체를 다룬 사내 교육·블로그 글. ‘…는 보도자료를 통해 밝혔다’ 같은 정상 인용 서술은 남긴다.
_JOURNALISM_TASK_RE = re.compile(
    r'기사\s*(를\s*)?(작성|송출|어투)|스트레이트\s*기사|보도자료를\s*(기사|바꾸|작성|어투)|기사\s*어투|'
    r'취재해\s*놓았던|신문이고\s*언론')
MAX_LEN = 400


def reject_reason(s):
    t = str(s).strip()
    if is_personal_voice(t):
        return "1인칭·인사"
    if _TABLE_RE.search(t):
        return "표·목록 잔재"
    if _NUMRUN_RE.search(t):
        return "숫자 나열"
    if len(t) > MAX_LEN:
        return "초장문"
    if _GLUED_RE.search(t):
        return "붙여 쓴 덩어리"
    if _JOURNALISM_TASK_RE.search(t):
        return "기사 작성 업무 문서"
    return None


# ── 보수적 띄어쓰기 복원(Kiwi) ────────────────────────────────────────────
# Kiwi.space()는 ‘기후변화→기후 변화’처럼 복합명사까지 다시 쓰고 ‘국립의과학지식센터’ 같은 고유명사를 자른다(실측).
# 그래서 형태소 경계 중 문법상 붙여 쓸 수 없는 자리에만 공백을 넣는다:
#   ① 어미(E*) 뒤 의존명사 {수·것·채·적·만·줄·듯·척·리·뻔·번} (‘느낄수→느낄 수’, ‘본적→본 적’)
#      ※ ‘데·지’는 제외 — ‘있는데(연결어미)’·‘없는지라’를 잘못 자른다(실측)
#   ② 어미 뒤 일반·고유명사, 단 원문 어절이 8자 이상일 때만(‘효과적인치료법’)
#   ③ 조사(J*, 관형격 ‘의’ 제외) 뒤 명사, 원문 어절이 7자 이상일 때만(‘데이터로확인’, ‘를의미’)
_NNB_OK = {"수", "것", "채", "적", "만", "줄", "듯", "척", "리", "뻔", "번"}
_kiwi = None
_kiwi_failed = False
_kiwi_lock = threading.Lock()


def _get_kiwi():
    global _kiwi, _kiwi_failed
    if _kiwi is not None or _kiwi_failed:
        return _kiwi
    with _kiwi_lock:
        if _kiwi is None and not _kiwi_failed:
            try:
                from kiwipiepy import Kiwi
                _kiwi = Kiwi()
            except Exception as e:                       # 미설치 → 복원만 꺼진다(주입은 계속)
                _kiwi_failed = True
                print(f"[corpus_quality] Kiwi 사용 불가, 띄어쓰기 복원 생략: {e}")
    return _kiwi


def repair_spacing(s):
    k = _get_kiwi()
    t = str(s)
    if k is None or len(t) < 8:
        return t
    try:
        toks = k.tokenize(t)
    except Exception:
        return t
    spans = [(m.start(), m.end()) for m in re.finditer(r'\S+', t)]

    def wlen(pos):
        for a, b in spans:
            if a <= pos < b:
                return b - a
        return 0

    cuts = []
    for i in range(len(toks) - 1):
        a, b = toks[i], toks[i + 1]
        if b.start != a.start + a.len:
            continue
        ok = False
        if a.tag[0] == 'E' and b.tag == 'NNB' and b.form in _NNB_OK:
            ok = True
        elif a.tag[0] == 'E' and b.tag in ('NNG', 'NNP') and wlen(a.start) >= 8:
            ok = True
        elif a.tag[0] == 'J' and a.tag != 'JKG' and b.tag in ('NNG', 'NNP', 'NNB') and wlen(a.start) >= 7:
            ok = b.tag != 'NNB' or b.form in _NNB_OK
        if ok:
            cuts.append(b.start)
    for pos in sorted(set(cuts), reverse=True):
        t = t[:pos] + ' ' + t[pos:]
    return t


def clean_sentence(s):
    """주입용: (정제된 문장, None) 또는 (None, 폐기 사유)."""
    why = reject_reason(s)
    if why:
        return None, why
    return repair_spacing(str(s).strip()), None
