"""CODA 창작 모드 + 사용자 대화 습관 기억(2026-09-15).

1) 대화 습관 기억
   로그인 사용자별로 말투(존대/반말 · 합쇼체/해요체/해체/평서체), 문장 길이, 문장부호 버릇, 입버릇(부사),
   관심 주제, 자주 쓰는 기능·엔진, 최근 문장 몇 개를 서버(USER_DATA_DIR/user_habits/<키>.json)에 누적한다.
   원문 전체가 아니라 집계와 최근 문장 40개만 둔다(대화 원문은 원래 chat_sessions.json에 있다).
   설정 모달 '대화 습관 기억'에서 보기·끄기·지우기.

2) 창작 모드
   '내 말투로 가을 시 써줘'·'청년 정책 에세이 지어줘' 같은 요청에 새 글을 짓는다.
   ⚠️ CODA의 '근거 없이 지어내지 않는다' 원칙을 이 경로에서만 푼다(사용자 결정, 2026-09-15).
   후보 재료는 세 가지다.
     ① 서브워드 LM(swnews_subword.keras) 생성 문장 — 모든 낱말이 학습 코퍼스 사전에 있고, 확신도·주제
        유사도 기준을 넘을 때만 쓴다(그대로 두면 '고거하였다'·'왕가로 져야 해' 같은 가짜 낱말 문장이 나온다 — 실측)
     ② 주제로 찾은 학습 문장의 절을 서로 바꿔 엮은 새 문장 — 쉼표·확실한 연결어미에서만 자르고
        ‘-고 있는’처럼 보조용언이 이어지는 자리는 자르지 않는다. 같은 절·원문은 한 번씩만 쓴다.
     ③ 잡담 답변(사람이 쓴 감성 문장)
   깨진 문장·숫자(지어낸 날짜·수치)·따옴표·영문·비속어·민감어를 거른 뒤, SBERT 주제 유사도 + LM 확신도로
   점수를 매겨 MMR로 겹치지 않게 고르고, 장르 틀(시·에세이·일기·편지·SNS·이야기)에 담아
   사용자 문체(말투·문장부호·입버릇)로 바꾼다. 결과에는 '창작' 표시와 사실 미확인 안내를 붙인다.

표준 라이브러리 + numpy만 import한다(TF·sentencepiece는 생성기를 처음 쓸 때 로드).
검색·문장 인코딩·사전 조회·문체 변환 등 coda.py 기능은 deps로 주입받는다(앱 없이 단위검증 가능).
"""
import hashlib
import json
import os
import random
import re
import threading
from collections import Counter
from datetime import datetime

import numpy as np

# ============================================================
# 1. 대화 습관 기억
# ============================================================
HABIT_VERSION = 1
MAX_TOPICS, MAX_PHRASES, MAX_ADVERBS, MAX_ENDINGS = 150, 40, 40, 40
TOPIC_DECAY = 0.97          # 새 메시지마다 옛 관심 주제 가중치를 조금씩 줄인다(최근 관심 우선)
MIN_HABIT_MSGS = 4          # 이만큼 쌓이기 전에는 습관을 적용하지 않는다

POLITE, CASUAL = "polite", "casual"
SUBSTYLE_LABEL = {"hapsho": "합쇼체(…습니다)", "haeyo": "해요체(…해요)",
                  "hae": "반말(…해)", "plain": "평서체(…한다)"}
# 입버릇으로 옮겨 써도 문장이 깨지지 않는 부사만 흉내 낸다(문장 앞에 붙여도 되는 것).
SAFE_ADVERBS = ("정말", "진짜", "너무", "아주", "참", "되게", "완전", "역시", "사실", "그냥", "문득",
                "괜히", "꼭", "많이", "엄청", "무척", "매우", "특히", "다시", "벌써", "아직", "솔직히")
PUNCT_KEYS = {"!": r"!", "?": r"\?", "~": r"~", "ㅋ": r"ㅋ", "ㅎ": r"ㅎㅎ", "…": r"…|\.\.\.", "^^": r"\^\^"}
_TOPIC_STOP = {
    "오늘", "내일", "어제", "지금", "요즘", "정말", "진짜", "그냥", "이거", "저거", "그거", "무엇", "어떻게",
    "코다", "질문", "답변", "생각", "부분", "경우", "정도", "하나", "우리", "저희", "사람", "때문", "이번",
    "창작", "말투", "문체", "스타일", "어투", "에세이", "칼럼", "수필", "소설", "동화", "일기", "편지", "가사",
    "노랫말", "시나리오", "홍보", "문구", "게시글", "해시태그", "한편", "짧은", "자유",
}


def habit_key(user):
    """로그인 사용자 → 파일 이름으로 쓸 수 있는 키. 영문 로그인명이면 그대로, 아니면 해시를 붙인다."""
    u = user or {}
    raw = str(u.get("user_login") or u.get("email") or u.get("name") or "desk").strip().lower()
    safe = re.sub(r"[^a-z0-9_.@-]", "", raw)
    if not safe or safe != raw:
        safe = (safe[:24] + "-" if safe else "u-") + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return safe[:64]


def new_profile(key, display=""):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {"version": HABIT_VERSION, "key": key, "display": display, "enabled": True,
            "created": now, "updated": now, "n_msgs": 0,
            "speech": {POLITE: 0, CASUAL: 0},
            "substyle": {"hapsho": 0, "haeyo": 0, "hae": 0, "plain": 0},
            "len_sum": 0, "len_n": 0, "punct": {}, "adverbs": {}, "endings": {}, "topics": {},
            "phrases": [], "engines": {}, "actions": {}, "hours": {}, "creations": 0}


def _profile_path(habit_dir, key):
    return os.path.join(habit_dir, re.sub(r"[^A-Za-z0-9_.@-]", "", key) + ".json")


def load_profile(habit_dir, key, display=""):
    base = new_profile(key, display)
    try:
        with open(_profile_path(habit_dir, key), encoding="utf-8") as f:
            saved = json.load(f)
        if isinstance(saved, dict):
            base.update(saved)
    except Exception:
        pass
    if display:
        base["display"] = display
    return base


def save_profile(habit_dir, prof):
    """원자적 저장(임시 파일 → os.replace)."""
    os.makedirs(habit_dir, exist_ok=True)
    path = _profile_path(habit_dir, prof["key"])
    tmp = "%s.tmp%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(prof, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def forget_profile(habit_dir, key):
    try:
        os.remove(_profile_path(habit_dir, key))
        return True
    except FileNotFoundError:
        return False


def _bump(d, k, w=1.0):
    d[k] = round(d.get(k, 0) + w, 3)


def _trim(d, n):
    if len(d) > n:
        keep = sorted(d.items(), key=lambda kv: -kv[1])[:n]
        d.clear()
        d.update(keep)


def _last_eojeol(text):
    t = re.sub(r"[\s!?.…~,ㅋㅎ^]+$", "", str(text or "").strip())
    parts = t.split()
    return parts[-1] if parts else ""


def substyle_of(text, level):
    """한 메시지의 세부 문체. 존대: hapsho(…습니다)·haeyo(…요) / 반말: plain(…다)·hae(…해·줘)."""
    last = _last_eojeol(text)
    if not last:
        return None
    if level == POLITE:
        if re.search(r"(니다|니까|십시오)$", last):
            return "hapsho"
        if re.search(r"(요|죠)$", last):
            return "haeyo"
        return None
    if re.search(r"다$", last):
        return "plain"
    return "hae"


def _learn_topics(prof, text, okt, stop, weight, limit):
    try:
        nouns = okt.nouns(text) if okt is not None else re.findall(r"[가-힣]{2,}", text)
    except Exception:
        nouns = re.findall(r"[가-힣]{2,}", text)
    cand = [n for n in nouns if len(n) >= 2 and n not in _TOPIC_STOP and n not in stop]
    if weight >= 1.0:
        for k in list(prof["topics"]):
            prof["topics"][k] = round(prof["topics"][k] * TOPIC_DECAY, 3)
            if prof["topics"][k] < 0.05:
                del prof["topics"][k]
    for n, _c in Counter(cand).most_common(limit):
        _bump(prof["topics"], n, weight)
    _trim(prof["topics"], MAX_TOPICS)


def observe(prof, text, *, level, okt=None, stop=(), engine=None, action=None, is_file=False, now=None):
    """사용자 메시지 하나를 습관 프로필에 반영한다. 기억을 꺼 두었으면 아무것도 하지 않는다(False)."""
    if not prof.get("enabled", True):
        return False
    t = str(text or "").strip()
    if not t:
        return False
    now = now or datetime.now()
    prof["n_msgs"] = prof.get("n_msgs", 0) + 1
    prof["updated"] = now.strftime("%Y-%m-%d %H:%M:%S")
    _bump(prof["hours"], str(now.hour))
    if engine:
        _bump(prof["engines"], str(engine))
    if action:
        _bump(prof["actions"], str(action))
    if is_file:                        # 파일 원문은 사용자의 말버릇이 아니다 → 주제만 약하게
        _bump(prof["actions"], "file")
        _learn_topics(prof, t[:3000], okt, stop, weight=0.3, limit=5)
        return True
    _bump(prof["speech"], CASUAL if level == CASUAL else POLITE)
    sub = substyle_of(t, CASUAL if level == CASUAL else POLITE)
    if sub:
        _bump(prof["substyle"], sub)
    prof["len_sum"] = prof.get("len_sum", 0) + len(t)
    prof["len_n"] = prof.get("len_n", 0) + 1
    for k, pat in PUNCT_KEYS.items():
        if re.search(pat, t):
            _bump(prof["punct"], k)
    tail = re.sub(r"[^가-힣]", "", _last_eojeol(t))[-2:]
    if tail:
        _bump(prof["endings"], tail)
        _trim(prof["endings"], MAX_ENDINGS)
    # 입버릇: 목록의 부사가 낱말로 쓰였는지만 본다(Okt는 ‘진짜’를 명사로 태깅해 품사로 거르면 놓친다 — 실측).
    for w in SAFE_ADVERBS:
        if re.search(r"(?<![가-힣])%s(?![가-힣])" % w, t):
            _bump(prof["adverbs"], w)
    _trim(prof["adverbs"], MAX_ADVERBS)
    _learn_topics(prof, t, okt, stop, weight=1.0, limit=8)
    if 6 <= len(t) <= 80 and t not in prof["phrases"]:
        prof["phrases"] = (prof["phrases"] + [t])[-MAX_PHRASES:]
    return True


def top_items(d, n):
    return [k for k, _v in sorted((d or {}).items(), key=lambda kv: -kv[1])[:n]]


def preferred_level(prof, fallback=POLITE, ratio=0.6):
    """쌓인 메시지의 60% 이상이 반말이면 반말, 존대면 존대. 모자라면 fallback."""
    sp = (prof or {}).get("speech") or {}
    n = sp.get(POLITE, 0) + sp.get(CASUAL, 0)
    if n < MIN_HABIT_MSGS:
        return fallback
    if sp.get(CASUAL, 0) / n >= ratio:
        return CASUAL
    if sp.get(POLITE, 0) / n >= ratio:
        return POLITE
    return fallback


def preferred_substyle(prof, level):
    ss = (prof or {}).get("substyle") or {}
    if level == CASUAL:
        return "plain" if ss.get("plain", 0) > ss.get("hae", 0) else "hae"
    return "hapsho" if ss.get("hapsho", 0) > ss.get("haeyo", 0) else "haeyo"


def punct_habits(prof):
    n = (prof or {}).get("len_n", 0) or 0
    if n < MIN_HABIT_MSGS:
        return set()
    return {k for k, v in (prof.get("punct") or {}).items()
            if v / n >= (0.2 if k in ("ㅋ", "ㅎ", "^^") else 0.25)}


def avg_len(prof):
    n = (prof or {}).get("len_n", 0) or 0
    return (prof.get("len_sum", 0) / n) if n else 0.0


def profile_summary(prof):
    """설정 화면용 요약."""
    prof = prof or {}
    sp = prof.get("speech") or {}
    n_sp = sp.get(POLITE, 0) + sp.get(CASUAL, 0)
    level = preferred_level(prof, fallback=None)
    return {
        "n_msgs": prof.get("n_msgs", 0), "enabled": prof.get("enabled", True),
        "updated": prof.get("updated"), "creations": prof.get("creations", 0),
        "polite_pct": round(100 * sp.get(POLITE, 0) / n_sp) if n_sp else None,
        "level": level,
        "substyle": preferred_substyle(prof, level) if level else None,
        "avg_len": round(avg_len(prof), 1),
        "punct": sorted(punct_habits(prof)),
        "adverbs": top_items(prof.get("adverbs"), 5),
        "endings": top_items(prof.get("endings"), 5),
        "topics": top_items(prof.get("topics"), 10),
        "actions": top_items(prof.get("actions"), 5),
        "engines": top_items(prof.get("engines"), 3),
        "phrases": list(prof.get("phrases") or [])[-5:],
        "ready": n_sp >= MIN_HABIT_MSGS,
    }


# ============================================================
# 2. 창작 요청 판별
# ============================================================
_GENRE_WORDS = (r"(?<![가-힣])시(?![가-힣])|시를|동시|시조|소설|동화|수필|에세이|칼럼|일기|편지|가사|노랫말|"
                r"시나리오|콩트|짧은\s*글|글\s*한\s*편|홍보\s*문구|카피|슬로건|SNS\s*글|인스타\s*글|게시글|축사|인사말|이야기")
_CREATIVE_RE = re.compile(
    r"창작|지어\s*(?:줘|주|봐|볼래|줄래|주세요|주실래요|달라)|"
    r"(?:%s)\s*(?:를|을|로|으로|하나|한\s*편|좀|도)?\s*(?:써|지어|작성|만들)|"
    r"내\s*(?:말투|문체|스타일|어투|말버릇)|나처럼\s*(?:써|말해)|자유롭게\s*(?:써|지어)" % _GENRE_WORDS,
    re.IGNORECASE)
# 순서가 곧 우선순위 — ‘엄마에게 청년 이야기 편지’처럼 여러 장르어가 섞이면 앞의 것(편지)을 고른다.
_GENRES = [("poem", r"(?<![가-힣])시(?![가-힣])|시를|동시|시조|가사|노랫말|슬로건"),
           ("letter", r"편지|축사|인사말"),
           ("diary", r"일기"),
           ("sns", r"SNS|인스타|게시글|홍보\s*문구|카피|해시태그"),
           ("story", r"소설|동화|이야기|콩트|시나리오"),
           ("essay", r"칼럼|에세이|수필|글")]
GENRE_LABEL = {"poem": "시", "story": "짧은 이야기", "diary": "일기", "letter": "편지",
               "sns": "SNS 글", "essay": "에세이"}
_JOSA_TAIL_RE = re.compile(r"(에게서|에서|에게|으로|처럼|같은|관한|대한|로|에|을|를|이|가|은|는|의|와|과|도|랑|이랑)$")
_CREATIVE_STOP = {
    "창작", "창작해", "창작해줘", "지어", "지어줘", "지어봐", "써줘", "써", "써봐", "작성", "작성해줘", "만들어줘",
    "주세요", "해줘", "좀", "하나", "한편", "자유롭게", "말투", "문체", "스타일", "어투", "말버릇", "나처럼",
    "짧은", "주제", "관한", "대한", "대해", "대해서", "관해", "관해서", "내가", "우리", "보여줘", "부탁해",
    "시를", "동시", "시조", "소설", "동화", "수필", "에세이", "칼럼", "일기", "편지", "가사", "노랫말",
    "시나리오", "콩트", "홍보", "문구", "카피", "슬로건", "게시글", "인스타", "축사", "인사말", "이야기",
}


def looks_like_creative_request(text):
    """창작 요청인가. '기사 써줘'(근거 기반 기사 경로)는 가로채지 않는다."""
    return bool(_CREATIVE_RE.search(str(text or "")))


def detect_genre(text):
    t = str(text or "")
    for g, pat in _GENRES:
        if re.search(pat, t, re.IGNORECASE):
            return g
    return "essay"


def creative_topic(text, stop=()):
    """요청문에서 주제어(최대 3개). 장르어·요청어·조사를 뗀다."""
    words = []
    for w in re.findall(r"[가-힣A-Za-z0-9]{2,}", str(text or "")):
        if w in _CREATIVE_STOP or w in stop:
            continue
        base = _JOSA_TAIL_RE.sub("", w) if len(w) > 2 else w
        if len(base) < 2 or base in _CREATIVE_STOP or base in stop or base in _TOPIC_STOP:
            continue
        if base not in words:
            words.append(base)
    return words[:3]


# ============================================================
# 3. 서브워드 생성기(지연 로드)
# ============================================================
class SubwordLM:
    """swnews_subword.keras(SentencePiece BPE 16k · LSTM+Attention, 입력 63토큰 앞쪽 패딩) 샘플러.
    처음 부를 때 TF·sentencepiece를 로드한다. 한 단계 23ms(tf.function), 8개를 한 번에 뽑아도 비슷하다(실측)."""

    def __init__(self, model_path, spm_path):
        self.model_path, self.spm_path = model_path, spm_path
        self._lock = threading.Lock()
        self._ready = None
        self.error = None

    def available(self):
        return os.path.exists(self.model_path) and os.path.exists(self.spm_path)

    def _load(self):
        if self._ready is not None:
            return self._ready
        with self._lock:
            if self._ready is not None:
                return self._ready
            try:
                import sentencepiece as spm
                import tensorflow as tf
                self._tf = tf
                self.sp = spm.SentencePieceProcessor(model_file=self.spm_path)
                self.model = tf.keras.models.load_model(self.model_path, compile=False)
                self.L = int(self.model.input_shape[1])
                self._step = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)
                self._ready = True
            except Exception as e:           # 생성기가 없어도 창작은 조립 후보로 계속된다
                self.error = str(e)
                self._ready = False
        return self._ready

    def sample(self, seeds, max_new=36, temp=0.65, topk=40, rep=1.35, rng=None):
        """seeds마다 이어 쓴다 → [(seed, 새 글, 평균 log p)]. 첫 문장부호(8토큰 뒤)나 EOS에서 멈춘다."""
        if not seeds or not self._load():
            return []
        rng = rng or np.random.default_rng()
        sp, L = self.sp, self.L
        with self._lock:                     # Keras 모델 호출은 세션 간 직렬화
            seqs = [list(sp.encode(s)) for s in seeds]
            base = [len(s) for s in seqs]
            B = len(seqs)
            lp_sum = np.zeros(B)
            cnt = [dict() for _ in range(B)]
            done = [False] * B
            n_new = [0] * B
            for _ in range(max_new):
                x = np.zeros((B, L), dtype="int32")
                for b in range(B):
                    tail = seqs[b][-L:]
                    x[b, L - len(tail):] = tail
                P = self._step(self._tf.constant(x)).numpy()
                for b in range(B):
                    if done[b]:
                        continue
                    raw = np.log(P[b] + 1e-12)
                    lp = raw.copy()
                    for t, c in cnt[b].items():
                        lp[t] -= c * np.log(rep)
                    lp[[0, 1, 2]] = -1e9          # pad·unk·bos
                    idx = np.argsort(lp)[-topk:]
                    q = np.exp((lp[idx] - lp[idx].max()) / max(temp, 1e-3))
                    q /= q.sum()
                    t = int(rng.choice(idx, p=q))
                    if t == 3:                     # eos
                        done[b] = True
                        continue
                    seqs[b].append(t)
                    cnt[b][t] = cnt[b].get(t, 0) + 1
                    lp_sum[b] += raw[t]
                    n_new[b] += 1
                    if n_new[b] > 8 and re.search(r"[.!?]$", sp.id_to_piece(t)):
                        done[b] = True
                if all(done):
                    break
        out = []
        for b, s in enumerate(seqs):
            full, prefix = sp.decode(s), sp.decode(s[:base[b]])
            new = full[len(prefix):] if full.startswith(prefix) else full
            out.append((seeds[b], new, lp_sum[b] / max(1, n_new[b])))
        return out


# ============================================================
# 4. 창작 조립
# ============================================================
BAD_CHARS_RE = re.compile(r"[<>()\[\]{}「」『』“”\"'‘’▲△▶▷■□◆●※=#@/\\|·•]|[A-Za-z]|사진|제공|기자|앵커|특파원|통신원")
PROFANITY_RE = re.compile(r"씨발|시발|씨바|좆|존나|병신|븅신|개새|새끼|지랄|자지|보지|섹스|강간|야동", re.IGNORECASE)
# 창작 글에 끼어들면 곤란한 사건·범죄 낱말 — 주제 자체에 들어 있을 때만 허용한다.
SENSITIVE_RE = re.compile(r"추행|성폭|성범죄|성착취|살인|살해|자살|마약|폭행|학대|음란|테러|시신|사망자|숨진|참사")
# 기사 전달 문장(‘…라고 밝혔다’) — 창작 글에 섞이면 이름 없는 누군가의 발언처럼 사실로 읽힌다(실측).
#   ‘…것이라고 밝혔다’·‘…한다고 말했다’는 전달 틀만 떼어 ‘…것이다’·‘…한다’로 쓰고(unreport),
#   떼지 못한 것(‘…며 강조했다’ 등)만 뺀다. 무조건 빼면 재료가 모자라 에세이가 한 문장이 됐다(실측).
_REPORT_VERB = r"(?:밝혔|말했|전했|강조했|설명했|덧붙였|당부했|주장했|언급했|발표했)"
REPORT_END_RE = re.compile(_REPORT_VERB + r"다[.!?…]?$")
_UNREPORT_RE = re.compile(r"^(.+?)(이라고|라고|다고)\s+" + _REPORT_VERB + r"다([.!?…]?)$")
# 기사 제목·꼭지 머리말(‘칼럼 지역 인재 정책은…’) — 문장 앞에서 뗀다.
_LEAD_LABEL_RE = re.compile(r"^(?:칼럼|사설|기고|인터뷰|기자수첩|논평|포토|영상|속보|단독|종합|카드뉴스|오피니언)\s+")
_LEAD_CONN_RE = re.compile(r"^(?:또한|그리고|하지만|그러나|한편|이에|아울러|특히|이를\s*통해|이러한|이처럼|"
                           r"따라서|그래서|즉|더불어)\s*,?\s*")
# 절 경계: 쉼표가 붙은 연결어미이거나, 보조용언과 헷갈리지 않는 확실한 연결어미.
_CONNECTIVE_END_RE = re.compile(r"[가-힣](?:고|며|면서|지만|는데|은데|으며|으나|어서|아서|해서|도록|려고|거나)$")
_STRONG_CONN_RE = re.compile(r"[가-힣](?:며|면서|지만|는데|은데|으며|으나)$")
# ‘-고 있다·-고 싶다·-어서는 안 된다’처럼 앞 절에 붙어야 하는 말로 시작하는 뒤 절은 쓰지 않는다.
_AUX_START_RE = re.compile(r"^(?:있|싶|계시|계|않|못|말|없|보|주|두|놓|버리|나서|내|오|가|안\s)")
_SENT_END_RE = re.compile(r"(?<=[.!?…])\s+")
# 문장 끝 어절이 종결어미로 끝나는가(평서·해요·해체·의문·감탄). 명사로 끝난 조각을 거른다.
_FINAL_END_RE = re.compile(r"(?:다|요|죠|까|네|지|야|어|아|여|워|해|래|자|군|걸|게|니|나|데|라|오|세|쇼|봐|줘|돼)$")
LM_MIN_LP = -3.9            # 생성 문장 평균 log p 하한(주제 유사도 0.3 이상과 함께)
LM_MIN_SIM = 0.30


def _clean(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def ok_sentence(s, lo=12, hi=95, min_tokens=3):
    """창작 후보로 쓸 만한 문장인가(깨진 문장·지어낸 수치·따옴표·영문·비속어 차단)."""
    s = _clean(s)
    if not (lo <= len(s) <= hi):
        return False
    if BAD_CHARS_RE.search(s) or PROFANITY_RE.search(s) or re.search(r"\d", s):
        return False
    compact = re.sub(r"\s", "", s)
    if len(re.findall(r"[가-힣]", compact)) / max(1, len(compact)) < 0.85:
        return False
    if not re.search(r"[가-힣][.!?…]$", s):
        return False
    if not _FINAL_END_RE.search(re.sub(r"[^가-힣]", "", s.split()[-1])):
        return False                                   # ‘…즐길 수 있는 것들.’처럼 서술어 없이 끝난 조각(실측)
    toks = s.split()
    if len(toks) < min_tokens:
        return False
    if len(toks) >= 4 and sum(1 for t in toks if len(re.sub(r"[^가-힣]", "", t)) <= 1) / len(toks) > 0.3:
        return False                                   # 한 글자 파편이 많으면 깨진 문장
    if Counter(toks).most_common(1)[0][1] >= 3:
        return False
    if re.search(r"(?:^|[\s,])(?:이다|다|이|가|을|를|은|는|의)[.!?…]$", s):
        return False                                   # ‘…, 이다.’처럼 끝이 파편
    if re.search(r",\s*[.!?]$|([가-힣])\1\1", s):
        return False
    if re.search(r"[.!?…][가-힣]|\s,|,,", s):
        return False                                   # ‘있다.발표…’처럼 문장이 붙었거나 ‘ ,’ 파편
    return True


def _first_sentence(text):
    t = _clean(text)
    if not t:
        return ""
    return _SENT_END_RE.split(t)[0].strip()


def strip_lead(s):
    """문장 앞 머리말(칼럼·사설…)과 접속사(또한·그리고·이를 통해…)를 뗀다 — 앞 문맥 없이 읽히게."""
    return _LEAD_CONN_RE.sub("", _LEAD_LABEL_RE.sub("", _clean(s))).strip()


def unreport(s):
    """‘…것이라고 밝혔다’ → ‘…것이다’, ‘…확대한다고 말했다’ → ‘…확대한다’. 전달 틀이 없으면 그대로."""
    t = _clean(s)
    m = _UNREPORT_RE.match(t)
    if not m:
        return t
    body, conn, end = m.group(1), m.group(2), m.group(3) or "."
    return body + ("이다" if conn == "이라고" else "다") + end


def _clause_pairs(sentence):
    """문장을 절 경계에서 나눈다 → [(앞 절, 뒤 절)]. 앞 절은 ‘…고,’처럼 쉼표로 끝나게 맞춘다.
    쉼표가 붙은 연결어미이거나 확실한 연결어미(며·지만·는데…)만 경계로 보고, 보조용언으로 시작하는 뒤 절은 버린다."""
    toks = sentence.split()
    out = []
    for i in range(1, len(toks) - 2):
        raw = toks[i]
        w = raw.rstrip(",")
        if not _CONNECTIVE_END_RE.search(w):
            continue
        if not (raw.endswith(",") or _STRONG_CONN_RE.search(w)):
            continue
        tail = " ".join(toks[i + 1:])
        if _AUX_START_RE.search(tail):
            continue
        out.append((" ".join(toks[:i]) + " " + w + ",", tail))
    return out


def _josa(word, kind, attach):
    return attach(word, kind) if attach else word


def _style_sentence(s, fn):
    try:
        return fn(s) if fn else s
    except Exception:
        return s


def _style_text(text, fn):
    """여러 문장을 문장마다 변환한다(문체 변환 함수는 한 문장의 종결만 바꾼다)."""
    return " ".join(_style_sentence(p, fn) for p in _SENT_END_RE.split(_clean(text)) if p)


def _apply_punct(sentences, habits, substyle, genre):
    """문장부호 버릇 흉내: ‘!’는 셋에 하나, ‘~’·‘…’·‘ㅎㅎ/ㅋㅋ’는 한 문장에만."""
    out = list(sentences)
    if not out:
        return out
    if "!" in habits:
        for i in range(1, len(out), 3):
            out[i] = re.sub(r"\.$", "!", out[i])
    if "~" in habits and substyle in ("haeyo", "hae"):
        j = len(out) - 1
        out[j] = re.sub(r"([가-힣])([.!?])$", r"\1~\2", out[j])
    if "…" in habits and len(out) > 2:
        out[1] = re.sub(r"\.$", "…", out[1])
    laugh = "ㅋㅋ" if "ㅋ" in habits else ("ㅎㅎ" if "ㅎ" in habits else "")
    if laugh and genre in ("sns", "diary", "letter"):
        k = min(len(out) - 1, 1)
        out[k] = out[k] + " " + laugh
    return out


def _add_adverb(sentences, adverb):
    if not adverb or len(sentences) < 2:
        return sentences
    out = list(sentences)
    s = out[1]
    if s.split() and s.split()[0] not in SAFE_ADVERBS and adverb not in s:
        out[1] = adverb + " " + s
    return out


def compose_creative(prompt, *, deps, profile=None, level=POLITE, name="", lm=None, rng=None,
                     now=None, stop=(), max_lm_rounds=2):
    """창작 글을 짓는다 → dict(text, genre, topic, topic_source, style, picked, counts, lm_error, body).

    deps(필수): search(query, top_k, source) → [(문장, 유사도)], encode([문장]) → 벡터(np),
                is_junk(문장) → bool, chitchat() → {질문: [답변…]},
                styles: {"hapsho","haeyo","hae","plain": 문장 → 문장}, attach(단어, '은는'…) → 조사 붙인 말
    deps(선택): known(낱말) → bool — 학습 코퍼스 사전(생성 문장의 가짜 낱말 차단)
    """
    rng = rng or random.Random()
    nrng = np.random.default_rng(rng.randrange(1 << 30))
    now = now or datetime.now()
    attach = deps.get("attach")
    known = deps.get("known")
    genre = detect_genre(prompt)
    kws = creative_topic(prompt, stop)
    topic_source = "요청"
    if not kws and profile:
        kws = top_items(profile.get("topics"), 2)
        topic_source = "관심 주제"
    if not kws:
        kws, topic_source = ["오늘"], "기본"
    topic = " ".join(kws[:2])
    substyle = preferred_substyle(profile, level) if profile else ("haeyo" if level == POLITE else "hae")
    habits = punct_habits(profile) if profile else set()
    adv = next((a for a in top_items((profile or {}).get("adverbs"), 5) if a in SAFE_ADVERBS), None)
    counts = Counter()
    sensitive_topic = bool(SENSITIVE_RE.search(topic))

    def usable(s, **kw):
        return (ok_sentence(s, **kw) and (sensitive_topic or not SENSITIVE_RE.search(s))
                and not REPORT_END_RE.search(_clean(s)))

    def real_words(s):
        if known is None:
            return True
        words = [re.sub(r"[^가-힣]", "", w) for w in s.split()]
        words = [w for w in words if w]
        return bool(words) and all(known(w) for w in words)

    # ── 재료: 주제로 찾은 학습 문장(뉴스) + 잡담 답변(감성 문장)
    news, seen = [], set()
    for s, sc in deps["search"](topic, 80, "news"):
        s = unreport(strip_lead(s))
        if s in seen or deps["is_junk"](s) or not usable(s, lo=14, hi=110):
            continue
        seen.add(s)
        news.append((s, sc))
    counts["news"] = len(news)
    friendly = []
    qa = deps["chitchat"]() or {}
    for s, sc in deps["search"](topic, 25, None):
        ans = qa.get(str(s).strip())
        for a in (ans if isinstance(ans, list) else ([ans] if ans else [])):
            a = _clean(a)
            if usable(a, lo=6, hi=80, min_tokens=2) and a not in seen:
                seen.add(a)
                friendly.append((a, sc))
    counts["chat"] = len(friendly)

    cands = []                       # {text, kind, lp, parts}
    for i, (s, _sc) in enumerate(news[:15]):
        cands.append({"text": s, "kind": "src", "lp": None, "parts": {("h", i), ("t", i)}})
    for i, (a, _sc) in enumerate(friendly[:10]):
        cands.append({"text": a, "kind": "chat", "lp": None, "parts": {("c", i)}})
    # ── 절을 바꿔 엮은 새 문장(앞 절 A + 뒤 절 B, A≠B)
    heads, tails = [], []
    for i, (s, _sc) in enumerate(news[:20]):
        for h, t in _clause_pairs(s):
            heads.append((i, h))
            tails.append((i, t))
    pairs = [(i, h, j, t) for (i, h) in heads for (j, t) in tails if i != j]
    rng.shuffle(pairs)
    n_mix = 0
    for i, h, j, t in pairs[:150]:
        m = _clean(h + " " + t)
        if m not in seen and usable(m, lo=16, hi=100):
            seen.add(m)
            cands.append({"text": m, "kind": "mix", "lp": None, "parts": {("h", i), ("t", j)}})
            n_mix += 1
    counts["mix"] = n_mix
    # ── 생성기 문장(사전에 없는 낱말·낮은 확신도는 버린다)
    lm_error = None
    if lm is not None and lm.available():
        seeds = [_josa(topic, "은는", attach) + " ", _josa(topic, "을를", attach) + " 떠올리면 ",
                 "오늘은 " + topic + " 이야기를 하고 싶다. ", topic + " 앞에서 "]
        for s, _sc in news[:4]:
            w = s.split()
            if len(w) >= 3:
                seeds.append(" ".join(w[:2]) + " ")
        seeds = seeds[:8]
        n_raw = n_lm = 0
        for _round in range(max_lm_rounds):
            for seed, new, lp in lm.sample(seeds, max_new=36, temp=0.65, rng=nrng):
                n_raw += 1
                lead = seed.split(". ")[-1] if seed.endswith(". ") else seed
                sent = strip_lead(_first_sentence(lead + new))
                if (sent and sent not in seen and lp >= LM_MIN_LP and usable(sent, lo=12, hi=90)
                        and real_words(sent)):
                    seen.add(sent)
                    cands.append({"text": sent, "kind": "lm", "lp": float(lp), "parts": {("l", n_lm)}})
                    n_lm += 1
        counts["lm_raw"], counts["lm"] = n_raw, n_lm
        lm_error = lm.error
    else:
        lm_error = getattr(lm, "error", None) or "생성기 자산 없음"
    if not cands:
        return None

    # ── 점수: 주제 유사도 + 종류 가중(생성·새로 엮은 문장 우대) + 생성기 확신도
    texts = [c["text"] for c in cands]
    try:
        E = np.asarray(deps["encode"](texts + [topic]), dtype="float32")
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        sims = E[:-1] @ E[-1]
        V = E[:-1]
    except Exception:
        sims = np.zeros(len(texts))
        V = None
    warm = genre in ("essay", "diary", "letter", "sns", "story")
    for c, sim in zip(cands, sims):
        c["sim"] = float(sim)
        bonus = {"lm": 0.12 + 0.05 * ((c["lp"] or -4.0) + 4.0), "mix": 0.06, "src": -0.04,
                 "chat": -0.02 if warm else -0.2}[c["kind"]]
        c["score"] = c["sim"] + bonus + rng.uniform(0.0, 0.10)   # 같은 주제를 다시 청해도 조금씩 다르게
    cands = [c for c in cands if not (c["kind"] == "lm" and c["sim"] < LM_MIN_SIM)]   # 주제와 동떨어진 생성 문장
    if not cands:
        return None

    # ── 분량: 장르 기본 × 사용자 평균 문장 길이(짧게 말하는 사람은 짧게)
    k = {"essay": 6, "story": 5, "diary": 4, "letter": 4, "sns": 3, "poem": 6}[genre]
    al = avg_len(profile) if profile else 0
    if al and al < 20:
        k = max(3, int(round(k * 0.7)))
    elif al > 60:
        k = int(round(k * 1.3))

    # ── MMR 선택: 의미가 겹치지 않게, 같은 절·원문은 한 번씩만, 원문 그대로의 학습 문장은 1/3 이하
    idx_of = {id(c): n for n, c in enumerate(cands)}
    order = sorted(cands, key=lambda c: -c["score"])
    chosen, used = [], set()

    def _select(max_src):
        while len(chosen) < k:
            best, best_val = None, -9.0
            for c in order:
                if c in chosen or (c["parts"] & used):
                    continue
                if c["kind"] == "src" and sum(1 for x in chosen if x["kind"] == "src") >= max_src:
                    continue
                red = 0.0
                if V is not None and chosen:
                    red = max(float(V[idx_of[id(c)]] @ V[idx_of[id(x)]]) for x in chosen)
                if red > 0.88:
                    continue
                val = c["score"] - 0.6 * red
                if val > best_val:
                    best, best_val = c, val
            if best is None:
                return
            chosen.append(best)
            used.update(best["parts"])
    _select(max(1, k // 3))
    if len(chosen) < k:
        _select(k)          # 새로 엮은·생성 문장이 모자라면 학습 문장 원문을 더 허용한다(한 문장 에세이 방지)
    lm_pool = [c for c in order if c["kind"] == "lm" and not (c["parts"] & used)]
    if lm_pool and not any(c["kind"] == "lm" for c in chosen):   # 기준을 넘은 생성 문장이 있으면 하나는 싣는다
        if len(chosen) >= k and chosen:
            chosen[-1] = lm_pool[0]
        else:
            chosen.append(lm_pool[0])
    picked = Counter(c["kind"] for c in chosen)
    body = [c["text"] for c in chosen]
    body.sort(key=lambda s: 0 if any(w in s for w in kws) else 1)     # 주제가 들어간 문장을 앞으로

    # ── 장르 틀 + 사용자 문체
    style_fn = (deps.get("styles") or {}).get(substyle)
    t_eul = _josa(topic, "을를", attach)
    t_eun = _josa(topic, "은는", attach)
    lines = []
    if genre == "poem":
        frags = []
        for s in body:
            for part in re.split(r",\s*", re.sub(r"[.!?…]$", "", s)):
                part = strip_lead(part)
                if 4 <= len(part) <= 26 and part not in frags:
                    frags.append(part)
        frags = frags[:max(4, k)]
        # 시 행 문체: 반말 사용자는 평서체(…한다), 존대 사용자는 습관 문체. 연결어미로 끝난 행(…느끼며)은 그대로.
        #   (반말 사용자의 시에 잡담 답변의 ‘추천합니다’가 그대로 섞였다 — 실측)
        styles = deps.get("styles") or {}
        poem_fn = styles.get("plain") if level == CASUAL else style_fn

        def _poem_line(p):
            if not re.search(r"(다|요|니다|까)$", p):
                return p
            q = _style_sentence(p + ".", poem_fn).rstrip(".")
            if level == CASUAL and q.endswith("요"):
                q = _style_sentence(q + ".", styles.get("hae")).rstrip(".")
            return q
        frags = [_poem_line(f) for f in frags]
        half = (len(frags) + 1) // 2
        lines = ["### " + topic, ""] + frags[:half] + [""] + frags[half:] + ["", "%s 다시 불러 본다" % t_eul]
    else:
        opener = {"essay": "요즘 %s 자주 떠올린다." % t_eul,
                  "story": "%s에 얽힌 이야기가 하나 있다." % topic,
                  "diary": "오늘은 %s 생각을 오래 했다." % topic,
                  "letter": "%s 이야기를 꼭 들려주고 싶었다." % topic,
                  "sns": "%s 이야기, 오늘은 이렇게 남겨 둔다." % topic}[genre]
        closer = {"essay": "그래서 나는 %s 조금 더 오래 들여다보기로 했다." % t_eul,
                  "story": "그날 이후 %s 누구에게나 조금 다르게 보였다." % t_eun,
                  "diary": "내일은 오늘보다 조금 더 나아질 것이다.",
                  "letter": "다음에 또 이야기를 나누고 싶다.",
                  "sns": "여러분의 생각도 궁금하다."}[genre]
        sents = [opener] + body + [closer]
        sents = [_style_sentence(s, style_fn) for s in sents]
        sents = _add_adverb(sents, adv)
        sents = _apply_punct(sents, habits, substyle, genre)
        if genre == "essay":
            titles = ["%s에 대하여" % topic, "다시, %s" % topic, "%s 생각하는 시간" % t_eul,
                      "우리가 %s 말할 때" % t_eul]
            lines = ["### " + rng.choice(titles), ""]
            per = max(2, (len(sents) + 2) // 3)
            for i in range(0, len(sents), per):
                lines += [" ".join(sents[i:i + per]), ""]
        elif genre == "story":
            lines = ["### " + rng.choice(["%s의 하루" % topic, "그해 %s" % topic, "%s 이야기" % topic]), ""]
            per = max(2, (len(sents) + 1) // 2)
            for i in range(0, len(sents), per):
                lines += [" ".join(sents[i:i + per]), ""]
        elif genre == "diary":
            wd = "월화수목금토일"[now.weekday()]
            lines = ["**%d년 %d월 %d일 %s요일**" % (now.year, now.month, now.day, wd), "", " ".join(sents), ""]
        elif genre == "letter":
            rec = re.search(r"([가-힣]{1,6})(?:에게|께)\s*(?:보내는|쓰는)?", str(prompt))
            to = rec.group(1) if rec else "당신"
            sign = ("%s 드림" % (name or "나")) if level == POLITE else ("— %s" % (name or "나"))
            lines = ["**%s에게**" % to, "", " ".join(sents), "", sign, ""]
        else:   # sns
            tags = []
            for w in kws[:2] + top_items((profile or {}).get("topics"), 2):
                w = re.sub(r"\s", "", w)
                if w and ("#" + w) not in tags:
                    tags.append("#" + w)
            lines = [" ".join(sents), "", " ".join(tags[:4]), ""]
    who = (name + "님") if (name and level == POLITE) else (name or "사용자")
    note = ("창작 모드: %s의 말투와 관심사를 반영해 새로 지은 글이다. 학습한 문장을 새로 엮고 생성기로 "
            "문장을 지었으므로 사실 관계는 확인되지 않았다." % who)
    note = _style_text(note, (deps.get("styles") or {}).get("hapsho" if level == POLITE else "hae"))
    text = "**창작 · %s** — 주제 ‘%s’\n\n%s\n_※ %s_" % (GENRE_LABEL[genre], topic, "\n".join(lines).strip(), note)
    return {"text": text, "genre": genre, "topic": topic, "topic_source": topic_source,
            "style": substyle, "punct": sorted(habits), "adverb": adv,
            "picked": dict(picked), "counts": dict(counts), "lm_error": lm_error, "body": body}
