"""회원 월간 토큰 사용량 — FREE 요금제 한도(기본 월 500,000토큰).

토큰 = CODA 자체 SentencePiece(spm_news_16000, 뉴스 16k BPE)로 센 조각 수. 질문(첨부 파일 원문 포함) + 답변
(조립 코드 포함)을 센다. 모델이 없으면 글자 수 ÷ 2.5 로 어림한다(실측 비율 ≈ 2.6자/토큰).

저장: <dir>/<YYYY-MM>.json = {회원키: 누적 토큰}. 달(KST)이 바뀌면 새 파일 → 자동 초기화.
여러 프로세스(coda 재실행·스레드)가 동시에 써도 flock + 원자적 교체로 잃지 않는다.
표준 라이브러리(+ 선택 sentencepiece)만 쓴다.
"""
import fcntl
import json
import os
import threading
from datetime import datetime, timedelta, timezone

FREE_MONTHLY_LIMIT = int(os.environ.get("CODA_FREE_MONTHLY_TOKENS", "500000"))
KST = timezone(timedelta(hours=9))
_SPM_PATH = os.environ.get("CODA_USAGE_SPM", "/home/robots/www/data/swnews_model_data/spm_news_16000.model")
_spm = None
_spm_lock = threading.Lock()


def _tokenizer():
    global _spm
    if _spm is None:
        with _spm_lock:
            if _spm is None:
                try:
                    import sentencepiece as _s
                    _spm = _s.SentencePieceProcessor(model_file=_SPM_PATH)
                except Exception:
                    _spm = False
    return _spm or None


def count_tokens(text):
    if not text:
        return 0
    text = str(text)
    sp = _tokenizer()
    if sp is not None:
        try:
            return len(sp.encode(text))
        except Exception:
            pass
    return int(len(text) / 2.5) + 1


def month_key(now=None):
    return (now or datetime.now(KST)).astimezone(KST).strftime("%Y-%m")


def next_reset(now=None):
    n = (now or datetime.now(KST)).astimezone(KST)
    y, m = (n.year + 1, 1) if n.month == 12 else (n.year, n.month + 1)
    return datetime(y, m, 1, tzinfo=KST)


def _path(store_dir, month):
    return os.path.join(store_dir, f"{month}.json")


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def get_used(store_dir, key, month=None):
    return int(_read(_path(store_dir, month or month_key())).get(key, 0))


def add_used(store_dir, key, n, month=None):
    """n 토큰을 더하고 새 누적값을 돌려준다."""
    n = int(n or 0)
    if n <= 0 or not key:
        return get_used(store_dir, key, month)
    os.makedirs(store_dir, mode=0o700, exist_ok=True)
    path = _path(store_dir, month or month_key())
    with open(os.path.join(store_dir, ".lock"), "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = _read(path)
        d[key] = int(d.get(key, 0)) + n
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False)
        os.replace(tmp, path)
        return d[key]


def status(store_dir, key, limit=FREE_MONTHLY_LIMIT, now=None):
    used = get_used(store_dir, key, month_key(now))
    return {"used": used, "limit": limit, "left": max(0, limit - used),
            "blocked": used >= limit, "reset": next_reset(now)}


def month_table(store_dir, month=None):
    """그 달 회원별 누적 {키: 토큰}."""
    return {k: int(v) for k, v in _read(_path(store_dir, month or month_key())).items()}


def history(store_dir, key, months=6, now=None):
    """최근 months 달의 [(YYYY-MM, 토큰)] — 이번 달부터 거꾸로."""
    n = (now or datetime.now(KST)).astimezone(KST)
    y, m, out = n.year, n.month, []
    for _ in range(months):
        mk = f"{y:04d}-{m:02d}"
        out.append((mk, get_used(store_dir, key, mk)))
        y, m = (y - 1, 12) if m == 1 else (y, m - 1)
    return out
