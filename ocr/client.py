"""CODA 사진 글자 읽기(OCR) — coda 쪽 연결 모듈(표준 라이브러리 전용, 2026-10-14).

EasyOCR 과 영수증 reCAPTCHA 필사 보정은 coda 밖의 상주 프로세스(ocr_worker.py, 시스템 python3)에서 돈다.
이 모듈은 그 프로세스를 처음 쓸 때 띄우고(또는 warmup_async 로 미리), 이미지 파일 경로를 보내 결과를 받는다.
프로세스가 죽었거나 응답이 늦으면 끊고 다음 요청 때 다시 띄운다 — 글자 읽기가 실패해도 사진 인식(CLIP)은
그대로 동작해야 하므로 예외를 밖으로 던지지 않고 {"ok": False, "error": …} 를 돌려준다.
"""
import json
import os
import re
import select
import subprocess
import threading
import time

PYTHON = os.environ.get("CODA_OCR_PYTHON", "/usr/bin/python3")
WORKER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")   # 시스템 python3 -I 로 실행
START_TIMEOUT = float(os.environ.get("CODA_OCR_START_TIMEOUT", "120"))
READ_TIMEOUT = float(os.environ.get("CODA_OCR_TIMEOUT", "60"))

# 글자가 ‘있다’고 볼 기준 — 사진의 무늬·잡음을 글자로 읽은 조각(신뢰도 낮은 한두 글자)은 버린다.
MIN_LINE_CONF = float(os.environ.get("CODA_OCR_MIN_LINE_CONF", "0.35"))
MIN_TEXT_CHARS = int(os.environ.get("CODA_OCR_MIN_CHARS", "3"))
MIN_BEST_CONF = float(os.environ.get("CODA_OCR_MIN_BEST_CONF", "0.55"))
# 한국어 줄은 EasyOCR 신뢰도가 낮게 나온다(거의 맞게 읽어도 0.3 안팎 — 2026-10-16 실측: ‘비상구는 왼쪽입니다’ 0.31).
#   한글 4자 이상·한글 비중 60% 이상인 줄은 이 기준까지 받고, 이런 줄이 있으면 최고 신뢰도 기준(0.55)도 면제한다.
#   글자 그림 12장 10 → 12장, 글자 없는 사진·뉴스 사진 36장에서 새로 읽은 잡음 0(낮추기 전과 같은 사진만).
MIN_HAN_LINE_CONF = float(os.environ.get("CODA_OCR_MIN_HAN_LINE_CONF", "0.25"))

_lock = threading.Lock()
_proc = None
_info = {}
_seq = 0
_MEANING = re.compile(r"[가-힣A-Za-z0-9]")
_HANGUL = re.compile(r"[가-힣]")


def _hangul_line(l):
    t = l.get("text") or ""
    m, h = len(_MEANING.findall(t)), len(_HANGUL.findall(t))
    return float(l.get("conf") or 0) >= MIN_HAN_LINE_CONF and h >= 4 and h / max(1, m) >= 0.6


def available():
    return os.path.exists(PYTHON) and os.path.exists(WORKER)


def _readline(proc, timeout):
    """timeout 초 안에 한 줄. 늦으면 None."""
    end = time.time() + timeout
    while True:
        left = end - time.time()
        if left <= 0:
            return None
        r, _, _ = select.select([proc.stdout], [], [], left)
        if r:
            line = proc.stdout.readline()
            return line if line else None


def _kill():
    global _proc
    if _proc is not None:
        try:
            _proc.kill()
            _proc.wait(timeout=5)
        except Exception:
            pass
    _proc = None


def _ensure():
    """잠금 안에서 부른다. 살아 있는 작업 프로세스를 돌려주거나 None(+_info['error'])."""
    global _proc, _info
    if _proc is not None and _proc.poll() is None:
        return _proc
    _kill()
    if not available():
        _info = {"ready": False, "error": "OCR 작업 프로그램이 없습니다"}
        return None
    try:
        # -I: 작업 디렉터리·환경변수 PYTHONPATH 의 모듈을 끌어오지 않는다(learn.py 경로는 작업 프로세스가 직접 넣는다).
        _proc = subprocess.Popen([PYTHON, "-I", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL, text=True, bufsize=1, close_fds=True)
    except OSError as e:
        _info = {"ready": False, "error": "OCR 작업 프로세스를 띄우지 못했습니다: %s" % e}
        return None
    line = _readline(_proc, START_TIMEOUT)
    try:
        info = json.loads(line) if line else {"ready": False, "error": "OCR 작업 프로세스가 응답하지 않습니다"}
    except ValueError:
        info = {"ready": False, "error": "OCR 작업 프로세스 응답을 읽지 못했습니다"}
    _info = info
    if not info.get("ready"):
        _kill()
        return None
    return _proc


def warmup_async():
    """EasyOCR 모델(수 초)을 미리 올려 첫 사진이 늦지 않게."""
    def _go():
        with _lock:
            _ensure()
    threading.Thread(target=_go, daemon=True, name="coda-ocr-warmup").start()


def status():
    return {"ready": bool(_proc is not None and _proc.poll() is None and _info.get("ready")),
            "learn": bool(_info.get("learn")), "learn_samples": _info.get("learn_samples", 0),
            "word_rules": _info.get("word_rules", 0), "digit_rules": _info.get("digit_rules", 0),
            "error": _info.get("error")}


def read_text(image_path, timeout=READ_TIMEOUT):
    """이미지 파일의 글자 → {"ok", "lines":[{text,conf,y}], "corrections":[…], "elapsed", "error"}."""
    global _seq
    with _lock:
        proc = _ensure()
        if proc is None:
            return {"ok": False, "error": _info.get("error") or "OCR 을 쓸 수 없습니다", "lines": []}
        _seq += 1
        rid = _seq
        try:
            proc.stdin.write(json.dumps({"id": rid, "path": str(image_path)}, ensure_ascii=False) + "\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            _kill()
            return {"ok": False, "error": "OCR 작업 프로세스와 연결이 끊겼습니다", "lines": []}
        while True:
            line = _readline(proc, timeout)
            if line is None:
                _kill()                       # 멈췄거나 죽었다 — 다음 요청 때 새로 띄운다
                return {"ok": False, "error": "글자 읽기가 %d초 안에 끝나지 않았습니다" % timeout, "lines": []}
            try:
                res = json.loads(line)
            except ValueError:
                continue
            if res.get("id") == rid:
                res.setdefault("lines", [])
                return res


def meaningful_lines(res):
    """잡음 조각을 뺀 읽을 줄. 글자가 없다고 보면 빈 목록."""
    if not res or not res.get("ok"):
        return []
    lines = [l for l in res.get("lines") or []
             if (float(l.get("conf") or 0) >= MIN_LINE_CONF and len(_MEANING.findall(l.get("text") or "")) >= 2)
             or _hangul_line(l)]
    if not lines:
        return []
    if sum(len(_MEANING.findall(l["text"])) for l in lines) < MIN_TEXT_CHARS:
        return []
    if max(float(l.get("conf") or 0) for l in lines) < MIN_BEST_CONF and not any(_hangul_line(l) for l in lines):
        return []
    return lines
