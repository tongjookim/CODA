"""CODA 사진 글자 읽기(OCR) 작업 프로세스 — coda 밖에서 상주한다(2026-10-14).

coda·coda-api 는 modules/venv(torch 2.11 고정)로 돈다. EasyOCR 은 그 venv 에 없고, 설치하면 torch·opencv 핀이
흔들릴 수 있다 → EasyOCR 이 이미 동작하는 시스템 python3(/usr/bin/python3, 영수증 reCAPTCHA 와 같은 환경)에서
이 스크립트를 별도 프로세스로 돌리고, coda(image_ocr.py)와는 표준 입출력의 JSON 한 줄로 주고받는다.

보정(영수증 reCAPTCHA /home/web-project/reCAPTCHA 의 사람 필사 학습 반영):
  ① 필사 기억·CRNN — reCAPTCHA learn.py 의 recall()/recognize()(사람이 맞힌 칸 이미지와 그 글자로 학습한
     CRNN·CTC). 사진 속 글자 상자를 잘라 넣고, EasyOCR 이 애매할 때만 그 결과를 받는다. 학습 칸은 영수증이라
     카메라 사진엔 과감히 쓰지 않는다 — 원래 읽은 글자와 많이 다르면 받지 않는다(바꿔 쓰기가 아니라 고치기).
  ② 교정 사전 — labels.jsonl 의 (EasyOCR 결과 → 사람이 적은 글자) 쌍에서 낱말 단위로 다른 곳을 뽑아
     (부기세→부가세, 웨손시→훼손시) 같은 오인식을 고친다. 숫자 안의 O/o→0, l/I→1 같은 글자 혼동도
     필사 쌍에서 실제로 나온 것만 쓴다(6,9OO→6900, 3OOg→300g).
  learn.py 의 모델 파일·필사 파일이 바뀌면(reCAPTCHA 가 새로 학습) 다음 요청 때 다시 읽는다.
  이 프로세스는 읽기만 한다 — learn.record()/maybe_train() 을 부르지 않고 reCAPTCHA 데이터에 쓰지 않는다.

프로토콜: 입력 {"id": …, "path": "<이미지 파일>"} → 출력 {"id": …, "ok": bool, "lines": [...], "boxes": n,
"corrections": [...], "elapsed": 초, "error": …}. 시작하면 {"ready": true, …} 한 줄.
"""
import difflib
import json
import os
import re
import sys
import time
import unicodedata

RECAPTCHA_DIR = os.environ.get("CODA_OCR_LEARN_DIR", "/home/web-project/reCAPTCHA")
LABELS = os.path.join(RECAPTCHA_DIR, "data", "ocr_learn", "labels.jsonl")
MODEL = os.path.join(RECAPTCHA_DIR, "data", "ocr_learn", "model.pt")
MAX_SIDE = int(os.environ.get("CODA_OCR_MAX_SIDE", "1600"))
THREADS = int(os.environ.get("CODA_OCR_THREADS", "4"))
IDLE_EXIT = float(os.environ.get("CODA_OCR_IDLE_EXIT", "21600"))   # 6시간 요청이 없으면 스스로 끝낸다(메모리 반납)

_HANGUL = re.compile(r"[가-힣]")
_MEANING = re.compile(r"[가-힣A-Za-z0-9]")


def _out(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def _fold(t):
    t = unicodedata.normalize("NFKC", t or "").strip().lower()
    return re.sub(r"[\s\-_.·•*`~'\"()\[\]{}/\\,:;|]+", "", t)


def _sim(a, b):
    a, b = _fold(a), _fold(b)
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b).ratio()


# ── ② 교정 사전: 사람 필사 ↔ EasyOCR 결과 ───────────────────────────────────────
def _safe(label):
    """개인정보 꼴(가린 이름 ‘박*연’, 사업자·카드 번호)은 교정 사전에 넣지 않는다."""
    if not label or "*" in label:
        return False
    if re.search(r"\d{3}-?\d{2}-?\d{5}", label) or re.search(r"\d{4,}[xX]{2,}", label):
        return False
    return True


def build_rules(path=LABELS):
    """labels.jsonl → (낱말 교정 {틀린 낱말: 고친 낱말}, 숫자 글자 혼동 {글자: 숫자}).
    낱말 교정은 한글이 2자 이상이고, 두 낱말이 반쯤 이상 비슷하고(전혀 다른 낱말을 바꿔 넣지 않게),
    같은 틀린 낱말이 서로 다른 답으로 고쳐진 적이 없을 때만 쓴다."""
    words, digit_map = {}, {}
    conflicts = set()
    try:
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    except (OSError, ValueError):
        rows = []
    for r in rows:
        if r.get("source") != "human":
            continue
        ocr, lab = (r.get("ocr") or "").strip(), (r.get("label") or "").strip()
        if not ocr or not lab or not _safe(lab) or _fold(ocr) == _fold(lab):
            continue
        # 숫자 안의 글자 혼동: 쉼표·공백·원을 뗀 OCR 이 사람 숫자와 길이가 같으면 글자별로 비교
        oc = re.sub(r"[\s,원]", "", ocr)
        lc = re.sub(r"[\s,원]", "", lab)
        if len(oc) == len(lc):
            for a, b in zip(oc, lc):
                if a != b and b.isdigit() and a.isalpha() and a.isascii():
                    digit_map[a] = b
        # 낱말 교정: 사람 필사의 낱말마다 OCR 쪽 같은 자리를 짝짓는다. 띄어쓰기가 달라도 공백을 뗀 두 글의
        #   길이가 같으면 글자 위치로 맞출 수 있다(‘포장/ 가격 택 웨손시 교환’ → 웨손시↔훼손시). 길이가 다르면
        #   글자를 빠뜨리거나 더 읽은 것이라 위치를 믿을 수 없어 쓰지 않는다.
        on, ln_ = re.sub(r"\s+", "", ocr), re.sub(r"\s+", "", lab)
        if len(on) != len(ln_):
            continue
        pos = 0
        for l in lab.split():
            o = on[pos:pos + len(l)]
            pos += len(l)
            o, l = o.strip(":;.,[]{}()"), l.strip(":;.,[]{}()")
            if o == l or len(_HANGUL.findall(o)) < 2 or len(_HANGUL.findall(l)) < 2:
                continue
            if len(o) != len(l) or len(o) > 12 or o in l or l in o:   # 잘린 칸(정보통신↔보통신)은 교정이 아니다
                continue
            if difflib.SequenceMatcher(None, o, l).ratio() < 0.5:
                continue
            if o in words and words[o] != l:
                conflicts.add(o)
            words[o] = l
    for c in conflicts:
        words.pop(c, None)
    return words, digit_map


def apply_rules(text, words, digit_map):
    """교정 사전 적용 → (고친 글, [(전, 후), …])."""
    fixes = []
    out = text
    for wrong in sorted(words, key=len, reverse=True):
        if wrong in out:
            out = out.replace(wrong, words[wrong])
            fixes.append((wrong, words[wrong]))
    if digit_map:
        cls = "".join(re.escape(c) for c in digit_map)

        def _num(m):
            tok = m.group(0)
            if not any(ch.isdigit() for ch in tok):      # 숫자가 섞인 토막에서만(‘OK’·‘lol’은 그대로)
                return tok
            new = "".join(digit_map.get(ch, ch) for ch in tok)
            if new != tok:
                fixes.append((tok, new))
            return new
        out = re.sub(r"(?<![A-Za-z])[0-9%s][0-9,.%s]*[0-9%s](?![A-Za-z]{2})" % (cls, cls, cls), _num, out)
    return out, fixes


# ── ① 필사 기억·CRNN(learn.py) ────────────────────────────────────────────────
_learn = None
_learn_tag = None


def _load_learn():
    """learn.py 를 읽기 전용으로 쓴다. 모델 파일이 바뀌었으면 다시 읽는다."""
    global _learn, _learn_tag
    tag = (os.path.getmtime(MODEL) if os.path.exists(MODEL) else 0,
           os.path.getmtime(LABELS) if os.path.exists(LABELS) else 0)
    if _learn is not None and tag == _learn_tag:
        return _learn
    try:
        if RECAPTCHA_DIR not in sys.path:
            sys.path.insert(0, RECAPTCHA_DIR)
        import learn  # noqa: E402  (reCAPTCHA 의 필사 학습 모듈)
        if _learn is not None:
            learn._load_model()              # 새로 학습된 모델·필사 기억 다시 읽기
        else:
            learn._ensure_loaded()
        _learn = learn
    except Exception as e:                   # 없거나 깨져도 EasyOCR 만으로 동작
        sys.stderr.write("[ocr] learn.py 를 불러오지 못함: %s\n" % e)
        _learn = None
    _learn_tag = tag
    return _learn


def learned_refine(crop, text, conf):
    """사람 필사로 학습한 보정. 받아들일 때만 (새 글, 새 신뢰도, 출처) — 아니면 None."""
    learn = _load_learn()
    if learn is None or not learn.available():
        return None
    try:
        hit = learn.recall(crop)                         # 같은 칸을 사람이 맞힌 적이 있으면
        if hit and hit != text and _sim(hit, text) >= 0.5:
            return hit, max(conf, 0.94), "필사 기억"
        if conf >= 0.5:
            return None
        pred, pconf = learn.recognize(crop, use_memory=False)
        if pred and pred != text and pconf >= 0.75 and _sim(pred, text) >= 0.5:
            return pred, pconf, "CRNN"
    except Exception as e:
        sys.stderr.write("[ocr] 보정 실패: %s\n" % e)
    return None


# ── 읽기 ─────────────────────────────────────────────────────────────────────
def group_lines(boxes):
    """글자 상자를 줄로 묶는다(세로 중심이 가까우면 같은 줄), 줄 안은 왼쪽부터."""
    if not boxes:
        return []
    hs = sorted(b["xyxy"][3] - b["xyxy"][1] for b in boxes)
    tol = max(6.0, hs[len(hs) // 2] * 0.55)
    lines = []
    for b in sorted(boxes, key=lambda b: (b["xyxy"][1] + b["xyxy"][3]) / 2):
        cy = (b["xyxy"][1] + b["xyxy"][3]) / 2
        for ln in lines:
            if abs(ln["cy"] - cy) <= tol:
                ln["items"].append(b)
                ln["cy"] = sum((x["xyxy"][1] + x["xyxy"][3]) / 2 for x in ln["items"]) / len(ln["items"])
                break
        else:
            lines.append({"cy": cy, "items": [b]})
    out = []
    for ln in sorted(lines, key=lambda l: l["cy"]):
        items = sorted(ln["items"], key=lambda b: b["xyxy"][0])
        out.append({"text": " ".join(b["text"] for b in items),
                    "conf": round(sum(b["conf"] for b in items) / len(items), 3),
                    "y": int(ln["cy"])})
    return out


def read_image(reader, path, words, digit_map):
    from PIL import Image, ImageOps
    import numpy as np
    t0 = time.time()
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if max(im.size) > MAX_SIDE:
        s = MAX_SIDE / max(im.size)
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.Resampling.LANCZOS)
    res = reader.readtext(np.array(im), detail=1, paragraph=False)
    boxes, fixes = [], []
    for bbox, text, conf in res:
        text = unicodedata.normalize("NFKC", text or "").strip()
        conf = float(conf)
        if not text or not _MEANING.search(text):
            continue
        xs = [p[0] for p in bbox]
        ys = [p[1] for p in bbox]
        xyxy = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
        l, t, r, b = xyxy
        if r - l >= 6 and b - t >= 6:
            crop = im.crop((max(0, l - 2), max(0, t - 2), min(im.width, r + 2), min(im.height, b + 2)))
            got = learned_refine(crop, text, conf)
            if got:
                fixes.append({"from": text, "to": got[0], "by": got[2]})
                text, conf = got[0], got[1]
        fixed, rf = apply_rules(text, words, digit_map)
        for a, bb in rf:
            fixes.append({"from": a, "to": bb, "by": "교정 사전"})
        boxes.append({"text": fixed, "conf": round(conf, 3), "xyxy": xyxy})
    return {"ok": True, "lines": group_lines(boxes), "boxes": len(boxes), "corrections": fixes,
            "size": list(im.size), "elapsed": round(time.time() - t0, 2)}


def main():
    import select
    try:
        os.nice(10)
    except OSError:
        pass
    t0 = time.time()
    try:
        import torch
        torch.set_num_threads(THREADS)
        import easyocr
        reader = easyocr.Reader(["ko", "en"], gpu=False, verbose=False)
    except Exception as e:
        _out({"ready": False, "error": "EasyOCR 을 불러오지 못했습니다: %s" % e})
        return 1
    words, digit_map = build_rules()
    rules_tag = os.path.getmtime(LABELS) if os.path.exists(LABELS) else 0
    learn = _load_learn()
    _out({"ready": True, "load_sec": round(time.time() - t0, 1), "word_rules": len(words),
          "digit_rules": len(digit_map), "learn": bool(learn and learn.available()),
          "learn_samples": len(getattr(learn, "_memory", []) or []) if learn else 0})
    while True:
        r, _, _ = select.select([sys.stdin], [], [], IDLE_EXIT)
        if not r:
            return 0                                   # 오래 쓰지 않았으면 끝낸다 — coda 가 필요할 때 다시 띄운다
        line = sys.stdin.readline()
        if not line:
            return 0
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid = req.get("id")
        try:
            tag = os.path.getmtime(LABELS) if os.path.exists(LABELS) else 0
            if tag != rules_tag:                       # reCAPTCHA 에 새 필사가 쌓였으면 사전을 다시 만든다
                words, digit_map = build_rules()
                rules_tag = tag
            res = read_image(reader, req["path"], words, digit_map)
        except Exception as e:
            res = {"ok": False, "error": "%s: %s" % (type(e).__name__, e)}
        res["id"] = rid
        _out(res)


if __name__ == "__main__":
    sys.exit(main() or 0)
