"""drug_info.py — 의약품개요정보(e약은요, 공공데이터포털 DrbEasyDrugInfoService) × 알약 사진 대조.

  1) 색인 만들기(`--build`): API 의 제품 목록에서 낱알이미지(itemImage)가 있는 약을 받아 CLIP 임베딩으로 색인
     (`data/swnews_model_data/drug_pills/`). 하루 한 번 정도 돌리면 된다(서비스 갱신 주기 일 1회).
  2) 알약 사진 대조(`identify`): 촬영한 사진 ↔ 낱알이미지 코사인 유사도 상위 후보 → 그 약의 복약 정보(효능·사용법·
     주의사항·상호작용·부작용·보관법)를 **API 원문 그대로** 보여 준다(생성·요약 없음 → 지어내지 않는다).
  3) 글자 대조: 사진에서 읽은 글자에 제품명(…정·…캡슐·…시럽 등)이 있으면 같은 정보를 찾아 준다.

⚠️ 외형(색·모양)만으로는 같은 모양의 다른 약을 구별할 수 없다. 그래서 결과는 늘 ‘후보’이며 확정이 아니다 —
   식별 문자·포장을 확인하고 복용 전 의사·약사와 상담하라는 안내를 붙인다.

인증키: env `DRUG_SERVICE_KEY` > 파일 `data/swnews_model_data/.drug_api_key` > `modules/.env` 의 `DRUG_SERVICE_KEY`.
        (공공데이터포털에서 ‘의약품개요정보(e약은요)’ 활용 신청·승인된 키. 다른 서비스용 키를 쓰지 않는다.)
표준 라이브러리 + numpy + PIL. CLIP 은 image_recognizer 의 모델을 재사용한다.
"""
import fcntl
import html
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # chatbot/ (옛 위치 기준 — 자료 경로 유지)
ROOT = os.path.abspath(os.path.join(BASE, ".."))
DATA_DIR = os.environ.get("CODA_DRUG_DIR", os.path.join(ROOT, "data", "swnews_model_data", "drug_pills"))
IMG_DIR = os.path.join(DATA_DIR, "images")
META_PATH = os.path.join(DATA_DIR, "meta.json")
INDEX_PATH = os.path.join(DATA_DIR, "index.npz")
STATE_PATH = os.path.join(DATA_DIR, "state.json")
KEY_FILE = os.path.join(ROOT, "data", "swnews_model_data", ".drug_api_key")
ENV_FILE = os.path.join(ROOT, "modules", ".env")

API_URL = os.environ.get("DRUG_API_URL", "http://apis.data.go.kr/1471000/DrbEasyDrugInfoService/getDrbEasyDrugList")
DAILY_MAX = int(os.environ.get("CODA_DRUG_DAILY_MAX", "9000"))        # 하루 호출 상한(개발계정 기본 10,000)
IMG_HOSTS = tuple(h for h in os.environ.get("CODA_DRUG_IMG_HOSTS", ".go.kr").split(",") if h)
MIN_SIM = float(os.environ.get("CODA_DRUG_MIN_SIM", "0.72"))          # 낱알 이미지 코사인 유사도 하한(실측 전 잠정값)
PILL_GATE = float(os.environ.get("CODA_DRUG_PILL_GATE", "0.4"))       # 사진이 알약일 확률 하한(제로샷)
SHOW_N = 3                                                            # 후보 표시 개수
TEXT_MAX = 360                                                        # 항목별 본문 길이 상한(글자)

FIELDS = [("efcy", "efcyQesitm", "효능"), ("use", "useMethodQesitm", "사용법"),
          ("warn", "atpnWarnQesitm", "사용 전 꼭 알아야 할 내용"), ("atpn", "atpnQesitm", "주의사항"),
          ("intrc", "intrcQesitm", "상호작용"), ("se", "seQesitm", "부작용"), ("dep", "depositMethodQesitm", "보관법")]

DISCLAIMER = ("※ 사진의 색·모양이 비슷한 약을 공공데이터포털 ‘의약품개요정보(e약은요)’ 낱알이미지와 견주어 찾은 후보이며, "
              "같은 모양의 다른 약일 수 있어 확정이 아닙니다. 약에 새겨진 식별 문자와 포장을 확인하고, 복용 전에는 반드시 "
              "의사·약사와 상담하세요.")


# ───────────────────────── 인증키·API ─────────────────────────
def api_key():
    k = os.environ.get("DRUG_SERVICE_KEY", "").strip()
    if not k:
        try:
            k = open(KEY_FILE, encoding="utf-8").read().strip()
        except OSError:
            k = ""
    if not k:
        try:
            for ln in open(ENV_FILE, encoding="utf-8"):
                m = re.match(r"\s*DRUG_SERVICE_KEY\s*=\s*[\"']?([^\"'\n]+)", ln)
                if m:
                    k = m.group(1).strip()
        except OSError:
            pass
    return urllib.parse.unquote(k) if k else ""


def _state():
    try:
        return json.load(open(STATE_PATH, encoding="utf-8"))
    except Exception:
        return {}


def _save_state(st):
    os.makedirs(DATA_DIR, exist_ok=True)
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(st, f, ensure_ascii=False)
    os.replace(tmp, STATE_PATH)


def _count_call():
    """오늘 호출 수를 세고 상한을 넘으면 False."""
    st = _state()
    today = time.strftime("%Y-%m-%d")
    if st.get("day") != today:
        st["day"], st["calls"] = today, 0
    if st["calls"] >= DAILY_MAX:
        return False
    st["calls"] += 1
    _save_state(st)
    return True


def _parse_items(raw):
    """JSON 또는 XML 응답 → (resultCode, totalCount, [item dict(키 소문자 → 원문)])."""
    raw = raw.strip()
    if raw.startswith("{"):
        j = json.loads(raw)
        hd = j.get("header") or j.get("response", {}).get("header") or {}
        bd = j.get("body") or j.get("response", {}).get("body") or {}
        items = bd.get("items") or []
        if isinstance(items, dict):
            items = items.get("item") or []
        if isinstance(items, dict):
            items = [items]
        return str(hd.get("resultCode", "")), int(bd.get("totalCount") or 0), \
            [{str(k).lower(): ("" if v is None else str(v)) for k, v in it.items()} for it in items]
    import xml.etree.ElementTree as ET
    root = ET.fromstring(raw)
    code = (root.findtext(".//resultCode") or "").strip()
    total = int((root.findtext(".//totalCount") or "0").strip() or 0)
    out = []
    for it in root.iter("item"):
        d = {}
        for ch in it:
            d[ch.tag.lower()] = "".join(ch.itertext()).strip()   # <p> 자식 포함 — 문단 사이는 줄바꿈
            if len(list(ch)):
                d[ch.tag.lower()] = "\n".join("".join(p.itertext()).strip() for p in ch)
        out.append(d)
    return code, total, out


def fetch(page=1, rows=100, **filters):
    """API 한 번 호출 → {'ok','code','total','items','error'}. 키 없음·한도 초과·오류는 ok False 로 돌려준다."""
    key = api_key()
    if not key:
        return {"ok": False, "error": "no_key", "items": [], "total": 0}
    if not _count_call():
        return {"ok": False, "error": "daily_limit", "items": [], "total": 0}
    q = {"serviceKey": key, "pageNo": page, "numOfRows": rows, "type": "json"}
    q.update({k: v for k, v in filters.items() if v})
    url = API_URL + "?" + urllib.parse.urlencode(q)
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "coda-drug/1.0"}), timeout=20) as r:
            raw = r.read(8 * 1024 * 1024).decode("utf-8", "replace")
        code, total, items = _parse_items(raw)
    except Exception as e:
        return {"ok": False, "error": "%s" % type(e).__name__, "items": [], "total": 0}
    if code not in ("00", "0", ""):
        return {"ok": False, "error": "api_%s" % code, "code": code, "items": [], "total": 0}
    return {"ok": True, "code": code, "total": total, "items": items}


# ───────────────────────── 본문 정리 ─────────────────────────
def clean_text(s, limit=TEXT_MAX):
    s = html.unescape(str(s or ""))
    s = re.sub(r"</p\s*>|<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = "\n".join(re.sub(r"[ \t]+", " ", ln).strip() for ln in s.split("\n"))
    s = re.sub(r"\n{2,}", "\n", s).strip()
    if limit and len(s) > limit:
        cut = s[:limit]
        m = max(cut.rfind("다. "), cut.rfind("다.\n"), cut.rfind("오. "), cut.rfind("요. "))
        s = (cut[:m + 2] if m > limit * 0.5 else cut.rstrip()) + " …"
    return s


def record_from_item(it):
    """API item → 저장용 레코드(원문 정리본). 키는 itemseq 로 식별."""
    rec = {"seq": it.get("itemseq", ""), "name": it.get("itemname", "").strip(), "entp": it.get("entpname", "").strip(),
           "image": it.get("itemimage", "").strip(), "open": it.get("openDe".lower(), ""), "update": it.get("updatede", "")}
    for short, api, _ in FIELDS:
        rec[short] = clean_text(it.get(api.lower(), ""), limit=0)
    return rec


# ───────────────────────── 이미지 처리 ─────────────────────────
def trim_pill(im, margin=0.12):
    """단색에 가까운 배경에서 알약 영역만 잘라 정사각형으로(낱알이미지·깨끗한 촬영 모두). 못 찾으면 원본."""
    import numpy as np
    a = np.asarray(im.convert("RGB").resize((160, 160)), dtype=np.int16)
    border = np.concatenate([a[:4].reshape(-1, 3), a[-4:].reshape(-1, 3), a[:, :4].reshape(-1, 3), a[:, -4:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    diff = np.abs(a - bg).sum(axis=2) > 60
    if diff.sum() < 40 or diff.mean() > 0.85:
        return im
    ys, xs = np.where(diff)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    w, h = im.size
    sx, sy = w / 160.0, h / 160.0
    cx, cy = (x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy
    half = max((x1 - x0) * sx, (y1 - y0) * sy) / 2 * (1 + margin) + 4
    box = (int(max(0, cx - half)), int(max(0, cy - half)), int(min(w, cx + half)), int(min(h, cy + half)))
    if box[2] - box[0] < 24 or box[3] - box[1] < 24:
        return im
    return im.crop(box)


def photo_variants(im):
    """촬영 사진 → 대조용 변형(전체·가운데 70%·알약만 오려낸 것). 최대 유사도를 쓴다."""
    w, h = im.size
    c = im.crop((int(w * .15), int(h * .15), int(w * .85), int(h * .85)))
    return [trim_pill(im), c, im]


def _download(url, dest):
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    if u.scheme not in ("http", "https") or not any(host.endswith(s) for s in IMG_HOSTS):
        return False
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "coda-drug/1.0"}), timeout=15) as r:
        if not (r.headers.get("Content-Type") or "").lower().startswith("image/"):
            return False
        data = r.read(3 * 1024 * 1024 + 1)
    if len(data) > 3 * 1024 * 1024:
        return False
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.verify()
    with open(dest + ".tmp", "wb") as f:
        f.write(data)
    os.replace(dest + ".tmp", dest)
    return True


# ───────────────────────── 색인 ─────────────────────────
_cache = {"sig": None, "meta": None, "seqs": None, "emb": None, "names": None}


def _load_index():
    try:
        sig = (os.path.getmtime(META_PATH), os.path.getmtime(INDEX_PATH))
    except OSError:
        return False
    if _cache["sig"] == sig:
        return True
    import numpy as np
    try:
        meta = json.load(open(META_PATH, encoding="utf-8"))
        z = np.load(INDEX_PATH, allow_pickle=False)
        seqs, emb = [str(x) for x in z["seqs"]], z["emb"].astype(np.float32)
    except Exception:
        return False
    if len(seqs) != emb.shape[0]:
        return False
    _cache.update(sig=sig, meta=meta, seqs=seqs, emb=emb,
                  names=[(_norm(meta[s]["name"]), s) for s in meta])
    return True


def available():
    return _load_index() and _cache["emb"].shape[0] > 0


def status():
    ok = _load_index()
    st = _state()
    return {"index": ok, "pills": int(_cache["emb"].shape[0]) if ok else 0, "records": len(_cache["meta"] or {}) if ok else 0,
            "key": bool(api_key()), "calls_today": st.get("calls", 0) if st.get("day") == time.strftime("%Y-%m-%d") else 0}


def build_index(limit=None, rows=100, log=print, recognizer=None):
    """API 를 처음부터 끝까지 훑어 낱알이미지가 있는 약을 색인한다(이어받기 가능 — 이미 받은 품목은 건너뜀).
    반환 {'records','new','embedded','stopped'}."""
    import numpy as np
    from PIL import Image
    rec = recognizer
    if rec is None:
        sys.path.insert(0, BASE)
        import image_recognizer as rec
    os.makedirs(IMG_DIR, exist_ok=True)
    lock = open(os.path.join(DATA_DIR, "build.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return {"error": "already_running"}
    try:
        meta = json.load(open(META_PATH, encoding="utf-8")) if os.path.exists(META_PATH) else {}
    except Exception:
        meta = {}
    new, page, total, stopped = 0, 1, None, ""
    while True:
        r = fetch(page, rows)
        if not r["ok"]:
            stopped = r["error"]
            break
        total = r["total"]
        if not r["items"]:
            break
        for it in r["items"]:
            rc = record_from_item(it)
            if not rc["seq"] or not rc["image"] or rc["seq"] in meta:
                if rc["seq"] in meta:     # 내용이 갱신됐을 수 있으니 글만 덮어쓴다(이미지는 그대로)
                    meta[rc["seq"]].update({k: v for k, v in rc.items() if k not in ("image",)})
                continue
            dest = os.path.join(IMG_DIR, "%s.jpg" % re.sub(r"[^0-9A-Za-z_-]", "", rc["seq"]))
            try:
                if not _download(rc["image"], dest):
                    continue
            except Exception as e:
                log("이미지 받기 실패 %s: %s" % (rc["seq"], type(e).__name__))
                continue
            meta[rc["seq"]] = rc
            new += 1
            if limit and new >= limit:
                break
        log("page %d · 누적 %d · 신규 %d" % (page, len(meta), new))
        if limit and new >= limit:
            break
        if page * rows >= (total or 0):
            break
        page += 1
        time.sleep(0.2)
    # 임베딩 — 새로 받은 이미지만 계산하고 기존 임베딩은 유지
    old_seqs, old_emb = [], None
    if os.path.exists(INDEX_PATH):
        try:
            z = np.load(INDEX_PATH, allow_pickle=False)
            old_seqs, old_emb = [str(x) for x in z["seqs"]], z["emb"].astype(np.float32)
        except Exception:
            old_seqs, old_emb = [], None
    have = set(old_seqs)
    todo = [s for s in meta if s not in have and os.path.exists(os.path.join(IMG_DIR, "%s.jpg" % re.sub(r"[^0-9A-Za-z_-]", "", s)))]
    seqs, embs = list(old_seqs), ([old_emb] if old_emb is not None and len(old_seqs) else [])
    for i in range(0, len(todo), 16):
        chunk = todo[i:i + 16]
        ims = []
        for s in chunk:
            try:
                ims.append(trim_pill(Image.open(os.path.join(IMG_DIR, "%s.jpg" % re.sub(r"[^0-9A-Za-z_-]", "", s))).convert("RGB")))
            except Exception:
                ims.append(Image.new("RGB", (64, 64), (255, 255, 255)))
        v = rec.embed_images(ims)
        if v is None:
            stopped = stopped or "clip_unavailable"
            break
        seqs += chunk
        embs.append(v)
    emb = np.concatenate(embs) if embs else np.zeros((0, 512), dtype=np.float32)
    tmp = INDEX_PATH + ".tmp.npz"
    np.savez(tmp, seqs=np.array(seqs), emb=emb)
    os.replace(tmp, INDEX_PATH)
    tmpm = META_PATH + ".tmp"
    with open(tmpm, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)
    os.replace(tmpm, META_PATH)
    return {"records": len(meta), "new": new, "embedded": len(seqs), "stopped": stopped}


# ───────────────────────── 대조 ─────────────────────────
def _norm(s):
    return re.sub(r"[\s\-·().,/]+", "", str(s or "")).lower()


_PILL_YES = ["a pill", "a tablet", "a capsule", "medicine pills on a table", "a close-up of a pill"]
_PILL_NO = ["a person", "a building", "food on a plate", "a printed document", "an animal", "a landscape",
            "a street", "a computer screen", "a car", "a bottle of drink"]


def pill_probability(im, recognizer=None):
    rec = recognizer
    if rec is None:
        import image_recognizer as rec
    return rec.zero_shot_pair(im, _PILL_YES, _PILL_NO)


def match_pill(im, top_k=5, recognizer=None):
    """사진 → 낱알이미지 유사도 상위 후보 [{seq,name,entp,sim}] (동일 약은 한 번만). 색인이 없으면 []."""
    import numpy as np
    if not available():
        return []
    rec = recognizer
    if rec is None:
        import image_recognizer as rec
    v = rec.embed_images(photo_variants(im))
    if v is None:
        return []
    sims = (_cache["emb"] @ v.T).max(axis=1)         # 변형 중 가장 비슷한 것
    order = np.argsort(-sims)[:max(1, int(top_k))]
    meta = _cache["meta"]
    return [{"seq": _cache["seqs"][i], "name": meta[_cache["seqs"][i]]["name"], "entp": meta[_cache["seqs"][i]]["entp"],
             "sim": float(sims[i])} for i in order if _cache["seqs"][i] in meta]


_NAME_RE = re.compile(r"[가-힣A-Za-z0-9]{2,}(?:\s?\d+(?:\.\d+)?\s?(?:mg|밀리그램|밀리그람|㎎|mL|㎖))?\s?"
                      r"(?:서방정|장용정|필름코팅정|연질캡슐|캡슐|정|시럽|현탁액|점안액|연고|크림|겔|패치|과립|세립|환|산|액|좌제|스프레이)"
                      r"(?![가-힣])")


def names_from_lines(lines, max_n=3):
    """OCR 줄 목록 → 제품명 후보(…정·…캡슐 등으로 끝나는 낱말, 중복 제거)."""
    out, seen = [], set()
    for l in lines or []:
        t = l.get("text", "") if isinstance(l, dict) else str(l)
        for m in _NAME_RE.finditer(t):
            c = m.group(0).strip()
            n = _norm(c)
            if len(n) >= 3 and n not in seen:
                seen.add(n)
                out.append(c)
    return out[:max_n]


def lookup_name(cand):
    """제품명 후보 → 레코드 목록. 로컬 색인에서 먼저, 없으면 API(itemName)로. 후보가 제품명에 실제로 들어 있어야 인정."""
    n = _norm(re.sub(r"\d+(?:\.\d+)?\s?(?:mg|밀리그램|밀리그람|㎎|mL|㎖)", "", cand))
    if len(n) < 3:
        return []
    hits = []
    if _load_index():
        hits = [_cache["meta"][s] for nm, s in _cache["names"] if n in nm][:3]
    if hits:
        return hits
    r = fetch(1, 5, itemName=cand)
    if not r["ok"]:
        return []
    return [rc for rc in (record_from_item(it) for it in r["items"]) if rc["seq"] and n in _norm(rc["name"])][:3]


def _detail_md(rc):
    parts = ["**%s**%s" % (rc["name"], (" · " + rc["entp"]) if rc.get("entp") else "")]
    for short, _, label in FIELDS:
        t = clean_text(rc.get(short, ""))
        if t:
            parts.append("**%s**\n\n%s" % (label, t.replace("\n", "  \n")))
    if rc.get("image"):
        parts.append("[낱알 이미지 보기](%s)" % rc["image"] if re.match(r"https?://", rc["image"]) else "")
    return "\n\n".join(p for p in parts if p)


def identify(im, ocr_lines=None, recognizer=None):
    """사진(PIL) + 읽은 글자 → {'kind','cands','detail'(markdown),'confident'} 또는 None(약과 무관·아무것도 못 찾음).
    ① 글자에서 제품명을 찾으면 그 약 정보(확정에 가까움) ② 알약 사진이면 낱알이미지 유사도 후보(확정 아님)."""
    # ① 글자 → 제품명
    for c in names_from_lines(ocr_lines):
        recs = lookup_name(c)
        if recs:
            return {"kind": "name", "query": c, "cands": [{"seq": r["seq"], "name": r["name"], "entp": r["entp"], "sim": None} for r in recs],
                    "detail": "\n\n---\n\n".join(_detail_md(r) for r in recs[:1]), "confident": True,
                    "others": [r["name"] for r in recs[1:]]}
    # ② 알약 사진 ↔ 낱알이미지
    if not available() or im is None:
        return None
    pp = pill_probability(im, recognizer)
    if pp is None or pp < PILL_GATE:
        return None
    cands = match_pill(im, top_k=5, recognizer=recognizer)
    if not cands:
        return None
    top = cands[0]
    if top["sim"] < MIN_SIM:
        return {"kind": "pill", "cands": cands[:SHOW_N], "detail": "", "confident": False, "pill_prob": pp}
    rc = _cache["meta"][top["seq"]]
    return {"kind": "pill", "cands": cands[:SHOW_N], "detail": _detail_md(rc), "confident": True, "pill_prob": pp}


def format_answer(res, who="", tone=None):
    """identify() 결과 → 채팅 답변 markdown. tone(문장)->문장 은 말투 변환 함수 — **우리가 쓴 안내 문장에만** 적용하고
    API 원문(복약 정보)·면책 문구는 건드리지 않는다(의학 안내문이 변형되면 안 된다)."""
    t = tone or (lambda x: x)
    if not res:
        return ""
    if res["kind"] == "name":
        head = "사진에서 읽은 제품명 ‘%s’로 찾은 의약품 정보입니다." % res["query"]
        tail = ["※ 공공데이터포털 ‘의약품개요정보(e약은요)’ 원문 기준 정보입니다. 복용 전에는 반드시 의사·약사와 상담하세요."]
        if res.get("others"):
            tail.insert(0, "같은 이름이 든 다른 제품: " + " · ".join(res["others"]))
        return "\n\n".join([who + t(head), res["detail"]] + tail)
    lst = "\n".join("%d. %s%s — 낱알 이미지 유사도 %d%%" % (i + 1, c["name"], (" (%s)" % c["entp"]) if c["entp"] else "",
                                                      round(c["sim"] * 100)) for i, c in enumerate(res["cands"]))
    if not res["confident"]:
        return "\n\n".join([who + t("알약 사진으로 보이지만, 낱알 이미지와 충분히 비슷한 약을 찾지 못했습니다. "
                                  "알약을 흰 종이 위에 놓고 밝은 곳에서 가까이 다시 찍어 주세요."),
                            "**가장 비슷했던 약(참고)**\n\n" + lst, DISCLAIMER])
    return "\n\n".join([who + t("촬영한 알약과 가장 비슷한 낱알 이미지는 ‘%s’입니다. 복약 정보를 알려 드립니다." % res["cands"][0]["name"]),
                        "**비슷한 낱알 후보**\n\n" + lst, res["detail"], DISCLAIMER])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="e약은요 낱알이미지 색인")
    ap.add_argument("--build", action="store_true", help="API 를 훑어 낱알이미지 색인을 만들거나 갱신")
    ap.add_argument("--limit", type=int, default=None, help="새로 받을 품목 수 상한(시험용)")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status or not a.build:
        print(json.dumps(status(), ensure_ascii=False))
    if a.build:
        if not api_key():
            sys.exit("DRUG_SERVICE_KEY 가 없습니다(env·%s·modules/.env). 공공데이터포털에서 e약은요 활용 신청 후 넣어 주세요." % KEY_FILE)
        print(json.dumps(build_index(limit=a.limit), ensure_ascii=False))
