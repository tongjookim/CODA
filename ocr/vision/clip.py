"""📷 CODA 이미지 인식(2026-10-05) — 음성 비서의 카메라 사진을 알아보고 검색어로 바꾼다.

라이브러리: sentence-transformers 의 CLIP(오픈 가중치, 서버 CPU에서 실행 — 외부 API 아님).
  - 이미지 인코더 `clip-ViT-B-32`
  - 텍스트 쪽은 같은 CLIP 의 텍스트 인코더로 한국어 낱말마다 붙인 영어 설명을 인코딩한다.
    ⚠️ 다국어 증류 모델(clip-ViT-B-32-multilingual-v1)에 한국어 낱말을 바로 넣었더니 단체 사진 12장 중
    10장을 ‘김치·김밥’으로 읽었다(실측) → 한국어(표시·검색어) ↔ 영어(비교) 쌍 목록으로 바꿨다.
방식: 사진 임베딩과 낱말 설명(프롬프트 4종 평균) 임베딩의 코사인 유사도 → CLIP 온도(×100) 소프트맥스 → 상위 낱말.
  생성(캡션)이 아니라 정해진 낱말 목록에서 고르기만 하므로 없는 것을 지어내지 않는다. 목록 밖의 물체는
  가장 가까운 낱말로 나오고, 확신도가 낮으면 호출측이 ‘잘 모르겠다’고 밝힌다.

coda.py 와 분리된 모듈(Streamlit 미import). 모델은 처음 쓸 때 한 번 로드(약 1GB 메모리), 낱말 임베딩은
목록 해시로 디스크에 캐시한다. 락으로 순차 실행(동시 요청이 CPU를 두 배로 쓰지 않게).
"""
import base64
import hashlib
import io
import os
import threading
import time

import numpy as np

IMAGE_MODEL = os.environ.get("CODA_VISION_IMAGE_MODEL", "clip-ViT-B-32")
TEXT_MODEL = os.environ.get("CODA_VISION_TEXT_MODEL", "")   # 비우면 CLIP 자체 텍스트 인코더(영어 설명)
CACHE_DIR = os.environ.get("CODA_VISION_CACHE", "/home/robots/www/data/swnews_model_data/vision")
MAX_BYTES = 8 * 1024 * 1024        # 받은 사진(디코딩 전) 상한
MIN_SIDE = 48                      # 너무 작은 이미지는 거절
SAVE_SIDE = 1280                   # 기록용 저장본 긴 변 상한
LOGIT_SCALE = 100.0                # CLIP 학습 온도
# 프롬프트 앙상블(CLIP 논문 방식) — 낱말마다 여러 문장을 인코딩해 평균한다.
TEMPLATES = ("a photo of {}.", "a photo of {}, taken in korea.", "a news photo of {}.", "a close-up photo of {}.")

# 한국어 낱말 목록 — 뉴스·생활에서 카메라로 비출 만한 구체적인 대상 위주(추상어는 CLIP이 못 가린다).
#   (분류, [낱말…]). 분류는 결과 설명에만 쓴다. 낱말을 바꾸면 임베딩 캐시가 해시로 자동 갱신된다.
LABEL_GROUPS = [
    ("사람·행사", "사람:a person|아기:a baby|어린이:children|학생:students|노인:elderly people|군중:a crowd of people|"
                 "기자회견:a press conference|회의:a business meeting|강연:a lecture|시위:a street protest|"
                 "결혼식:a wedding|졸업식:a graduation ceremony|축제:a festival|공연:a stage performance|"
                 "콘서트:a concert|오케스트라:an orchestra|셀카:a selfie|단체 사진:a group photo of people posing|"
                 "기념식:an official ceremony|기부 전달식:a donation ceremony with donated goods|"
                 "현수막을 든 사람들:people holding a banner|악수:people shaking hands|투표:people voting|"
                 "자원봉사:volunteers working|경찰관:a police officer|소방관:a firefighter|의사:a doctor|"
                 "간호사:a nurse|군인:a soldier|요리사:a chef|농부:a farmer|건설 노동자:a construction worker|"
                 "한복:people wearing hanbok|아이들의 놀이:children playing"),
    ("스포츠", "야구 경기:a baseball game|야구장:a baseball stadium|축구 경기:a soccer match|축구장:a soccer field|"
              "농구:basketball|배구:volleyball|골프:golf|테니스:tennis|수영장:a swimming pool|마라톤:a marathon|"
              "자전거 타기:cycling|스키:skiing|스케이트:ice skating|태권도:taekwondo|등산:hiking|헬스장:a gym"),
    ("장소·건물", "학교:a school building|교실:a classroom|도서관:a library|병원:a hospital|약국:a pharmacy|"
                 "관공서:a government office building|법원:a courthouse|경찰서:a police station|은행:a bank|"
                 "교회:a church|절:a buddhist temple|궁궐:a korean palace|한옥:a traditional korean house|"
                 "아파트:an apartment complex|주택:a house|빌딩:a skyscraper|사무실:an office|공장:a factory|"
                 "창고:a warehouse|공사 현장:a construction site|전통시장:a traditional market|마트:a supermarket|"
                 "편의점:a convenience store|카페:a cafe|식당:a restaurant|주방:a kitchen|거실:a living room|"
                 "침실:a bedroom|화장실:a bathroom|놀이터:a playground|공원:a park|박물관:a museum|"
                 "미술관:an art gallery|영화관:a movie theater|호텔:a hotel|공항:an airport|기차역:a train station|"
                 "지하철역:a subway station|버스 정류장:a bus stop|주차장:a parking lot|주유소:a gas station|"
                 "항구:a harbor|다리:a bridge|터널:a tunnel|도로:a road|고속도로:a highway|횡단보도:a crosswalk|"
                 "골목길:an alley|광장:a public square|탑:a tower|성벽:a fortress wall|등대:a lighthouse|"
                 "상점가:a shopping street|건물 입구:a building entrance"),
    ("자연·날씨", "산:a mountain|바다:the sea|해변:a beach|강:a river|호수:a lake|폭포:a waterfall|숲:a forest|"
                 "나무:a tree|꽃:flowers|벚꽃:cherry blossoms|단풍:autumn leaves|논:a rice paddy|밭:a farm field|"
                 "섬:an island|하늘:the sky|구름:clouds|일몰:a sunset|밤하늘:the night sky|달:the moon|"
                 "무지개:a rainbow|눈 오는 풍경:snow|비:rain|안개:fog|태풍:a typhoon|홍수:a flood|산불:a wildfire|"
                 "지진 피해:earthquake damage|폭설:heavy snowfall|미세먼지:hazy air pollution"),
    ("동물", "개:a dog|강아지:a puppy|고양이:a cat|새:a bird|비둘기:a pigeon|닭:a chicken|오리:a duck|소:a cow|"
            "돼지:a pig|말:a horse|양:a sheep|염소:a goat|토끼:a rabbit|햄스터:a hamster|물고기:a fish|"
            "거북이:a turtle|곰:a bear|호랑이:a tiger|사자:a lion|코끼리:an elephant|기린:a giraffe|"
            "원숭이:a monkey|판다:a panda|사슴:a deer|여우:a fox|다람쥐:a squirrel|뱀:a snake|개구리:a frog|"
            "나비:a butterfly|벌:a bee|거미:a spider|고래:a whale|돌고래:a dolphin|게:a crab"),
    ("음식", "음식:food on a table|김치:kimchi|김밥:gimbap rolls|비빔밥:bibimbap|떡볶이:tteokbokki|라면:ramen noodles|"
            "국수:noodles|만두:dumplings|불고기:bulgogi|삼겹살:grilled pork belly|치킨:fried chicken|피자:pizza|"
            "햄버거:a hamburger|샌드위치:a sandwich|빵:bread|케이크:a cake|송편:songpyeon rice cakes|떡:rice cakes|"
            "과자:snacks|아이스크림:ice cream|커피:a cup of coffee|찻잔:a cup of tea|우유:milk|맥주:beer|"
            "와인:wine|물병:a water bottle|과일:fruit|사과:apples|배 과일:pears|귤:tangerines|바나나:bananas|"
            "딸기:strawberries|포도:grapes|수박:a watermelon|채소:vegetables|당근:carrots|감자:potatoes|"
            "고구마:sweet potatoes|양파:onions|배추:napa cabbage|고추:chili peppers|버섯:mushrooms|"
            "생선:fish for cooking|계란:eggs|도시락:a lunch box|쌀:bags of rice|명절 선물 세트:holiday gift sets"),
    ("교통", "자동차:a car|택시:a taxi|버스:a bus|트럭:a truck|오토바이:a motorcycle|자전거:a bicycle|"
            "전동 킥보드:an electric scooter|기차:a train|고속열차:a high-speed train|지하철:a subway train|"
            "비행기:an airplane|헬리콥터:a helicopter|선박:a ship|요트:a yacht|구급차:an ambulance|"
            "소방차:a fire truck|경찰차:a police car|트랙터:a tractor|굴착기:an excavator|크레인:a crane|"
            "교통 체증:a traffic jam|교통사고:a car accident|신호등:a traffic light|전기차 충전기:an electric car charger"),
    ("물건", "스마트폰:a smartphone|노트북:a laptop|컴퓨터:a desktop computer|모니터:a computer monitor|"
            "키보드:a keyboard|마우스:a computer mouse|태블릿:a tablet|텔레비전:a television|카메라:a camera|"
            "마이크:a microphone|헤드폰:headphones|스피커:a speaker|손목시계:a wristwatch|시계:a clock|"
            "안경:eyeglasses|가방:a bag|지갑:a wallet|신발:shoes|모자:a hat|옷:clothes|우산:an umbrella|"
            "책:a book|공책:a notebook|신문:a newspaper|잡지:a magazine|문서:a printed document|"
            "영수증:a receipt|명함:a business card|편지:a letter|달력:a calendar|지도:a map|펜:a pen|"
            "가위:scissors|의자:a chair|책상:a desk|소파:a sofa|침대:a bed|냉장고:a refrigerator|"
            "세탁기:a washing machine|에어컨:an air conditioner|선풍기:an electric fan|전등:a lamp|"
            "창문:a window|문:a door|열쇠:a key|지폐:paper money|동전:coins|신용카드:a credit card|"
            "장난감:a toy|인형:a doll|공:a ball|축구공:a soccer ball|야구공:a baseball|기타:a guitar|"
            "피아노:a piano|그림:a painting|포스터:a poster|안내 전단:a printed flyer with korean text|"
            "간판:a shop sign|현수막:a banner|깃발:a flag|태극기:the korean flag|화분:a potted plant|"
            "꽃다발:a bouquet|선물 상자:a gift box|택배 상자:cardboard boxes|쓰레기:trash|쓰레기통:a trash can|"
            "페트병:plastic bottles|마스크:a face mask|약:medicine pills|주사기:a syringe|로봇:a robot|"
            "드론:a drone|태양광 패널:solar panels|배터리:a battery|반도체 칩:a computer chip|칠판:a blackboard|"
            "화이트보드:a whiteboard|스크린 화면:a presentation screen|QR 코드:a QR code|그래프:a chart graph|"
            "표:a data table|게시판:a bulletin board|봉투:envelopes|쇼핑백:shopping bags"),
]

_lock = threading.Lock()
_state = {"img": None, "txt": None, "labels": None, "groups": None, "emb": None, "error": None,
          "loaded_at": None, "load_s": None}


def all_labels():
    """반환: (한국어 낱말 목록, 분류 목록, 영어 설명 목록). 한국어는 표시·검색어, 영어는 CLIP 비교용."""
    labels, groups, en, seen = [], [], [], set()
    for g, spec in LABEL_GROUPS:
        for item in spec.split("|"):
            ko, _, e = item.partition(":")
            ko, e = ko.strip(), e.strip()
            if ko and e and ko not in seen:
                seen.add(ko)
                labels.append(ko)
                groups.append(g)
                en.append(e)
    return labels, groups, en


def _labels_hash(labels):
    h = hashlib.sha1(("\n".join([IMAGE_MODEL, TEXT_MODEL] + list(TEMPLATES) + labels)).encode("utf-8")).hexdigest()
    return h[:16]


def _load():
    """모델·낱말 임베딩을 한 번 로드(락 안에서 호출). 실패하면 error 를 남기고 None."""
    if _state["emb"] is not None or _state["error"]:
        return
    t0 = time.time()
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        try:
            torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        except Exception:
            pass
        img = SentenceTransformer(IMAGE_MODEL, device="cpu")
        txt = SentenceTransformer(TEXT_MODEL, device="cpu") if TEXT_MODEL else img
        labels, groups, en = all_labels()
        cache = os.path.join(CACHE_DIR, "labels_%s.npy" % _labels_hash(labels))
        emb = None
        if os.path.exists(cache):
            try:
                emb = np.load(cache)
                if emb.shape[0] != len(labels):
                    emb = None
            except Exception:
                emb = None
        if emb is None:
            descs = en if not TEXT_MODEL else labels
            parts = [txt.encode([t.format(d) for d in descs], convert_to_numpy=True,
                                normalize_embeddings=True, batch_size=64) for t in TEMPLATES]
            emb = np.mean(parts, axis=0)
            emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
            try:
                os.makedirs(CACHE_DIR, exist_ok=True)
                tmp = cache + ".tmp.npy"
                np.save(tmp, emb)
                os.replace(tmp, cache)
            except Exception:
                pass
        _state.update(img=img, txt=txt, labels=labels, groups=groups, emb=emb,
                      loaded_at=time.time(), load_s=round(time.time() - t0, 1))
    except Exception as e:  # 패키지·모델 파일 문제 — 앱은 계속 동작, 호출측이 안내
        _state["error"] = "%s: %s" % (type(e).__name__, e)


def warmup_async():
    """백그라운드에서 미리 로드(첫 사진 응답을 빠르게)."""
    def _w():
        with _lock:
            _load()
    threading.Thread(target=_w, name="coda-vision-warmup", daemon=True).start()


def status():
    return {"loaded": _state["emb"] is not None, "error": _state["error"],
            "labels": len(all_labels()[0]), "load_s": _state["load_s"],
            "image_model": IMAGE_MODEL, "text_model": TEXT_MODEL or IMAGE_MODEL}


def decode_image(data):
    """data URL·base64 문자열·bytes → (PIL RGB 이미지, None) 또는 (None, 사유).
    EXIF 회전을 바로잡고, 손상·너무 작음·너무 큼을 거른다."""
    try:
        from PIL import Image, ImageOps
    except Exception:
        return None, "이미지 라이브러리(Pillow)가 없습니다."
    raw = data
    if isinstance(data, str):
        s = data.strip()
        if s.startswith("data:"):
            s = s.split(",", 1)[1] if "," in s else ""
        if len(s) > MAX_BYTES * 4 // 3 + 16:
            return None, "사진이 너무 큽니다(최대 8MB)."
        try:
            raw = base64.b64decode(s, validate=False)
        except Exception:
            return None, "사진 데이터를 읽지 못했습니다."
    if not raw:
        return None, "사진 데이터가 비어 있습니다."
    if len(raw) > MAX_BYTES:
        return None, "사진이 너무 큽니다(최대 8MB)."
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            probe.verify()
        im = Image.open(io.BytesIO(raw))
        im = ImageOps.exif_transpose(im)
        if im.width * im.height > 40_000_000:
            return None, "사진 해상도가 너무 큽니다."
        im = im.convert("RGB")
    except Exception:
        return None, "이미지 파일이 아니거나 손상되었습니다."
    if min(im.size) < MIN_SIDE:
        return None, "사진이 너무 작습니다."
    return im, None


def save_image(im, out_dir):
    """기록용 JPEG 저장(긴 변 SAVE_SIDE 이하). 반환: (이미지 id, 경로). id = 내용 해시 앞 16자."""
    im2 = im.copy()
    im2.thumbnail((SAVE_SIDE, SAVE_SIDE))
    buf = io.BytesIO()
    im2.save(buf, format="JPEG", quality=85, optimize=True)
    b = buf.getvalue()
    iid = hashlib.sha1(b).hexdigest()[:16]
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, iid + ".jpg")
    if not os.path.exists(path):
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(b)
        os.replace(tmp, path)
    return iid, path


def image_path(iid, out_dir):
    """저장된 사진 경로(id 형식이 맞고 파일이 있을 때만)."""
    iid = str(iid or "")
    if len(iid) != 16 or any(c not in "0123456789abcdef" for c in iid):
        return None
    p = os.path.join(out_dir, iid + ".jpg")
    return p if os.path.exists(p) else None


def recognize(im, top_k=5):
    """사진 → {'ok', 'labels':[{'label','group','prob','sim'}…], 'elapsed', 'error'}.
    prob = 낱말 목록 전체에 대한 소프트맥스 확률(합 1), sim = 코사인 유사도."""
    t0 = time.time()
    with _lock:
        _load()
        if _state["emb"] is None:
            return {"ok": False, "labels": [], "error": _state["error"] or "모델을 불러오지 못했습니다."}
        try:
            v = _state["img"].encode([im], convert_to_numpy=True, normalize_embeddings=True)[0]
        except Exception as e:
            return {"ok": False, "labels": [], "error": "인식 실패: %s" % e}
    sims = _state["emb"] @ v.astype(np.float32)
    z = sims * LOGIT_SCALE
    z = z - z.max()
    p = np.exp(z)
    p = p / p.sum()
    order = np.argsort(-p)[:max(1, int(top_k))]
    labels = [{"label": _state["labels"][i], "group": _state["groups"][i],
               "prob": float(p[i]), "sim": float(sims[i])} for i in order]
    return {"ok": True, "labels": labels, "elapsed": round(time.time() - t0, 2), "error": None}


def embed_images(ims):
    """PIL 이미지 목록 → 정규화된 CLIP 이미지 임베딩(float32, N×D). 모델을 못 불러오면 None.
    낱알 이미지 대조(drug_info)가 같은 모델을 재사용한다(추가 메모리 없음)."""
    if not ims:
        return np.zeros((0, 512), dtype=np.float32)
    with _lock:
        _load()
        if _state["emb"] is None:
            return None
        try:
            v = _state["img"].encode(list(ims), convert_to_numpy=True, normalize_embeddings=True, batch_size=16)
        except Exception:
            return None
    return v.astype(np.float32)


def zero_shot_pair(im, positive, negative):
    """사진이 ‘positive 설명’ 쪽인지 ‘negative 설명’ 쪽인지 소프트맥스 확률로(영어 설명 목록). 실패하면 None."""
    with _lock:
        _load()
        if _state["emb"] is None:
            return None
        try:
            t = _state["txt"].encode(["a photo of %s." % d for d in (list(positive) + list(negative))],
                                     convert_to_numpy=True, normalize_embeddings=True)
            v = _state["img"].encode([im], convert_to_numpy=True, normalize_embeddings=True)[0]
        except Exception:
            return None
    z = (t @ v) * LOGIT_SCALE
    z = np.exp(z - z.max())
    z = z / z.sum()
    return float(z[:len(positive)].sum())


def build_query(labels, min_prob=0.2, extra_prob=0.1, max_terms=2):
    """인식 결과 → 검색어. 1위는 늘 쓰고, 2위부터는 확률이 extra_prob 이상이고 1위의 1/4 이상일 때만
    덧붙인다(‘기부 전달식 쌀’처럼). 1위가 min_prob 미만이면 확신 없음(confident=False) — 무작위 잡음
    사진이 ‘텔레비전 9%’로 나와 검색까지 가던 것(실측)을 막는다. 실제 뉴스 사진의 1위는 0.25~0.98이었다."""
    if not labels:
        return "", False
    top = labels[0]
    terms = [top["label"]]
    for x in labels[1:]:
        if len(terms) >= max_terms:
            break
        if x["prob"] >= extra_prob and x["prob"] >= top["prob"] / 4 and x["label"] not in terms[0]:
            terms.append(x["label"])
    return " ".join(terms), top["prob"] >= min_prob
