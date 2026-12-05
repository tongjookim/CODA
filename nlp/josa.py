"""
josa_corrector.py — CODA 조사/어미 교정 모듈 (Sliding Window Masking · MLM)

설계 의도(소형 LM 파이프라인 전략):
  거대한 기사를 '창작'하지 않는다. 사용자가 준 문장의 **문장 구조와 팩트(명사/동사/부사 등
  내용어)는 그대로 고정(Freeze)**하고, **명사 뒤 조사(은/는/이/가/을/를/의/에…)와 종결어미만**
  '기사체 정답 확률'로 교체한다. 즉 빈칸(<MASK>) 채우기(MLM) 문제로 역할을 축소한다.

기존 CODA 생성 모델(swnews_model.keras, 단어 단위 Keras Tokenizer)과는 **완전히 분리**된다:
  - 별도 형태소(Okt) 토크나이저(josa_vocab.pickle)
  - 별도 모델 자산(josa_corrector.keras)
  - 기존 자산/엔진은 일절 건드리지 않음.

3단계 파이프라인:
  1) 마스킹 자동화: Okt 형태소 분석 → Josa/Eomi 태그 토큰만 확률적으로 <MASK> 치환.
  2) MLM 학습: Embedding→BiLSTM→Attention→TimeDistributed(Dense) (Many-to-Many).
     입력 X = 구멍 뚫린 형태소 시퀀스, 타깃 y = 원본 형태소 시퀀스. 마스크 위치 손실에 가중.
  3) 길이 잠금 추론: 어절 단위로 분해 → 띄어쓰기/내용어는 보존, 조사·어미 자리만 모델이 고른
     '조사/어미 vocab subset' 최빈 토큰으로 교체 → 토큰 수 고정(루프/길이 드리프트 원천 차단).

사용(학습은 동기·장시간 → 사용자가 직접 트리거):
  PY=/home/robots/www/modules/venv/bin/python
  $PY chatbot/josa_corrector.py --train --epochs 30
  $PY chatbot/josa_corrector.py --test "정부는 오늘 새 정책가 발표했다"

⚠️ TensorFlow/Okt는 무거우므로 '학습 진행 중'에는 실행하지 말 것(CPU/메모리 경합).
"""

import os
import re
import json
import pickle
import random
import argparse

# 무거운 의존성(TF/Okt)은 필요 시점에만 지연 import 한다.
SAVE_DIR = "/home/robots/www/data/swnews_model_data"
CORPUS_PATH = os.path.join(SAVE_DIR, "sbert_corpus.pickle")     # 학습 문장 소스(기존 자산 재사용·읽기 전용)
JOSA_MODEL_PATH = os.path.join(SAVE_DIR, "josa_corrector.keras")
JOSA_VOCAB_PATH = os.path.join(SAVE_DIR, "josa_vocab.pickle")
JOSA_META_PATH = os.path.join(SAVE_DIR, "josa_meta.json")
JOSA_PAIRS_PATH = os.path.join(SAVE_DIR, "josa_pairs.npz")      # 전처리 산출물(2단계 분리용)

# 마스킹 대상 형태소 태그: 조사(Josa) + 어미(Eomi). (선택적으로 PreEomi/Suffix까지 확장 가능)
MASKABLE_TAGS = {"Josa", "Eomi"}

# ── 받침 스냅 후처리 ─────────────────────────────────────────────────────────
#   받침에 따른 조사 변이(은/는, 이/가, 을/를, 과/와)는 통계가 아니라 '음운 규칙'이다.
#   모델은 조사의 '기능(주격/목적격/주제…)'만 고르게 하고, 받침 변이는 여기서 결정적으로 교정한다.
#   각 family 문자열 = (받침 있을 때, 받침 없을 때).
_JOSA_FAMILY = {
    "은": "은는", "는": "은는",
    "이": "이가", "가": "이가",
    "을": "을를", "를": "을를",
    "과": "과와", "와": "과와",
}


def _has_batchim(ch):
    """한글 음절의 받침 유무. 비한글이면 None(판단 불가)."""
    if not ch:
        return None
    o = ord(ch[-1])
    if 0xAC00 <= o <= 0xD7A3:
        return (o - 0xAC00) % 28 > 0
    return None


def snap_josa(prev_word, particle):
    """모델이 고른 particle을 앞 단어(prev_word) 받침에 맞는 변이로 스냅.
    받침 변이가 없는 조사(의/에/도/에서/까지…)·비한글 선행어는 그대로 둔다."""
    fam = _JOSA_FAMILY.get(particle)
    if not fam:
        return particle
    b = _has_batchim(prev_word)
    if b is None:
        return particle
    return fam[0] if b else fam[1]


# ── 보수적 정규식 폴백 (Okt가 명사+틀린조사를 한 토큰으로 합친 경우) ─────────────
#   Okt는 '책를'(오류)과 '사과'(실제 명사)를 똑같이 단일 Noun으로 처리해 사전 구분이 불가능하다.
#   → '받침 뒤에 오면 거의 100% 틀린 조사인' 무받침형(를/는/와)만 받침형(을/은/과)으로 교정한다.
#   (가/이/을/은/과/와 받침형은 국가·높이·마을·라면은·사과 등 실제 명사가 많아 제외 → 오교정 0)
_MERGED_SAFE_TAIL = {"를": "을", "는": "은", "와": "과"}


def _regex_snap_merged(word):
    """Okt 미분리 단일 명사 토큰의 끝이 '받침+무받침형조사'면 받침형으로 교정(보수적)."""
    if len(word) < 2:
        return word
    repl = _MERGED_SAFE_TAIL.get(word[-1])
    if not repl:
        return word
    if _has_batchim(word[-2]):     # 앞 글자에 받침 → 무받침형 조사는 오용 → 받침형으로
        return word[:-1] + repl
    return word

# 특수 토큰 (고정 인덱스)
PAD, MASK, UNK = 0, 1, 2
SPECIALS = {"<PAD>": PAD, "<MASK>": MASK, "<UNK>": UNK}

DEFAULT_MAX_LEN = 60       # 형태소 시퀀스 최대 길이(문장)
DEFAULT_MASK_PROB = 0.85   # 마스킹 대상 토큰을 실제로 가릴 확률
DEFAULT_VOCAB_CAP = 30000  # 형태소 vocab 상한(빈도순). 내용어는 문맥용이라 UNK 허용.

_HANGUL = re.compile(r"[가-힣]")

# ----------------------------------------------------------------------------
# Okt (지연 로드 · 1회 재사용)
# ----------------------------------------------------------------------------
_OKT = None


def _okt():
    global _OKT
    if _OKT is None:
        from coda_engine.nlp.morph import Okt   # Kiwi 어댑터(KoNLPy 대체)
        _OKT = Okt()
    return _OKT


def analyze_eojeols(sentence):
    """문장을 '어절(띄어쓰기) 단위'로 나눈 뒤 각 어절을 형태소 분해.

    반환: [[(morph, tag), ...], ...]  (어절별 형태소 리스트)
    norm/stem=False 로 표면형을 보존해야 재구성 시 원문 구조가 유지된다.
    """
    okt = _okt()
    eojeols = []
    for word in str(sentence).split():
        try:
            pos = okt.pos(word, norm=False, stem=False)
        except Exception:
            pos = [(word, "Unknown")]
        if pos:
            eojeols.append(pos)
    return eojeols


def flatten(eojeols):
    """어절별 형태소 → 평탄화된 (morph, tag) 시퀀스."""
    return [mt for eoj in eojeols for mt in eoj]


# ----------------------------------------------------------------------------
# Vocab (형태소 단위)
# ----------------------------------------------------------------------------
def analyze_all(sentences):
    """문장 리스트 → [평탄화된 (morph,tag) 리스트, ...]. Okt를 문장당 1회만 호출(JVM 노출 최소화)."""
    return [flatten(analyze_eojeols(s)) for s in sentences]


def build_vocab(analyzed, cap=DEFAULT_VOCAB_CAP):
    """분석 결과(analyzed)에서 형태소 vocab + 조사/어미 토큰 id 집합을 만든다."""
    from collections import Counter
    freq = Counter()
    particle_surfaces = set()
    for morphs in analyzed:
        for morph, tag in morphs:
            freq[morph] += 1
            if tag in MASKABLE_TAGS:
                particle_surfaces.add(morph)

    word2id = dict(SPECIALS)
    for morph, _ in freq.most_common(cap):
        if morph not in word2id:
            word2id[morph] = len(word2id)

    # 조사/어미로 '등장한 적 있는' 표면형의 id 집합 (추론 시 출력 제한용)
    particle_ids = sorted({word2id[m] for m in particle_surfaces if m in word2id})
    id2word = {i: w for w, i in word2id.items()}
    return word2id, id2word, particle_ids


# ----------------------------------------------------------------------------
# 1) 마스킹 자동화 → 학습 페어 생성
# ----------------------------------------------------------------------------
def make_pairs(analyzed, word2id, max_len=DEFAULT_MAX_LEN, mask_prob=DEFAULT_MASK_PROB):
    """(X 마스킹 입력, y 원본 타깃, sample_weight) 시퀀스를 만든다(analyzed 입력).

    - y: 형태소 원본 id (PAD=0)
    - X: y 와 동일하되, Josa/Eomi 위치를 확률적으로 <MASK>(=1)로 치환
    - sample_weight: 마스크 위치=1.0, 그 외 내용어=0.2, PAD=0.0
      → 손실을 '조사/어미 복원'에 집중시키고 내용어는 약하게 항등 학습.
    """
    import numpy as np
    X, Y, W = [], [], []
    for morphs in analyzed:
        if not morphs:
            continue
        ids, weights, masked = [], [], []
        for morph, tag in morphs[:max_len]:
            tid = word2id.get(morph, UNK)
            ids.append(tid)
            if tag in MASKABLE_TAGS:
                masked.append(random.random() < mask_prob)
                weights.append(1.0)
            else:
                masked.append(False)
                weights.append(0.2)
        if not any(masked):
            continue  # 가릴 조사/어미가 없으면 학습 가치 없음
        x = [MASK if m else t for t, m in zip(ids, masked)]
        # post-padding
        pad = max_len - len(ids)
        X.append(x + [PAD] * pad)
        Y.append(ids + [PAD] * pad)
        W.append(weights + [0.0] * pad)
    return np.array(X), np.array(Y), np.array(W, dtype="float32")


# ----------------------------------------------------------------------------
# 2) 모델 (Embedding → BiLSTM → Attention → TimeDistributed Dense)
# ----------------------------------------------------------------------------
def build_model(vocab_size, max_len):
    from tensorflow.keras.layers import (Input, Embedding, LSTM, Dense, Dropout,
                                         Attention, Bidirectional, TimeDistributed)
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    inputs = Input(shape=(max_len,))
    emb = Embedding(input_dim=vocab_size, output_dim=128, mask_zero=True)(inputs)
    # '앞뒤 문맥'을 모두 보고 빈칸을 채워야 하므로 양방향 LSTM (MLM).
    lstm = Bidirectional(LSTM(256, return_sequences=True))(emb)
    attn = Attention()([lstm, lstm])
    drop = Dropout(0.2)(attn)
    td = TimeDistributed(Dense(128, activation="relu"))(drop)
    outputs = TimeDistributed(Dense(vocab_size, activation="softmax"))(td)

    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(1e-3),
                  loss="sparse_categorical_crossentropy",
                  weighted_metrics=["accuracy"])
    return model


def load_corpus_sentences(limit=None):
    """기존 RAG 코퍼스(sbert_corpus.pickle)에서 학습 문장을 읽는다(읽기 전용)."""
    with open(CORPUS_PATH, "rb") as f:
        corpus = pickle.load(f)
    out = []
    for s in corpus:
        s = re.sub(r"\s+0\s*$", "", str(s)).strip()  # 일부 문장 끝의 ' 0' 라벨 제거
        if _HANGUL.search(s) and len(s.split()) >= 2:
            out.append(s)
    if limit:
        out = out[:limit]
    return out


# ⚠️ konlpy(JVM/jpype)와 TF를 한 프로세스에서 장시간 공존시키면 jpype SIGSEGV 크래시가 발생함
#    (2026-06-27 사고). 따라서 학습은 '2단계 분리'한다:
#      Phase 1 (preprocess): Okt로 vocab+마스킹 페어 생성 → 디스크 저장 후 프로세스 종료(JVM 정리)
#      Phase 2 (train_from_pairs): konlpy를 import하지 않고 저장된 페어만 로드해 TF 학습
#    → 학습 진행 중에는 JVM이 메모리에 없어 충돌 자체가 불가능.

def preprocess(sentences=None, max_len=DEFAULT_MAX_LEN,
               mask_prob=DEFAULT_MASK_PROB, vocab_cap=DEFAULT_VOCAB_CAP):
    """[Phase 1] Okt 전처리 → vocab + 마스킹 페어를 디스크에 저장(이후 프로세스 종료로 JVM 정리)."""
    import numpy as np
    if sentences is None:
        sentences = load_corpus_sentences()
    print(f"[josa][1/2 전처리] 문장 {len(sentences)} — Okt 형태소 분석(1회)…", flush=True)
    analyzed = analyze_all(sentences)
    word2id, _id2word, particle_ids = build_vocab(analyzed, cap=vocab_cap)
    print(f"[josa] vocab={len(word2id)}, 조사/어미 토큰={len(particle_ids)}", flush=True)
    X, Y, W = make_pairs(analyzed, word2id, max_len=max_len, mask_prob=mask_prob)
    print(f"[josa] 마스킹 페어 X={X.shape}", flush=True)
    if len(X) == 0:
        raise RuntimeError("학습 샘플이 비었습니다(조사/어미 미검출).")
    np.savez_compressed(JOSA_PAIRS_PATH, X=X, Y=Y, W=W)
    with open(JOSA_VOCAB_PATH, "wb") as f:
        pickle.dump({"word2id": word2id, "particle_ids": particle_ids,
                     "max_len": max_len}, f)
    print(f"[josa] 전처리 저장 완료 → {JOSA_PAIRS_PATH}, {JOSA_VOCAB_PATH}", flush=True)
    print("[josa] 이 프로세스를 종료하면 JVM이 정리됩니다. 이어서 --fit 으로 학습하세요.", flush=True)


def train_from_pairs(epochs=30, batch_size=64):
    """[Phase 2] 저장된 페어만 로드해 TF 학습 → josa_corrector.keras 저장.

    ⚠️ 이 함수/프로세스는 konlpy를 절대 import하지 않는다(JVM 미로드 → jpype 충돌 불가).
    """
    import numpy as np
    if not (os.path.exists(JOSA_PAIRS_PATH) and os.path.exists(JOSA_VOCAB_PATH)):
        raise RuntimeError("전처리 산출물이 없습니다. 먼저 preprocess(--preprocess)를 실행하세요.")
    data = np.load(JOSA_PAIRS_PATH)
    X, Y, W = data["X"], data["Y"], data["W"]
    with open(JOSA_VOCAB_PATH, "rb") as f:
        v = pickle.load(f)
    word2id, max_len = v["word2id"], v["max_len"]
    print(f"[josa][2/2 학습] X={X.shape}, vocab={len(word2id)} (konlpy 미로드)", flush=True)

    model = build_model(len(word2id), max_len)
    model.summary(print_fn=lambda x: print("[josa] " + x))
    model.fit(X, Y, sample_weight=W, epochs=epochs, batch_size=batch_size, verbose=2)
    model.save(JOSA_MODEL_PATH)

    with open(JOSA_META_PATH, "w", encoding="utf-8") as f:
        json.dump({"vocab": len(word2id), "particles": len(v["particle_ids"]),
                   "max_len": max_len, "epochs": epochs, "samples": int(len(X))},
                  f, ensure_ascii=False)
    print(f"[josa] 저장 완료 → {JOSA_MODEL_PATH}", flush=True)


def train(sentences=None, epochs=30, max_len=DEFAULT_MAX_LEN,
          mask_prob=DEFAULT_MASK_PROB, vocab_cap=DEFAULT_VOCAB_CAP, batch_size=64):
    """[레거시·단일 프로세스] preprocess + train_from_pairs 를 한 번에 수행.
    ⚠️ konlpy(JVM)와 TF가 공존하므로 jpype 크래시 위험 → 운영에서는 --preprocess/--fit 분리 권장."""
    preprocess(sentences=sentences, max_len=max_len, mask_prob=mask_prob, vocab_cap=vocab_cap)
    train_from_pairs(epochs=epochs, batch_size=batch_size)


# ----------------------------------------------------------------------------
# 3) 추론 (길이 잠금 · 구조 보존)
# ----------------------------------------------------------------------------
_INFER = {"model": None, "word2id": None, "particle_ids": None, "max_len": None}


def _load_infer():
    """모델/vocab 1회 로드. 자산 없으면 None 반환(호출측 graceful 폴백)."""
    if _INFER["model"] is not None:
        return _INFER
    if not (os.path.exists(JOSA_MODEL_PATH) and os.path.exists(JOSA_VOCAB_PATH)):
        return None
    from tensorflow.keras.models import load_model
    with open(JOSA_VOCAB_PATH, "rb") as f:
        v = pickle.load(f)
    _INFER["model"] = load_model(JOSA_MODEL_PATH)
    _INFER["word2id"] = v["word2id"]
    _INFER["particle_ids"] = v["particle_ids"]
    _INFER["max_len"] = v["max_len"]
    return _INFER


def correct(sentence, use_model=False):
    """문장의 조사를 교정. 구조/내용어/띄어쓰기·토큰 수 보존.

    기본(use_model=False): **결정적 받침 스냅만** 적용 — 어절 끝 짝조사(은/는·이/가·을/를·과/와)를
      앞 본체의 받침에 맞게 교정. 음운 규칙이라 100% 신뢰 가능하며, 올바른 조사를 망치지 않는다.
      (학습된 MLM은 Okt가 '틀린 조사'를 Josa로 못 잡아 못 고치고, 반대로 '맞는 조사'는
       재예측하며 오히려 망가뜨리는 것이 확인되어 기본 경로에서 제외함.)
    use_model=True: 학습된 MLM으로 조사 '기능'까지 재예측(실험적·과교정 위험).
    """
    eojeols = analyze_eojeols(sentence)
    if not eojeols:
        return sentence
    if use_model:
        return _correct_with_model(sentence)
    out = []
    for eoj in eojeols:
        parts = [m for m, _t in eoj]
        # 어절 끝 형태소가 짝조사이고 앞에 본체가 있으면 받침 규칙으로 스냅(태그 Josa/Noun 한정)
        if len(parts) >= 2 and parts[-1] in _JOSA_FAMILY and eoj[-1][1] in ("Josa", "Noun"):
            parts[-1] = snap_josa("".join(parts[:-1]), parts[-1])
        # 보수적 정규식 폴백: Okt가 명사+틀린조사를 한 토큰(Noun)으로 합친 경우만, 그리고
        #   '받침+무받침형(를/는/와)' 오용이 확실한 경우에만 받침형으로 교정(동사/형용사는 제외).
        elif len(parts) == 1 and eoj[0][1] == "Noun":
            parts[0] = _regex_snap_merged(parts[0])
        out.append("".join(parts))
    return " ".join(out)


def _correct_with_model(sentence):
    """[실험적] 학습된 MLM으로 조사/어미를 재예측 + 받침 스냅. 모델 자산 없으면 입력 그대로."""
    st = _load_infer()
    if st is None:
        return sentence

    import numpy as np
    word2id, particle_ids, max_len = st["word2id"], st["particle_ids"], st["max_len"]
    particle_set = set(particle_ids)

    eojeols = analyze_eojeols(sentence)
    flat = flatten(eojeols)
    if not flat:
        return sentence

    # 입력 시퀀스 구성: Josa/Eomi 위치는 <MASK>
    ids, is_mask = [], []
    for morph, tag in flat[:max_len]:
        ids.append(word2id.get(morph, UNK))
        is_mask.append(tag in MASKABLE_TAGS)
    n = len(ids)
    x = np.array([ids + [PAD] * (max_len - n)])
    x_masked = x.copy()
    for i in range(n):
        if is_mask[i]:
            x_masked[0, i] = MASK

    preds = st["model"].predict(x_masked, verbose=0)[0]  # (max_len, vocab)

    # 마스크 위치만 '조사/어미 vocab subset'에서 최빈 토큰 선택 → 표면형으로 매핑
    id2word = {i: w for w, i in word2id.items()}
    new_surface = [None] * n
    for i in range(n):
        if is_mask[i] and particle_set:
            prob = preds[i]
            best_id = max(particle_ids, key=lambda j: prob[j])
            pred = id2word.get(best_id, flat[i][0])
            # 받침 스냅: 모델이 고른 조사를 앞 단어 받침에 맞는 변이로 결정적 교정
            #   (을↔를·이↔가·은↔는·과↔와). 앞 단어는 원본 표면형 기준.
            prev = flat[i - 1][0] if i > 0 else ""
            new_surface[i] = snap_josa(prev, pred)
        else:
            new_surface[i] = flat[i][0]  # 내용어/마스크 외: 원본 표면형 그대로(Freeze)

    # 길이 초과분(잘린 부분)은 원본 표면형 유지
    for i in range(n, len(flat)):
        new_surface.append(flat[i][0])

    # 어절 경계(띄어쓰기) 보존하며 재구성
    out_words, k = [], 0
    for eoj in eojeols:
        parts = []
        for _ in eoj:
            parts.append(new_surface[k]); k += 1
        # 받침 스냅(결정적·Okt 미스태깅 보완): 어절 끝 형태소가 짝조사(은/는·이/가·을/를·과/와)이고
        #   앞에 본체가 있으면, Okt가 Josa로 못 잡아 마스킹 못 한 '틀린 조사'까지 받침 규칙으로 교정.
        #   (어미/동사 끝은 제외 위해 마지막 형태소 태그가 Josa/Noun일 때만)
        if len(parts) >= 2 and parts[-1] in _JOSA_FAMILY and eoj[-1][1] in ("Josa", "Noun"):
            parts[-1] = snap_josa("".join(parts[:-1]), parts[-1])
        out_words.append("".join(parts))
    return " ".join(out_words)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def _main():
    ap = argparse.ArgumentParser(description="CODA 조사/어미 교정 모듈 (2단계 분리 학습)")
    ap.add_argument("--preprocess", action="store_true",
                    help="[Phase 1] Okt 전처리 → 페어 저장(끝나면 종료, JVM 정리)")
    ap.add_argument("--fit", action="store_true",
                    help="[Phase 2] 저장된 페어로 TF 학습(konlpy 미로드)")
    ap.add_argument("--train", action="store_true",
                    help="[레거시] 전처리+학습 단일 프로세스(jpype 크래시 위험, 비권장)")
    ap.add_argument("--test", type=str, default=None, help="문장 1개 교정 테스트")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--mask-prob", type=float, default=DEFAULT_MASK_PROB)
    ap.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN)
    ap.add_argument("--limit", type=int, default=None, help="학습 문장 수 제한(빠른 검증용)")
    ap.add_argument("--mask-demo", type=str, default=None, help="마스킹 결과만 출력(TF 불필요)")
    args = ap.parse_args()

    if args.mask_demo:
        eoj = analyze_eojeols(args.mask_demo)
        flat = flatten(eoj)
        masked = ["<MASK>" if t in MASKABLE_TAGS else m for m, t in flat]
        print("형태소:", flat)
        print("마스킹:", " ".join(masked))
        return
    if args.preprocess:
        preprocess(sentences=load_corpus_sentences(limit=args.limit),
                   max_len=args.max_len, mask_prob=args.mask_prob)
        return
    if args.fit:
        train_from_pairs(epochs=args.epochs)
        return
    if args.train:
        train(sentences=load_corpus_sentences(limit=args.limit),
              epochs=args.epochs, max_len=args.max_len, mask_prob=args.mask_prob)
        return
    if args.test is not None:
        print("입력:", args.test)
        print("교정:", correct(args.test))
        return
    ap.print_help()


if __name__ == "__main__":
    _main()
