#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CODA / MARCH 데이터 인입(ingest) 파이프라인 — 1단계
====================================================
자체 서비스/앱이 학습 데이터를 '밀어넣는'(외부→내부) 경로의 저장·반영 엔진.

■ 설계 원칙 (이 코드베이스의 사고 이력이 강제한 규칙)
  - 인입(경량)과 학습(무거움)을 절대 한 요청에서 같이 하지 않는다.
    · 인입 = 정제된 문장을 '스테이징(JSONL)'에 append. CPU 경합 0, 학습 없음.
    · 반영(flush) = 신규 문장만 SBERT 인코딩해 코퍼스/임베딩에 append.
      → RAG(검색증강)·기사 재구성이 재학습·pm2 재시작 없이 즉시 활용.
      (CLAUDE.md 결론: CODA 품질의 실제 레버는 LM 재학습이 아니라 RAG 코퍼스/임베딩)
  - 무거운 LM model.fit(3단계)은 이 모듈이 절대 호출하지 않는다(pm2 밖 독립 배치).

■ 의존성
  - 표준 라이브러리 + numpy 만 사용(새 브로커/큐 미설치 → torch/TF 고정 무영향).
  - 문장 정제 헬퍼(clean_gutenberg_html 등)는 coda.py 소유이므로 '의존성 주입'으로 받는다
    (이 모듈은 coda.py를 import하지 않는다 → Streamlit 실행 회피, 단위 테스트 가능).

■ 자산(모두 data/swnews_model_data/ 아래)
  - ingest_queue.jsonl : 스테이징(정제 완료·미임베딩 문장)
  - ingest_meta.json   : 마지막 flush/march 인입 시각 등 운영 메타
  - sbert_corpus.pickle / sbert_embeddings.pickle : flush가 append 대상(순서 정합 유지)
"""
import os
import io
import csv
import json
import glob
import time
import pickle
import hashlib
import tempfile
from datetime import datetime

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 공통 유틸
# ─────────────────────────────────────────────────────────────────────────────
def _now_iso():
    """서버 TZ(Asia/Seoul, KST) 기준 ISO 문자열."""
    return datetime.now().isoformat(timespec="seconds")


def sent_hash(text):
    """문장 dedup용 짧은 해시(공백 정규화 후)."""
    norm = " ".join(str(text).split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def _atomic_write(path, data_bytes):
    """부분 쓰기 방지: 임시파일에 쓴 뒤 os.replace로 원자적 교체."""
    d = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".ingest_tmp_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data_bytes)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


# ─────────────────────────────────────────────────────────────────────────────
# 운영 메타 (ingest_meta.json)
# ─────────────────────────────────────────────────────────────────────────────
def load_meta(meta_path):
    if os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_meta(meta_path, meta):
    _atomic_write(meta_path, json.dumps(meta, ensure_ascii=False, indent=2).encode("utf-8"))


def _update_meta(meta_path, **fields):
    meta = load_meta(meta_path)
    meta.update(fields)
    _save_meta(meta_path, meta)
    return meta


# ─────────────────────────────────────────────────────────────────────────────
# 스테이징 (ingest_queue.jsonl)
#   각 줄: {"h": <hash>, "text": <정제문장>, "source": <str>, "staged_at": <iso>}
# ─────────────────────────────────────────────────────────────────────────────
def load_staged(staging_path):
    """스테이징에 쌓인 항목 목록(list[dict])."""
    if not os.path.exists(staging_path):
        return []
    items = []
    with open(staging_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except Exception:
                continue  # 손상 줄은 조용히 건너뜀
    return items


def _staged_hashes(staging_path):
    return {it.get("h") for it in load_staged(staging_path)}


def append_staged(staging_path, sentences, source="api"):
    """정제 완료된 문장 리스트를 스테이징에 append.
    스테이징 '내부' 중복만 여기서 dedup(코퍼스 기존 중복은 flush 시점에 재확인).
    반환: (추가된 수, 스테이징 내 중복으로 스킵된 수)."""
    existing = _staged_hashes(staging_path)
    added = 0
    skipped = 0
    ts = _now_iso()
    buf = io.StringIO()
    for s in sentences:
        s = (s or "").strip()
        if not s:
            skipped += 1
            continue
        h = sent_hash(s)
        if h in existing:
            skipped += 1
            continue
        existing.add(h)
        buf.write(json.dumps({"h": h, "text": s, "source": source, "staged_at": ts},
                             ensure_ascii=False) + "\n")
        added += 1
    if added:
        # append 모드(원자성보다 이어쓰기 성격이 맞음). 파일이 없으면 생성.
        with open(staging_path, "a", encoding="utf-8") as f:
            f.write(buf.getvalue())
    return added, skipped


def _rewrite_staged(staging_path, items):
    """스테이징을 items로 통째 재작성(flush 후 잔여분 반영). 원자적."""
    if not items:
        # 비었으면 파일 제거(존재 시)
        if os.path.exists(staging_path):
            os.remove(staging_path)
        return
    body = "".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items)
    _atomic_write(staging_path, body.encode("utf-8"))


# ─────────────────────────────────────────────────────────────────────────────
# CODA flush: 스테이징 → 코퍼스/임베딩 append (신규분만 인코딩)
# ─────────────────────────────────────────────────────────────────────────────
def flush_coda(tf_model, staging_path, corpus_path, embeddings_path, meta_path=None):
    """스테이징 문장 중 코퍼스에 없는 것만 SBERT 인코딩해 코퍼스/임베딩에 append.

    핵심 불변식:
      - corpus[i] ↔ embeddings[i] 순서 정합을 절대 깨지 않는다(기존 블록 그대로 두고 뒤에 append).
      - 전체 재임베딩 금지(신규분만 encode).
    반환: dict(status/added/skipped_dup/corpus_size/embeddings_size)
    """
    staged = load_staged(staging_path)
    if not staged:
        return {"status": "empty", "added": 0, "skipped_dup": 0,
                "corpus_size": len(tf_model.corpus),
                "embeddings_size": _emb_len(tf_model)}

    corpus_set = set(tf_model.corpus)
    new_sents = []
    seen = set()
    for it in staged:
        s = (it.get("text") or "").strip()
        if not s or s in corpus_set or s in seen:
            continue
        seen.add(s)
        new_sents.append(s)

    skipped_dup = len(staged) - len(new_sents)

    if not new_sents:
        # 전부 이미 코퍼스에 존재 → 스테이징만 비우고 종료
        _rewrite_staged(staging_path, [])
        if meta_path:
            _update_meta(meta_path, last_flush_at=_now_iso(), last_flush_added=0)
        return {"status": "noop", "added": 0, "skipped_dup": skipped_dup,
                "corpus_size": len(tf_model.corpus),
                "embeddings_size": _emb_len(tf_model)}

    # 1) 기존 임베딩(메모리)을 numpy로 확보
    if tf_model.corpus_embeddings is not None:
        existing_np = _to_numpy(tf_model.corpus_embeddings)
    else:
        existing_np = np.zeros((0, 0), dtype=np.float32)

    # 2) 신규분만 인코딩
    new_np = np.asarray(
        tf_model.sbert_model.encode(new_sents, convert_to_tensor=False),
        dtype=np.float32,
    )
    if new_np.ndim == 1:
        new_np = new_np.reshape(1, -1)

    # 3) concat (기존 블록이 앞, 신규가 뒤)
    if existing_np.size == 0:
        combined = new_np
    else:
        if existing_np.shape[1] != new_np.shape[1]:
            raise ValueError(f"임베딩 차원 불일치: 기존 {existing_np.shape[1]} vs 신규 {new_np.shape[1]}")
        combined = np.concatenate([existing_np, new_np], axis=0)
        # 불변성 가드: 기존 블록이 그대로 보존됐는지 확인(순서 정합의 안전장치)
        if not np.array_equal(combined[: existing_np.shape[0]], existing_np):
            raise RuntimeError("기존 임베딩 블록이 변경됨 — append 중단(자산 보호)")

    new_corpus = list(tf_model.corpus) + new_sents
    if len(new_corpus) != combined.shape[0]:
        raise RuntimeError(f"코퍼스({len(new_corpus)})/임베딩({combined.shape[0]}) 개수 불일치 — 저장 중단")

    # 4) 디스크 저장(원자적). 임베딩은 numpy로 저장(기존 포맷과 동일)
    _atomic_write(corpus_path, pickle.dumps(new_corpus))
    _atomic_write(embeddings_path, pickle.dumps(combined))

    # 5) 메모리 갱신(coda-api 프로세스의 검색/기사에 즉시 반영)
    tf_model.corpus = new_corpus
    try:
        import torch
        tf_model.corpus_embeddings = torch.tensor(combined)
    except Exception:
        tf_model.corpus_embeddings = combined  # torch 없으면 numpy 폴백
    # 컨텍스트 락용 명사 캐시 무효화(코퍼스 변경됨)
    if hasattr(tf_model, "_corpus_nouns"):
        tf_model._corpus_nouns = None

    # 6) 스테이징 비우기
    _rewrite_staged(staging_path, [])
    if meta_path:
        _update_meta(meta_path, last_flush_at=_now_iso(), last_flush_added=len(new_sents),
                     corpus_size=len(new_corpus))

    return {"status": "ok", "added": len(new_sents), "skipped_dup": skipped_dup,
            "corpus_size": len(new_corpus), "embeddings_size": int(combined.shape[0])}


def append_precomputed(tf_model, sentences, embeddings, corpus_path, embeddings_path, meta_path=None):
    """미리 계산한 임베딩(같은 SBERT 모델로 밖에서 인코딩)을 코퍼스 뒤에 붙인다 — 수십만 문장을
    coda-api 안에서 인코딩하면 몇 시간 응답이 멈추므로(2026-12-04 marxists.org 원문 주입).
    flush_coda 와 같은 불변식: 기존 블록 그대로, corpus[i]↔embeddings[i], 원자적 저장."""
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2 or emb.shape[0] != len(sentences):
        raise ValueError(f"문장 {len(sentences)}개 ↔ 임베딩 {emb.shape} 불일치")
    corpus_set = set(tf_model.corpus)
    keep, seen = [], set()
    for i, s in enumerate(sentences):
        s = (s or "").strip()
        if s and s not in corpus_set and s not in seen:
            seen.add(s)
            keep.append(i)
    if not keep:
        return {"status": "noop", "added": 0, "skipped_dup": len(sentences),
                "corpus_size": len(tf_model.corpus), "embeddings_size": _emb_len(tf_model)}
    new_sents = [sentences[i].strip() for i in keep]
    new_np = emb[keep]
    existing_np = (_to_numpy(tf_model.corpus_embeddings) if tf_model.corpus_embeddings is not None
                   else np.zeros((0, new_np.shape[1]), dtype=np.float32))
    if existing_np.size and existing_np.shape[1] != new_np.shape[1]:
        raise ValueError(f"임베딩 차원 불일치: 기존 {existing_np.shape[1]} vs 신규 {new_np.shape[1]}")
    combined = np.concatenate([existing_np, new_np], axis=0) if existing_np.size else new_np
    if existing_np.size and not np.array_equal(combined[: existing_np.shape[0]], existing_np):
        raise RuntimeError("기존 임베딩 블록이 변경됨 — append 중단(자산 보호)")
    new_corpus = list(tf_model.corpus) + new_sents
    if len(new_corpus) != combined.shape[0]:
        raise RuntimeError(f"코퍼스({len(new_corpus)})/임베딩({combined.shape[0]}) 개수 불일치 — 저장 중단")
    _atomic_write(corpus_path, pickle.dumps(new_corpus))
    _atomic_write(embeddings_path, pickle.dumps(combined))
    tf_model.corpus = new_corpus
    try:
        import torch
        tf_model.corpus_embeddings = torch.tensor(combined)
    except Exception:
        tf_model.corpus_embeddings = combined
    if hasattr(tf_model, "_corpus_nouns"):
        tf_model._corpus_nouns = None
    if meta_path:
        _update_meta(meta_path, last_flush_at=_now_iso(), last_flush_added=len(new_sents),
                     corpus_size=len(new_corpus))
    return {"status": "ok", "added": len(new_sents), "skipped_dup": len(sentences) - len(new_sents),
            "corpus_size": len(new_corpus), "embeddings_size": int(combined.shape[0])}


# ─────────────────────────────────────────────────────────────────────────────
# CODA remove: 코퍼스/임베딩에서 특정 문장 제거 (동의 해제 회원 기사 철회용)
# ─────────────────────────────────────────────────────────────────────────────
def remove_from_corpus(tf_model, remove_sentences, corpus_path, embeddings_path,
                       meta_path=None, protect=None):
    """지정 문장을 코퍼스/임베딩에서 제거한다.

    핵심: 임베딩을 **재인코딩하지 않고** '남길 인덱스만 선택'(fancy indexing)한다.
      - corpus[i] ↔ embeddings[i] 정합을 그대로 유지(둘 다 같은 인덱스로 필터).
      - SBERT 호출 0 → CPU 부담 없음(대량 제거도 즉시). flush의 역연산.
    protect: 이 집합의 문장은 제거하지 않는다(예: 잡담 QA 원문 보호).
    반환: dict(status/removed/corpus_size/embeddings_size)
    """
    remove_set = set()
    for s in ( remove_sentences or [] ):
        s = ( s or "" ).strip()
        if s:
            remove_set.add(s)
    if protect:
        remove_set -= set(protect)

    corpus = list(tf_model.corpus)
    if not remove_set or not corpus:
        return {"status": "noop", "removed": 0,
                "corpus_size": len(corpus), "embeddings_size": _emb_len(tf_model)}

    emb = None
    if tf_model.corpus_embeddings is not None:
        emb = _to_numpy(tf_model.corpus_embeddings)
        if emb.shape[0] != len(corpus):
            raise RuntimeError(f"코퍼스({len(corpus)})/임베딩({emb.shape[0]}) 개수 불일치 — 제거 중단(자산 보호)")

    keep_idx = [i for i, s in enumerate(corpus) if s not in remove_set]
    removed = len(corpus) - len(keep_idx)
    if removed == 0:
        return {"status": "noop", "removed": 0,
                "corpus_size": len(corpus), "embeddings_size": _emb_len(tf_model)}

    new_corpus = [corpus[i] for i in keep_idx]

    if emb is not None:
        new_emb = emb[keep_idx] if keep_idx else emb[:0]
        if new_emb.shape[0] != len(new_corpus):
            raise RuntimeError("제거 후 코퍼스/임베딩 개수 불일치 — 저장 중단")
        _atomic_write(embeddings_path, pickle.dumps(new_emb))

    _atomic_write(corpus_path, pickle.dumps(new_corpus))

    # 메모리 반영
    tf_model.corpus = new_corpus
    if emb is not None:
        try:
            import torch
            tf_model.corpus_embeddings = torch.tensor(new_emb)
        except Exception:
            tf_model.corpus_embeddings = new_emb
    if hasattr(tf_model, "_corpus_nouns"):
        tf_model._corpus_nouns = None

    if meta_path:
        _update_meta(meta_path, last_remove_at=_now_iso(), last_remove_count=removed,
                     corpus_size=len(new_corpus))

    return {"status": "ok", "removed": removed,
            "corpus_size": len(new_corpus),
            "embeddings_size": int(new_emb.shape[0]) if emb is not None else 0}


def _to_numpy(x):
    """torch.Tensor/np.ndarray 무엇이 오든 float32 numpy로."""
    if hasattr(x, "cpu"):  # torch.Tensor
        return x.cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _emb_len(tf_model):
    if tf_model.corpus_embeddings is None:
        return 0
    try:
        return int(tf_model.corpus_embeddings.shape[0])
    except Exception:
        return 0


# ─────────────────────────────────────────────────────────────────────────────
# CODA status
# ─────────────────────────────────────────────────────────────────────────────
def coda_status(tf_model, staging_path, meta_path):
    meta = load_meta(meta_path)
    return {
        "staged": len(load_staged(staging_path)),
        "corpus_size": len(tf_model.corpus),
        "embeddings_size": _emb_len(tf_model),
        "last_flush_at": meta.get("last_flush_at"),
        "last_flush_added": meta.get("last_flush_added"),
        "last_remove_at": meta.get("last_remove_at"),
        "last_remove_count": meta.get("last_remove_count"),
        "last_march_ingest_at": meta.get("last_march_ingest_at"),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MARCH CSV 인입
#   - 원본 CSV는 건드리지 않고 전용 파일(hitter_ingested.csv / defense_ingested.csv)에 append.
#   - 헤더는 기존 CSV에서 읽어 정합을 맞춘다(폴백은 하드코딩 스키마).
#   - march_engine.load_sj1_master_dataset()의 glob(*.csv)가 이 파일도 자동 포함.
# ─────────────────────────────────────────────────────────────────────────────
_HITTER_HEADER = ["순위", "선수명", "팀명", "AVG", "G", "PA", "AB", "H", "2B", "3B", "HR",
                  "RBI", "SB", "CS", "BB", "HBP", "SO", "GDP", "E", "고유ID", "시즌", "경기종류"]
_DEFENSE_HEADER = ["순위", "선수명", "팀명", "POS", "G", "GS", "IP", "E", "PKO", "PO", "A",
                   "DP", "FPCT", "PB", "SB", "CS", "CS%", "고유ID", "시즌", "경기종류"]
# 인입 행이 반드시 가져야 하는 최소 키(없으면 거부)
_MARCH_REQUIRED = {
    "hitter": ["선수명", "시즌", "경기종류"],
    "defense": ["선수명", "시즌", "경기종류", "POS"],
}


def _march_header(kbo_base, kind):
    """기존 CSV에서 헤더를 읽어 스키마 정합을 맞춘다(폴백: 하드코딩)."""
    files = sorted(glob.glob(os.path.join(kbo_base, kind, "*.csv")))
    for fp in files:
        try:
            with open(fp, encoding="utf-8-sig") as f:
                first = f.readline().strip()
            cols = [c.strip() for c in first.split(",") if c.strip()]
            if cols:
                return cols
        except Exception:
            continue
    return _HITTER_HEADER if kind == "hitter" else _DEFENSE_HEADER


def _march_row_key(row, header):
    """인입 파일 내 dedup 키(선수·시즌·경기종류·팀·포지션)."""
    parts = [str(row.get(k, "")).strip() for k in ("선수명", "시즌", "경기종류", "팀명", "POS")
             if k in header or k in row]
    return "|".join(parts)


def ingest_march_rows(kbo_base, kind, rows, meta_path=None):
    """KBO 통계 행을 전용 CSV에 append. 원본 CSV 불변.
    kind: 'hitter' | 'defense'
    rows: [{선수명, 시즌, 경기종류, ...}] (헤더 밖 키는 무시, 없는 컬럼은 공란)
    반환: dict(status/accepted/skipped/target)
    """
    if kind not in ("hitter", "defense"):
        raise ValueError("kind는 'hitter' 또는 'defense' 여야 합니다.")
    if not isinstance(rows, list) or not rows:
        return {"status": "empty", "accepted": 0, "skipped": 0, "target": None}

    header = _march_header(kbo_base, kind)
    required = _MARCH_REQUIRED[kind]
    target = os.path.join(kbo_base, kind, f"{kind}_ingested.csv")

    # 기존 인입 파일의 dedup 키 수집
    existing_keys = set()
    file_exists = os.path.exists(target)
    if file_exists:
        try:
            with open(target, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    existing_keys.add(_march_row_key(r, header))
        except Exception:
            pass

    accepted = 0
    skipped = 0
    out_rows = []
    for row in rows:
        if not isinstance(row, dict):
            skipped += 1
            continue
        # 필수 키 확인
        if any(not str(row.get(k, "")).strip() for k in required):
            skipped += 1
            continue
        key = _march_row_key(row, header)
        if key in existing_keys:
            skipped += 1
            continue
        existing_keys.add(key)
        out_rows.append({col: str(row.get(col, "")).strip() for col in header})
        accepted += 1

    if accepted:
        # append(헤더는 새 파일일 때만)
        with open(target, "a", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=header)
            if not file_exists:
                writer.writeheader()
            writer.writerows(out_rows)
        if meta_path:
            _update_meta(meta_path, last_march_ingest_at=_now_iso())

    return {"status": "ok" if accepted else "noop",
            "accepted": accepted, "skipped": skipped,
            "target": os.path.basename(target)}
