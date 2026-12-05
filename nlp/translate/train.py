#!/usr/bin/env python3
"""영어↔한국어 신경망 번역(Transformer) 직접 학습 — 사전학습 가중치 없이 이 서버 CPU 에서.

데이터(상업 이용 가능 라이선스만, /home/robots/www/data/translate/raw — OPUS):
  Tatoeba(CC-BY 2.0) · WikiMatrix(CC-BY-SA 4.0, 자동 수집이라 잡음 많음) · wikimedia(CC-BY-SA 4.0) ·
  bible-uedin(CC0) · ELRC-wikipedia_health(원출처 라이선스 = 위키백과 CC-BY-SA)
  제외: TED2020·QED(비영리·변경 금지), XLEnt(비영리), OpenSubtitles·CCMatrix·NLLB(라이선스 불명확).

양방향 한 모델: 원문 앞에 목표 언어 태그(<2ko>·<2en>)를 붙인다.

  python -m coda_engine.nlp.translate.train prepare            # 정제·분할·SentencePiece
  python -m coda_engine.nlp.translate.train train --hours 2    # 학습(이어받기, 시간 상한)
  python -m coda_engine.nlp.translate.train eval               # 시험셋 chrF·BLEU
"""
import argparse
import json
import math
import os
import random
import re
import time

DATA = "/home/robots/www/data/translate"
RAW = os.path.join(DATA, "raw")
WORK = os.path.join(DATA, "enko")
CORPORA = ["Tatoeba", "WikiMatrix", "wikimedia", "bible-uedin", "ELRC-wikipedia_health"]
VOCAB = 16000
SPECIAL = ["<2ko>", "<2en>"]
_HANGUL = re.compile(r"[가-힣]")
_LATIN = re.compile(r"[A-Za-z]")


def _clean_pair(en, ko):
    en, ko = en.strip(), ko.strip()
    if not (3 <= len(en) <= 300 and 2 <= len(ko) <= 200):
        return None
    if not _HANGUL.search(ko) or len(_HANGUL.findall(ko)) < 0.3 * len(re.sub(r"\s", "", ko)):
        return None
    if len(_LATIN.findall(en)) < 0.5 * len(re.sub(r"\s", "", en)):
        return None
    r = len(ko) / max(1, len(en))
    if not 0.15 <= r <= 1.6:                     # 한국어는 글자 수가 영어의 약 0.3~0.8배
        return None
    return en, ko


def prepare():
    import sentencepiece as spm
    os.makedirs(WORK, exist_ok=True)
    pairs, seen, stat = [], set(), {}
    for c in CORPORA:
        en = open(os.path.join(RAW, c, f"{c}.en-ko.en"), encoding="utf-8").read().splitlines()
        ko = open(os.path.join(RAW, c, f"{c}.en-ko.ko"), encoding="utf-8").read().splitlines()
        n = 0
        for a, b in zip(en, ko):
            p = _clean_pair(a, b)
            if not p or p in seen:
                continue
            seen.add(p)
            pairs.append(p)
            n += 1
        stat[c] = {"raw": len(en), "kept": n}
    random.Random(13).shuffle(pairs)
    test, dev, train = pairs[:2000], pairs[2000:3000], pairs[3000:]
    for name, part in (("train", train), ("dev", dev), ("test", test)):
        with open(os.path.join(WORK, name + ".tsv"), "w", encoding="utf-8") as f:
            for a, b in part:
                f.write(a.replace("\t", " ") + "\t" + b.replace("\t", " ") + "\n")
    sp_in = os.path.join(WORK, "spm_input.txt")
    with open(sp_in, "w", encoding="utf-8") as f:
        for a, b in train:
            f.write(a + "\n" + b + "\n")
    spm.SentencePieceTrainer.train(input=sp_in, model_prefix=os.path.join(WORK, "spm"), vocab_size=VOCAB,
                                   model_type="unigram", character_coverage=0.9995, pad_id=0, unk_id=1,
                                   bos_id=2, eos_id=3, user_defined_symbols=SPECIAL,
                                   input_sentence_size=1000000, shuffle_input_sentence=True)
    os.remove(sp_in)
    json.dump({"corpora": stat, "train": len(train), "dev": len(dev), "test": len(test)},
              open(os.path.join(WORK, "data.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stat, ensure_ascii=False), "train", len(train))


def _load_sp():
    import sentencepiece as spm
    return spm.SentencePieceProcessor(model_file=os.path.join(WORK, "spm.model"))


def _examples(sp, path, max_tok=96):
    out = []
    tag_ko, tag_en = sp.piece_to_id("<2ko>"), sp.piece_to_id("<2en>")
    for ln in open(path, encoding="utf-8"):
        en, ko = ln.rstrip("\n").split("\t")
        e, k = sp.encode(en), sp.encode(ko)
        if len(e) > max_tok or len(k) > max_tok:
            continue
        out.append(([tag_ko] + e, k))           # 영→한
        out.append(([tag_en] + k, e))           # 한→영
    return out


def _batches(examples, max_tokens, shuffle=True):
    idx = sorted(range(len(examples)), key=lambda i: len(examples[i][0]) + len(examples[i][1]))
    batches, cur, longest = [], [], 0
    for i in idx:
        L = max(len(examples[i][0]), len(examples[i][1]) + 1)
        if cur and max(longest, L) * (len(cur) + 1) > max_tokens:
            batches.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        batches.append(cur)
    if shuffle:
        random.shuffle(batches)
    return batches


def _tensorize(examples, ids, bos, eos, pad):
    import torch
    src = [examples[i][0] for i in ids]
    tgt = [[bos] + examples[i][1] + [eos] for i in ids]
    S, T = max(map(len, src)), max(map(len, tgt))
    s = torch.full((len(ids), S), pad, dtype=torch.long)
    t = torch.full((len(ids), T), pad, dtype=torch.long)
    for j, (a, b) in enumerate(zip(src, tgt)):
        s[j, : len(a)] = torch.tensor(a)
        t[j, : len(b)] = torch.tensor(b)
    return s, t[:, :-1], t[:, 1:]


def train(hours, threads, max_tokens):
    import torch
    from .model import Seq2SeqTransformer
    torch.set_num_threads(threads)
    sp = _load_sp()
    ex = _examples(sp, os.path.join(WORK, "train.tsv"))
    dev = _examples(sp, os.path.join(WORK, "dev.tsv"))
    ckpt = os.path.join(WORK, "ckpt.pt")
    model = Seq2SeqTransformer(sp.get_piece_size())
    opt = torch.optim.AdamW(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.01)
    warm = 4000
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 2.0 * (256 ** -0.5) * min((s + 1) ** -0.5, (s + 1) * warm ** -1.5))
    step, epoch, best = 0, 0, float("inf")
    if os.path.exists(ckpt):
        st = torch.load(ckpt, map_location="cpu")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, epoch, best = st["step"], st["epoch"], st.get("best", best)
        print(f"이어받기: step {step} · epoch {epoch} · best dev {best:.3f}", flush=True)
    lossf = torch.nn.CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
    print(f"params {sum(p.numel() for p in model.parameters())/1e6:.1f}M · train {len(ex)} · dev {len(dev)}", flush=True)
    t_end = time.time() + hours * 3600
    hist = os.path.join(WORK, "history.jsonl")

    def save(path):
        tmp = path + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "epoch": epoch, "best": best, "cfg": model.cfg}, tmp)
        os.replace(tmp, path)

    def dev_loss():
        model.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for b in _batches(dev, max_tokens, shuffle=False):
                s, ti, to = _tensorize(dev, b, 2, 3, 0)
                lo = model(s, ti)
                tot += torch.nn.functional.cross_entropy(lo.reshape(-1, lo.size(-1)), to.reshape(-1),
                                                         ignore_index=0, reduction="sum").item()
                n += to.ne(0).sum().item()
        model.train()
        return tot / max(1, n)

    model.train()
    while time.time() < t_end:
        t0, run, tok = time.time(), 0.0, 0
        bl = _batches(ex, max_tokens)
        nb = len(bl)
        for bi, b in enumerate(bl):
            s, ti, to = _tensorize(ex, b, 2, 3, 0)
            lo = model(s, ti)
            loss = lossf(lo.reshape(-1, lo.size(-1)), to.reshape(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run += loss.item(); tok += to.ne(0).sum().item()
            if step % 200 == 0 or step in (10, 50):
                k = 200 if step % 200 == 0 else step
                print(f"{time.strftime('%F %T')} step {step} epoch {epoch} batch {bi+1}/{nb} loss {run/k:.3f} · "
                      f"{tok/(time.time()-t0):.0f} tok/s", flush=True)
                run = 0.0
            if step % 2000 == 0 or time.time() >= t_end:
                d = dev_loss()
                rec = {"time": time.strftime("%F %T"), "step": step, "epoch": epoch, "dev_loss": round(d, 4),
                       "dev_ppl": round(math.exp(d), 2)}
                open(hist, "a").write(json.dumps(rec) + "\n")
                print("dev", rec, flush=True)
                if d < best:
                    best = d
                    save(os.path.join(WORK, "best.pt"))
                save(ckpt)
                if time.time() >= t_end:
                    return
        epoch += 1


def chrf(hyp, ref, n=6, beta=2):
    def grams(s, k):
        s = s.replace(" ", "")
        return {s[i:i + k]: 0 for i in range(len(s) - k + 1)}, [s[i:i + k] for i in range(len(s) - k + 1)]
    ps, rs = [], []
    for k in range(1, n + 1):
        from collections import Counter
        h = Counter(grams(hyp, k)[1]); r = Counter(grams(ref, k)[1])
        m = sum((h & r).values())
        ps.append(m / max(1, sum(h.values()))); rs.append(m / max(1, sum(r.values())))
    p, r = sum(ps) / n, sum(rs) / n
    return 0.0 if p + r == 0 else (1 + beta ** 2) * p * r / (beta ** 2 * p + r) * 100


def evaluate(limit):
    from .translate import Translator
    tr = Translator(os.path.join(WORK, "best.pt"))
    rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(WORK, "test.tsv"), encoding="utf-8")][:limit]
    res = {}
    for direction, (si, ti) in (("en→ko", (0, 1)), ("ko→en", (1, 0))):
        scores, samples = [], []
        for r in rows:
            h = tr.translate(r[si], "ko" if direction == "en→ko" else "en")
            scores.append(chrf(h, r[ti]))
            if len(samples) < 5:
                samples.append({"src": r[si], "ref": r[ti], "hyp": h})
        res[direction] = {"chrF": round(sum(scores) / len(scores), 1), "n": len(scores), "samples": samples}
    json.dump(res, open(os.path.join(WORK, "eval.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    t = sub.add_parser("train"); t.add_argument("--hours", type=float, default=2.0)
    t.add_argument("--threads", type=int, default=4); t.add_argument("--max-tokens", type=int, default=6000)
    e = sub.add_parser("eval"); e.add_argument("--limit", type=int, default=300)
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "train":
        train(a.hours, a.threads, a.max_tokens)
    else:
        evaluate(a.limit)
