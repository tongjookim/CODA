"""학습한 Transformer 로 번역 — 검색어 옮기기(한→영)와 원문 병기(영→한)에 쓴다.

    tr = Translator()                         # 기본: data/translate/enko/best.pt
    tr.translate("자본의 축적", "en")          # 한→영 (검색어)
    tr.translate("Capital is dead labour.", "ko")

품질 문턱(QUALITY_GATE): eval.json 의 chrF 가 기준 미만이면 available() 이 False —
호출측(검색·병기)은 번역을 쓰지 않고 원래 동작을 유지한다(품질이 낮은 번역을 사용자에게 내보내지 않는다).
"""
import json
import os
import threading

WORK = "/home/robots/www/data/translate/enko"
QUALITY_GATE = {"en→ko": 35.0, "ko→en": 35.0}   # chrF — 이 이상일 때만 실제 경로에 쓴다


class Translator:
    def __init__(self, ckpt=None, beam=4):
        self.ckpt = ckpt or os.path.join(WORK, "best.pt")
        self.beam = beam
        self._m = self._sp = None
        self._lock = threading.Lock()

    def _load(self):
        if self._m is None:
            import sentencepiece as spm
            import torch
            from .model import Seq2SeqTransformer
            st = torch.load(self.ckpt, map_location="cpu")
            m = Seq2SeqTransformer(**st["cfg"])
            m.load_state_dict(st["model"])
            m.eval()
            self._sp = spm.SentencePieceProcessor(model_file=os.path.join(WORK, "spm.model"))
            self._m = m
        return self._m, self._sp

    def translate(self, text, target):
        from .model import beam_search
        with self._lock:
            m, sp = self._load()
            tag = sp.piece_to_id("<2ko>" if target == "ko" else "<2en>")
            ids = [tag] + sp.encode(str(text))[:120]
            out = beam_search(m, ids, bos=2, eos=3, beam=self.beam, max_len=min(160, 2 * len(ids) + 10))
            return sp.decode(out)


def available(direction):
    """학습된 모델이 있고 시험셋 chrF 가 문턱 이상인지."""
    try:
        ev = json.load(open(os.path.join(WORK, "eval.json"), encoding="utf-8"))
        return os.path.exists(os.path.join(WORK, "best.pt")) and ev[direction]["chrF"] >= QUALITY_GATE[direction]
    except Exception:
        return False
