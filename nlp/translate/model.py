"""작은 인코더-디코더 Transformer(Vaswani et al. 2017) — torch.nn 기본 모듈로 구성, 사전학습 가중치 없음.

- 공유 SentencePiece 어휘(영·한 함께), 입력/출력 임베딩 공유(weight tying).
- Pre-LN(norm_first) — 작은 모델·CPU 학습에서 학습률 예열에 덜 민감하다.
- 사인파 위치 인코딩(학습 파라미터 없음).
"""
import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


class Seq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=256, nhead=4, enc_layers=4, dec_layers=4, ff=1024,
                 dropout=0.1, pad_id=0, max_len=256):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, nhead=nhead, enc_layers=enc_layers,
                        dec_layers=dec_layers, ff=ff, dropout=dropout, pad_id=pad_id, max_len=max_len)
        self.pad_id = pad_id
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, max_len)
        self.drop = nn.Dropout(dropout)
        self.transformer = nn.Transformer(d_model=d_model, nhead=nhead, num_encoder_layers=enc_layers,
                                          num_decoder_layers=dec_layers, dim_feedforward=ff, dropout=dropout,
                                          batch_first=True, norm_first=True)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.embed.weight          # 입력·출력 임베딩 공유
        nn.init.normal_(self.embed.weight, mean=0.0, std=d_model ** -0.5)

    def _emb(self, ids):
        return self.drop(self.pos(self.embed(ids) * math.sqrt(self.d_model)))

    def encode(self, src):
        mask = src.eq(self.pad_id)
        return self.transformer.encoder(self._emb(src), src_key_padding_mask=mask), mask

    def decode(self, tgt_in, memory, src_mask):
        T = tgt_in.size(1)
        causal = torch.triu(torch.full((T, T), float("-inf"), device=tgt_in.device), diagonal=1)
        h = self.transformer.decoder(self._emb(tgt_in), memory, tgt_mask=causal,
                                     tgt_key_padding_mask=tgt_in.eq(self.pad_id),
                                     memory_key_padding_mask=src_mask)
        return self.out(h)

    def forward(self, src, tgt_in):
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)


@torch.no_grad()
def beam_search(model, src_ids, bos, eos, beam=4, max_len=128, len_penalty=0.6):
    """한 문장 빔 탐색. src_ids: [L] 리스트. 반환: 토큰 id 리스트(bos·eos 제외)."""
    model.eval()
    src = torch.tensor([src_ids], dtype=torch.long)
    memory, src_mask = model.encode(src)
    beams = [([bos], 0.0)]
    done = []
    for _ in range(max_len):
        cand = []
        for seq, score in beams:
            if seq[-1] == eos:
                done.append((seq, score))
                continue
            logits = model.decode(torch.tensor([seq]), memory, src_mask)[0, -1]
            logp = torch.log_softmax(logits, -1)
            top = torch.topk(logp, beam)
            for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((seq + [idx], score + lp))
        if not cand:
            break
        cand.sort(key=lambda x: x[1] / (((5 + len(x[0])) / 6) ** len_penalty), reverse=True)
        beams = cand[:beam]
        if len(done) >= beam:
            break
    done += beams
    best = max(done, key=lambda x: x[1] / (((5 + len(x[0])) / 6) ** len_penalty))[0]
    return [t for t in best[1:] if t != eos]
