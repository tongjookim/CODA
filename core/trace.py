"""CODA 추론 과정 실시간 시각화(InferenceTrace).

프롬프트를 보낸 뒤 답변을 기다리는 동안, 추론 파이프라인이 한 단계씩 진행되는 모습을
세로 흐름도로 그린다. 단계가 시작되면 노드가 나타나 맥동하고(진행 중), 끝나면 소요 시간과
결과가 채워진다. SBERT 검색 단계는 후보 유사도 막대, 응답 경로 판정 단계는 우선순위 사다리
(어느 경로를 왜 건너뛰었고 무엇을 채택했는지)로 그린다.

설계
  - 표준 라이브러리만 쓴다(Streamlit/TF 미import) → 로드 비용 0, 단위검증 가능.
  - 출력은 `sink.markdown(html, unsafe_allow_html=True)` 한 곳뿐이다. sink는 보통 `st.empty()`로,
    같은 자리를 계속 덮어쓰므로 스크립트가 무거운 연산(SBERT 인코딩 등)을 하는 동안에도
    브라우저에는 직전 상태가 CSS 애니메이션과 함께 보인다(서버 스레드가 델타를 즉시 내보냄).
  - 시각화는 답변을 막지 않는다 — 렌더 실패는 삼키고 추론은 그대로 진행한다.
  - 끝나면(`finish`) 접힌 <details> 한 줄로 바뀐다(추론 중에만 보이는 기존 상태 패널 정책과 같음).

⚠️ Streamlit 마크다운 함정: HTML 중간에 빈 줄이 있거나 줄이 들여쓰기돼 있으면 그 뒤가 코드블록으로
   렌더된다(랜딩 페이지에서 실측). → 모든 HTML을 빈 줄·들여쓰기 없는 한 줄로 만들어 내보낸다.
"""

import html as _html
import time

_CSS = """
.ct{--ct-accent:#3b82f6;--ct-ok:#16a34a;--ct-warn:#d97706;--ct-bad:#dc2626;
--ct-line:rgba(128,128,128,.3);--ct-soft:rgba(128,128,128,.14);
border:1px solid var(--ct-line);border-radius:12px;padding:10px 14px 4px;margin:2px 0 10px;
font-size:13.5px;line-height:1.45;word-break:keep-all;overflow-wrap:anywhere}
.ct-head{display:flex;align-items:center;gap:8px;margin:0 0 10px;flex-wrap:wrap}
.ct-title{font-weight:600}
.ct-live{display:inline-flex;align-items:center;gap:5px;font-size:12px;color:var(--ct-accent)}
.ct-live::before{content:"";width:7px;height:7px;border-radius:50%;background:currentColor;
animation:ct-blink 1s ease-in-out infinite}
.ct-clock{margin-left:auto;font-size:12px;opacity:.6;font-variant-numeric:tabular-nums}
.ct ol.ct-steps{list-style:none!important;margin:0!important;padding:0!important}
.ct ol.ct-steps>li.ct-step{position:relative;list-style:none!important;margin:0!important;padding:0 0 12px 28px!important}
.ct-step::before{content:"";position:absolute;left:8px;top:20px;bottom:0;width:2px;background:var(--ct-line)}
.ct-step:last-child::before{display:none}
.ct-step.is-active::before{display:block;background:linear-gradient(to bottom,var(--ct-accent) 0 45%,transparent 45% 100%);
background-size:2px 12px;animation:ct-flow .5s linear infinite}
.ct-dot{position:absolute;left:0;top:1px;width:18px;height:18px;border-radius:50%;box-sizing:border-box;
border:2px solid var(--ct-line)}
.is-done .ct-dot{border-color:var(--ct-ok);background:var(--ct-ok)}
.is-done .ct-dot::after{content:"";position:absolute;left:5px;top:2px;width:4px;height:8px;
border:solid #fff;border-width:0 2px 2px 0;transform:rotate(45deg)}
.is-active .ct-dot{border-color:var(--ct-accent);background:var(--ct-accent);animation:ct-pulse 1.1s ease-out infinite}
.is-skip .ct-dot{border-style:dashed}
.is-fail .ct-dot{border-color:var(--ct-bad);background:var(--ct-bad)}
.ct-row{display:flex;align-items:baseline;gap:8px}
.ct-label{font-weight:600}
.is-skip .ct-label{font-weight:500;opacity:.6}
.ct-ms{margin-left:auto;font-size:11.5px;opacity:.6;white-space:nowrap;font-variant-numeric:tabular-nums}
.is-active .ct-ms{opacity:1;color:var(--ct-accent)}
.ct-detail{font-size:12.5px;opacity:.78}
.ct-new{animation:ct-in .28s ease-out}
.ct-bars{display:grid;gap:5px;margin:6px 0 2px}
.ct-bar{display:grid;grid-template-columns:16px minmax(0,1fr) 40px;gap:6px;align-items:center;font-size:12px}
.ct-rank{opacity:.55;text-align:right;font-variant-numeric:tabular-nums}
.ct-snip{white-space:nowrap;overflow:hidden;text-overflow:ellipsis;opacity:.85}
.ct-track{position:relative;height:6px;margin-top:2px;border-radius:3px;background:var(--ct-soft)}
.ct-fill{position:absolute;left:0;top:0;bottom:0;border-radius:3px;background:rgba(128,128,128,.5);
transform-origin:left center;animation:ct-grow .5s ease-out}
.ct-bar.is-ok .ct-fill{background:var(--ct-accent)}
.ct-bar.is-used .ct-fill{background:var(--ct-ok)}
.ct-mark{position:absolute;top:-3px;bottom:-3px;border-left:1.5px dashed var(--ct-warn)}
.ct-score{text-align:right;font-variant-numeric:tabular-nums}
.ct-bar.is-ok .ct-score{font-weight:600}
.ct-legend{display:flex;flex-wrap:wrap;gap:4px 12px;font-size:11px;opacity:.65;margin:2px 0 0 22px}
.ct-legend i{display:inline-block;width:0;height:9px;border-left:1.5px dashed var(--ct-warn);margin-right:4px}
.ct-ladder{display:flex;flex-wrap:wrap;align-items:stretch;gap:6px 4px;margin:6px 0 2px}
.ct-rung{display:flex;flex-direction:column;min-width:0;max-width:100%;padding:4px 9px;border-radius:8px;
border:1px solid var(--ct-line);font-size:12px}
.ct-rung b{font-weight:600}
.ct-rung span{font-size:11.5px;opacity:.72}
.ct-rung.is-pending{border-style:dashed;opacity:.5}
.ct-rung.is-eval{border-color:var(--ct-accent);animation:ct-pulse-b 1.1s ease-out infinite}
.ct-rung.is-no b{opacity:.6;text-decoration:line-through;text-decoration-thickness:1px}
.ct-rung.is-skip{opacity:.5}
.ct-rung.is-chosen{border-color:var(--ct-ok);background:rgba(22,163,74,.1)}
.ct-rung.is-chosen b{color:var(--ct-ok)}
.ct-arrow{align-self:center;opacity:.4;font-size:12px}
details.ct{padding:8px 14px}
details.ct>summary{cursor:pointer;font-size:13px;opacity:.8}
details.ct[open]>summary{margin-bottom:10px}
@keyframes ct-pulse{0%{box-shadow:0 0 0 0 rgba(59,130,246,.55)}100%{box-shadow:0 0 0 8px rgba(59,130,246,0)}}
@keyframes ct-pulse-b{0%{box-shadow:0 0 0 0 rgba(59,130,246,.35)}100%{box-shadow:0 0 0 5px rgba(59,130,246,0)}}
@keyframes ct-flow{from{background-position:0 0}to{background-position:0 12px}}
@keyframes ct-blink{50%{opacity:.25}}
@keyframes ct-in{from{opacity:0;transform:translateY(-4px)}to{opacity:1;transform:none}}
@keyframes ct-grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}
@media (prefers-reduced-motion:reduce){.ct *,.ct *::before,.ct *::after{animation:none!important}}
"""
_STYLE = "<style>" + "".join(ln.strip() for ln in _CSS.splitlines()) + "</style>"

STATES = ("active", "done", "skip", "fail")
RUNG_STATES = ("pending", "eval", "no", "skip", "chosen")


def _esc(text):
    # $…$ 는 Streamlit 마크다운에서 수식으로 해석될 수 있어 엔티티로 막는다.
    return _html.escape(str(text if text is not None else ""), quote=True).replace("$", "&#36;")


def _fmt_ms(sec):
    if sec is None:
        return ""
    return "%dms" % round(sec * 1000) if sec < 1 else "%.2fs" % sec


def _pct(x):
    try:
        return max(0.0, min(100.0, float(x) * 100.0))
    except (TypeError, ValueError):
        return 0.0


def bars_viz(items, marks=(), used=()):
    """SBERT 후보 유사도 막대. items=[(문장, 점수)], marks=[(임계값, 이름)] — 첫 임계가 채택 기준.
    used=실제로 답변에 쓴 문장(초록 막대)."""
    return {"type": "bars", "items": list(items or []), "marks": list(marks or []),
            "used": {str(s).strip() for s in (used or [])}}


def ladder_viz(rungs):
    """응답 경로 우선순위 사다리. rungs=[{"key","name","state","reason"}] (state ∈ RUNG_STATES)."""
    return {"type": "ladder", "rungs": [dict(r) for r in rungs]}


def set_rung(rungs, key, state, reason=""):
    """사다리의 한 칸 상태를 바꾼다(판정 중 표시 등). 원본 리스트를 고치고 viz를 돌려준다."""
    for r in rungs:
        if r.get("key") == key:
            r["state"], r["reason"] = state, reason
    return ladder_viz(rungs)


def resolve_ladder(rungs, chosen, reasons=None):
    """채택된 칸(chosen)을 기준으로 사다리를 확정한다 — 앞 칸은 탈락(no), 뒤 칸은 건너뜀(skip).
    이미 skip인 앞 칸(애초에 대상이 아닌 경로)은 그대로 둔다. reasons={key: 사유}."""
    reasons = reasons or {}
    out, hit = [], False
    for r in rungs:
        r = dict(r)
        k = r.get("key")
        if k == chosen:
            r["state"], hit = "chosen", True
        elif hit:
            r["state"], r["reason"] = "skip", "상위 경로 채택"
            out.append(r)
            continue
        elif r.get("state") != "skip":
            r["state"] = "no"
        if k in reasons:
            r["reason"] = reasons[k]
        out.append(r)
    return ladder_viz(out)


def _render_bars(v):
    items = v.get("items") or []
    if not items:
        return '<div class="ct-detail">검색 결과가 없습니다(임베딩 미로드 시 검색 폴백).</div>'
    marks = v.get("marks") or []
    accept = marks[0][0] if marks else 0.0
    used = v.get("used") or set()
    marks_html = "".join('<span class="ct-mark" style="left:%.1f%%"></span>' % _pct(m) for m, _ in marks)
    rows = []
    for i, (sent, score) in enumerate(items, 1):
        cls = "ct-bar"
        if str(sent).strip() in used:
            cls += " is-used"
        elif score >= accept:
            cls += " is-ok"
        rows.append(
            '<div class="%s"><span class="ct-rank">%d</span><div style="min-width:0">'
            '<div class="ct-snip" title="%s">%s</div><div class="ct-track">'
            '<span class="ct-fill" style="width:%.1f%%"></span>%s</div></div>'
            '<span class="ct-score">%.0f%%</span></div>'
            % (cls, i, _esc(sent), _esc(sent), _pct(score), marks_html, _pct(score)))
    legend = "".join("<span><i></i>%.0f%% %s</span>" % (_pct(m), _esc(name)) for m, name in marks)
    return ('<div class="ct-bars">%s</div>' % "".join(rows)
            + ('<div class="ct-legend">%s</div>' % legend if legend else ""))


def _render_ladder(v):
    parts = []
    for i, r in enumerate(v.get("rungs") or []):
        if i:
            parts.append('<span class="ct-arrow">→</span>')
        state = r.get("state") if r.get("state") in RUNG_STATES else "pending"
        reason = r.get("reason") or {"pending": "대기", "eval": "판정 중…"}.get(state, "")
        parts.append('<div class="ct-rung is-%s"><b>%s</b>%s</div>'
                     % (state, _esc(r.get("name")), "<span>%s</span>" % _esc(reason) if reason else ""))
    return '<div class="ct-ladder">%s</div>' % "".join(parts)


class InferenceTrace:
    """추론 단계를 모아 흐름도로 그린다. sink가 None이면 기록만 한다(시각화 꺼짐)."""

    def __init__(self, sink=None, title="추론 과정", clock=time.perf_counter):
        self.sink = sink
        self.title = title
        self.clock = clock
        self.t_start = clock()
        self.steps = []
        self.summary = ""
        self.finished = False
        self._seq = 0          # 렌더 차수 — 새로 생긴 단계만 등장 애니메이션을 준다

    # ---- 단계 조작 -------------------------------------------------------------
    def _get(self, key):
        return next((s for s in self.steps if s["key"] == key), None)

    def _close_active(self, now):
        for s in self.steps:
            if s["state"] == "active":
                s["state"], s["t1"] = "done", now

    def step(self, key, label, detail="", viz=None):
        """새 단계를 시작한다(진행 중). 직전에 진행 중이던 단계는 완료로 닫는다."""
        now = self.clock()
        self._close_active(now)
        s = self._get(key)
        if s is None:
            s = {"key": key, "born": self._seq + 1}
            self.steps.append(s)
        s.update(label=label, detail=detail, viz=viz, state="active", t0=now, t1=None)
        return self.render()

    def update(self, key, detail=None, viz=None, label=None):
        """진행 중인 단계의 설명·시각화만 바꾼다(판정 사다리를 한 칸씩 채울 때)."""
        s = self._get(key)
        if s is None:
            return None
        if detail is not None:
            s["detail"] = detail
        if viz is not None:
            s["viz"] = viz
        if label is not None:
            s["label"] = label
        return self.render()

    def _end(self, key, state, detail, viz, label):
        now = self.clock()
        s = self._get(key)
        if s is None:
            # 시작 없이 바로 끝난 단계(순간 판정) — 진행 중이던 단계는 여기서 닫는다.
            self._close_active(now)
            s = {"key": key, "born": self._seq + 1, "label": label or key, "detail": "",
                 "viz": None, "t0": now}
            self.steps.append(s)
        s["state"], s["t1"] = state, now
        if detail is not None:
            s["detail"] = detail
        if viz is not None:
            s["viz"] = viz
        if label is not None:
            s["label"] = label
        return self.render()

    def done(self, key, detail=None, viz=None, label=None):
        return self._end(key, "done", detail, viz, label)

    def fail(self, key, detail=None, viz=None, label=None):
        return self._end(key, "fail", detail, viz, label)

    def skip(self, key, label, reason=""):
        """실행하지 않은 단계(예: FAQ 일치로 검색 생략)를 흐린 노드로 남긴다."""
        self._close_active(self.clock())
        return self._end(key, "skip", reason, None, label)

    def finish(self, summary=""):
        """모든 단계를 닫고 접힌 요약 한 줄로 바꾼다(클릭하면 전체 흐름도가 다시 펼쳐진다)."""
        self._close_active(self.clock())
        self.summary = summary or ""
        self.finished = True
        return self.render()

    def clear(self):
        if self.sink is not None:
            try:
                self.sink.empty()
            except Exception:
                pass

    # ---- 렌더 -----------------------------------------------------------------
    def elapsed(self):
        return self.clock() - self.t_start

    def _step_html(self, s):
        dur = None
        if s.get("t1") is not None:
            dur = s["t1"] - s["t0"]
        elif s["state"] == "active":
            dur = self.clock() - s["t0"]
        ms = "진행 중" if s["state"] == "active" else ("건너뜀" if s["state"] == "skip" else _fmt_ms(dur))
        cls = "ct-step is-%s" % s["state"]
        if s.get("born") == self._seq:
            cls += " ct-new"
        viz = s.get("viz") or {}
        body = ""
        if viz.get("type") == "bars":
            body = _render_bars(viz)
        elif viz.get("type") == "ladder":
            body = _render_ladder(viz)
        detail = '<div class="ct-detail">%s</div>' % _esc(s["detail"]) if s.get("detail") else ""
        return ('<li class="%s"><span class="ct-dot"></span><div class="ct-row">'
                '<span class="ct-label">%s</span><span class="ct-ms">%s</span></div>%s%s</li>'
                % (cls, _esc(s.get("label")), ms, detail, body))

    def render_html(self):
        steps = '<ol class="ct-steps">%s</ol>' % "".join(self._step_html(s) for s in self.steps)
        total = _fmt_ms(self.elapsed())
        if self.finished:
            n = sum(1 for s in self.steps if s["state"] != "skip")
            head = "%s · %d단계 · %s" % (self.title, n, total)
            if self.summary:
                head += " · " + self.summary
            return '%s<details class="ct"><summary>%s</summary>%s</details>' % (_STYLE, _esc(head), steps)
        return ('%s<div class="ct"><div class="ct-head"><span class="ct-title">%s</span>'
                '<span class="ct-live">실시간</span><span class="ct-clock">%s</span></div>%s</div>'
                % (_STYLE, _esc(self.title), total, steps))

    def render(self):
        """sink에 현재 상태를 그린다. 시각화 실패가 답변을 막지 않도록 예외는 삼킨다."""
        self._seq += 1
        # 이번 렌더에서 태어난 단계만 등장 애니메이션(ct-new) — 다시 그릴 때 깜빡이지 않게.
        for s in self.steps:
            if s.get("born", 0) > self._seq:
                s["born"] = self._seq
        if self.sink is None:
            return None
        try:
            out = self.render_html()
            self.sink.markdown(out, unsafe_allow_html=True)
            return out
        except Exception as e:   # pragma: no cover - 시각화는 부가 기능
            print("InferenceTrace 렌더 실패: %s" % e)
            return None
