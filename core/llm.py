# -*- coding: utf-8 -*-
"""로컬 LLM 호출 공통 계층 — LM Studio(OpenAI 호환) 기본, Ollama 선택.

coda_agent·coda_appbuild·eval/harness2_tune 가 같은 함수로 부른다. 표준 라이브러리 전용.
반환은 Ollama 모양 {"message": {"content", "tool_calls"}, "prompt_eval_count"} 로 맞춰
호출부 코드를 거의 바꾸지 않는다.

환경변수:
  CODA_LLM_BACKEND   lmstudio(기본) | ollama
  CODA_LMSTUDIO_BASE 기본 http://127.0.0.1:1234   (뒤에 /v1 은 붙여도 됨)
  CODA_OLLAMA_BASE   기본 http://127.0.0.1:11434
  모델 이름이 비어 있거나 'auto' 이면 LM Studio 에 올라온 채팅 모델(임베딩 제외) 중 첫 번째를 쓴다.
"""
import json
import os
import re
import urllib.error
import urllib.request

BACKEND = os.environ.get("CODA_LLM_BACKEND", "auto").strip().lower()   # auto | lmstudio | ollama
LMSTUDIO_BASE = re.sub(r"/v1/?$", "", os.environ.get("CODA_LMSTUDIO_BASE", "http://127.0.0.1:1234").rstrip("/"))
OLLAMA_BASE = os.environ.get("CODA_OLLAMA_BASE", os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434")).rstrip("/")


def base_url():
    return OLLAMA_BASE if BACKEND == "ollama" else LMSTUDIO_BASE


def label(be=None):
    be = be or BACKEND
    return "Ollama" if be == "ollama" else ("LM Studio" if be == "lmstudio" else "LM Studio→Ollama")


def order():
    """시도 순서. auto = LM Studio 에 채팅 모델이 있으면 먼저, 실패·없음이면 Ollama."""
    if BACKEND == "ollama":
        return ["ollama"]
    if BACKEND == "lmstudio":
        return ["lmstudio"]
    return ["lmstudio", "ollama"]


def list_models():
    """LM Studio 에 있는 채팅 모델 id 목록(임베딩 제외). 실패하면 []."""
    try:
        with urllib.request.urlopen(LMSTUDIO_BASE + "/v1/models", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8")).get("data") or []
    except Exception:
        return []
    return [m["id"] for m in data if m.get("id") and "embed" not in m["id"].lower()]


def resolve_model(model, be=None):
    """LM Studio: 이름이 없거나 auto 면 첫 채팅 모델. Ollama: 그대로."""
    if (be or BACKEND) == "ollama":
        return model
    if model and model.lower() != "auto":
        return model
    ms = list_models()
    if not ms:
        raise RuntimeError("LM Studio 에 채팅 모델이 없습니다(%s). 모델을 받아 로드하거나 "
                           "CODA_LLM_BACKEND=ollama 로 되돌리세요." % LMSTUDIO_BASE)
    return ms[0]


def _oa_messages(messages):
    """Ollama 식 메시지 → OpenAI 식(도구 호출 인자는 문자열, tool 메시지는 tool_call_id)."""
    out, pending, n = [], [], 0
    for m in messages:
        m = {k: v for k, v in m.items() if v is not None}
        if m.get("role") == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                n += 1
                fn = dict(tc.get("function") or {})
                a = fn.get("arguments", {})
                fn["arguments"] = a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)
                fn.pop("index", None)
                tid = tc.get("id") or "call_%d" % n
                tcs.append({"id": tid, "type": "function", "function": fn})
                pending.append(tid)
            m["tool_calls"] = tcs
            m["content"] = m.get("content") or ""
        elif m.get("role") == "tool":
            m.pop("tool_name", None)
            m["tool_call_id"] = m.get("tool_call_id") or (pending.pop(0) if pending else "call_0")
        out.append(m)
    return out


def _http(url, payload, timeout, stream=False):
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def _chat_one(be, messages, model, tools, max_tokens, temperature, json_mode, num_ctx, timeout, keep_alive, extra_options):
    try:
        if be == "ollama":
            opts = {"temperature": temperature}
            if max_tokens is not None:
                opts["num_predict"] = max_tokens
            if num_ctx:
                opts["num_ctx"] = num_ctx
            opts.update(extra_options or {})
            p = {"model": model, "messages": messages, "stream": False, "options": opts}
            if keep_alive:
                p["keep_alive"] = keep_alive
            if tools:
                p["tools"] = tools
            if json_mode:
                p["format"] = "json"
            with _http(OLLAMA_BASE + "/api/chat", p, timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        p = {"model": resolve_model(model, "lmstudio"), "messages": _oa_messages(messages),
             "stream": False, "temperature": temperature}
        if max_tokens is not None:
            p["max_tokens"] = max_tokens
        if tools:
            p["tools"] = tools
        if json_mode:
            p["response_format"] = {"type": "text"}   # LM Studio 는 json_object 미지원 모델이 있어 프롬프트로 요구
        with _http(LMSTUDIO_BASE + "/v1/chat/completions", p, timeout) as r:
            d = json.loads(r.read().decode("utf-8"))
        msg = ((d.get("choices") or [{}])[0].get("message")) or {}
        return {"message": {"role": "assistant", "content": msg.get("content") or "",
                            "tool_calls": msg.get("tool_calls") or None},
                "prompt_eval_count": (d.get("usage") or {}).get("prompt_tokens")}
    except urllib.error.HTTPError as e:
        raise RuntimeError("%s %s: %s" % (label(be), e.code, e.read().decode("utf-8", "replace")[:300]))
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError("%s 연결 실패(%s): %s" % (label(be), OLLAMA_BASE if be == "ollama" else LMSTUDIO_BASE, e))


def _stream_one(be, messages, model, on_token, max_tokens, temperature, num_ctx, timeout, keep_alive, extra_options):
    out = []
    try:
        if be == "ollama":
            opts = {"temperature": temperature}
            if max_tokens is not None:
                opts["num_predict"] = max_tokens
            if num_ctx:
                opts["num_ctx"] = num_ctx
            opts.update(extra_options or {})
            p = {"model": model, "messages": messages, "stream": True, "options": opts}
            if keep_alive:
                p["keep_alive"] = keep_alive
            with _http(OLLAMA_BASE + "/api/chat", p, timeout) as r:
                for raw in r:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except ValueError:
                        continue
                    piece = (obj.get("message") or {}).get("content", "")
                    if piece:
                        out.append(piece)
                        on_token(piece)
                    if obj.get("done"):
                        break
            return "".join(out)
        p = {"model": resolve_model(model, "lmstudio"), "messages": _oa_messages(messages),
             "stream": True, "temperature": temperature}
        if max_tokens is not None:
            p["max_tokens"] = max_tokens
        with _http(LMSTUDIO_BASE + "/v1/chat/completions", p, timeout) as r:
            for raw in r:                                   # SSE: "data: {...}"
                raw = raw.strip()
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                piece = (((obj.get("choices") or [{}])[0].get("delta")) or {}).get("content") or ""
                if piece:
                    out.append(piece)
                    on_token(piece)
        return "".join(out)
    except urllib.error.HTTPError as e:
        raise RuntimeError("%s %s: %s" % (label(be), e.code, e.read().decode("utf-8", "replace")[:300]))
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError("%s 연결 실패(%s): %s" % (label(be), OLLAMA_BASE if be == "ollama" else LMSTUDIO_BASE, e))


def chat(messages, model, tools=None, max_tokens=None, temperature=0.2, json_mode=False,
         num_ctx=None, timeout=600, keep_alive=None, extra_options=None, ollama_model=None):
    """한 번 호출해 Ollama 모양 응답을 돌려준다. 실패는 RuntimeError.
    auto 면 LM Studio → (모델 없음·연결 실패·오류) → Ollama(ollama_model, 없으면 model)."""
    errs = []
    for be in order():
        m = (ollama_model or model) if be == "ollama" else model
        try:
            return _chat_one(be, messages, m, tools, max_tokens, temperature, json_mode,
                             num_ctx, timeout, keep_alive, extra_options)
        except RuntimeError as e:
            errs.append(str(e))
    raise RuntimeError(" / ".join(errs))


def chat_stream(messages, model, on_token, max_tokens=None, temperature=0.2, num_ctx=None,
                timeout=600, keep_alive=None, extra_options=None, ollama_model=None):
    """도구 없는 스트리밍. 토큰을 on_token(str)로 흘리고 전체 글을 반환(auto 폴백은 chat 과 같음)."""
    errs = []
    for be in order():
        m = (ollama_model or model) if be == "ollama" else model
        got = []
        try:
            return _stream_one(be, messages, m, lambda t: (got.append(t), on_token(t)), max_tokens,
                               temperature, num_ctx, timeout, keep_alive, extra_options)
        except RuntimeError as e:
            if got:                      # 이미 흘린 뒤의 실패는 다시 시도하지 않는다(중복 출력 방지)
                raise
            errs.append(str(e))
    raise RuntimeError(" / ".join(errs))
