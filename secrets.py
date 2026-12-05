"""비밀값 읽기 — 코드에 비밀값을 두지 않는다.

우선순위: 환경변수 > 비밀 파일 /home/robots/www/data/secrets/chatbot.json (root 0600, env CODA_SECRETS_FILE 로 변경).
없으면 default(기본 빈 문자열)를 돌려준다 — 호출측은 빈 값이면 해당 기능을 '닫힌' 상태로 둬야 한다.

    from coda_engine.secrets import get_secret
    get_secret("WP_OAUTH_DLREPORT_CLIENT_SECRET")
"""
import json
import os

SECRETS_FILE = os.environ.get("CODA_SECRETS_FILE", "/home/robots/www/data/secrets/chatbot.json")
_cache = None


def _file_values():
    global _cache
    if _cache is None:
        try:
            with open(SECRETS_FILE, encoding="utf-8") as f:
                _cache = json.load(f)
        except Exception:
            _cache = {}
    return _cache


def get_secret(name, default=""):
    v = os.environ.get(name)
    if v:
        return v
    v = _file_values().get(name)
    return str(v) if v else default
