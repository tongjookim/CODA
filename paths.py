"""패키지 안에서 옛 기준 경로(chatbot/, www/)를 쓰는 모듈용 — 파일 위치가 바뀌어도 자료 경로는 그대로."""
import os

CHATBOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WWW_DIR = os.path.dirname(CHATBOT_DIR)
