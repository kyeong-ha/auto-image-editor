"""오프라인 동작 검사: 네트워크 없이 OCR이 동작하고, 사용 통계를 기록·전송하지 않는다."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

PROBE = """
import numpy as np
from auto_image_editor.numbering_reader import NumberingReader
reader = NumberingReader(threads=1)
reader.read_items(np.full((64, 256, 3), 255, np.uint8))
"""


@pytest.mark.skipif(sys.platform == "win32", reason="Windows 판은 파일 대신 Windows 진단 데이터로 기록하므로 이 방법으로 검사할 수 없음")
def test_no_telemetry_storage(tmp_path):
    """OCR을 써도 ONNX Runtime이 전송 대기용 사용 통계 파일(기기 ID, 이벤트 저장소)을 만들지 않는다."""
    environment = dict(os.environ, HOME=str(tmp_path), XDG_CACHE_HOME=str(tmp_path / ".cache"))
    environment.pop("ORT_DISABLE_TELEMETRY", None)  # 프로그램 코드가 스스로 끄는지 확인
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, "-c", PROBE], cwd=root, env=environment, check=True, timeout=300)
    created = [path.name for path in tmp_path.rglob("*") if path.is_file()]
    assert created == [], created


NETWORK_BLOCKED_PROBE = """
import socket

import cv2
import numpy as np

attempts = []


def blocked(*args, **kwargs):
    \"\"\"네트워크 연결 시도를 기록하고 막는다.\"\"\"
    attempts.append(args[1:] if args else kwargs)
    raise OSError("이 테스트에서는 네트워크를 쓸 수 없음")


socket.socket.connect = blocked
socket.socket.connect_ex = blocked
socket.create_connection = blocked
socket.getaddrinfo = blocked

from auto_image_editor.numbering_reader import NumberingReader

image = np.full((120, 420, 3), 235, np.uint8)
cv2.putText(image, "12345", (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (40, 40, 40), 5, cv2.LINE_AA)
items = NumberingReader(threads=1).read_items(image)
assert attempts == [], attempts
print("READ:" + "|".join(item.text or "" for item in items))
"""


def test_ocr_works_without_network(tmp_path):
    """네트워크를 완전히 막아도 OCR이 동작하고, 연결 시도가 한 번도 없다 (모델·글자 사전은 프로그램 안에 있음)."""
    environment = dict(os.environ, HOME=str(tmp_path), XDG_CACHE_HOME=str(tmp_path / ".cache"))
    root = Path(__file__).resolve().parents[1]
    finished = subprocess.run(
        [sys.executable, "-c", NETWORK_BLOCKED_PROBE], cwd=root, env=environment,
        capture_output=True, text=True, encoding="utf-8", timeout=300,
    )
    assert finished.returncode == 0, finished.stderr
    assert "READ:" in finished.stdout and "12345" in finished.stdout, finished.stdout
