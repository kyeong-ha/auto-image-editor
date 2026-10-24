"""문자 인식 계산기(ONNX Runtime)가 사용 통계를 기록·전송하지 않는지 검사한다."""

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
