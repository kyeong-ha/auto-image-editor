"""이미지 전체가 문서인 경우(흰 종이가 흰 바탕을 가득 채운 복사본) 판정 테스트 (2026-11-11 신규 세트 01번)."""

import cv2
import numpy as np
import pytest

from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.pipeline import ScaleMapping, make_work_image, process_loaded, run_first_search
from auto_image_editor.settings import STATUS_REVIEW, Settings
from auto_image_editor.whole_image import document_fills_image, whole_image_detection
from tools.make_synthetic import SampleOptions, generate_sample, save_sample

WIDTH, HEIGHT = 1792, 2400  # 300dpi 기준 약 152×203mm (실제 복사본과 같은 크기)


def make_copy_like_image() -> np.ndarray:
    """흰 바탕을 가득 채운 복사본처럼 생긴 이미지: 위·왼쪽·아래의 검은 복사 띠, 본문 글줄, 아래쪽 표."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    cv2.rectangle(image, (80, 60), (1700, 150), (0, 0, 0), -1)        # 위 검은 띠
    cv2.rectangle(image, (60, 60), (110, 2340), (0, 0, 0), -1)        # 왼쪽 검은 띠
    cv2.rectangle(image, (200, 2250), (1700, 2340), (0, 0, 0), -1)    # 아래 검은 띠
    # 본문 글줄 (짧은 낱말 상자들)
    rng = np.random.default_rng(3)
    for row in range(400, 1300, 60):
        x = 300
        while x < 1500:
            width = int(rng.integers(60, 160))
            cv2.rectangle(image, (x, row), (x + width, row + 28), (20, 20, 20), -1)
            x += width + 30
    # 아래쪽 표 (두꺼운 윗선 + 격자)
    cv2.rectangle(image, (300, 1500), (1600, 1540), (0, 0, 0), -1)
    for y in range(1540, 1900, 70):
        cv2.line(image, (300, y), (1600, y), (0, 0, 0), 3)
    for x in (300, 500, 1200, 1400, 1600):
        cv2.line(image, (x, 1500), (x, 1890), (0, 0, 0), 3)
    return image


def first_search_of(image: np.ndarray):
    """작업 이미지에서 1차 탐색 모델을 돌린다. 돌려주는 값: (문서 찾기 결과, 작업 이미지, 작업 이미지의 mm당 픽셀)."""
    settings = Settings()
    work = make_work_image(image, 300.0, settings.work_dpi)
    px_per_mm = 300.0 / 25.4 / ScaleMapping(image.shape, work.shape).factor
    detection = run_first_search(work, px_per_mm, settings.shadow_min_width_mm, settings.low_contrast_review_score)
    return detection, work, px_per_mm


def test_copy_filling_white_background_is_whole_image():
    """흰 바탕을 가득 채운 복사본은 찾은 종이(검은 띠·표) 밖에 글줄이 넓게 남아 이미지 전체를 문서로 본다."""
    detection, work, px_per_mm = first_search_of(make_copy_like_image())
    fills, detail = document_fills_image(detection, work, px_per_mm)
    assert fills, detail
    assert "밖 잉크" in detail and "밖까지 퍼짐" in detail
    whole = whole_image_detection(detection, work, px_per_mm, detail)
    assert whole.paper_mask.min() == 255 and whole.whole_image_reason == detail
    assert all(not side.valid for side in whole.sides.values()) and whole.coarse_angle_deg == 0.0


def test_normal_document_is_not_whole_image(tmp_path):
    """덮개와 색이 다른 보통 문서는 찾은 외곽을 그대로 쓴다 (이미지 전체로 보지 않는다)."""
    image, truth = generate_sample(SampleOptions(), seed=11)
    detection, work, px_per_mm = first_search_of(image)
    fills, detail = document_fills_image(detection, work, px_per_mm)
    assert not fills and detail == ""


def test_whole_image_result_keeps_entire_scan(tmp_path):
    """끝까지 처리하면 자르지 않은 원본 크기 그대로 나오고, 사유에 '이미지 전체'가 적혀 검수필요가 된다."""
    path = tmp_path / "복사본.jpg"
    cv2.imwrite(str(path), make_copy_like_image(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    result = process_loaded(read_image(path, 300), Settings(), NumberingReader(), path)
    assert result.status == STATUS_REVIEW
    assert any("이미지 전체를 자르지 않고 둠" in reason for reason in result.reasons), result.reasons
    assert result.paper_angle_deg == 0.0
    width, height = result.geometry["output_size"]
    assert abs(width - WIDTH) <= 2 and abs(height - HEIGHT) <= 2
