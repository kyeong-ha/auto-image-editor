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


def test_whole_image_result_cuts_copy_bands_only(tmp_path):
    """끝까지 처리하면 복사 띠(위·왼쪽·아래)만 안쪽 끝에서 잘려 나가고 글줄은 모두 남는다. 참고에 '이미지 전체'와 잘라 낸 변이 적힌다."""
    path = tmp_path / "복사본.jpg"
    cv2.imwrite(str(path), make_copy_like_image(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    result = process_loaded(read_image(path, 300), Settings(), NumberingReader(), path)
    assert not any("이미지 전체" in reason for reason in result.reasons), result.reasons
    note = next(n for n in result.notes if "이미지 전체를 문서로 봄" in n)
    assert "복사 띠를 안쪽 끝에서 잘라냄" in note and "위" in note and "왼쪽" in note and "아래" in note, note
    assert abs(result.paper_angle_deg) < 0.3  # 합성 복사본은 기울지 않았다
    width, height = result.geometry["output_size"]
    # 위 띠(150px)·아래 띠(2400-2250)·왼쪽 띠(110px)가 잘려 나가고 오른쪽은 그대로
    assert height <= HEIGHT - 150 - 150 + 20 and width <= WIDTH - 110 + 20, (width, height)
    # 글줄(x 300~1500, y 400~1300)과 표(y 1500~1900)는 모두 남아 있다
    from auto_image_editor.geometry import transform_points
    matrix = result.geometry["output_matrix"]
    corners = transform_points(matrix, [[300, 400], [1500, 400], [1500, 1900], [300, 1900]])
    assert corners[:, 0].min() >= -1 and corners[:, 1].min() >= -1
    assert corners[:, 0].max() <= width + 1 and corners[:, 1].max() <= height + 1


def test_copy_band_with_text_outside_is_kept(tmp_path):
    """띠와 이미지 끝 사이에 글자(복사기 바닥글)가 있으면 그 변의 띠는 자르지 않는다."""
    from auto_image_editor.whole_image import find_copy_bands

    image = make_copy_like_image()
    cv2.rectangle(image, (300, 2360), (900, 2385), (20, 20, 20), -1)  # 아래 띠 밑의 바닥글
    detection, work, px_per_mm = first_search_of(image)
    assert document_fills_image(detection, work, px_per_mm)[0]
    whole = whole_image_detection(detection, work, px_per_mm, "시험")
    depths, band_mask, skipped = find_copy_bands(whole, work, px_per_mm)
    assert "top" in depths and "left" in depths and "bottom" not in depths, (depths, skipped)
    assert "bottom" in skipped


def test_text_angle_matches_known_tilt():
    """합성 문서의 글줄로 잰 기울기는 실제 기울기와 0.3° 안에서 맞고, 부호도 같다 (가로쓰기·세로 투영 모두 포함)."""
    from auto_image_editor.whole_image import estimate_text_angle

    for truth_angle in (2.0, -3.0):
        image, truth = generate_sample(SampleOptions(angle_deg=truth_angle, paper_color_name="white", background_color_name="black"), seed=5)
        work = make_work_image(image, 300.0, 150.0)
        lightness = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * 100 / 255
        paper = cv2.dilate((lightness > 80).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ink = ((lightness < 60) & paper).astype(np.uint8) * 255
        angle, peak = estimate_text_angle(ink, 150.0 / 25.4)
        assert abs(angle - truth["paper_angle_deg"]) < 0.3, (angle, truth["paper_angle_deg"])
        assert peak > 1.5
