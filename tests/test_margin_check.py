"""결과에 남는 여백 깊이 측정 테스트 (찾은 문서 바깥까지 잘라 여백이 1.5mm 이상 남으면 검수필요로 보내는 기준에 쓰인다)."""

import cv2
import numpy as np
import pytest

from auto_image_editor.crop_planner import make_rotated_frame
from auto_image_editor.pipeline import margin_depth_mm

PX_PER_MM = 150 / 25.4


def paper_mask() -> np.ndarray:
    """기울지 않은 직사각형 종이 (x 100~500, y 100~700)."""
    mask = np.zeros((800, 600), dtype=np.uint8)
    mask[100:700, 100:500] = 255
    return mask


def test_no_margin_when_crop_is_inside_paper():
    """종이 안쪽만 자르면 여백이 없다."""
    mask = paper_mask()
    frame = make_rotated_frame(mask.shape, 0.0)
    assert margin_depth_mm(mask, frame, (100, 100, 500, 700), PX_PER_MM) == 0.0


def test_margin_depth_is_distance_from_paper():
    """한 변을 종이 밖으로 2mm 넓히면 여백 깊이는 약 2mm다."""
    mask = paper_mask()
    frame = make_rotated_frame(mask.shape, 0.0)
    extra = int(round(2.0 * PX_PER_MM))
    depth = margin_depth_mm(mask, frame, (100 - extra, 100, 500, 700), PX_PER_MM)
    assert depth == pytest.approx(2.0, abs=0.2)


def test_torn_corner_left_in_crop_is_margin():
    """자르지 못하고 남긴 찢어진 모서리(종이가 없는 삼각형)는 여백으로 잰다."""
    mask = paper_mask()
    cv2.fillPoly(mask, [np.array([[100, 100], [160, 100], [100, 160]], dtype=np.int32)], 0)
    frame = make_rotated_frame(mask.shape, 0.0)
    depth = margin_depth_mm(mask, frame, (100, 100, 500, 700), PX_PER_MM)
    # 직각 삼각형 꼭짓점에서 빗변까지 거리 = 60 / √2 ≈ 42px ≈ 7.2mm
    assert depth == pytest.approx(60 / np.sqrt(2) / PX_PER_MM, abs=0.3)


def test_area_outside_image_counts_as_margin():
    """원본 이미지 밖(여백 색으로 채우는 부분)까지 자르면 그 부분도 여백이다."""
    mask = np.zeros((300, 300), dtype=np.uint8)
    mask[:, :] = 255  # 문서가 이미지 전체를 덮음 (이미지 끝에 걸림)
    frame = make_rotated_frame(mask.shape, 0.0)
    extra = int(round(3.0 * PX_PER_MM))
    depth = margin_depth_mm(mask, frame, (-extra, 0, 300, 300), PX_PER_MM)
    assert depth == pytest.approx(3.0, abs=0.3)


def test_margin_inside_allowed_box_is_not_counted():
    """allowed_boxes 안(찾은 종이를 감싸는 직사각형 = 문서 모양 때문에 남는 여백)은 여백으로 세지 않는다."""
    mask = paper_mask()
    cv2.fillPoly(mask, [np.array([[100, 100], [160, 100], [100, 160]], dtype=np.int32)], 0)
    frame = make_rotated_frame(mask.shape, 0.0)
    assert margin_depth_mm(mask, frame, (100, 100, 500, 700), PX_PER_MM, allowed_boxes=((100, 100, 500, 700),)) == 0.0
    # 그 직사각형 바깥까지 자르면 그 부분만 잰다
    extra = int(round(2.0 * PX_PER_MM))
    depth = margin_depth_mm(mask, frame, (100 - extra, 100, 500, 700), PX_PER_MM, allowed_boxes=((100, 100, 500, 700),))
    assert depth == pytest.approx(2.0, abs=0.2)
