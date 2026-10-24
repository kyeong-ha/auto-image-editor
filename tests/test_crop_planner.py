"""자르기 영역 계산 테스트 (단순한 도형 마스크로)."""

import cv2
import numpy as np

from auto_image_editor.crop_planner import plan_crop, plan_crop_at_angle

PX_PER_MM = 150 / 25.4


def trapezoid_mask() -> np.ndarray:
    """윗변이 짧은 사다리꼴 종이 (왼쪽 위 모서리가 20px 안쪽)."""
    mask = np.zeros((400, 300), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[70, 50], [250, 50], [250, 350], [50, 350]], dtype=np.int32)], 255)
    return mask


def test_rectangle_is_cropped_to_paper():
    """직사각형 종이는 종이 끝에 딱 맞게 자른다."""
    mask = np.zeros((400, 300), dtype=np.uint8)
    mask[50:350, 40:260] = 255
    plan = plan_crop_at_angle(mask, None, None, 0.0, PX_PER_MM, 1.0)
    assert plan.rect == (40, 50, 260, 350)
    assert plan.background_mm2 == 0


def test_blank_trapezoid_wing_is_cut():
    """글자가 없는 사다리꼴 날개는 잘라낸다 (여백이 남지 않게)."""
    plan = plan_crop_at_angle(trapezoid_mask(), None, None, 0.0, PX_PER_MM, 1.0)
    x0 = plan.rect[0]
    assert x0 >= 60  # 날개(50~70) 대부분을 잘라냄


def test_text_in_trapezoid_wing_is_kept():
    """날개에 글자가 있으면 여백이 남더라도 글자를 살린다."""
    text = np.array([[53, 300], [60, 300], [60, 310], [53, 310]], dtype=np.float64)
    plan = plan_crop_at_angle(trapezoid_mask(), text, None, 0.0, PX_PER_MM, 1.0, text_margin_mm=0.0)
    assert plan.rect[0] <= 53
    assert plan.constrained["left"]


def test_numbering_keeps_one_mm_margin():
    """넘버링 상하좌우에 1mm가 남아야 한다 (종이 밖이라도)."""
    mask = np.zeros((400, 300), dtype=np.uint8)
    mask[50:350, 40:260] = 255
    numbering = np.array([[230, 340], [258, 340], [258, 349], [230, 349]], dtype=np.float64)
    plan = plan_crop_at_angle(mask, None, numbering, 0.0, PX_PER_MM, 1.0)
    margin = 1.0 * PX_PER_MM
    assert plan.rect[2] >= 258 + margin - 1
    assert plan.rect[3] >= 349 + margin - 1
    assert plan.numbering_outside_paper


def test_angle_search_stays_within_one_degree():
    """기울기 재보정은 ±1° 안에서만 한다."""
    text = np.array([[53, 300], [60, 300], [60, 310], [53, 310]], dtype=np.float64)
    plan = plan_crop(trapezoid_mask(), text, None, 0.0, PX_PER_MM, 1.0, 1.0, 0.1)
    assert abs(plan.angle_adjust_deg) <= 1.0 + 1e-9
