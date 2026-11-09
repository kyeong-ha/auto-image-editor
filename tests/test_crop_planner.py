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


def text_under_left_shadow() -> tuple:
    """왼쪽 그림자 띠(x 20~40) 안에 글자가 있는 직사각형 종이(x 40~260)와 그림자 띠 마스크."""
    mask = np.zeros((400, 300), dtype=np.uint8)
    mask[50:350, 40:260] = 255
    shadow = np.zeros_like(mask)
    shadow[50:350, 20:40] = 255
    text = np.array([[25, 200], [35, 200], [35, 210], [25, 210]], dtype=np.float64)
    return mask, shadow, text


def test_shadow_left_for_text_is_not_far_background():
    """그림자 아래 글자 때문에 남긴 그림자 띠는 재보정 판단용 여백(종이에서 1mm 넘게 떨어진 여백)으로 세지 않는다."""
    mask, shadow, text = text_under_left_shadow()
    without_shadow = plan_crop_at_angle(mask, text, None, 0.0, PX_PER_MM, 1.0)
    with_shadow = plan_crop_at_angle(mask, text, None, 0.0, PX_PER_MM, 1.0, shadow_mask=shadow)
    assert without_shadow.text_constrained["left"]
    assert without_shadow.background_far_mm2 > 1.0
    assert with_shadow.background_far_mm2 <= 1.0


def test_no_angle_search_for_text_under_shadow():
    """그림자 아래 글자로 남은 여백만 있으면 기울기를 다시 맞추지 않는다 (그림자에 맞춰 문서를 기울이지 않도록)."""
    mask, shadow, text = text_under_left_shadow()
    plan = plan_crop(mask, text, None, 0.0, PX_PER_MM, 1.0, 1.0, 0.1, shadow_mask=shadow)
    assert plan.angle_adjust_deg == 0.0
    assert plan.rect[0] <= 25


def rotated_points(points: np.ndarray, angle_deg: float, center: tuple) -> np.ndarray:
    """점들을 center를 중심으로 angle_deg만큼 돌린다."""
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    return np.hstack([points, np.ones((len(points), 1))]) @ matrix.T


def page_with_left_edge_text(angle_deg: float) -> tuple:
    """A4 크기(약 200×290mm) 종이와 왼쪽 끝 1mm 안쪽의 세로 글자 줄을 angle_deg만큼 돌린다."""
    center = (800.0, 1000.0)
    paper = np.array([[200, 150], [1400, 150], [1400, 1850], [200, 1850]], dtype=np.float64)
    text = np.array([[206, 300], [215, 300], [215, 1700], [206, 1700]], dtype=np.float64)
    mask = np.zeros((2000, 1600), dtype=np.uint8)
    cv2.fillPoly(mask, [np.round(rotated_points(paper, angle_deg, center)).astype(np.int32)], 255)
    return mask, rotated_points(text, angle_deg, center)


def test_small_angle_error_is_recorrected():
    """기울기가 0.5° 틀려 끝 글자 때문에 쐐기 모양 여백이 남으면, 기울기를 다시 맞춰 여백을 없앤다."""
    mask, text = page_with_left_edge_text(0.5)
    base = plan_crop_at_angle(mask, text, None, 0.0, PX_PER_MM, 1.0)
    plan = plan_crop(mask, text, None, 0.0, PX_PER_MM, 1.0, 0.8, 0.1)
    assert base.text_constrained["left"] and base.background_far_mm2 > 1.0
    assert abs(abs(plan.angle_adjust_deg) - 0.5) <= 0.1
    assert plan.background_in_image_mm2 < base.background_in_image_mm2
    assert plan.paper_lost_mm2 < base.paper_lost_mm2


def test_torn_corner_does_not_tilt_document():
    """찢어진 모서리 때문에 남은 여백은 문서를 돌려도 종이만 더 잘라 내므로 기울기를 다시 맞추지 않는다."""
    mask = np.zeros((2000, 1600), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[200, 150], [1400, 150], [1400, 1850], [200, 1850]], dtype=np.int32)], 255)
    cv2.fillPoly(mask, [np.array([[200, 150], [900, 150], [200, 175]], dtype=np.int32)], 0)  # 위 변 왼쪽이 얕고 길게 찢어짐
    text = np.array([[1000, 155], [1300, 155], [1300, 170], [1000, 170]], dtype=np.float64)  # 오른쪽 위 끝 글자
    base = plan_crop_at_angle(mask, text, None, 0.0, PX_PER_MM, 1.0)
    plan = plan_crop(mask, text, None, 0.0, PX_PER_MM, 1.0, 0.8, 0.1)
    assert base.text_constrained["top"] and base.background_far_mm2 > 1.0
    # 돌리면 여백은 줄지만(213 → 109mm²) 잘려 나가는 종이가 훨씬 많이 늘어난다(45 → 1204mm²)
    turned = plan_crop_at_angle(mask, text, None, 0.8, PX_PER_MM, 1.0)
    assert turned.background_in_image_mm2 < 0.85 * base.background_in_image_mm2
    assert plan.angle_adjust_deg == 0.0


def torn_bottom_left_mask() -> np.ndarray:
    """왼쪽 아래 모서리가 크게 찢어진 직사각형 종이 (x 40~260, y 50~350, 찢어진 삼각형 변 길이 120px)."""
    mask = np.zeros((400, 300), dtype=np.uint8)
    mask[50:350, 40:260] = 255
    cv2.fillPoly(mask, [np.array([[40, 230], [40, 350], [160, 350]], dtype=np.int32)], 0)
    return mask


def test_side_stopped_by_numbering_keeps_the_paper():
    """여백을 줄이려 아랫변을 잘라 들어가다 넘버링 1mm에서 멈추면, 종이가 그 아래까지 있으므로 종이를 자르지 않는다."""
    numbering = np.array([[200, 300], [240, 300], [240, 312], [200, 312]], dtype=np.float64)
    plan = plan_crop_at_angle(torn_bottom_left_mask(), None, numbering, 0.0, PX_PER_MM, 1.0)
    assert plan.rect[3] == 350
    assert not plan.constrained["bottom"]


def test_numbering_at_paper_edge_still_gets_its_margin():
    """넘버링이 종이 끝에 붙어 있으면(종이 끝에서 잘라도 1mm가 안 되면) 종이 밖으로 넓혀 1mm를 남긴다."""
    mask = np.zeros((400, 300), dtype=np.uint8)
    mask[50:350, 40:260] = 255
    numbering = np.array([[200, 335], [240, 335], [240, 348], [200, 348]], dtype=np.float64)
    plan = plan_crop_at_angle(mask, None, numbering, 0.0, PX_PER_MM, 1.0)
    assert plan.rect[3] >= 348 + 1.0 * PX_PER_MM - 1


def wavy_bottom_paper(dip_depth_px: int, dip_width_px: int, dip_count: int, first_left: int = 100) -> np.ndarray:
    """아래 변을 따라 덮개가 들어온 곳(휜·닳은 종이 끝)이 dip_count개 있는 A4 비율 종이 마스크 (각 dip_width_px 너비, dip_depth_px 깊이, 150px 간격)."""
    paper = np.zeros((800, 600), dtype=np.uint8)
    paper[50:750, 50:550] = 255
    for index in range(dip_count):
        left = first_left + index * 150
        paper[750 - dip_depth_px:750, left:left + dip_width_px] = 0
    return paper


def test_blank_side_strip_is_trimmed():
    """변을 따라 남는 덮개 띠는 내용이 없으면 종이를 조금 잘라 없앤다 (요구사항 2026-11-08: 문서에 fit 하게).

    아래 변 덮개(12px 깊이, 줄의 7%)는 예전 기준(줄 종이의 10% 넘는 여백만 잘라 냄)으로는 남았다.
    """
    plan = plan_crop_at_angle(wavy_bottom_paper(12, 12, 3), None, None, 0.0, PX_PER_MM, 1.0, trim_max_mm=60 / PX_PER_MM)
    assert plan.rect[3] <= 750 - 12, plan.rect
    assert plan.background_mm2 < 0.1


def test_side_strip_without_trimming_keeps_whole_paper():
    """덮개 줄이기를 끄면(trim_max_mm 0) 줄 종이의 10% 미만인 덮개 띠를 없애려고 종이를 잘라 들어가지 않는다."""
    plan = plan_crop_at_angle(wavy_bottom_paper(12, 12, 3), None, None, 0.0, PX_PER_MM, 1.0)
    assert plan.rect == (50, 50, 550, 750)


def test_side_strip_trim_stops_at_text():
    """변 가까이에 글자가 있으면 글자 앞에서 멈춘다 (글자는 자르지 않는다)."""
    text = np.array([[300, 735], [400, 735], [400, 745], [300, 745]], dtype=np.float64)  # 아래 변 바로 위 글자 줄
    plan = plan_crop_at_angle(wavy_bottom_paper(12, 12, 3), text, None, 0.0, PX_PER_MM, 1.0, trim_max_mm=60 / PX_PER_MM)
    margin = int(0.5 * PX_PER_MM)
    assert plan.rect[3] >= 745 + margin, plan.rect


def test_deep_side_dip_is_trimmed_only_up_to_limit():
    """아래 변 가운데로 깊게 들어온 덮개(120px ≈ 20mm)는 정한 거리(60px)까지만 잘라 내고, 더 깊은 자리는 남긴다."""
    plan = plan_crop_at_angle(wavy_bottom_paper(120, 30, 1, first_left=285), None, None, 0.0, PX_PER_MM, 1.0, trim_max_mm=60 / PX_PER_MM)
    assert 750 - 61 <= plan.rect[3] <= 750 - 55, plan.rect


def test_punch_hole_is_not_trimmed():
    """종이에 둘러싸인 펀치 구멍은 종이 바깥과 이어지지 않아, 그 구멍을 없애려고 종이를 잘라 들어가지 않는다."""
    paper = np.zeros((800, 600), dtype=np.uint8)
    paper[50:750, 50:550] = 255
    for center_y in (300, 500):
        cv2.circle(paper, (50 + 70, center_y), 18, 0, -1)
    plan = plan_crop_at_angle(paper, None, None, 0.0, PX_PER_MM, 1.0, trim_max_mm=60 / PX_PER_MM)
    assert plan.rect == (50, 50, 550, 750)


def test_one_pixel_steps_along_straight_edge_are_not_trimmed():
    """곧은 종이 끝의 1픽셀 계단(래스터 잡음)은 잘라서 없앨 덮개로 세지 않아, 그 때문에 종이 끝 줄을 더 잘라 내지 않는다
    (2026-11-08 전체 회귀: 종이 끝까지 번진 그림을 0.4mm 잘랐다)."""
    paper = np.zeros((800, 600), dtype=np.uint8)
    paper[50:750, 50:550] = 255
    for left in range(80, 520, 60):
        paper[50, left:left + 4] = 0  # 위 끝 줄의 짧은 1픽셀 홈 (줄의 약 3%)
    plan = plan_crop_at_angle(paper, None, None, 0.0, PX_PER_MM, 1.0, trim_max_mm=60 / PX_PER_MM)
    assert plan.rect[1] == 50, plan.rect
