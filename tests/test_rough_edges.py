"""종이 끝 맞춤 테스트: 찾은 변이 실제 종이 끝보다 바깥에 놓인 변(닳거나 찢긴 끝)은 종이 끝 띠에서 픽셀마다 종이·덮개를 갈라 종이 모양을 맞춘다."""

import numpy as np

from auto_image_editor.first_search_model import BackgroundModel, PaperDetection, SideLine, polygon_to_mask, to_lab
from auto_image_editor.geometry import Line
from auto_image_editor.rough_edges import follow_rough_edges, overhang_profile

PX_PER_MM = 4.0
PAPER_BGR = (235, 240, 242)
COVER_BGR = (70, 70, 72)


def test_overhang_profile_straight_edge_is_none():
    """곧게 종이 끝에 맞는 변(±0.4mm)은 맞출 것이 없다."""
    edges = np.array([0.1, -0.1, 0.4, -0.4, 0.1, 0.1, -0.1, 0.4, 0.1, -0.4] * 5)
    assert overhang_profile(edges) is None


def test_overhang_profile_detects_edge_inside_line():
    """잰 종이 끝이 변에서 1.5mm 안쪽에 있으면(변이 바깥에 놓임) 다듬은 거리를 돌려준다."""
    edges = np.array([-1.6, -1.4, -1.5, -1.9, -1.1, -1.6, -1.4, -1.5, -1.6, -1.4] * 5)
    profile = overhang_profile(edges)
    assert profile is not None and abs(float(np.median(profile)) + 1.5) < 0.3


def test_overhang_profile_rejects_deep_band_and_jumps():
    """너무 깊이 들어간 것(복사본 띠·사진 테두리일 수 있음)과 두 값 사이를 뛰어다니는 것(무늬)은 종이 끝이 아니다."""
    deep = np.full(50, -5.0)
    assert overhang_profile(deep) is None
    jumping = np.array([0.0, -3.0] * 25)
    assert overhang_profile(jumping) is None
    sparse = np.array([np.nan] * 30 + [-1.5] * 20)
    assert overhang_profile(sparse) is None


def make_detection(real_box: tuple, quad_box: tuple, shape: tuple = (600, 480)) -> tuple:
    """덮개 위 종이(real_box)와, 찾은 네 변 사각형(quad_box)으로 문서 찾기 결과를 만든다. 상자 = (x0, y0, x1, y1)."""
    height, width = shape
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = COVER_BGR
    x0, y0, x1, y1 = real_box
    image[y0:y1, x0:x1] = PAPER_BGR
    qx0, qy0, qx1, qy1 = quad_box
    quad = np.array([[qx0, qy0], [qx1, qy0], [qx1, qy1], [qx0, qy1]], dtype=np.float64)
    paper_mask = polygon_to_mask(quad, shape)
    sides = {}
    for side, (first, second) in {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}.items():
        direction = quad[second] - quad[first]
        direction /= np.linalg.norm(direction)
        sides[side] = SideLine(side=side, line=Line(quad[first].copy(), direction), angle_deg=0.0, inlier_ratio=1.0,
                               span_mm=100.0, length_mm=100.0, valid=True)
    paper_lab = to_lab(np.array([[PAPER_BGR]], dtype=np.uint8))[0, 0]
    cover_lab = to_lab(np.array([[COVER_BGR]], dtype=np.uint8))[0, 0]
    detection = PaperDetection(
        paper_mask=paper_mask, component_mask=paper_mask.copy(), sides=sides, quad=quad, coarse_angle_deg=0.0,
        paper_lab=paper_lab, background=BackgroundModel(mean_lab=cover_lab, inverse_covariance=np.eye(3), color_bgr=COVER_BGR),
    )
    return image, detection


def test_side_outside_real_edge_is_fitted_to_paper():
    """아래 변이 실제 종이 끝보다 1.5mm 바깥에 놓였으면 종이 모양에서 그 사이 덮개가 빠지고, 맞는 변들은 그대로다.

    2026-11-10 실제 스캔 추가 세트 01·09·10번: 닳은 끝에서 변이 0.9~1.6mm 바깥에 놓여 덮개 띠가 결과에 남았다.
    """
    image, detection = make_detection((40, 40, 440, 520), (40, 40, 440, 526))
    fitted, rough, overhang = follow_rough_edges(detection, image, PX_PER_MM)
    assert rough == {}
    assert set(overhang) == {"bottom"} and abs(overhang["bottom"] - 1.5) < 0.5
    # 아래 덮개 1.5mm(행 520~526)가 종이에서 빠짐 (띠 양 끝 경계의 섞인 픽셀 한두 개는 남을 수 있다)
    assert (fitted.paper_mask[521:527] > 0).sum() < 0.01 * 401 * 6
    assert (fitted.paper_mask[516:520] > 0).sum() > 0.99 * 401 * 4  # 그 안쪽 종이는 그대로
    assert np.where(fitted.paper_mask.any(axis=1))[0][0] == 40  # 위 변은 그대로
    columns = np.where(fitted.paper_mask.any(axis=0))[0]
    assert columns[0] == 40 and columns[-1] == 440  # 좌우 변도 그대로 (사각형 마스크는 경계 포함)


def test_fitted_side_is_not_counted_as_rough_for_corners():
    """맞춘 변은 울퉁불퉁한 변(rough_sides)에 넣지 않는다: 그 변의 찢어진 모서리는 그대로 모서리로 본다."""
    image, detection = make_detection((40, 40, 440, 520), (40, 40, 440, 526))
    fitted, _, overhang = follow_rough_edges(detection, image, PX_PER_MM)
    assert overhang and fitted.rough_sides == ()
    assert fitted.rough_zone_mask is not None and fitted.rough_zone_mask.any()


def test_skipped_side_keeps_dark_band_as_paper():
    """어두운 띠를 종이로 보아 변을 옮긴 변(skip_overhang_sides)은 바깥에 놓였는지 보지 않는다."""
    image, detection = make_detection((40, 40, 440, 520), (40, 40, 440, 526))
    fitted, rough, overhang = follow_rough_edges(detection, image, PX_PER_MM, skip_overhang_sides=("bottom",))
    assert rough == {} and overhang == {}
    assert np.array_equal(fitted.paper_mask, detection.paper_mask)


def test_shadowed_paper_strip_is_not_cover():
    """변 안쪽의 띠가 덮개 색이 아니라 어두워진 종이(종이 위 그림자, 종이와 덮개의 중간 색)면 종이 모양을 바꾸지 않는다.

    2026-11-10 합성 broad_901 313번: 종이 위 그림자 띠를 덮개로 보아 위를 4.9mm 잘라 낱말이 잘렸다.
    """
    image, detection = make_detection((40, 40, 440, 526), (40, 40, 440, 526))
    image[518:526, 40:440] = (150, 155, 157)  # 아래 2mm가 그림자로 어두워진 종이 (덮개 L 29, 종이 L 95, 띠 L 63)
    fitted, rough, overhang = follow_rough_edges(detection, image, PX_PER_MM)
    assert rough == {} and overhang == {}
    assert np.array_equal(fitted.paper_mask, detection.paper_mask)


def test_side_with_shadow_band_is_not_fitted():
    """그림자 띠가 있는 변은 바깥에 놓였는지 보지 않는다 (종이 위 그림자가 종이 끝처럼 재어진다)."""
    from dataclasses import replace
    image, detection = make_detection((40, 40, 440, 520), (40, 40, 440, 526))
    sides = dict(detection.sides)
    sides["bottom"] = replace(sides["bottom"], has_shadow=True, shadow_width_mm=1.5)
    detection = replace(detection, sides=sides)
    fitted, rough, overhang = follow_rough_edges(detection, image, PX_PER_MM)
    assert overhang == {} and np.array_equal(fitted.paper_mask, detection.paper_mask)
