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


# ---- 종이와 덮개 색이 비슷한 문서의 가장자리 얼룩 (2026-11-12 사용자가 보낸 2장) ----
LOW_PAPER_BGR = (190, 228, 244)   # 누런 종이
LOW_COVER_BGR = (160, 205, 222)   # 종이와 비슷한 황갈색 덮개 (색 차이 ΔE 약 9)
STAIN_BGR = (120, 170, 195)       # 종이 가장자리의 얼룩 (덮개보다도 어둡다)


def make_low_contrast_detection(top_edge_wave_px: float = 0.0, stains: bool = False) -> tuple:
    """황갈색 덮개 위의 누런 종이 (색이 비슷함). 돌려주는 값: (이미지, 문서 찾기 결과).

    top_edge_wave_px: 위 종이 끝을 이 폭(px)으로 물결치게 한다 (진짜 울퉁불퉁한 끝). stains: 위 종이 끝 안쪽에 얼룩을 둔다 (종이 끝은 곧다).
    """
    shape = (600, 480)
    image, detection = make_detection((60, 80, 420, 520), (60, 80, 420, 520), shape)
    image[:] = LOW_COVER_BGR
    image[80:520, 60:420] = LOW_PAPER_BGR
    # CASE: 위 종이 끝이 물결침 → 물결 골짜기마다 덮개가 종이 사각형 안으로 들어온다
    if top_edge_wave_px > 0:
        for x in range(60, 420):
            depth = int(round(top_edge_wave_px * (0.5 + 0.5 * np.sin((x - 60) / 9.0))))
            image[80:80 + depth, x] = LOW_COVER_BGR
    # CASE: 위 종이 끝 안쪽에 얼룩 → 종이 끝에서 12~20px 깊이까지, 군데군데
    if stains:
        for x0, depth in ((75, 18), (130, 12), (190, 20), (250, 14), (305, 19), (365, 13)):
            image[80:80 + depth, x0:x0 + 34] = STAIN_BGR
    paper_lab = to_lab(np.array([[LOW_PAPER_BGR]], dtype=np.uint8))[0, 0]
    cover_lab = to_lab(np.array([[LOW_COVER_BGR]], dtype=np.uint8))[0, 0]
    detection.paper_lab = paper_lab
    detection.background = BackgroundModel(mean_lab=cover_lab, inverse_covariance=np.eye(3), color_bgr=LOW_COVER_BGR)
    return image, detection


def test_edge_stains_on_low_contrast_paper_are_not_cover():
    """종이와 덮개 색이 비슷할 때 종이 가장자리의 얼룩(덮개보다 어두움)은 덮개가 아니다 → 곧은 종이 끝을 울퉁불퉁하다고 보지 않고 종이를 깎지 않는다."""
    image, detection = make_low_contrast_detection(stains=True)
    fitted, rough, overhang = follow_rough_edges(detection, image, PX_PER_MM)
    assert rough == {} and overhang == {}, (rough, overhang)
    assert (fitted.paper_mask == detection.paper_mask).all()


def test_really_wavy_edge_on_low_contrast_paper_is_still_followed():
    """같은 색 차이에서도 종이 끝이 정말 물결치면(골짜기에 덮개 색이 보임) 울퉁불퉁한 변으로 보고 종이 끝을 따른다."""
    image, detection = make_low_contrast_detection(top_edge_wave_px=14.0)
    fitted, rough, _ = follow_rough_edges(detection, image, PX_PER_MM)
    assert "top" in rough, rough
    assert fitted.paper_mask[84, 131] == 0   # 물결 골짜기(덮개가 14px 들어온 곳)는 종이에서 빠진다


def test_edge_stains_are_not_cover_even_on_side_with_shadow_band():
    """그림자 띠를 찾은 변에서도 종이 가장자리의 어두운 때는 덮개가 아니다 → 종이를 깎지 않는다.

    2026-11-12 실제 4차 11번: 위 변에 그림자 띠가 잡히는데, 그 변에서만 '덮개에 가까운 색은 덮개'로 보면 위 빈 종이 약 7mm를 깎았다.
    (종이 밖 그림자와 종이 가장자리의 때는 색만으로 가를 수 없어, 그림자 띠를 조금 남기더라도 종이를 지키는 쪽을 택했다)
    """
    from dataclasses import replace
    image, detection = make_low_contrast_detection(stains=True)
    sides = dict(detection.sides)
    sides["top"] = replace(sides["top"], has_shadow=True, shadow_width_mm=2.0)
    detection = replace(detection, sides=sides)
    fitted, rough, overhang = follow_rough_edges(detection, image, PX_PER_MM)
    assert rough == {} and overhang == {}, (rough, overhang)
    assert (fitted.paper_mask == detection.paper_mask).all()
