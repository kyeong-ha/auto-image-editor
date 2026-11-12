"""이미지 전체가 문서인 경우(흰 종이가 흰 바탕을 가득 채운 복사본 등) 알아보기.

종이와 덮개 색이 같으면 1차 탐색 모델은 '덮개와 다른 색' 덩어리(검은 복사 띠·표)를 종이로 잡는다. 그 밖에 잉크(글자)가 넓고 멀리
남아 있으면 찾은 외곽이 틀린 것이므로, 이미지 전체를 문서로 보고 자르지 않은 채 검수필요로 보낸다 (2026-11-11 신규 세트 01번).
"""
from dataclasses import replace

import cv2
import numpy as np

from .first_search_model import SIDES, PaperDetection, SideLine
from .geometry import Line

# 종이 색과 덮개 색 차이(ΔE)가 이보다 작으면 색으로 종이를 가를 수 없다 (실제 복사본: ΔE 0.3)
SAME_COLOR_MAX_DELTA_E = 3.0
# 찾은 '종이'가 밝은 덮개(L 80 이상) 위의 어두운(덮개보다 L 40 넘게) 작은 조각(이미지의 30% 이하)이면,
# 검은 복사 띠·테두리를 종이로 잘못 잡은 것일 수 있다 (흰 종이와 흰 덮개는 가를 수 없어 띠만 '덮개와 다른 색'으로 남는다)
BRIGHT_COVER_MIN_L = 80.0
DARK_FRAGMENT_MIN_DARKNESS_L = 40.0
DARK_FRAGMENT_MAX_AREA_RATIO = 0.3
# 종이·덮개 중 밝은 쪽보다 L이 이만큼 어두우면 잉크로 본다
INK_MIN_DARKNESS_L = 35.0
# 종이 모양 바로 바깥 이 폭(mm)은 종이 끝 그림자·번짐이라 밖 잉크로 세지 않는다
OUTSIDE_GAP_MM = 2.0
# 찾은 종이 밖 잉크가 이 넓이(mm²) 이상이어야 '밖에 글이 있다'고 본다 (실제 복사본 3,508mm², 글줄 몇 줄이면 수백 mm²)
OUTSIDE_INK_MIN_AREA_MM2 = 300.0
# 밖 잉크의 90%가 종이 모양에서 이 거리(mm) 안에 있으면 겹친 문서·얼룩이지 '밖에 퍼진 글자'가 아니다
OUTSIDE_INK_MIN_EXTENT_MM = 30.0


def ink_inside_and_outside(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """잉크 마스크를 찾은 종이 안·밖으로 나눈다. 잉크는 종이·덮개 중 밝은 쪽보다 뚜렷이 어두운 픽셀이다.

    돌려주는 값: (안 잉크 마스크, 밖 잉크 마스크, 밖 잉크 픽셀마다 종이 모양에서의 거리(mm)).
    """
    lab = detection.corrected_lab(work_bgr)
    reference_l = max(float(detection.paper_lab[0]), float(detection.background.mean_lab[0]))
    ink = (lab[..., 0] < reference_l - INK_MIN_DARKNESS_L).astype(np.uint8) * 255
    gap = max(1, int(round(OUTSIDE_GAP_MM * px_per_mm)))
    near_paper = cv2.dilate(detection.paper_mask, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    inside = cv2.bitwise_and(ink, detection.paper_mask)
    outside = cv2.bitwise_and(ink, cv2.bitwise_not(near_paper))
    distance_mm = cv2.distanceTransform(cv2.bitwise_not(detection.paper_mask), cv2.DIST_L2, 5) / px_per_mm
    return inside, outside, distance_mm[outside > 0]


def document_fills_image(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """이미지 전체를 문서로 봐야 하는지 판정한다. 돌려주는 값: (판정, 사람이 읽을 설명)."""
    # CASE 1: 2차 탐색 모델이나 한 변 그림자(경계선)로 외곽을 확실히 찾음 → 그 외곽을 믿는다
    if detection.found_by_second_search or detection.shadow_anchored:
        return False, ""
    paper_l = float(detection.paper_lab[0])
    cover_l = float(detection.background.mean_lab[0])
    delta_e = float(np.linalg.norm(np.asarray(detection.paper_lab, dtype=float) - np.asarray(detection.background.mean_lab, dtype=float)))
    area_ratio = cv2.countNonZero(detection.paper_mask) / float(detection.paper_mask.size)
    same_color = delta_e < SAME_COLOR_MAX_DELTA_E
    dark_fragment = (cover_l >= BRIGHT_COVER_MIN_L and paper_l <= cover_l - DARK_FRAGMENT_MIN_DARKNESS_L
                     and area_ratio <= DARK_FRAGMENT_MAX_AREA_RATIO)
    # CASE 2: 종이와 덮개 색이 다르고, 찾은 종이가 밝은 덮개 위의 작은 어두운 조각도 아님 → 색으로 가른 외곽을 믿는다
    if not same_color and not dark_fragment:
        return False, ""
    inside, outside, distances_mm = ink_inside_and_outside(detection, work_bgr, px_per_mm)
    mm2 = px_per_mm ** 2
    inside_area = cv2.countNonZero(inside) / mm2
    outside_area = cv2.countNonZero(outside) / mm2
    extent_mm = float(np.percentile(distances_mm, 90)) if distances_mm.size else 0.0
    # CASE 3: 찾은 종이 밖에 잉크가 넓고 멀리까지 퍼져 있음 → 외곽이 틀렸다 (이미지 전체가 문서)
    if outside_area >= OUTSIDE_INK_MIN_AREA_MM2 and extent_mm >= OUTSIDE_INK_MIN_EXTENT_MM:
        # CASE 3-1: 종이와 덮개가 같은 색
        if same_color:
            why = f"종이·덮개 색 차이 ΔE {delta_e:.1f}"
        # CASE 3-2: 찾은 종이가 밝은 덮개 위의 어두운 조각 (검은 복사 띠 등)
        else:
            why = f"찾은 종이가 밝은 바탕 위 어두운 조각 (L {paper_l:.0f}, 이미지의 {area_ratio * 100:.0f}%)"
        return True, f"{why}, 찾은 종이 밖 잉크 {outside_area:.0f}mm² (안 {inside_area:.0f}mm²), 종이 모양에서 {extent_mm:.0f}mm 밖까지 퍼짐"
    # CASE 4: 그 밖에는 찾은 외곽을 쓴다
    return False, ""


def whole_image_detection(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float, reason: str) -> PaperDetection:
    """이미지 전체를 종이로 하는 문서 찾기 결과를 만든다 (네 변은 이미지 끝, 기울기 0, 그림자·겹침 없음)."""
    height, width = work_bgr.shape[:2]
    full = np.full((height, width), 255, np.uint8)
    quad = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float64)
    edge_lines = {
        "top": Line(np.array([0.0, 0.0]), np.array([1.0, 0.0])),
        "bottom": Line(np.array([0.0, height - 1.0]), np.array([1.0, 0.0])),
        "left": Line(np.array([0.0, 0.0]), np.array([0.0, 1.0])),
        "right": Line(np.array([width - 1.0, 0.0]), np.array([0.0, 1.0])),
    }
    sides = {}
    for name in SIDES:
        length_mm = (width if name in ("top", "bottom") else height) / px_per_mm
        # 이미지 끝은 종이 변이 아니므로 기울기 기준으로 쓰지 않는다 (valid=False)
        sides[name] = SideLine(side=name, line=edge_lines[name], angle_deg=0.0, inlier_ratio=1.0, span_mm=0.0, length_mm=length_mm, valid=False)
    return replace(
        detection,
        paper_mask=full,
        component_mask=full.copy(),
        sides=sides,
        quad=quad,
        coarse_angle_deg=0.0,
        overlap_suspected=False,
        overlap_detail="",
        overlap_kind="",
        other_blobs_mask=None,
        border_touch_ratio=0.0,
        shape_reliable=True,
        edge_band_masks={},
        transition_band_masks={},
        shadow_anchored=False,
        shadow_anchor_note="",
        paper_color_from_edge=False,
        found_by_second_search=False,
        rough_sides=(),
        rough_zone_mask=None,
        whole_image_reason=reason,
    )
