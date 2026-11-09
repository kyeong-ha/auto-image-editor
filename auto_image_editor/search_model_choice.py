"""2차 탐색 모델(second_search_model)로 찾은 사각형을 문서 찾기 결과(PaperDetection)로 바꾼다 (2026-11-02 3단계).
(아래에서 '2차 외곽'은 2차 탐색 모델이 찾은 외곽, '1차 탐색 모델의 외곽'은 paper_detector가 찾은 외곽이다)

1차 탐색 모델(first_search_model)로 찾은 결과에서 여백 색·조명 보정은 그대로 쓰고,
종이 모양·네 변·종이 색·그림자 띠는 2차 탐색 모델 결과로 바꾸고, 겹친 문서 판정은 2차 외곽으로 다시 한다.
- 종이 모양은 네 변(자를 선, 변 안쪽 그림자를 뺀 선)으로 만든 사각형 전체다. 접히거나 찢어진 모서리, 변의 홈도 종이로 본다
  (요구사항 2026-11-01: 종이 전체를 남기고 자른다).
- 그림자가 있는 변은 그림자 띠(종이 위 그림자 + 종이 바깥 그림자)를 따로 남긴다. 띠 아래 글자를 찾고(자르지 않도록),
  남긴 그림자를 여백으로 세지 않는 데 쓴다.
- 겹친 문서: 1차 탐색 모델이 찾은 외곽이 2차 외곽과 거의 같으면 1차 탐색 모델의 판정을 그대로 쓰고(외곽선 모양으로 보는 검사들),
  2차 외곽 바깥의 덮개 아닌 큰 덩어리와 2차 외곽 바깥의 글자도 본다. 1차 탐색 모델의 외곽이 틀렸으면(흰 덮개 위 흰 종이 등)
  그 외곽으로 한 판정은 진짜 종이의 글자·가장자리를 '문서 밖'으로 보므로 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from . import angle_selector
from .geometry import Line, side_angle_deg
from .second_search_model import OUTSIDE_COVER_START_MM, SecondSearchFit, find_ink, run_second_search, shadow_of
from .first_search_model import (
    PAPER_EDGE_BAND_FAR_MM,
    PAPER_EDGE_BAND_NEAR_MM,
    PAPER_EDGE_SIDE_MIN_PIXELS,
    PaperDetection,
    SideLine,
    build_quad,
    detect_outside_text,
    detect_overlap,
    detect_separate_paper,
    paper_lab_from_bands,
    polygon_to_mask,
)
from .settings import Settings

# 종이 바깥 그림자로 보는 덮개까지의 틈 (mm). 2차 탐색 모델은 변에서 1mm부터 덮개를 찾으므로 그림자가 없어도 틈이 1mm 안팎이다
OUTER_SHADOW_MIN_GAP_MM = OUTSIDE_COVER_START_MM[0] + 0.5
# 종이 위 그림자로 보는 최소 폭 (mm)
INNER_SHADOW_MIN_MM = 0.5
# 그림자 띠를 그림자 바깥으로 조금 더 넓히는 폭 (mm, 그림자 끝의 흐린 부분)
SHADOW_BAND_EXTRA_MM = 0.5
# 꼭짓점 순서(위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)에서 변마다 양 끝 꼭짓점 번호
CORNERS_OF_SIDE = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
# 1차 탐색 모델의 외곽과 상관없이 그대로 쓰는 겹친 문서 판정 (다른 종이의 모양을 직접 본 것)
SHAPE_OVERLAP_KINDS = ("protrusion", "foreign_edge")
# 1차 탐색 모델의 덮개 색이 2차 탐색 모델의 덮개 색과 이 ΔE 안이면 1차 탐색 모델이 가려낸 '여백과 다른 색 덩어리'를 믿는다
SAME_COVER_DELTA_E = 6.0
# 두 외곽이 이만큼(겹친 넓이 / 합친 넓이) 같으면 같은 외곽으로 본다
SAME_OUTLINE_IOU = 0.9
# 떨어진 종이 조각: 2차 외곽 바깥에 이 비율 넘게 있는 덩어리만 본다 (2차 외곽 안의 덩어리는 같은 종이의 일부)
SEPARATE_OUTSIDE_RATIO = 0.5
# 두 외곽 견주기: 변 위치가 이만큼(mm) 넘게 다르면 두 변 사이 띠를 보고 어느 쪽이 맞는지 정한다
SIDE_AGREE_MM = 1.0
# 띠를 볼 변 구간 (변 길이의 이 비율 사이. 모서리·접힌 모서리를 피한다)
SIDE_SAMPLE_RANGE = (0.2, 0.8)
# 띠 색이 한쪽(종이 또는 덮개) 색과 이 ΔE 안이고, 다른 쪽까지 거리의 이 비율 이하일 때만 그쪽 색으로 본다
BAND_MATCH_DELTA_E = 4.0
BAND_MATCH_RATIO = 0.5
# 띠가 종이보다 이만큼(L) 어둡고 종이나 덮개에 진 그림자 색이면 그림자 띠다 (그림자는 결과에서 빼므로 안쪽 변이 맞다)
BAND_SHADOW_DARKER_L = 5.0
# 종이 색은 안쪽 변에서 이 거리(mm) 사이, 덮개 색은 바깥 변에서 이 거리(mm) 사이에서 잰다
BAND_PAPER_RANGE_MM = (3.0, 10.0)
BAND_COVER_RANGE_MM = (2.0, 6.0)
# 색을 재는 영역의 최소 픽셀 수
BAND_MIN_PIXELS = 30
# 두 외곽 사이 띠가 덮개인지 모서리에서 확인 (2026-11-07, 덮개 색 그라데이션): 띠의 모서리 쪽 끝(변 바깥 2~6mm, 모서리에서 변을 따라 3~10mm)과
# 이웃 변 바로 바깥(같은 모서리)이 이만큼(ΔE) 안으로 같고, 띠가 종이보다 그 덮개에 이 비율만큼 더 가까우면 덮개가 모서리를 돌아 이어지는 것이다.
# 덮개 색이 이미지 위치에 따라 크게 바뀌면(그라데이션) 띠 전체의 색만으로는 종이와 구별되지 않았다 (밝아진 덮개를 종이로 보고 덮개 14~120mm를 남긴 채 완료)
CORNER_PATCH_OUT_MM = (2.0, 6.0)
CORNER_PATCH_ALONG_MM = (3.0, 10.0)
CORNER_COVER_MATCH_DELTA_E = 5.0
CORNER_COVER_MATCH_RATIO = 0.6
# 안쪽 사각형 판정 (1차 탐색 모델이 종이 안의 큰 그림·표를 문서로 찾음): 2차 탐색 모델이 세 변 이상에서 1차 탐색 모델보다 1mm 넘게 바깥이고
# (나머지 변은 1mm 안으로 같음. 그림이 그 변의 종이 끝까지 닿은 경우), 다른 변마다 1차 탐색 모델의 변 바로 바깥 띠(0.5~3mm)의 픽셀 중
# 이 비율 넘게 '2차 탐색 모델의 변 바로 안쪽(1~4mm)의 종이 색'이고 덮개 색인 픽셀은 이 비율 이하면, 1차 탐색 모델의 변 너머로 같은 종이가
# 이어지는 것이라 2차 탐색 모델을 쓴다. 겹친 다른 종이는 보통 한두 변 쪽으로만 튀어나와 해당하지 않는다
INNER_RECT_MIN_SIDES = 3
INNER_RECT_OUTSIDE_MM = (0.5, 3.0)
INNER_RECT_PAPER_MM = (1.0, 4.0)
INNER_RECT_MIN_PAPER_SHARE = 0.8
INNER_RECT_MAX_COVER_SHARE = 0.05
# 픽셀을 종이 색으로 보는 기준: 종이 색과 이 ΔE 안이고 덮개 색까지 거리의 BAND_MATCH_RATIO 이하
INNER_RECT_PAPER_DELTA_E = 6.0
# 안쪽 사각형 판정의 '종이 여백에 둘러싸인 그림' (2026-11-03): 같은 종이 띠가 확인된 변이 INNER_RECT_MIN_SIDES 이상이면, 나머지 다른 변은
# 바로 바깥이 종이 색이 아니어도(그림 위쪽 하늘이 덮개와 같은 회색 등), 그 변 바로 바깥의 '종이 색이 아닌 영역'이 2차 탐색 모델의 사각형 끝
# (안쪽 1mm)까지 이어지지 않으면 같은 종이 안의 그림으로 본다. 덮개는 종이 뒤에 있어 종이 바깥과 이어지고, 그림자·겹친 다른 종이·
# 두 문서 사이 빈틈도 외곽 끝까지 이어진다. 종이와 덮개 색이 이만큼(ΔE) 넘게 다를 때만 본다 (미농지 등은 종이 색 구분이 불안정)
ENCLOSED_MIN_PAPER_COVER_DELTA_E = 8.0
ENCLOSED_BORDER_MM = 1.0
# 인쇄된 테두리 선을 종이 끝으로 잡았는지 (2026-11-03, 흰 덮개 위 흰 종이 + 상장·증서 테두리): 찾은 변 바로 바깥 0~3mm의 가장 어두운 곳이
# 안쪽 글자 잉크 밝기(L)보다 이만큼 이하로 밝고(글자만큼 진함), 종이보다 이만큼 넘게 어둡고, 그 너머(3.5~5mm)가 종이 밝기와 이만큼 안이면
# 인쇄된 선이다. 진짜 그림자는 글자보다 훨씬 옅다. 글자 진하기는 변에서 5mm 안쪽의 잉크로 잰다 (픽셀이 이만큼 이상 있을 때만)
PRINTED_LINE_INK_MARGIN_L = 15.0
PRINTED_LINE_MIN_DEPTH_L = 30.0
PRINTED_LINE_BEYOND_SAME_L = 5.0
PRINTED_LINE_INSIDE_MM = 5.0
PRINTED_LINE_MIN_INK_PIXELS = 200
PRINTED_LINE_MIN_SIDES = 3
# 색 인쇄 선 (2026-11-08): 찾은 변 바로 바깥 선이 종이보다 이만큼(L) 어둡고, 채도가 종이보다 이만큼 높으며(붉은 괘선·파란 테두리 등),
# 그 너머가 다시 종이 밝기면 한 변이라도 인쇄된 선으로 본다 (그림자는 종이를 어둡게 할 뿐 색을 띠지 않는다.
# 붉은 선은 검은 글자보다 밝아 위의 '글자만큼 진한 선' 조건에 걸리지 않는다)
PRINTED_COLOR_LINE_MIN_DEPTH_L = 20.0
PRINTED_COLOR_LINE_MIN_CHROMA = 20.0
# 색 인쇄 선의 '너머가 다시 종이 밝기' 허용 차이 (흰 덮개는 흰 종이보다 4~6 밝다)
PRINTED_COLOR_LINE_BEYOND_SAME_L = 7.0
# 종이 끝이 모서리 너머로 이어지는 변 (2026-11-03, 미농지 + 덮개와 비슷한 색 + 고르지 않은 조명 + 이미지 끝에 걸린 변): 2차 탐색 모델의 변 S 옆의
# 이웃 변 A를 모서리 너머(S 바깥)로 늘였을 때도 A의 안팎 색 차이가 이어지면, 종이가 S 너머까지 있는 것이라 S는 종이 끝이 아니다
# (조명으로 어두워진 종이 여백을 덮개로 보고 글자 덩어리 끝을 변으로 잡은 경우. 진짜 모서리 너머는 덮개라 색 차이가 거의 없다).
# A 위의 색 차이는 모서리에서 안쪽으로 이 구간(mm), 늘인 곳은 모서리 너머 이 구간(mm)에서 재고(늘인 곳은 이만큼(mm) 넘게 잴 수 있어야 함),
# 변 안팎 이 거리들(mm)의 평균 색을 견준다. A 위 색 차이가 이만큼(ΔE) 이상이고, 늘인 곳 색 차이가 이 값(ΔE) 이상이면서 A 위의 이 비율 이상이면 이어진다
CONTINUE_INSIDE_RANGE_MM = (5.0, 45.0)
CONTINUE_BEYOND_RANGE_MM = (2.5, 17.5)
CONTINUE_MIN_BEYOND_MM = 5.0
CONTINUE_PROBE_MM = (0.6, 1.0, 1.5, 2.0)
CONTINUE_MIN_SIDE_STEP = 2.0
CONTINUE_MIN_STEP = 1.5
CONTINUE_RATIO = 0.5
CONTINUE_STEP_MM = 0.5
# 종이가 덮개와 구별되지 않는 변(미농지·흰 종이)은 변 너머(2mm 바깥부터, 사각형 밖) 잉크(글자)가 이 넓이(mm²)를 넘으면 믿지 않는다.
# 그런 변은 경계선 하나가 유일한 증거라, 너머에 글자가 있으면 같은 종이가 이어지는 것이다 (미농지에서 글자 없는 빈 곳의 경계를
# 위 변으로 잡아 맨 위 글자 줄을 잘랐다). 흰 덮개 위 흰 종이는 변 너머가 덮개라 글자가 없다
INVISIBLE_SIDE_TEXT_BEYOND_MM = 2.0
INVISIBLE_SIDE_MAX_TEXT_MM2 = 30.0


def outlines_agree(first_detection: PaperDetection, second_detection: PaperDetection) -> bool:
    """두 문서 찾기 결과의 종이 모양(네 변으로 만든 사각형)이 거의 같은지 (겹친 넓이 / 합친 넓이 0.9 이상)."""
    shape = first_detection.paper_mask.shape[:2]
    first_mask = polygon_to_mask(np.asarray(first_detection.quad, dtype=np.float64), shape) > 0
    second_mask = polygon_to_mask(np.asarray(second_detection.quad, dtype=np.float64), shape) > 0
    union = float((first_mask | second_mask).sum())
    return union > 0 and float((first_mask & second_mask).sum()) / union >= SAME_OUTLINE_IOU


def shadow_widths_mm(side_fit) -> tuple:
    """변 하나의 그림자 폭 (종이 바깥, 종이 위) (mm). 그림자가 없으면 0."""
    outer = 0.0
    # CASE: 덮개까지 틈이 1.5mm 넘음 → 그 틈은 종이 바깥 그림자 (2차 탐색 모델의 변 검사에서 덮개를 어둡게 한 그림자임을 확인했다)
    if side_fit.outside_gap_mm is not None and side_fit.outside_gap_mm >= OUTER_SHADOW_MIN_GAP_MM:
        outer = float(side_fit.outside_gap_mm)
    inner = float(side_fit.inner_shadow_mm) if side_fit.inner_shadow_mm >= INNER_SHADOW_MIN_MM else 0.0
    return outer, inner


def inset_quad(lines: dict, center: np.ndarray, distance_px: float) -> np.ndarray | None:
    """네 변을 모두 안쪽으로 distance_px만큼 옮긴 사각형 꼭짓점. 만들 수 없으면 None."""
    return build_quad({name: line.offset(distance_px, toward=center) for name, line in lines.items()})


def paper_lab_in_quad(lab: np.ndarray, quad: np.ndarray, lines: dict, px_per_mm: float) -> tuple:
    """사각형 종이의 색을 1차 탐색 모델(estimate_paper_lab)과 같은 규칙으로 잰다. 돌려주는 값: (종이 색 Lab, 종이 끝 안쪽 띠 색을 썼는지)

    종이 모양이 사각형이므로 안쪽(5mm 안)과 종이 끝 안쪽 띠(2~12mm)를 큰 침식 연산 대신 안으로 줄인 사각형으로 바로 만든다.
    띠 픽셀은 가장 가까운 변으로 나눈다.
    """
    shape = lab.shape[:2]
    center = quad.mean(axis=0)
    paper_mask = polygon_to_mask(quad, shape)
    inner_quad = inset_quad(lines, center, 5.0 * px_per_mm)
    inner = polygon_to_mask(inner_quad, shape) if inner_quad is not None else paper_mask
    # CASE: 안쪽이 남지 않음 (작은 문서) → 종이 전체
    if not inner.any():
        inner = paper_mask
    interior_lab = np.median(lab[inner > 0], axis=0)
    near_quad = inset_quad(lines, center, PAPER_EDGE_BAND_NEAR_MM * px_per_mm)
    far_quad = inset_quad(lines, center, PAPER_EDGE_BAND_FAR_MM * px_per_mm)
    # CASE: 띠를 만들 수 없음 (작은 문서) → 안쪽 중앙값
    if near_quad is None:
        return interior_lab, False
    band = polygon_to_mask(near_quad, shape) > 0
    # CASE: 띠 안쪽 끝 사각형을 만들 수 있음 → 그 안은 띠에서 뺀다
    if far_quad is not None:
        band &= polygon_to_mask(far_quad, shape) == 0
    rows, columns = np.nonzero(band)
    points = np.stack([columns, rows], axis=1).astype(np.float64)
    names = list(lines)
    distances = np.stack([np.abs(lines[name].signed_distance(points)) for name in names], axis=1)
    nearest = np.argmin(distances, axis=1)
    sides = {}
    for index, name in enumerate(names):
        chosen = nearest == index
        # CASE: 이 변의 띠 픽셀이 충분함
        if chosen.sum() >= PAPER_EDGE_SIDE_MIN_PIXELS:
            sides[name] = (rows[chosen], columns[chosen])
    return paper_lab_from_bands(lab, interior_lab, sides)


def detection_from_second_search(second_fit: SecondSearchFit, first_detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> PaperDetection | None:
    """2차 탐색 모델 결과(확실한 것)로 문서 찾기 결과를 만든다. 네 변으로 종이 모양을 만들 수 없으면 None.

    first_detection: 1차 탐색 모델로 찾은 결과 (여백 색·조명 보정은 그대로 쓰고, 겹친 문서 판정은 2차 외곽과 견주어 다시 한다)
    """
    lines = {name: side.line for name, side in second_fit.sides.items()}
    quad = build_quad(lines)
    # CASE: 네 변이 다 없거나 꼭짓점을 만들 수 없음
    if quad is None or len(lines) != 4:
        return None
    shape = work_bgr.shape[:2]
    paper_mask = polygon_to_mask(quad, shape)
    # 종이 색: 1차 탐색 모델과 같게 살짝 흐린 이미지를 조명 보정해 잰다
    lab = first_detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    paper_lab, paper_color_from_edge = paper_lab_in_quad(lab, quad, lines, px_per_mm)

    center = quad.mean(axis=0)
    perimeter = 0.0
    image_edge_length = 0.0
    sides = {}
    band_masks = {}
    for name, side_fit in second_fit.sides.items():
        start_corner, end_corner = CORNERS_OF_SIDE[name]
        length_mm = float(np.linalg.norm(quad[start_corner] - quad[end_corner])) / px_per_mm
        perimeter += length_mm
        is_image_edge = side_fit.kind == "image_edge"
        # CASE: 문서가 이미지 끝에 걸려 이미지 끝을 변으로 씀 → 이미지 끝에 닿은 길이로 센다
        if is_image_edge:
            image_edge_length += length_mm
        outer_mm, inner_mm = shadow_widths_mm(side_fit)
        has_shadow = not is_image_edge and (outer_mm > 0 or inner_mm > 0)
        shadow_width = outer_mm + inner_mm
        outer_line = None
        # CASE: 그림자가 있음 → 자를 선에서 그림자 바깥 끝까지의 띠를 만든다
        if has_shadow:
            outer_line = side_fit.line.offset(-(shadow_width + SHADOW_BAND_EXTRA_MM) * px_per_mm, toward=center)
            band_lines = dict(lines)
            band_lines[name] = outer_line
            band_quad = build_quad(band_lines)
            # CASE: 띠 모양을 만들 수 있음
            if band_quad is not None:
                band = cv2.bitwise_and(polygon_to_mask(band_quad, shape), cv2.bitwise_not(paper_mask))
                band_masks[name] = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        sides[name] = SideLine(
            side=name,
            line=side_fit.line,
            angle_deg=side_angle_deg(side_fit.line.direction, name),
            inlier_ratio=float(side_fit.support),
            span_mm=length_mm if not is_image_edge else 0.0,
            length_mm=length_mm,
            valid=not is_image_edge,
            refined=True,
            has_shadow=has_shadow,
            shadow_width_mm=shadow_width,
            shadow_outer_line=outer_line,
            transition_width_mm=shadow_width,
        )
    component = paper_mask.copy()
    for band in band_masks.values():
        component = cv2.bitwise_or(component, band)
    overlap, overlap_detail = second_search_overlap(second_fit, first_detection, quad, sides, work_bgr, paper_lab, px_per_mm)
    return replace(
        first_detection,
        paper_mask=paper_mask,
        component_mask=component,
        sides=sides,
        quad=quad,
        coarse_angle_deg=float(second_fit.frame_angle_deg if second_fit.frame_angle_deg is not None else second_fit.angle_deg),
        paper_lab=paper_lab,
        border_touch_ratio=image_edge_length / max(perimeter, 1e-6),
        shape_reliable=True,
        edge_band_masks=band_masks,
        transition_band_masks=dict(band_masks),
        shadow_anchored=False,
        shadow_anchor_note="",
        paper_color_from_edge=paper_color_from_edge,
        found_by_second_search=True,
        overlap_suspected=overlap,
        overlap_detail=overlap_detail,
    )


def second_search_overlap(second_fit: SecondSearchFit, first_detection: PaperDetection, quad: np.ndarray, sides: dict, work_bgr: np.ndarray,
                    paper_lab: np.ndarray, px_per_mm: float) -> tuple:
    """2차 외곽으로 겹친 문서를 판정한다. 돌려주는 값: (겹친 문서 의심, 설명)

    1. 1차 탐색 모델이 다른 종이의 모양을 직접 본 판정 (튀어나온 영역, 네 변과 다른 직선 테두리), 또는 1차 탐색 모델의 외곽이
       2차 외곽과 거의 같을 때의 판정 (같은 외곽으로 한 판정이므로)
    2. 1차 탐색 모델이 가려낸 '여백과 다른 색 덩어리'(조명 보정 포함)를 믿을 수 있으면 (1차 탐색 모델의 덮개 색이 2차 탐색 모델의 덮개 색과
       같음), 그 덩어리로 2차 외곽에 대해 다시 본다: 2차 외곽 바깥으로 크게 튀어나왔는지(포스트잇 같은 부착물은 뺀다),
       2차 외곽 바깥의 떨어진 큰 종이 조각(2차 탐색 모델의 덮개 색에 더 가까운 덩어리는 뺀다).
       1차 탐색 모델이 종이 색을 덮개 색으로 잘못 골랐으면 그 덩어리는 진짜 덮개라 쓰지 않는다.
       (변이 끝난 뒤에도 이어지는지는 덩어리 윤곽이 변과 맞아야 하는 검사라, 그림자를 뺀 2차 외곽의 변으로는 다시 보지 않는다)
    3. 2차 외곽 바깥의 글자 (여백과 색이 비슷한 다른 종이)
    """
    # CASE: 1차 탐색 모델이 겹친 문서로 판정했고, 다른 종이의 모양을 직접 봤거나 1차 탐색 모델의 외곽이 2차 외곽과 거의 같음 → 그 판정을 쓴다
    if first_detection.overlap_suspected and (first_detection.overlap_kind in SHAPE_OVERLAP_KINDS or outlines_agree(first_detection, replace(first_detection, quad=quad))):
        return True, first_detection.overlap_detail
    lab = first_detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    cover_lab = second_fit.evidence.cover_lab if second_fit.evidence is not None else None
    # CASE: 1차 탐색 모델의 덮개 색이 2차 탐색 모델의 덮개 색과 같음 → 1차 탐색 모델이 가려낸 덩어리로 2차 외곽에 대해 다시 본다
    if cover_lab is None or np.linalg.norm(np.asarray(first_detection.background.mean_lab) - cover_lab) <= SAME_COVER_DELTA_E:
        lines = {name: side_line.line for name, side_line in sides.items()}
        found, detail = detect_overlap(first_detection.component_mask, sides, lines, lab, first_detection.background, paper_lab, px_per_mm)
        # CASE: 여백과 다른 색 덩어리가 2차 외곽 바깥으로 크게 튀어나옴
        if found:
            return True, detail
        # CASE: 1차 탐색 모델이 떨어진 덩어리를 남겼음 → 2차 외곽 바깥의 종이 같은 것만 떨어진 종이 조각으로 본다
        if first_detection.other_blobs_mask is not None and first_detection.other_blobs_mask.any():
            new_mask = polygon_to_mask(quad, work_bgr.shape[:2]) > 0
            found, detail = detect_separate_paper(paper_blobs_outside(first_detection.other_blobs_mask, new_mask, lab, paper_lab, cover_lab), px_per_mm)
            # CASE: 2차 외곽 바깥에 큰 종이 조각이 있음
            if found:
                return True, detail
    return detect_outside_text(work_bgr, quad, sides, px_per_mm)


def paper_blobs_outside(blobs: np.ndarray, paper: np.ndarray, lab: np.ndarray, paper_lab: np.ndarray,
                        cover_lab: np.ndarray | None) -> np.ndarray:
    """덩어리들 중 종이(paper) 바깥에 절반 넘게 있고, 덮개 색(cover_lab)보다 종이 색에 더 가까운 것만 남긴다."""
    count, labels = cv2.connectedComponents((blobs > 0).astype(np.uint8), connectivity=8)
    kept = np.zeros(blobs.shape, dtype=np.uint8)
    for label in range(1, count):
        blob = labels == label
        # CASE: 덩어리가 절반 넘게 종이 안 → 같은 종이의 일부
        if float((blob & ~paper).sum()) <= SEPARATE_OUTSIDE_RATIO * float(blob.sum()):
            continue
        color = np.median(lab[blob], axis=0)
        # CASE: 2차 탐색 모델의 덮개 색에 더 가까움 → 덮개 (조명·얼룩으로 조금 다르게 보이는 곳)
        if cover_lab is not None and np.linalg.norm(color - cover_lab) < np.linalg.norm(color - paper_lab):
            continue
        kept[blob] = 255
    return kept


def first_search_sure(first_detection: PaperDetection, first_angle_reliable: bool, low_contrast_review_score: float) -> bool:
    """1차 탐색 모델이 찾은 외곽을 그 자체로 믿을 수 있는지 (외곽 때문에 검수 대상이 될 사유가 없음).

    종이 모양이 정상이고, 종이와 여백 색 차이 점수가 검수 기준 이상이며, 문서가 이미지 끝에 너무 많이 닿지 않았고,
    문서 변(그림자·평행한 두 변·수직인 두 변)으로 기울기를 정할 수 있을 때.
    색 차이 점수는 '색 차이가 작음' 표시와 상관없이 본다 (그림자 경계선으로 찾은 흰 덮개 위 흰 종이는 표시가 꺼져 있어도 점수가 1 안팎이다).
    """
    low_contrast = first_detection.background.paper_score < low_contrast_review_score
    return first_detection.shape_reliable and not low_contrast and first_detection.border_touch_ratio <= 0.6 and first_angle_reliable


def side_samples(quad: np.ndarray, name: str) -> np.ndarray:
    """사각형 한 변 위의 점들 (변 길이의 SIDE_SAMPLE_RANGE 구간에서 고르게 9개)."""
    start_corner, end_corner = CORNERS_OF_SIDE[name]
    fractions = np.linspace(SIDE_SAMPLE_RANGE[0], SIDE_SAMPLE_RANGE[1], 9)
    return quad[start_corner][None, :] + fractions[:, None] * (quad[end_corner] - quad[start_corner])[None, :]


def strip_between(points: np.ndarray, outward: np.ndarray, start_px: float, end_px: float, shape: tuple) -> np.ndarray:
    """변 위 점들에서 바깥 방향(outward)으로 start~end 픽셀 사이의 띠 마스크 (음수면 안쪽)."""
    polygon = np.array([points[0] + outward * start_px, points[-1] + outward * start_px,
                        points[-1] + outward * end_px, points[0] + outward * end_px])
    return polygon_to_mask(polygon, shape) > 0


def band_verdict(band: np.ndarray, paper: np.ndarray, cover: np.ndarray | None) -> str:
    """두 변 사이 띠가 무엇인지: 'shadow'(그림자), 'paper'(종이), 'cover'(덮개), 'unknown'(알 수 없음)."""
    # CASE: 종이보다 확실히 어둡고 종이나 덮개에 진 그림자 색 → 그림자 띠
    if band[0] < paper[0] - BAND_SHADOW_DARKER_L and (shadow_of(band, paper) or (cover is not None and shadow_of(band, cover))):
        return "shadow"
    to_paper = float(np.linalg.norm(band - paper))
    to_cover = float(np.linalg.norm(band - cover)) if cover is not None else np.inf
    # CASE: 종이 색과 같고 덮개 색과는 확실히 다름 → 종이. 단, 덮개에 진 그림자로도 설명되면 알 수 없다
    # (흰 덮개 위 회색 종이: 덮개 그림자가 종이와 같은 밝기·색이 된다)
    if to_paper <= BAND_MATCH_DELTA_E and to_paper <= BAND_MATCH_RATIO * to_cover:
        cover_shadow = cover is not None and band[0] < cover[0] - BAND_SHADOW_DARKER_L and shadow_of(band, cover)
        return "unknown" if cover_shadow else "paper"
    # CASE: 덮개 색과 같고 종이 색과는 확실히 다름
    if to_cover <= BAND_MATCH_DELTA_E and to_cover <= BAND_MATCH_RATIO * to_paper:
        return "cover"
    return "unknown"


def outward_normal(start: np.ndarray, end: np.ndarray, center: np.ndarray) -> np.ndarray:
    """start → end 변의 사각형 바깥쪽 단위 법선."""
    direction = (end - start) / max(np.linalg.norm(end - start), 1e-9)
    normal = np.array([direction[1], -direction[0]])
    return normal if normal @ ((start + end) / 2 - center) > 0 else -normal


def corner_patch(corner: np.ndarray, along: np.ndarray, outward: np.ndarray, px_per_mm: float, shape: tuple) -> np.ndarray:
    """모서리에서 변을 따라 CORNER_PATCH_ALONG_MM, 변 바깥으로 CORNER_PATCH_OUT_MM 떨어진 작은 사각형 마스크 (이미지 밖은 빠짐)."""
    near, far = (value * px_per_mm for value in CORNER_PATCH_ALONG_MM)
    inner, outer = (value * px_per_mm for value in CORNER_PATCH_OUT_MM)
    polygon = np.array([corner + along * near + outward * inner, corner + along * far + outward * inner,
                        corner + along * far + outward * outer, corner + along * near + outward * outer])
    return polygon_to_mask(polygon, shape) > 0


def band_continues_cover_at_corners(lab: np.ndarray, quad: np.ndarray, side: str, paper: np.ndarray, px_per_mm: float) -> bool:
    """변(side) 바로 바깥 띠가 두 모서리에서 이웃 변 바로 바깥의 덮개와 같은 색으로 이어지는지 (띠가 덮개인지).

    모서리마다 띠의 모서리 쪽 끝과 이웃 변 바깥(같은 모서리)의 색을 견준다. 잴 수 있는 모서리(두 곳 모두 이미지 안)가 하나 이상이고,
    잰 모서리 모두에서 두 곳이 CORNER_COVER_MATCH_DELTA_E 안으로 같고 띠가 종이(paper)보다 그 덮개에 더 가까워야 한다.
    띠가 종이이면(같은 종이가 변 너머로 이어짐) 이웃 변 바깥 덮개와 색이 달라 이어지지 않는다.
    """
    shape = lab.shape[:2]
    center = quad.mean(axis=0)
    start_corner, end_corner = CORNERS_OF_SIDE[side]
    side_out = outward_normal(quad[start_corner], quad[end_corner], center)
    measured = 0
    for corner_index, other_index in ((start_corner, end_corner), (end_corner, start_corner)):
        corner = quad[corner_index]
        along = (quad[other_index] - corner) / max(np.linalg.norm(quad[other_index] - corner), 1e-9)
        neighbor = next(name for name, ends in CORNERS_OF_SIDE.items() if name != side and corner_index in ends)
        neighbor_other = [index for index in CORNERS_OF_SIDE[neighbor] if index != corner_index][0]
        neighbor_along = (quad[neighbor_other] - corner) / max(np.linalg.norm(quad[neighbor_other] - corner), 1e-9)
        neighbor_out = outward_normal(quad[corner_index], quad[neighbor_other], center)
        band_patch = corner_patch(corner, along, side_out, px_per_mm, shape)
        cover_patch = corner_patch(corner, neighbor_along, neighbor_out, px_per_mm, shape)
        # CASE: 이 모서리의 띠나 이웃 덮개가 이미지 밖이라 잴 수 없음 → 다른 모서리로
        if band_patch.sum() < BAND_MIN_PIXELS or cover_patch.sum() < BAND_MIN_PIXELS:
            continue
        measured += 1
        band_color = np.median(lab[band_patch], axis=0)
        to_cover = float(np.linalg.norm(band_color - np.median(lab[cover_patch], axis=0)))
        to_paper = float(np.linalg.norm(band_color - paper))
        # CASE: 이 모서리에서 띠가 이웃 덮개와 다르거나 종이 쪽에 더 가까움 → 덮개로 이어진다고 볼 수 없다
        if to_cover > CORNER_COVER_MATCH_DELTA_E or to_cover > CORNER_COVER_MATCH_RATIO * to_paper:
            return False
    return measured > 0


def invisible_sides_with_text_beyond(second_fit: SecondSearchFit, work_bgr: np.ndarray, px_per_mm: float) -> list:
    """종이가 덮개와 구별되지 않는 경계 변 중, 변 너머(2mm 바깥부터, 사각형 밖)에 잉크(글자)가 30mm² 넘게 있는 변 이름들."""
    invisible = {name: side for name, side in second_fit.sides.items() if side.kind == "edge" and not side.paper_visible and side.line is not None}
    # CASE: 그런 변이 없음
    if not invisible or second_fit.quad is None:
        return []
    shape = work_bgr.shape[:2]
    ink = find_ink(work_bgr, px_per_mm) > 0
    outside_quad = polygon_to_mask(np.asarray(second_fit.quad, dtype=np.float64), shape) == 0
    rows, columns = np.nonzero(ink & outside_quad)
    points = np.stack([columns, rows], axis=1).astype(np.float64)
    center = np.asarray(second_fit.quad, dtype=np.float64).mean(axis=0)
    names = []
    for name, side in invisible.items():
        normal = side.line.normal()
        normal = normal if normal @ (side.line.point - center) > 0 else -normal
        beyond = (points - side.line.point) @ normal > INVISIBLE_SIDE_TEXT_BEYOND_MM * px_per_mm
        # CASE: 변 너머에 글자가 많음 → 같은 종이가 이어진다
        if beyond.sum() > INVISIBLE_SIDE_MAX_TEXT_MM2 * px_per_mm * px_per_mm:
            names.append(name)
    return names


def first_inside_same_paper(second_quad: np.ndarray, first_quad: np.ndarray, lab: np.ndarray, px_per_mm: float) -> bool:
    """1차 탐색 모델의 사각형이 2차 탐색 모델의 사각형 안에 있고(세 변 이상이 1mm 넘게 안쪽, 나머지는 같음), 그 변들 바로 바깥이 같은 종이인지.

    변마다 '같은 종이'는 1차 탐색 모델의 변 바로 바깥 띠(0.5~3mm) 픽셀의 80% 넘게가 2차 탐색 모델의 변 바로 안쪽(1~4mm)의 종이 색이고
    덮개 색(2차 탐색 모델의 변 바깥 2~6mm, 이미지 끝 변은 다른 변들의 덮개 색)인 픽셀이 5% 이하일 때다.
    진짜 종이 끝이면 바로 바깥은 덮개나 그림자다. 그림이 큰 문서에서 1차 탐색 모델이 그림 테두리를 변으로 잡으면 바로 바깥은 종이 여백이다.
    """
    shape = lab.shape[:2]
    center = second_quad.mean(axis=0)
    sides = []
    for name in CORNERS_OF_SIDE:
        start_corner, end_corner = CORNERS_OF_SIDE[name]
        direction = first_quad[end_corner] - first_quad[start_corner]
        first_line = Line(first_quad[start_corner], direction / max(np.linalg.norm(direction), 1e-9))
        second_points = side_samples(second_quad, name)
        normal = first_line.normal()
        normal = normal if normal @ (second_points.mean(axis=0) - center) > 0 else -normal
        offset = float(np.median((second_points - first_line.point) @ normal)) / px_per_mm
        # CASE: 두 변이 같음 → 이 변은 보지 않는다
        if abs(offset) <= SIDE_AGREE_MM:
            continue
        # CASE: 2차 탐색 모델의 변이 1차 탐색 모델보다 안쪽 → 안쪽 사각형이 아니다
        if offset < 0:
            return False
        first_points = side_samples(first_quad, name)
        outside = strip_between(first_points, normal, INNER_RECT_OUTSIDE_MM[0] * px_per_mm, INNER_RECT_OUTSIDE_MM[1] * px_per_mm, shape)
        paper = strip_between(second_points, normal, -INNER_RECT_PAPER_MM[1] * px_per_mm, -INNER_RECT_PAPER_MM[0] * px_per_mm, shape)
        cover = strip_between(second_points, normal, BAND_COVER_RANGE_MM[0] * px_per_mm, BAND_COVER_RANGE_MM[1] * px_per_mm, shape)
        # CASE: 띠를 잴 수 없음
        if outside.sum() < BAND_MIN_PIXELS or paper.sum() < BAND_MIN_PIXELS:
            return False
        cover_color = np.median(lab[cover], axis=0) if cover.sum() >= BAND_MIN_PIXELS else None
        sides.append((outside, np.median(lab[paper], axis=0), cover_color))
    covers = [cover for _, _, cover in sides if cover is not None]
    # CASE: 1차 탐색 모델보다 바깥인 변이 적음(겹친 다른 종이일 수 있음) 또는 덮개 색을 잰 변이 없음
    if len(sides) < INNER_RECT_MIN_SIDES or not covers:
        return False
    same_paper_sides = 0
    other_sides = []
    for outside, paper_color, cover_color in sides:
        cover_color = cover_color if cover_color is not None else np.median(np.array(covers), axis=0)
        colors = lab[outside]
        to_paper = np.linalg.norm(colors - paper_color, axis=1)
        to_cover = np.linalg.norm(colors - cover_color, axis=1)
        paper_share = float(((to_paper <= INNER_RECT_PAPER_DELTA_E) & (to_paper <= BAND_MATCH_RATIO * to_cover)).mean())
        cover_share = float(((to_cover <= INNER_RECT_PAPER_DELTA_E) & (to_cover <= BAND_MATCH_RATIO * to_paper)).mean())
        # CASE 1: 이 변 바로 바깥이 같은 종이
        if paper_share > INNER_RECT_MIN_PAPER_SHARE and cover_share <= INNER_RECT_MAX_COVER_SHARE:
            same_paper_sides += 1
        # CASE 2: 같은 종이가 아님 (덮개·그림자·다른 색, 또는 덮개와 같은 색의 그림) → 아래에서 종이 여백에 둘러싸였는지 본다
        else:
            other_sides.append((outside, paper_color, cover_color))
    # CASE: 모든 변 바로 바깥이 같은 종이
    if not other_sides:
        return True
    # CASE: 같은 종이 띠가 확인된 변이 적음 → 나머지 변은 보지 않는다
    if same_paper_sides < INNER_RECT_MIN_SIDES:
        return False
    for outside, paper_color, cover_color in other_sides:
        # CASE: 종이와 덮개 색이 충분히 다르지 않음 → 종이 색이 아닌 영역을 믿고 가려낼 수 없다
        if np.linalg.norm(paper_color - cover_color) < ENCLOSED_MIN_PAPER_COVER_DELTA_E:
            return False
        # CASE: 변 바로 바깥의 종이 색이 아닌 영역이 2차 탐색 모델의 사각형 끝까지 이어짐 (덮개·그림자·다른 종이)
        if not enclosed_by_paper(outside, second_quad, lab, paper_color, px_per_mm):
            return False
    return True


def enclosed_by_paper(seed: np.ndarray, second_quad: np.ndarray, lab: np.ndarray, paper_color: np.ndarray, px_per_mm: float) -> bool:
    """seed(1차 탐색 모델의 변 바로 바깥 띠)에서 시작한 '종이 색이 아닌 영역'이 2차 탐색 모델의 사각형 끝까지 이어지지 않는지 (종이 여백에 둘러싸였는지).

    종이 색이 아닌 픽셀(종이 색과 ΔE 6 넘게 다름)을 2차 탐색 모델의 사각형 안쪽(끝에서 1mm 들어온 곳까지)에서만 이어 보고,
    seed와 닿은 덩어리가 그 경계에 닿으면 덮개·그림자·다른 종이처럼 종이 바깥과 이어진 것이다.
    """
    shape = lab.shape[:2]
    # 사각형 끝에서 약 1mm 들어온 영역 안에서만 이어 본다
    domain = polygon_to_mask(inset_quad_by(second_quad, ENCLOSED_BORDER_MM * px_per_mm), shape) > 0
    not_paper = (np.linalg.norm(lab - paper_color, axis=2) > INNER_RECT_PAPER_DELTA_E) & domain
    seeds = seed & not_paper
    # CASE: 변 바로 바깥에 종이 색이 아닌 픽셀이 없음 → 둘러싸였는지 볼 것이 없다 (같은 종이 판정에서 이미 걸렀어야 함)
    if not seeds.any():
        return False
    count, labels = cv2.connectedComponents(not_paper.astype(np.uint8), connectivity=8)
    seeded = np.unique(labels[seeds])
    seeded = seeded[seeded > 0]
    ring = domain & ~(cv2.erode(domain.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    touching = np.unique(labels[ring & not_paper])
    return not np.isin(seeded, touching).any()


def boundary_line_profiles(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> dict | None:
    """찾은 문서 변마다 바로 바깥(-0.5~3mm) 가장 어두운 선과 그 너머(3.5~5mm)의 밝기·채도를 잰다.

    돌려주는 값: {"ink_lightness", "paper_lightness", "paper_chroma", "sides": 변 이름 → (선 밝기, 선 채도, 너머 밝기)}.
    네 변 사각형이 없거나 안쪽 글자가 너무 적으면(글자 진하기를 알 수 없음) None
    """
    # CASE: 네 변 사각형이 없음
    if detection.quad is None:
        return None
    quad = np.asarray(detection.quad, dtype=np.float64)
    shape = work_bgr.shape[:2]
    lab = detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    lightness = lab[..., 0]
    chroma = np.hypot(lab[..., 1], lab[..., 2])
    inside = polygon_to_mask(inset_quad_by(quad, PRINTED_LINE_INSIDE_MM * px_per_mm), shape) > 0
    ink = (find_ink(work_bgr, px_per_mm) > 0) & inside
    # CASE: 안쪽 글자가 너무 적음 → 글자 진하기를 알 수 없다
    if ink.sum() < PRINTED_LINE_MIN_INK_PIXELS:
        return None
    profiles = {
        "ink_lightness": float(np.median(lightness[ink])),
        "paper_lightness": float(np.median(lightness[inside & ~ink])),
        "paper_chroma": float(np.median(chroma[inside & ~ink])),
        "sides": {},
    }
    center = quad.mean(axis=0)
    height, width = shape
    for name, (start_corner, end_corner) in CORNERS_OF_SIDE.items():
        start, end = quad[start_corner], quad[end_corner]
        direction = (end - start) / max(np.linalg.norm(end - start), 1e-9)
        normal = np.array([direction[1], -direction[0]])
        # CASE: 법선이 안쪽을 향함 → 바깥쪽으로 뒤집는다
        if normal @ ((start + end) / 2 - center) < 0:
            normal = -normal
        line_values, line_chromas, beyond_values = [], [], []
        for fraction in np.linspace(SIDE_SAMPLE_RANGE[0], SIDE_SAMPLE_RANGE[1], 15):
            point = start + (end - start) * fraction
            line_steps = point[None, :] + normal[None, :] * np.arange(-0.5, 3.01, 0.25)[:, None] * px_per_mm
            beyond_steps = point[None, :] + normal[None, :] * np.arange(3.5, 5.01, 0.5)[:, None] * px_per_mm
            columns = np.round(np.concatenate([line_steps, beyond_steps])[:, 0]).astype(int)
            rows = np.round(np.concatenate([line_steps, beyond_steps])[:, 1]).astype(int)
            # CASE: 재는 곳이 이미지 밖 (이미지 끝에 걸린 변) → 이 자리는 보지 않는다
            if columns.min() < 0 or rows.min() < 0 or columns.max() >= width or rows.max() >= height:
                continue
            values = lightness[rows, columns]
            darkest = int(np.argmin(values[:len(line_steps)]))
            line_values.append(float(values[darkest]))
            line_chromas.append(float(chroma[rows[darkest], columns[darkest]]))
            beyond_values.append(float(np.median(values[len(line_steps):])))
        # CASE: 잴 수 있는 자리가 적음
        if len(line_values) < 8:
            continue
        profiles["sides"][name] = (float(np.median(line_values)), float(np.median(line_chromas)), float(np.median(beyond_values)))
    return profiles


def printed_line_boundary_sides(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> list:
    """찾은 문서 변 바로 바깥(0~3mm)의 어두운 선이 그림자가 아니라 인쇄된 선(글자만큼 진함)이고, 그 너머가 다시 종이와 같은 색인 변 이름들.

    흰 덮개 위 흰 종이처럼 종이 끝이 거의 안 보이는 문서에서, 종이 끝 안쪽에 인쇄된 테두리 선(상장·증서)을 그림자 경계선으로 보고
    그 선을 종이 끝으로 잡으면 이렇게 된다 (진짜 종이 끝은 더 바깥). 진짜 그림자는 글자보다 훨씬 옅다.
    """
    profiles = boundary_line_profiles(detection, work_bgr, px_per_mm)
    # CASE: 잴 수 없음
    if profiles is None:
        return []
    names = []
    for name, (line_lightness, _, beyond_lightness) in profiles["sides"].items():
        # CASE: 변 바로 바깥 선이 글자만큼 진하고 종이보다 확실히 어두우며, 그 너머가 다시 종이 밝기 → 인쇄된 선
        if (line_lightness <= profiles["ink_lightness"] + PRINTED_LINE_INK_MARGIN_L
                and line_lightness < profiles["paper_lightness"] - PRINTED_LINE_MIN_DEPTH_L
                and abs(beyond_lightness - profiles["paper_lightness"]) <= PRINTED_LINE_BEYOND_SAME_L):
            names.append(name)
    return names


def colored_line_boundary_sides(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> list:
    """찾은 문서 변 바로 바깥 선이 색을 띤 인쇄 선(붉은 괘선 테두리 등)이고, 그 너머가 다시 종이 밝기인 변 이름들.

    그림자는 종이를 어둡게 할 뿐 색을 띠지 않으므로, 한 변이라도 이러면 인쇄된 선을 종이 끝으로 잡은 것이다 (진짜 종이 끝은 더 바깥).
    """
    profiles = boundary_line_profiles(detection, work_bgr, px_per_mm)
    # CASE: 잴 수 없음
    if profiles is None:
        return []
    names = []
    for name, (line_lightness, line_chroma, beyond_lightness) in profiles["sides"].items():
        # CASE: 선이 종이보다 어둡고 뚜렷이 색을 띠며, 그 너머가 다시 종이 밝기 → 색 인쇄 선
        if (line_lightness < profiles["paper_lightness"] - PRINTED_COLOR_LINE_MIN_DEPTH_L
                and line_chroma >= profiles["paper_chroma"] + PRINTED_COLOR_LINE_MIN_CHROMA
                and abs(beyond_lightness - profiles["paper_lightness"]) <= PRINTED_COLOR_LINE_BEYOND_SAME_L):
            names.append(name)
    return names


def edge_steps_along(lab: np.ndarray, start: np.ndarray, direction: np.ndarray, normal: np.ndarray, distances_mm: np.ndarray,
                     px_per_mm: float) -> np.ndarray:
    """start에서 direction으로 distances_mm 떨어진 점마다, 선 안쪽(-normal)과 바깥(+normal) CONTINUE_PROBE_MM 거리 평균 색의 차이(ΔE).

    안팎 점 중 하나라도 이미지 밖이면 그 점은 빼고 돌려준다.
    """
    height, width = lab.shape[:2]
    points = start[None, :] + direction[None, :] * (distances_mm * px_per_mm)[:, None]
    probes = np.asarray(CONTINUE_PROBE_MM) * px_per_mm
    inside = points[:, None, :] - normal[None, None, :] * probes[None, :, None]
    outside = points[:, None, :] + normal[None, None, :] * probes[None, :, None]
    every = np.concatenate([inside, outside], axis=1)
    valid = ((every[..., 0] >= 0) & (every[..., 0] <= width - 1) & (every[..., 1] >= 0) & (every[..., 1] <= height - 1)).all(axis=1)
    # CASE: 잴 수 있는 점이 없음
    if not valid.any():
        return np.zeros(0)
    columns = np.round(every[valid, :, 0]).astype(int)
    rows = np.round(every[valid, :, 1]).astype(int)
    colors = lab[rows, columns]
    count = len(probes)
    return np.linalg.norm(colors[:, :count].mean(axis=1) - colors[:, count:].mean(axis=1), axis=1)


def sides_with_paper_beyond_corner(second_fit: SecondSearchFit, first_detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> list:
    """2차 탐색 모델의 종이 끝 변(edge) 중, 이웃 변의 안팎 색 차이가 모서리 너머(이 변 바깥)까지 이어지는 변 이름들 (종이가 이 변 너머까지 있음)."""
    # CASE: 사각형이 없음
    if second_fit.quad is None:
        return []
    quad = np.asarray(second_fit.quad, dtype=np.float64)
    center = quad.mean(axis=0)
    lab = first_detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    inside_distances = np.arange(CONTINUE_INSIDE_RANGE_MM[0], CONTINUE_INSIDE_RANGE_MM[1], CONTINUE_STEP_MM)
    beyond_distances = np.arange(CONTINUE_BEYOND_RANGE_MM[0], CONTINUE_BEYOND_RANGE_MM[1], CONTINUE_STEP_MM)
    names = []
    for name, corners in CORNERS_OF_SIDE.items():
        side = second_fit.sides.get(name)
        # CASE: 이미지 끝 변이거나 변이 없음 → 보지 않는다
        if side is None or side.kind != "edge":
            continue
        for other_name, other_corners in CORNERS_OF_SIDE.items():
            shared = set(corners) & set(other_corners)
            other = second_fit.sides.get(other_name)
            # CASE: 이웃 변이 아니거나, 이웃 변이 종이 끝 변이 아님
            if other_name == name or len(shared) != 1 or other is None or other.kind != "edge":
                continue
            corner = quad[shared.pop()]
            far_corner = quad[(set(other_corners) - set(corners)).pop()]
            along = (corner - far_corner) / max(np.linalg.norm(corner - far_corner), 1e-9)
            normal = np.array([along[1], -along[0]])
            # CASE: 법선이 안쪽을 향함 → 바깥쪽으로 뒤집는다
            if normal @ ((corner + far_corner) / 2 - center) < 0:
                normal = -normal
            side_steps = edge_steps_along(lab, corner, -along, normal, inside_distances, px_per_mm)
            beyond_steps = edge_steps_along(lab, corner, along, normal, beyond_distances, px_per_mm)
            # CASE: 이웃 변 위나 모서리 너머를 충분히 잴 수 없음 (이미지 끝)
            if len(side_steps) < 8 or len(beyond_steps) * CONTINUE_STEP_MM < CONTINUE_MIN_BEYOND_MM:
                continue
            side_step = float(np.median(side_steps))
            beyond_step = float(np.median(beyond_steps))
            # CASE: 이웃 변의 종이 끝 색 차이가 모서리 너머에서도 이어짐 → 종이가 이 변 너머까지 있다
            if side_step >= CONTINUE_MIN_SIDE_STEP and beyond_step >= max(CONTINUE_MIN_STEP, CONTINUE_RATIO * side_step):
                names.append(name)
                break
    return names


def inset_quad_by(quad: np.ndarray, distance_px: float) -> np.ndarray:
    """사각형 꼭짓점을 중심 쪽으로 옮겨 변에서 약 distance_px 들어온 사각형을 만든다."""
    center = quad.mean(axis=0)
    direction = center - quad
    lengths = np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-9)
    return quad + direction / lengths * distance_px * np.sqrt(2.0)


def second_search_is_better(second_detection: PaperDetection, first_detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> bool:
    """2차 탐색 모델의 외곽을 1차 탐색 모델의 외곽(그 자체로 믿을 수 있을 때)과 변마다 견준다. 돌려주는 값: 2차 탐색 모델을 쓸지

    - 네 변이 모두 1mm 안으로 같으면 1차 탐색 모델을 쓴다 (같은 외곽이면 그림자 띠·모양 규칙 등 오래 검증한 1차 탐색 모델 결과 그대로)
    - 변 위치가 1mm 넘게 다른 변은 두 변 사이 띠의 색을 본다.
      그림자이거나 덮개 색 → 안쪽 변이 맞다 (그림자·덮개는 결과에서 뺀다) / 종이 색 → 바깥 변이 맞다 (종이를 잘라 내지 않는다) /
      알 수 없음 → 1차 탐색 모델이 맞다고 본다 (1차 탐색 모델은 확실했으므로)
      1차 탐색 모델이 겹친 문서를 의심했으면, 2차 탐색 모델이 바깥인 변의 종이 색 띠는 다른 종이일 수 있어 알 수 없음으로 본다
    - 다른 변이 모두 2차 탐색 모델 쪽이 맞을 때만 2차 탐색 모델을 쓴다 (1차 탐색 모델이 그림자·덮개를 품었거나 종이를 잘라 낸 경우)
    """
    # CASE: 1차 탐색 모델의 네 변 사각형이 없음 → 견줄 수 없어 2차 탐색 모델을 쓴다
    if first_detection.quad is None:
        return True
    shape = work_bgr.shape[:2]
    lab = first_detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    second_quad = np.asarray(second_detection.quad, dtype=np.float64)
    first_quad = np.asarray(first_detection.quad, dtype=np.float64)
    center = second_quad.mean(axis=0)
    # CASE: 1차 탐색 모델이 종이 안의 큰 그림·표를 문서로 찾음 (네 변 너머로 같은 종이가 이어짐) → 2차 탐색 모델
    # (2차 탐색 모델을 처음 만든 이유인 '그림이 큰 문서'. 다른 종이의 모양을 직접 본 겹친 문서 판정이 있으면 하지 않는다)
    if first_detection.overlap_kind not in SHAPE_OVERLAP_KINDS and first_inside_same_paper(second_quad, first_quad, lab, px_per_mm):
        return True
    second_wrong = False
    different = 0
    for name in CORNERS_OF_SIDE:
        points = side_samples(second_quad, name)
        start_corner, end_corner = CORNERS_OF_SIDE[name]
        first_line = Line(first_quad[start_corner], (first_quad[end_corner] - first_quad[start_corner]) / max(np.linalg.norm(first_quad[end_corner] - first_quad[start_corner]), 1e-9))
        outward = points.mean(axis=0) - center
        normal = first_line.normal()
        normal = normal if normal @ outward > 0 else -normal
        # 2차 탐색 모델의 변이 1차 탐색 모델의 변보다 바깥이면 +
        offset = float(np.median(((points - first_line.point) @ normal))) / px_per_mm
        # CASE: 두 변이 거의 같음
        if abs(offset) <= SIDE_AGREE_MM:
            continue
        different += 1
        second_outer = offset > 0
        inner_points = points if not second_outer else points - normal[None, :] * offset * px_per_mm
        width_px = abs(offset) * px_per_mm
        band_mask = strip_between(inner_points, normal, 0.0, width_px, shape)
        paper_mask = strip_between(inner_points, normal, -BAND_PAPER_RANGE_MM[1] * px_per_mm, -BAND_PAPER_RANGE_MM[0] * px_per_mm, shape)
        cover_mask = strip_between(inner_points, normal, width_px + BAND_COVER_RANGE_MM[0] * px_per_mm,
                                   width_px + BAND_COVER_RANGE_MM[1] * px_per_mm, shape)
        verdict = "unknown"
        # CASE: 띠와 종이 쪽을 잴 수 있음 → 띠가 무엇인지 본다 (덮개 쪽을 잴 수 없으면(이미지 끝) 덮개 색 없이)
        if band_mask.sum() >= BAND_MIN_PIXELS and paper_mask.sum() >= BAND_MIN_PIXELS:
            cover = np.median(lab[cover_mask], axis=0) if cover_mask.sum() >= BAND_MIN_PIXELS else None
            verdict = band_verdict(np.median(lab[band_mask], axis=0), np.median(lab[paper_mask], axis=0), cover)
        # CASE: 2차 탐색 모델의 변이 안쪽인데 띠 색만으로는 덮개라고 할 수 없음 → 모서리에서 띠가 이웃 변 바깥 덮개로 이어지는지 본다
        # (덮개 색 그라데이션으로 밝아진 덮개가 종이 색에 가까워진 경우)
        if verdict not in ("shadow", "cover") and not second_outer and paper_mask.sum() >= BAND_MIN_PIXELS:
            if band_continues_cover_at_corners(lab, second_quad, name, np.median(lab[paper_mask], axis=0), px_per_mm):
                verdict = "cover"
        inner_right = verdict in ("shadow", "cover")
        # 1차 탐색 모델이 겹친 문서를 의심했으면 바깥 띠가 종이 색이어도 다른 종이일 수 있어 바깥 변이 맞다고 보지 않는다
        outer_right = verdict == "paper" and not first_detection.overlap_suspected
        # CASE: 2차 탐색 모델 쪽이 맞음 (안쪽이 맞고 2차 탐색 모델이 안쪽, 또는 바깥이 맞고 2차 탐색 모델이 바깥)
        if (inner_right and not second_outer) or (outer_right and second_outer):
            continue
        second_wrong = True
    # CASE: 네 변이 모두 같음 → 1차 탐색 모델 그대로
    if different == 0:
        return False
    # 다른 변이 모두 2차 탐색 모델 쪽이 맞을 때만 2차 탐색 모델을 쓴다
    return not second_wrong


def choose_search_model(first_detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float, settings: Settings) -> tuple:
    """2차 탐색 모델로 외곽을 맞추고, 1차 탐색 모델 결과(first_detection) 대신 쓸지 정한다. 돌려주는 값: (2차 탐색 모델 결과, 쓸 문서 찾기 결과 또는 None)

    쓰지 않는 경우 (None):
    - 2차 탐색 모델이 확실하지 않음
    - 종이가 덮개와 구별되지 않는 2차 탐색 모델의 변 너머에 글자가 있음 (같은 종이가 이어짐)
    - 이웃 변의 종이 끝이 모서리 너머까지 이어지는 2차 탐색 모델의 변이 있음 (종이가 그 변 너머까지 있음)
    - 종이·여백 색 차이는 충분한데 1차 탐색 모델이 확실하지 않고 2차 탐색 모델에 이미지 끝 변이 있음 (덮개로 확인하지 못한 변)
    - 1차 탐색 모델도 확실하고, 두 외곽이 같거나 2차 탐색 모델이 틀린 변이 있음 (second_search_is_better)
    """
    second_fit = run_second_search(work_bgr, px_per_mm)
    second_detection = detection_from_second_search(second_fit, first_detection, work_bgr, px_per_mm) if second_fit.confident else None
    # CASE: 확실한 사각형이 없음
    if second_detection is None:
        return second_fit, None
    first_decision = angle_selector.choose_angle_from_sides(first_detection.sides, settings)
    first_angle_reliable = first_decision is not None and first_decision.reliable and first_decision.basis in (
        angle_selector.BASIS_SHADOW, angle_selector.BASIS_PARALLEL, angle_selector.BASIS_ADJACENT)
    first_sure = first_search_sure(first_detection, first_angle_reliable, settings.low_contrast_review_score)
    # CASE: 종이가 덮개와 구별되지 않는 2차 탐색 모델의 변 너머에 글자가 있음 → 같은 종이가 이어지는 것이라 1차 탐색 모델을 쓴다
    if invisible_sides_with_text_beyond(second_fit, work_bgr, px_per_mm):
        return second_fit, None
    # CASE: 이웃 변의 종이 끝이 모서리 너머까지 이어지는 변이 있음 → 종이가 그 변 너머까지 있어(조명으로 어두워진 여백을 덮개로 봄 등)
    # 2차 탐색 모델이 종이를 잘라 낸 것이라 1차 탐색 모델을 쓴다
    if sides_with_paper_beyond_corner(second_fit, first_detection, work_bgr, px_per_mm):
        return second_fit, None
    # CASE: 종이·여백 색 차이는 충분한데 1차 탐색 모델이 확실하지 않고(이미지 끝에 많이 닿음, 곧은 변으로 기울기를 못 정함 등)
    # 2차 탐색 모델에 이미지 끝 변이 있음 → 덮개로 확인하지 못한 변이 있어 1차 탐색 모델을 쓴다
    # (이미지 끝에 걸린 같은 색의 다른 종이까지 한 사각형으로 보는 겹친 문서. 1차 탐색 모델은 이런 문서를 검수 대상으로 보낸다)
    if (not first_sure and first_detection.background.paper_score >= settings.low_contrast_review_score
            and any(side.kind == "image_edge" for side in second_fit.sides.values())):
        return second_fit, None
    # CASE: 1차 탐색 모델의 외곽도 그 자체로 확실함 → 두 외곽을 변마다 견주어, 같거나 2차 탐색 모델이 틀린 변이 있으면 1차 탐색 모델을 쓴다
    # (2차 탐색 모델은 1차 탐색 모델이 확실하지 않을 때와, 1차 탐색 모델이 그림자·덮개를 품거나 종이를 잘라 냈거나 종이 안의 그림을 문서로 찾은
    #  것이 확인될 때만 쓴다)
    if first_sure and not second_search_is_better(second_detection, first_detection, work_bgr, px_per_mm):
        return second_fit, None
    return second_fit, second_detection
