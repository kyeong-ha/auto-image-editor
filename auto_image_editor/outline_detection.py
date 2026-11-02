"""외곽 모형(outline_model)으로 찾은 사각형을 문서 찾기 결과(PaperDetection)로 바꾼다 (2026-11-02 3단계).

지금 방식(paper_detector)으로 찾은 결과에서 여백 색·조명 보정은 그대로 쓰고,
종이 모양·네 변·종이 색·그림자 띠는 외곽 모형 결과로 바꾸고, 겹친 문서 판정은 새 외곽으로 다시 한다.
- 종이 모양은 네 변(자를 선, 변 안쪽 그림자를 뺀 선)으로 만든 사각형 전체다. 접히거나 찢어진 모서리, 변의 홈도 종이로 본다
  (요구사항 2026-11-01: 종이 전체를 남기고 자른다).
- 그림자가 있는 변은 그림자 띠(종이 위 그림자 + 종이 바깥 그림자)를 따로 남긴다. 띠 아래 글자를 찾고(자르지 않도록),
  남긴 그림자를 여백으로 세지 않는 데 쓴다.
- 겹친 문서: 지금 방식이 찾은 외곽이 새 외곽과 거의 같으면 지금 방식의 판정을 그대로 쓰고(외곽선 모양으로 보는 검사들),
  새 외곽 바깥의 덮개 아닌 큰 덩어리와 새 외곽 바깥의 글자도 본다. 지금 방식의 외곽이 틀렸으면(흰 덮개 위 흰 종이 등)
  그 외곽으로 한 판정은 진짜 종이의 글자·가장자리를 '문서 밖'으로 보므로 쓰지 않는다.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .geometry import side_angle_deg
from .outline_model import OUTSIDE_COVER_START_MM, OutlineFit
from .paper_detector import (
    PaperDetection,
    SideLine,
    build_quad,
    detect_outside_text,
    detect_overlap,
    detect_separate_paper,
    estimate_paper_lab,
    polygon_to_mask,
)

# 종이 바깥 그림자로 보는 덮개까지의 틈 (mm). 외곽 모형은 변에서 1mm부터 덮개를 찾으므로 그림자가 없어도 틈이 1mm 안팎이다
OUTER_SHADOW_MIN_GAP_MM = OUTSIDE_COVER_START_MM[0] + 0.5
# 종이 위 그림자로 보는 최소 폭 (mm)
INNER_SHADOW_MIN_MM = 0.5
# 그림자 띠를 그림자 바깥으로 조금 더 넓히는 폭 (mm, 그림자 끝의 흐린 부분)
SHADOW_BAND_EXTRA_MM = 0.5
# 꼭짓점 순서(위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)에서 변마다 양 끝 꼭짓점 번호
CORNERS_OF_SIDE = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
# 지금 방식의 외곽이 새 외곽과 이만큼(겹친 넓이 / 합친 넓이) 같으면 지금 방식의 겹친 문서 판정을 그대로 쓴다
SAME_OUTLINE_IOU = 0.9
# 지금 방식의 외곽과 상관없이 그대로 쓰는 겹친 문서 판정 (다른 종이의 모양을 직접 본 것)
SHAPE_OVERLAP_KINDS = ("protrusion", "foreign_edge")
# 떨어진 종이 조각: 새 외곽 바깥에 이 비율 넘게 있는 덩어리만 본다 (새 외곽 안의 덩어리는 같은 종이의 일부)
SEPARATE_OUTSIDE_RATIO = 0.5


def shadow_widths_mm(side_fit) -> tuple:
    """변 하나의 그림자 폭 (종이 바깥, 종이 위) (mm). 그림자가 없으면 0."""
    outer = 0.0
    # CASE: 덮개까지 틈이 1.5mm 넘음 → 그 틈은 종이 바깥 그림자 (외곽 모형 변 검사에서 덮개를 어둡게 한 그림자임을 확인했다)
    if side_fit.outside_gap_mm is not None and side_fit.outside_gap_mm >= OUTER_SHADOW_MIN_GAP_MM:
        outer = float(side_fit.outside_gap_mm)
    inner = float(side_fit.inner_shadow_mm) if side_fit.inner_shadow_mm >= INNER_SHADOW_MIN_MM else 0.0
    return outer, inner


def detection_from_outline(fit: OutlineFit, base: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> PaperDetection | None:
    """외곽 모형 결과(확실한 것)로 문서 찾기 결과를 만든다. 네 변으로 종이 모양을 만들 수 없으면 None.

    base: 지금 방식으로 찾은 결과 (여백 색·조명 보정은 그대로 쓰고, 겹친 문서 판정은 새 외곽과 견주어 다시 한다)
    """
    lines = {name: side.line for name, side in fit.sides.items()}
    quad = build_quad(lines)
    # CASE: 네 변이 다 없거나 꼭짓점을 만들 수 없음
    if quad is None or len(lines) != 4:
        return None
    shape = work_bgr.shape[:2]
    paper_mask = polygon_to_mask(quad, shape)
    # 종이 색: 지금 방식과 같게 살짝 흐린 이미지를 조명 보정해 종이 안쪽(5mm 줄인 곳)에서 잰다
    lab = base.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    erode_size = max(3, int(round(5 * px_per_mm)) | 1)
    inner = cv2.erode(paper_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size)))
    paper_lab, paper_color_from_edge = estimate_paper_lab(lab, inner if inner.any() else paper_mask, paper_mask, px_per_mm)

    center = quad.mean(axis=0)
    perimeter = 0.0
    image_edge_length = 0.0
    sides = {}
    band_masks = {}
    for name, side_fit in fit.sides.items():
        first, second = CORNERS_OF_SIDE[name]
        length_mm = float(np.linalg.norm(quad[first] - quad[second])) / px_per_mm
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
    overlap, overlap_detail = outline_overlap(fit, base, quad, sides, work_bgr, paper_lab, px_per_mm)
    return replace(
        base,
        paper_mask=paper_mask,
        component_mask=component,
        sides=sides,
        quad=quad,
        coarse_angle_deg=float(fit.frame_angle_deg if fit.frame_angle_deg is not None else fit.angle_deg),
        paper_lab=paper_lab,
        border_touch_ratio=image_edge_length / max(perimeter, 1e-6),
        shape_reliable=True,
        edge_band_masks=band_masks,
        transition_band_masks=dict(band_masks),
        shadow_anchored=False,
        shadow_anchor_note="",
        paper_color_from_edge=paper_color_from_edge,
        outline_fitted=True,
        overlap_suspected=overlap,
        overlap_detail=overlap_detail,
    )


def outline_overlap(fit: OutlineFit, base: PaperDetection, quad: np.ndarray, sides: dict, work_bgr: np.ndarray,
                    paper_lab: np.ndarray, px_per_mm: float) -> tuple:
    """새 외곽으로 겹친 문서를 판정한다. 돌려주는 값: (겹친 문서 의심, 설명)

    1. 지금 방식이 다른 종이의 모양을 직접 봤거나(튀어나온 영역, 다른 직선 테두리) 지금 방식의 외곽이 새 외곽과 거의 같으면
       지금 방식의 판정
    2. 지금 방식이 찾은 '여백과 다른 색 덩어리'(조명 보정 포함)가 새 외곽 바깥으로 크게 튀어나왔는지 (포스트잇 같은 부착물은 뺀다)
    3. 지금 방식이 찾은 떨어진 덩어리 중 새 외곽 바깥에 있는 큰 종이 조각
    4. 새 외곽 바깥의 글자 (여백과 색이 비슷한 다른 종이)
    """
    shape = work_bgr.shape[:2]
    new_mask = polygon_to_mask(quad, shape) > 0
    old_mask = polygon_to_mask(np.asarray(base.quad, dtype=np.float64), shape) > 0
    union = float((new_mask | old_mask).sum())
    same_outline = union > 0 and float((new_mask & old_mask).sum()) / union >= SAME_OUTLINE_IOU
    # CASE: 지금 방식이 겹친 문서로 판정했고, 다른 종이의 모양을 직접 봤거나 지금 방식의 외곽이 새 외곽과 거의 같음 → 그 판정을 쓴다
    if base.overlap_suspected and (base.overlap_kind in SHAPE_OVERLAP_KINDS or same_outline):
        return True, base.overlap_detail
    lines = {name: side_line.line for name, side_line in sides.items()}
    lab = base.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    found, detail = detect_overlap(base.component_mask, sides, lines, lab, base.background, paper_lab, px_per_mm)
    # CASE: 여백과 다른 색 덩어리가 새 외곽 바깥으로 크게 튀어나옴
    if found:
        return True, detail
    # CASE: 지금 방식이 떨어진 덩어리를 남겼음 → 새 외곽 바깥에 있는 것만 떨어진 종이 조각으로 본다
    if base.other_blobs_mask is not None and base.other_blobs_mask.any():
        found, detail = detect_separate_paper(blobs_outside(base.other_blobs_mask, new_mask), px_per_mm)
        # CASE: 새 외곽 바깥에 큰 종이 조각이 있음
        if found:
            return True, detail
    return detect_outside_text(work_bgr, quad, sides, px_per_mm)


def blobs_outside(blobs: np.ndarray, paper: np.ndarray) -> np.ndarray:
    """덩어리들 중 종이(paper) 바깥에 절반 넘게 있는 것만 남긴다."""
    count, labels = cv2.connectedComponents((blobs > 0).astype(np.uint8), connectivity=8)
    kept = np.zeros(blobs.shape, dtype=np.uint8)
    for label in range(1, count):
        blob = labels == label
        # CASE: 덩어리가 절반 넘게 종이 바깥 → 남긴다 (종이 안의 덩어리는 같은 종이의 일부)
        if float((blob & ~paper).sum()) > SEPARATE_OUTSIDE_RATIO * float(blob.sum()):
            kept[blob] = 255
    return kept
