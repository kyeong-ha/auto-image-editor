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

from .angle_selector import SIDE_NAMES_KO
from .geometry import Line, side_angle_deg
from .outline_model import OUTSIDE_COVER_START_MM, OutlineFit, find_ink, shadow_of
from .paper_detector import (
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

# 종이 바깥 그림자로 보는 덮개까지의 틈 (mm). 외곽 모형은 변에서 1mm부터 덮개를 찾으므로 그림자가 없어도 틈이 1mm 안팎이다
OUTER_SHADOW_MIN_GAP_MM = OUTSIDE_COVER_START_MM[0] + 0.5
# 종이 위 그림자로 보는 최소 폭 (mm)
INNER_SHADOW_MIN_MM = 0.5
# 그림자 띠를 그림자 바깥으로 조금 더 넓히는 폭 (mm, 그림자 끝의 흐린 부분)
SHADOW_BAND_EXTRA_MM = 0.5
# 꼭짓점 순서(위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)에서 변마다 양 끝 꼭짓점 번호
CORNERS_OF_SIDE = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
# 지금 방식의 외곽과 상관없이 그대로 쓰는 겹친 문서 판정 (다른 종이의 모양을 직접 본 것)
SHAPE_OVERLAP_KINDS = ("protrusion", "foreign_edge")
# 지금 방식의 덮개 색이 외곽 모형의 덮개 색과 이 ΔE 안이면 지금 방식이 가려낸 '여백과 다른 색 덩어리'를 믿는다
SAME_COVER_DELTA_E = 6.0
# 두 외곽이 이만큼(겹친 넓이 / 합친 넓이) 같으면 같은 외곽으로 본다
SAME_OUTLINE_IOU = 0.9
# 떨어진 종이 조각: 새 외곽 바깥에 이 비율 넘게 있는 덩어리만 본다 (새 외곽 안의 덩어리는 같은 종이의 일부)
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
# 안쪽 사각형 판정 (지금 방식이 종이 안의 큰 그림·표를 문서로 찾음): 외곽 모형이 세 변 이상에서 지금 방식보다 1mm 넘게 바깥이고
# (나머지 변은 1mm 안으로 같음. 그림이 그 변의 종이 끝까지 닿은 경우), 다른 변마다 지금 방식 변 바로 바깥 띠(0.5~3mm)의 픽셀 중
# 이 비율 넘게 '외곽 모형 변 바로 안쪽(1~4mm)의 종이 색'이고 덮개 색인 픽셀은 이 비율 이하면, 지금 방식 변 너머로 같은 종이가
# 이어지는 것이라 외곽 모형을 쓴다. 겹친 다른 종이는 보통 한두 변 쪽으로만 튀어나와 해당하지 않는다
INNER_RECT_MIN_SIDES = 3
INNER_RECT_OUTSIDE_MM = (0.5, 3.0)
INNER_RECT_PAPER_MM = (1.0, 4.0)
INNER_RECT_MIN_PAPER_SHARE = 0.8
INNER_RECT_MAX_COVER_SHARE = 0.05
# 픽셀을 종이 색으로 보는 기준: 종이 색과 이 ΔE 안이고 덮개 색까지 거리의 BAND_MATCH_RATIO 이하
INNER_RECT_PAPER_DELTA_E = 6.0
# 종이가 덮개와 구별되지 않는 변(미농지·흰 종이)은 변 너머(2mm 바깥부터, 사각형 밖) 잉크(글자)가 이 넓이(mm²)를 넘으면 믿지 않는다.
# 그런 변은 경계선 하나가 유일한 증거라, 너머에 글자가 있으면 같은 종이가 이어지는 것이다 (미농지에서 글자 없는 빈 곳의 경계를
# 위 변으로 잡아 맨 위 글자 줄을 잘랐다). 흰 덮개 위 흰 종이는 변 너머가 덮개라 글자가 없다
INVISIBLE_SIDE_TEXT_BEYOND_MM = 2.0
INVISIBLE_SIDE_MAX_TEXT_MM2 = 30.0


def outlines_agree(first: PaperDetection, second: PaperDetection) -> bool:
    """두 문서 찾기 결과의 종이 모양(네 변으로 만든 사각형)이 거의 같은지 (겹친 넓이 / 합친 넓이 0.9 이상)."""
    shape = first.paper_mask.shape[:2]
    first_mask = polygon_to_mask(np.asarray(first.quad, dtype=np.float64), shape) > 0
    second_mask = polygon_to_mask(np.asarray(second.quad, dtype=np.float64), shape) > 0
    union = float((first_mask | second_mask).sum())
    return union > 0 and float((first_mask & second_mask).sum()) / union >= SAME_OUTLINE_IOU


def shadow_widths_mm(side_fit) -> tuple:
    """변 하나의 그림자 폭 (종이 바깥, 종이 위) (mm). 그림자가 없으면 0."""
    outer = 0.0
    # CASE: 덮개까지 틈이 1.5mm 넘음 → 그 틈은 종이 바깥 그림자 (외곽 모형 변 검사에서 덮개를 어둡게 한 그림자임을 확인했다)
    if side_fit.outside_gap_mm is not None and side_fit.outside_gap_mm >= OUTER_SHADOW_MIN_GAP_MM:
        outer = float(side_fit.outside_gap_mm)
    inner = float(side_fit.inner_shadow_mm) if side_fit.inner_shadow_mm >= INNER_SHADOW_MIN_MM else 0.0
    return outer, inner


def inset_quad(lines: dict, center: np.ndarray, distance_px: float) -> np.ndarray | None:
    """네 변을 모두 안쪽으로 distance_px만큼 옮긴 사각형 꼭짓점. 만들 수 없으면 None."""
    return build_quad({name: line.offset(distance_px, toward=center) for name, line in lines.items()})


def paper_lab_in_quad(lab: np.ndarray, quad: np.ndarray, lines: dict, px_per_mm: float) -> tuple:
    """사각형 종이의 색을 지금 방식(estimate_paper_lab)과 같은 규칙으로 잰다. 돌려주는 값: (종이 색 Lab, 종이 끝 안쪽 띠 색을 썼는지)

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
    # 종이 색: 지금 방식과 같게 살짝 흐린 이미지를 조명 보정해 잰다
    lab = base.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    paper_lab, paper_color_from_edge = paper_lab_in_quad(lab, quad, lines, px_per_mm)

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

    1. 지금 방식이 다른 종이의 모양을 직접 본 판정 (튀어나온 영역, 네 변과 다른 직선 테두리), 또는 지금 방식의 외곽이
       새 외곽과 거의 같을 때의 판정 (같은 외곽으로 한 판정이므로)
    2. 지금 방식이 가려낸 '여백과 다른 색 덩어리'(조명 보정 포함)를 믿을 수 있으면 (지금 방식의 덮개 색이 외곽 모형의 덮개 색과
       같음), 그 덩어리로 새 외곽에 대해 다시 본다: 새 외곽 바깥으로 크게 튀어나왔는지(포스트잇 같은 부착물은 뺀다),
       새 외곽 바깥의 떨어진 큰 종이 조각(외곽 모형의 덮개 색에 더 가까운 덩어리는 뺀다).
       지금 방식이 종이 색을 덮개 색으로 잘못 골랐으면 그 덩어리는 진짜 덮개라 쓰지 않는다.
       (변이 끝난 뒤에도 이어지는지는 덩어리 윤곽이 변과 맞아야 하는 검사라, 그림자를 뺀 새 외곽의 변으로는 다시 보지 않는다)
    3. 새 외곽 바깥의 글자 (여백과 색이 비슷한 다른 종이)
    """
    # CASE: 지금 방식이 겹친 문서로 판정했고, 다른 종이의 모양을 직접 봤거나 지금 방식의 외곽이 새 외곽과 거의 같음 → 그 판정을 쓴다
    if base.overlap_suspected and (base.overlap_kind in SHAPE_OVERLAP_KINDS or outlines_agree(base, replace(base, quad=quad))):
        return True, base.overlap_detail
    lab = base.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    cover_lab = fit.evidence.cover_lab if fit.evidence is not None else None
    # CASE: 지금 방식의 덮개 색이 외곽 모형의 덮개 색과 같음 → 지금 방식이 가려낸 덩어리로 새 외곽에 대해 다시 본다
    if cover_lab is None or np.linalg.norm(np.asarray(base.background.mean_lab) - cover_lab) <= SAME_COVER_DELTA_E:
        lines = {name: side_line.line for name, side_line in sides.items()}
        found, detail = detect_overlap(base.component_mask, sides, lines, lab, base.background, paper_lab, px_per_mm)
        # CASE: 여백과 다른 색 덩어리가 새 외곽 바깥으로 크게 튀어나옴
        if found:
            return True, detail
        # CASE: 지금 방식이 떨어진 덩어리를 남겼음 → 새 외곽 바깥의 종이 같은 것만 떨어진 종이 조각으로 본다
        if base.other_blobs_mask is not None and base.other_blobs_mask.any():
            new_mask = polygon_to_mask(quad, work_bgr.shape[:2]) > 0
            found, detail = detect_separate_paper(paper_blobs_outside(base.other_blobs_mask, new_mask, lab, paper_lab, cover_lab), px_per_mm)
            # CASE: 새 외곽 바깥에 큰 종이 조각이 있음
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
        # CASE: 외곽 모형의 덮개 색에 더 가까움 → 덮개 (조명·얼룩으로 조금 다르게 보이는 곳)
        if cover_lab is not None and np.linalg.norm(color - cover_lab) < np.linalg.norm(color - paper_lab):
            continue
        kept[blob] = 255
    return kept


def base_outline_sure(base: PaperDetection, base_angle_reliable: bool, low_contrast_review_score: float) -> bool:
    """지금 방식이 찾은 외곽을 그 자체로 믿을 수 있는지 (외곽 때문에 검수 대상이 될 사유가 없음).

    종이 모양이 정상이고, 종이와 여백 색 차이 점수가 검수 기준 이상이며, 문서가 이미지 끝에 너무 많이 닿지 않았고,
    문서 변(그림자·평행한 두 변·수직인 두 변)으로 기울기를 정할 수 있을 때.
    색 차이 점수는 '색 차이가 작음' 표시와 상관없이 본다 (그림자 경계선으로 찾은 흰 덮개 위 흰 종이는 표시가 꺼져 있어도 점수가 1 안팎이다).
    """
    low_contrast = base.background.paper_score < low_contrast_review_score
    return base.shape_reliable and not low_contrast and base.border_touch_ratio <= 0.6 and base_angle_reliable


def side_samples(quad: np.ndarray, name: str) -> np.ndarray:
    """사각형 한 변 위의 점들 (변 길이의 SIDE_SAMPLE_RANGE 구간에서 고르게 9개)."""
    first, second = CORNERS_OF_SIDE[name]
    fractions = np.linspace(SIDE_SAMPLE_RANGE[0], SIDE_SAMPLE_RANGE[1], 9)
    return quad[first][None, :] + fractions[:, None] * (quad[second] - quad[first])[None, :]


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


def invisible_sides_with_text_beyond(fit: OutlineFit, work_bgr: np.ndarray, px_per_mm: float) -> list:
    """종이가 덮개와 구별되지 않는 경계 변 중, 변 너머(2mm 바깥부터, 사각형 밖)에 잉크(글자)가 30mm² 넘게 있는 변 이름들."""
    invisible = {name: side for name, side in fit.sides.items() if side.kind == "edge" and not side.paper_visible and side.line is not None}
    # CASE: 그런 변이 없음
    if not invisible or fit.quad is None:
        return []
    shape = work_bgr.shape[:2]
    ink = find_ink(work_bgr, px_per_mm) > 0
    outside_quad = polygon_to_mask(np.asarray(fit.quad, dtype=np.float64), shape) == 0
    rows, columns = np.nonzero(ink & outside_quad)
    points = np.stack([columns, rows], axis=1).astype(np.float64)
    center = np.asarray(fit.quad, dtype=np.float64).mean(axis=0)
    names = []
    for name, side in invisible.items():
        normal = side.line.normal()
        normal = normal if normal @ (side.line.point - center) > 0 else -normal
        beyond = (points - side.line.point) @ normal > INVISIBLE_SIDE_TEXT_BEYOND_MM * px_per_mm
        # CASE: 변 너머에 글자가 많음 → 같은 종이가 이어진다
        if beyond.sum() > INVISIBLE_SIDE_MAX_TEXT_MM2 * px_per_mm * px_per_mm:
            names.append(name)
    return names


def base_inside_same_paper(outline_quad: np.ndarray, base_quad: np.ndarray, lab: np.ndarray, px_per_mm: float) -> bool:
    """지금 방식의 사각형이 외곽 모형 사각형 안에 있고(세 변 이상이 1mm 넘게 안쪽, 나머지는 같음), 그 변들 바로 바깥이 같은 종이인지.

    변마다 '같은 종이'는 지금 방식 변 바로 바깥 띠(0.5~3mm) 픽셀의 80% 넘게가 외곽 모형 변 바로 안쪽(1~4mm)의 종이 색이고
    덮개 색(외곽 모형 변 바깥 2~6mm, 이미지 끝 변은 다른 변들의 덮개 색)인 픽셀이 5% 이하일 때다.
    진짜 종이 끝이면 바로 바깥은 덮개나 그림자다. 그림이 큰 문서에서 지금 방식이 그림 테두리를 변으로 잡으면 바로 바깥은 종이 여백이다.
    """
    shape = lab.shape[:2]
    center = outline_quad.mean(axis=0)
    sides = []
    for name in CORNERS_OF_SIDE:
        first, second = CORNERS_OF_SIDE[name]
        direction = base_quad[second] - base_quad[first]
        base_line = Line(base_quad[first], direction / max(np.linalg.norm(direction), 1e-9))
        outline_points = side_samples(outline_quad, name)
        normal = base_line.normal()
        normal = normal if normal @ (outline_points.mean(axis=0) - center) > 0 else -normal
        offset = float(np.median((outline_points - base_line.point) @ normal)) / px_per_mm
        # CASE: 두 변이 같음 → 이 변은 보지 않는다
        if abs(offset) <= SIDE_AGREE_MM:
            continue
        # CASE: 외곽 모형 변이 지금 방식보다 안쪽 → 안쪽 사각형이 아니다
        if offset < 0:
            return False
        base_points = side_samples(base_quad, name)
        outside = strip_between(base_points, normal, INNER_RECT_OUTSIDE_MM[0] * px_per_mm, INNER_RECT_OUTSIDE_MM[1] * px_per_mm, shape)
        paper = strip_between(outline_points, normal, -INNER_RECT_PAPER_MM[1] * px_per_mm, -INNER_RECT_PAPER_MM[0] * px_per_mm, shape)
        cover = strip_between(outline_points, normal, BAND_COVER_RANGE_MM[0] * px_per_mm, BAND_COVER_RANGE_MM[1] * px_per_mm, shape)
        # CASE: 띠를 잴 수 없음
        if outside.sum() < BAND_MIN_PIXELS or paper.sum() < BAND_MIN_PIXELS:
            return False
        cover_color = np.median(lab[cover], axis=0) if cover.sum() >= BAND_MIN_PIXELS else None
        sides.append((lab[outside], np.median(lab[paper], axis=0), cover_color))
    covers = [cover for _, _, cover in sides if cover is not None]
    # CASE: 지금 방식보다 바깥인 변이 적음(겹친 다른 종이일 수 있음) 또는 덮개 색을 잰 변이 없음
    if len(sides) < INNER_RECT_MIN_SIDES or not covers:
        return False
    for colors, paper_color, cover_color in sides:
        cover_color = cover_color if cover_color is not None else np.median(np.array(covers), axis=0)
        to_paper = np.linalg.norm(colors - paper_color, axis=1)
        to_cover = np.linalg.norm(colors - cover_color, axis=1)
        paper_share = float(((to_paper <= INNER_RECT_PAPER_DELTA_E) & (to_paper <= BAND_MATCH_RATIO * to_cover)).mean())
        cover_share = float(((to_cover <= INNER_RECT_PAPER_DELTA_E) & (to_cover <= BAND_MATCH_RATIO * to_paper)).mean())
        # CASE: 이 변 바로 바깥이 같은 종이가 아님 (덮개·그림자·다른 색)
        if paper_share <= INNER_RECT_MIN_PAPER_SHARE or cover_share > INNER_RECT_MAX_COVER_SHARE:
            return False
    return True


def compare_with_base(outline: PaperDetection, base: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """외곽 모형의 외곽을 지금 방식의 외곽(그 자체로 믿을 수 있을 때)과 변마다 견준다. 돌려주는 값: (외곽 모형을 쓸지, 설명)

    - 네 변이 모두 1mm 안으로 같으면 지금 방식을 쓴다 (같은 외곽이면 그림자 띠·모양 규칙 등 오래 검증한 지금 방식 결과 그대로)
    - 변 위치가 1mm 넘게 다른 변은 두 변 사이 띠의 색을 본다.
      그림자이거나 덮개 색 → 안쪽 변이 맞다 (그림자·덮개는 결과에서 뺀다) / 종이 색 → 바깥 변이 맞다 (종이를 잘라 내지 않는다) /
      알 수 없음 → 지금 방식이 맞다고 본다 (지금 방식은 확실했으므로)
      지금 방식이 겹친 문서를 의심했으면, 외곽 모형이 바깥인 변의 종이 색 띠는 다른 종이일 수 있어 알 수 없음으로 본다
    - 다른 변이 모두 외곽 모형 쪽이 맞을 때만 외곽 모형을 쓴다 (지금 방식이 그림자·덮개를 품었거나 종이를 잘라 낸 경우)
    설명은 지금 방식을 쓴 이유가 외곽이 달라서일 때만 붙인다.
    """
    # CASE: 지금 방식의 네 변 사각형이 없음 → 견줄 수 없어 외곽 모형을 쓴다
    if base.quad is None:
        return True, ""
    shape = work_bgr.shape[:2]
    lab = base.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    outline_quad = np.asarray(outline.quad, dtype=np.float64)
    base_quad = np.asarray(base.quad, dtype=np.float64)
    center = outline_quad.mean(axis=0)
    # CASE: 지금 방식이 종이 안의 큰 그림·표를 문서로 찾음 (네 변 너머로 같은 종이가 이어짐) → 외곽 모형
    # (외곽 모형을 처음 만든 이유인 '그림이 큰 문서'. 다른 종이의 모양을 직접 본 겹친 문서 판정이 있으면 하지 않는다)
    if base.overlap_kind not in SHAPE_OVERLAP_KINDS and base_inside_same_paper(outline_quad, base_quad, lab, px_per_mm):
        return True, ""
    wrong_sides = []
    different = 0
    for name in CORNERS_OF_SIDE:
        points = side_samples(outline_quad, name)
        first, second = CORNERS_OF_SIDE[name]
        base_line = Line(base_quad[first], (base_quad[second] - base_quad[first]) / max(np.linalg.norm(base_quad[second] - base_quad[first]), 1e-9))
        outward = points.mean(axis=0) - center
        normal = base_line.normal()
        normal = normal if normal @ outward > 0 else -normal
        # 외곽 모형 변이 지금 방식 변보다 바깥이면 +
        offset = float(np.median(((points - base_line.point) @ normal))) / px_per_mm
        # CASE: 두 변이 거의 같음
        if abs(offset) <= SIDE_AGREE_MM:
            continue
        different += 1
        outline_outer = offset > 0
        inner_points = points if not outline_outer else points - normal[None, :] * offset * px_per_mm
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
        inner_right = verdict in ("shadow", "cover")
        # 지금 방식이 겹친 문서를 의심했으면 바깥 띠가 종이 색이어도 다른 종이일 수 있어 바깥 변이 맞다고 보지 않는다
        outer_right = verdict == "paper" and not base.overlap_suspected
        # CASE: 외곽 모형 쪽이 맞음 (안쪽이 맞고 외곽 모형이 안쪽, 또는 바깥이 맞고 외곽 모형이 바깥)
        if (inner_right and not outline_outer) or (outer_right and outline_outer):
            continue
        wrong_sides.append(f"{SIDE_NAMES_KO[name]} {offset:+.1f}mm")
    # CASE: 네 변이 모두 같음 → 지금 방식 그대로
    if different == 0:
        return False, ""
    # CASE: 다른 변이 모두 외곽 모형 쪽이 맞음
    if not wrong_sides:
        return True, ""
    return False, "외곽 모형과 지금 방식의 외곽이 달라 지금 방식으로 찾은 외곽을 씀 (" + ", ".join(wrong_sides) + ")"
