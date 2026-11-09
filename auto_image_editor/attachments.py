"""종이 끝을 넘어 튀어나온 부착물(포스트잇 등) 찾기.

요구사항 R1-4: 포스트잇처럼 문서 밖으로 튀어나온 부착물은 문서에 넣지 않는다.
부착물 색은 문서 찾기에서 이미 빠지지만, 그 위에 쓴 손글씨("Ab-7" 같은 분류 표시)가 글자로 잡히면
그 글씨를 지키려고 그 변 전체를 종이 밖 덮개까지 넓혀 자르게 된다 (2026-11-08 실제 스캔 시험).
그래서 부착물을 찾아 그 위의 글씨와 색 덩어리를 문서 내용에서 뺀다.

부착물로 보는 조건 (실제 스캔 11장에서 잰 값: 포스트잇은 채도 20~60, 크기 13~29 × 29~39mm, 직사각형을 85~100% 채움)
- 색: 채도가 충분하고(15 이상) 종이와 색 방향(a·b)이 15 넘게 다르며, 종이보다 뚜렷이 색이 진하거나 색상이 다름
  (그림자는 종이를 어둡게 할 뿐 색이 진해지거나 색상이 바뀌지 않는다)
- 덮개 색과도 다름 (색이 진한 덮개를 부착물로 보지 않도록)
- 모양: 고르게 칠해진 직사각형 (최소 외접 사각형을 80% 넘게 채움), 짧은 변 8mm 이상, 긴 변 100mm 이하
  (붉은 괘선·빨간 도장·넘버링 같은 가는 획은 채움 비율이 낮고, 겹친 다른 문서는 길이가 길다)
- 종이 밖으로 튀어나옴 (종이 밖 부분이 20mm² 이상, 또는 바깥쪽이 덮개에 닿음)이면서 종이에 붙어 있음 (종이 끝 2mm 안에 닿음).
  덮개에 닿는 조건은, 포스트잇이 종이 끝을 넘어 붙어 찾은 종이 모양(네 변)이 포스트잇 바깥 끝까지 넓어진 경우를 잡는다
  (2026-11-08 찢긴 신문: 오른쪽 변을 포스트잇 끝으로 잡아 포스트잇이 종이 모양 안에 들어갔다).
  종이 안에만 있는 부착물은 문서 위에 있는 것이라 그대로 두고, 덮개 위에 따로 놓인 것은 문서와 상관없다
"""

from __future__ import annotations

import cv2
import numpy as np

from .crop_planner import make_rotated_frame

# 부착물로 볼 색: 채도(a·b 크기) 하한, 종이와의 a·b 거리 하한
ATTACHMENT_MIN_CHROMA = 15.0
ATTACHMENT_MIN_AB_DISTANCE = 15.0
# 종이보다 이만큼 채도가 높으면 '색이 진함'
ATTACHMENT_MORE_CHROMA = 8.0
# 종이가 이보다 채도가 높으면(색 종이) 색상 방향 차이로도 본다: 이 각도(도) 이상 다르면 '색상이 다름'
ATTACHMENT_COLORED_PAPER_CHROMA = 8.0
ATTACHMENT_MIN_HUE_DEGREES = 30.0
# 덮개 색과 이만큼(ΔE) 넘게 달라야 한다
ATTACHMENT_MIN_COVER_DELTA_E = 12.0
# 모양 조건
ATTACHMENT_MIN_AREA_MM2 = 100.0
ATTACHMENT_MIN_SHORT_MM = 8.0
ATTACHMENT_MAX_LONG_MM = 100.0
ATTACHMENT_MIN_FILL = 0.8
ATTACHMENT_MIN_OUTSIDE_MM2 = 20.0
# 종이에 붙어 있다고 보는 거리 (mm): 종이 영역을 이만큼 넓힌 곳에 닿아야 한다
ATTACHMENT_TOUCH_MM = 2.0
# 바깥쪽이 덮개에 닿았다고 보는 조건: 부착물을 이 거리(mm) 넓힌 띠에 덮개가 이 넓이(mm²) 이상 들어온다
ATTACHMENT_COVER_TOUCH_MM = 1.0
ATTACHMENT_MIN_COVER_TOUCH_MM2 = 5.0
# 부착물 둘레의 테두리·그림자까지 덮도록 넓히는 폭 (mm)
ATTACHMENT_MARGIN_MM = 1.5
# 부착물 아래 종이 끝 위치를 부착물 양옆(변을 따라) 이 거리(mm) 안의 종이 끝으로 어림한다
ATTACHMENT_EDGE_WINDOW_MM = 20.0
# 어림에 쓸 종이 줄이 이보다(mm) 적으면 그 방향 종이 끝은 어림하지 않는다
ATTACHMENT_EDGE_MIN_SPAN_MM = 3.0


def attachment_like_color(lab: np.ndarray, paper_lab: np.ndarray) -> np.ndarray:
    """Lab 이미지에서 부착물(포스트잇 등)처럼 색이 진하고 종이와 색 방향이 다른 픽셀을 True로 돌려준다.

    그림자는 종이와 같은 색상에서 어두워지기만 하므로 해당하지 않는다.
    """
    a_values, b_values = lab[..., 1], lab[..., 2]
    chroma = np.hypot(a_values, b_values)
    paper_a, paper_b = float(paper_lab[1]), float(paper_lab[2])
    paper_chroma = float(np.hypot(paper_a, paper_b))
    ab_distance = np.hypot(a_values - paper_a, b_values - paper_b)
    more_colorful = chroma >= paper_chroma + ATTACHMENT_MORE_CHROMA
    # CASE 1: 종이가 거의 무채색 → 채도가 높으면 색상이 다른 것으로 본다
    if paper_chroma < ATTACHMENT_COLORED_PAPER_CHROMA:
        other_hue = np.ones_like(chroma, dtype=bool)
    # CASE 2: 색 종이 → a·b 방향 각도가 충분히 다를 때만 색상이 다른 것으로 본다
    else:
        cosine = (a_values * paper_a + b_values * paper_b) / np.maximum(chroma * paper_chroma, 1e-6)
        other_hue = cosine <= np.cos(np.radians(ATTACHMENT_MIN_HUE_DEGREES))
    return (chroma >= ATTACHMENT_MIN_CHROMA) & (ab_distance >= ATTACHMENT_MIN_AB_DISTANCE) & (more_colorful | other_hue)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """덩어리 안의 구멍(부착물 위 글씨 자리)을 메운다."""
    filled = np.zeros_like(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def find_protruding_attachments(
    work_lab: np.ndarray,
    paper_mask: np.ndarray,
    paper_lab: np.ndarray | None,
    cover_lab: np.ndarray | None,
    px_per_mm: float,
    component_mask: np.ndarray | None = None,
) -> tuple:
    """종이 끝을 넘어 튀어나온 부착물을 찾는다.

    work_lab: 작업 이미지 Lab (조명을 평평하게 고친 것), paper_mask: 찾은 종이 영역, cover_lab: 덮개 평균 색
    (덮개와 다른 색 덩어리로 제한하지 않는다: 덮개 위로 튀어나온 부착물 일부가 덮개 쪽으로 분류되면 모양이 잘려 놓친다)
    component_mask: 덮개와 다른 색 덩어리 (종이 + 그림자 + 부착물). 있으면 그 바깥(덮개)에 닿은 부착물도 튀어나온 것으로 본다
    돌려주는 값: (부착물 영역 마스크(둘레 ATTACHMENT_MARGIN_MM 넓힘) 또는 None, 찾은 부착물 수)
    """
    # CASE: 종이 색을 모름 → 판단하지 않음
    if paper_lab is None:
        return None, 0
    candidate = attachment_like_color(cv2.GaussianBlur(work_lab, (0, 0), max(0.5, 0.3 * px_per_mm)), paper_lab)
    # CASE: 덮개 색을 앎 → 덮개와 비슷한 색은 뺀다 (색이 진한 덮개)
    if cover_lab is not None:
        candidate &= np.linalg.norm(work_lab - np.asarray(cover_lab, dtype=np.float32), axis=2) > ATTACHMENT_MIN_COVER_DELTA_E
    mask = candidate.astype(np.uint8) * 255
    # CASE: 후보가 없음
    if not mask.any():
        return None, 0
    open_size = max(3, int(round(1.0 * px_per_mm)) | 1)
    close_size = max(3, int(round(2.0 * px_per_mm)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size)))
    mask = fill_holes(mask)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    attachments = np.zeros_like(mask)
    found = 0
    mm2 = px_per_mm * px_per_mm
    outside_paper = paper_mask == 0
    touch_size = max(3, int(round(ATTACHMENT_TOUCH_MM * px_per_mm)) * 2 + 1)
    near_paper = cv2.dilate(paper_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (touch_size, touch_size))) > 0
    cover = None if component_mask is None else (component_mask == 0)
    cover_touch_size = max(3, int(round(ATTACHMENT_COVER_TOUCH_MM * px_per_mm)) * 2 + 1)
    for label in range(1, count):
        area_px = stats[label, cv2.CC_STAT_AREA]
        # CASE: 너무 작음 → 부착물이 아님
        if area_px < ATTACHMENT_MIN_AREA_MM2 * mm2:
            continue
        blob = labels == label
        points = np.argwhere(blob)[:, ::-1].astype(np.float32)
        (_, _), (side_a, side_b), _ = cv2.minAreaRect(points)
        short_mm, long_mm = min(side_a, side_b) / px_per_mm, max(side_a, side_b) / px_per_mm
        fill = area_px / max(side_a * side_b, 1.0)
        # CASE: 직사각형으로 고르게 칠해지지 않았거나 크기가 맞지 않음 (가는 괘선·도장, 겹친 다른 문서 등)
        if short_mm < ATTACHMENT_MIN_SHORT_MM or long_mm > ATTACHMENT_MAX_LONG_MM or fill < ATTACHMENT_MIN_FILL:
            continue
        outside_enough = (blob & outside_paper).sum() >= ATTACHMENT_MIN_OUTSIDE_MM2 * mm2
        touches_cover = False
        # CASE: 종이 밖 부분이 적음 → 바깥쪽이 덮개에 닿는지 본다 (찾은 종이 모양이 부착물 끝까지 넓어진 경우)
        if not outside_enough and cover is not None:
            ring = cv2.dilate(blob.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cover_touch_size, cover_touch_size))) > 0
            touches_cover = (ring & ~blob & cover).sum() >= ATTACHMENT_MIN_COVER_TOUCH_MM2 * mm2
        # CASE: 종이 밖으로 튀어나오지 않음 → 문서 위에 붙은 것이라 그대로 둔다
        if not outside_enough and not touches_cover:
            continue
        # CASE: 종이에 닿지 않음 → 덮개 위에 따로 놓인 것이라 문서와 상관없다
        if not (blob & near_paper).any():
            continue
        attachments[blob] = 255
        found += 1
    # CASE: 부착물이 없음
    if found == 0:
        return None, 0
    margin_size = max(3, int(round(ATTACHMENT_MARGIN_MM * px_per_mm)) * 2 + 1)
    return cv2.dilate(attachments, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (margin_size, margin_size))), found


def paper_edges_beside(paper: np.ndarray, lines: np.ndarray, along_rows: bool) -> tuple | None:
    """바로 세운 종이 마스크에서 lines 줄(행 또는 열)마다 종이의 처음·끝 위치를 재어 가운데 값을 돌려준다.

    along_rows=True면 행마다 왼쪽·오른쪽 끝 열, False면 열마다 위·아래 끝 행. 종이가 있는 줄이 없으면 None
    """
    strips = paper[lines, :] if along_rows else paper[:, lines].T
    has_paper = strips.any(axis=1)
    # CASE: 종이가 있는 줄이 없음
    if not has_paper.any():
        return None
    strips = strips[has_paper]
    first = np.argmax(strips, axis=1)
    last = strips.shape[1] - 1 - np.argmax(strips[:, ::-1], axis=1)
    return float(np.median(first)), float(np.median(last)), int(has_paper.sum())


def split_attachment_by_paper_edge(attachment_mask: np.ndarray, paper_mask: np.ndarray, paper_angle_deg: float, px_per_mm: float) -> tuple:
    """부착물 영역을 실제 종이 끝 바깥 부분과 안쪽 부분으로 나눈다 (원본 작업 좌표, 각각 없으면 None).

    부착물 아래 종이 끝은 보이지 않으므로, 바로 세운 좌표에서 부착물 양옆(종이 변을 따라 ATTACHMENT_EDGE_WINDOW_MM 안) 줄의 종이 끝 위치
    가운데 값으로 어림한다. 어림한 종이 끝 바깥 부분은 종이가 아니고(2026-11-08 실제 찢긴 신문: 찾은 종이 모양이 포스트잇 바깥 끝까지 넓어졌다),
    안쪽 부분은 포스트잇에 가려진 종이다 (종이 모양에서 빠져 있으면 그 자리를 덮개로 보고 종이를 2.5~6mm 잘라 들어갔다).
    종이 끝을 어림하지 못한 부착물은 어느 쪽에도 넣지 않는다.
    돌려주는 값: (종이 끝 바깥 부분, 종이 끝 안쪽 부분)
    """
    frame = make_rotated_frame(paper_mask.shape, paper_angle_deg)
    attachment = cv2.warpAffine(attachment_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST) > 0
    paper = (cv2.warpAffine(paper_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST) > 0) & ~attachment
    height, width = paper.shape
    window = max(1, int(round(ATTACHMENT_EDGE_WINDOW_MM * px_per_mm)))
    min_span = max(1, int(round(ATTACHMENT_EDGE_MIN_SPAN_MM * px_per_mm)))
    rows = np.arange(height)[:, None]
    columns = np.arange(width)[None, :]
    outside = np.zeros_like(paper)
    inside = np.zeros_like(paper)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(attachment.astype(np.uint8), connectivity=8)
    for label in range(1, count):
        x, y, w, h = stats[label, :4]
        blob = labels == label
        blob_outside = np.zeros_like(blob)
        estimated = False
        # 왼쪽·오른쪽 종이 끝: 부착물 위아래 행에서 잰다
        beside_rows = np.r_[max(0, y - window):y, min(height, y + h):min(height, y + h + window)]
        edges = paper_edges_beside(paper, beside_rows, along_rows=True) if len(beside_rows) else None
        # CASE: 위아래에 종이 줄이 충분함 → 그 종이 끝보다 바깥인 부착물 픽셀
        if edges is not None and edges[2] >= min_span:
            blob_outside |= blob & ((columns < edges[0]) | (columns > edges[1]))
            estimated = True
        # 위·아래 종이 끝: 부착물 양옆 열에서 잰다
        beside_columns = np.r_[max(0, x - window):x, min(width, x + w):min(width, x + w + window)]
        edges = paper_edges_beside(paper, beside_columns, along_rows=False) if len(beside_columns) else None
        # CASE: 양옆에 종이 줄이 충분함 → 그 종이 끝보다 바깥인 부착물 픽셀
        if edges is not None and edges[2] >= min_span:
            blob_outside |= blob & ((rows < edges[0]) | (rows > edges[1]))
            estimated = True
        outside |= blob_outside
        # CASE: 종이 끝을 어림함 → 나머지는 포스트잇에 가려진 종이
        if estimated:
            inside |= blob & ~blob_outside
    inverse = cv2.invertAffineTransform(frame.matrix)
    shape = (paper_mask.shape[1], paper_mask.shape[0])
    results = []
    for part in (outside, inside):
        # CASE: 해당 부분이 없음
        if not part.any():
            results.append(None)
            continue
        back = cv2.warpAffine(part.astype(np.uint8) * 255, inverse, shape, flags=cv2.INTER_NEAREST)
        results.append(cv2.bitwise_and(back, attachment_mask))
    return tuple(results)
