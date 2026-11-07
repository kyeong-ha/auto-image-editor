"""종이 끝의 인쇄된 어두운 띠 남기기 (2026-11-05, 넓은 합성 세트에서 찾은 문제).

복사본처럼 종이 끝 안쪽 1~6mm가 고르게 어두운 띠(토너)는 종이(문서)의 일부인데, 종이 색이 아니라 여백·그림자 쪽으로 보여
문서 찾기(1차 탐색 모델·2차 탐색 모델 모두)가 띠 안쪽 끝을 종이 끝으로 잡고 띠를 잘라 냈다 (종이 2~7mm를 잘라 낸 채 완료).

찾은 변 바로 바깥을 변을 따라 여러 곳에서 재어, 아래를 모두 만족하면 띠 바깥 끝까지 변을 옮긴다.
- 변에서 1mm 안에서 시작하는 띠가 종이보다 L 25 넘게 어둡고 여백 색과도 다르며, 폭이 0.8~32mm로 곳마다 비슷하다 (곧은 종이 끝)
- 띠가 종이 밝기의 55% 이하로 진하고(토너), 띠 안 밝기가 고르다 (종이 위 그림자는 종이 끝에서 멀어질수록 옅어진다)
- 띠 바깥 끝에서 밝기가 L 12 넘게 바뀌고, 그 바깥은 여백(덮개) 색이다 (다른 종이·종이 여백이 아니다)
넓은 세트에서 잰 값: 복사본 띠는 종이 밝기의 33~57%, 띠 안 밝기 차이 대부분 2 이하, 띠 끝 밝기 차이 21 이상이고,
진짜 그림자는 종이 밝기의 54~65%이며 띠 안 밝기 차이가 4 넘는다. 어두운 덮개 위 머리글 띠처럼 띠와 덮개 색이 거의 같으면(ΔE 7 안팎) 옮기지 않는다.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .geometry import Line
from .first_search_model import PaperDetection, build_quad, polygon_to_mask

CORNERS_OF_SIDE = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
# 변을 따라 재는 곳 (변 길이의 15~85% 구간에서 고르게 40곳)과 단면 (변 안쪽 3mm ~ 바깥 16mm, 0.25mm 간격)
BAND_SAMPLE_RANGE = (0.15, 0.85)
BAND_SAMPLES = 40
BAND_PROFILE_MM = (-3.0, 36.0)
BAND_STEP_MM = 0.25
# 종이 밝기는 변 안쪽 1.5~3mm에서 잰다
BAND_PAPER_RANGE_MM = (-3.0, -1.5)
# 띠: 종이보다 이만큼(L) 넘게 어둡고 여백 색과 이만큼(ΔE) 넘게 다르며, 변에서 이 거리(mm) 안에서 시작하고, 폭이 이 범위(mm)
# (머리글 띠는 12~30mm. 어두운 덮개 위에서는 띠와 덮개가 둘 다 종이보다 어두워, 덮개 색과 다른 곳까지만 띠로 본다)
BAND_DARKER_L = 25.0
BAND_COVER_DIFFERENT_DELTA_E = 6.0
BAND_START_MAX_MM = 1.0
BAND_WIDTH_MM = (0.8, 32.0)
# 띠로 본 곳이 잰 곳의 이 비율 이상이고, 띠 바깥 끝 위치의 표준편차가 이만큼(mm) 이하 (곧은 종이 끝)
BAND_MIN_RATIO = 0.8
BAND_MAX_END_STD_MM = 1.0
# 띠 밝기(중앙값)가 종이 밝기의 이 비율 이하, 띠 안 1/4·3/4 지점 밝기 차이가 이만큼(L) 이하
BAND_MAX_DARK_RATIO = 0.55
BAND_MAX_FLAT_L = 3.5
# 띠 바깥 끝에서 밝기 차이(L)가 이만큼 이상이고, 띠 바깥 0.5~2.5mm 색이 여백 색과 이만큼(ΔE) 안
BAND_MIN_STEP_L = 12.0
BAND_COVER_DELTA_E = 12.0
BAND_BEYOND_MM = (0.5, 2.5)


def side_line_from_quad(quad: np.ndarray, side: str) -> Line:
    """사각형 꼭짓점으로 한 변의 직선을 만든다."""
    first, second = CORNERS_OF_SIDE[side]
    direction = quad[second] - quad[first]
    return Line(quad[first].astype(np.float64), direction / max(np.linalg.norm(direction), 1e-9))


def slide_band_to_moved_corners(band: np.ndarray, quad: np.ndarray, side: str, moved_px: dict, new_quad_mask: np.ndarray) -> np.ndarray:
    """옮기지 않은 변의 바깥 띠(그림자·띠) 마스크를, 이웃 변을 옮긴 거리만큼 그 꼭짓점 쪽으로 늘린다.

    이웃 변을 띠 바깥 끝으로 옮기면 종이가 그만큼 넓어지는데, 이 변의 띠는 옛 꼭짓점에서 끝나 있어
    새 꼭짓점과 옛 꼭짓점 사이(넓어진 종이 바로 바깥)의 띠가 여백으로 잡혔다 (아래 변 띠 + 옮긴 왼쪽 변의 모서리).
    띠를 변 방향으로 옮긴 거리만큼 밀어 겹쳐 그 자리를 채운다. 새 사각형 안쪽(종이)은 빼고 돌려준다.
    """
    first, second = CORNERS_OF_SIDE[side]
    extended = band.copy()
    for neighbor, distance_px in moved_px.items():
        neighbor_corners = CORNERS_OF_SIDE[neighbor]
        # CASE: 옮긴 변이 이 변과 꼭짓점을 나누지 않음 (마주 보는 변) → 늘리지 않는다
        if first not in neighbor_corners and second not in neighbor_corners:
            continue
        shared, other = (first, second) if first in neighbor_corners else (second, first)
        direction = quad[shared] - quad[other]
        direction = direction / max(np.linalg.norm(direction), 1e-9)
        shift = np.float32([[1, 0, direction[0] * distance_px], [0, 1, direction[1] * distance_px]])
        shifted = cv2.warpAffine(band, shift, (band.shape[1], band.shape[0]), flags=cv2.INTER_NEAREST)
        extended = cv2.bitwise_or(extended, shifted)
    return cv2.bitwise_and(extended, cv2.bitwise_not(new_quad_mask))


def printed_band_width_mm(lab: np.ndarray, quad: np.ndarray, side: str, cover_lab: np.ndarray, px_per_mm: float) -> float | None:
    """변 바로 바깥의 인쇄된 어두운 띠가 있으면 변에서 띠 바깥 끝까지의 거리(mm)를, 없으면 None을 돌려준다."""
    height, width = lab.shape[:2]
    center = quad.mean(axis=0)
    first, second = CORNERS_OF_SIDE[side]
    start, end = quad[first], quad[second]
    direction = (end - start) / max(np.linalg.norm(end - start), 1e-9)
    normal = np.array([direction[1], -direction[0]])
    # CASE: 법선이 안쪽을 향함 → 바깥쪽으로 뒤집는다
    if normal @ ((start + end) / 2 - center) < 0:
        normal = -normal
    offsets = np.arange(BAND_PROFILE_MM[0], BAND_PROFILE_MM[1] + 1e-9, BAND_STEP_MM)
    outside_start = int(np.searchsorted(offsets, 0.0))
    paper_slice = (offsets >= BAND_PAPER_RANGE_MM[0]) & (offsets <= BAND_PAPER_RANGE_MM[1])
    max_start = int(round(BAND_START_MAX_MM / BAND_STEP_MM))
    ends, dark_ratios, flatness, steps, cover_distances = [], [], [], [], []
    measured = 0
    for fraction in np.linspace(BAND_SAMPLE_RANGE[0], BAND_SAMPLE_RANGE[1], BAND_SAMPLES):
        points = start + (end - start) * fraction + offsets[:, None] * px_per_mm * normal[None, :]
        columns = np.round(points[:, 0]).astype(int)
        rows = np.round(points[:, 1]).astype(int)
        inside_image = (columns >= 0) & (columns < width) & (rows >= 0) & (rows < height)
        # CASE: 변 안쪽이나 변 바로 바깥이 이미지 밖 → 이 자리는 재지 않는다
        if not inside_image[:outside_start + max_start + 1].all():
            continue
        measured += 1
        colors = np.full((len(offsets), 3), np.nan)
        colors[inside_image] = lab[rows[inside_image], columns[inside_image]]
        lightness = colors[:, 0]
        paper_lightness = float(np.median(lightness[paper_slice]))
        outside_colors = colors[outside_start:]
        dark = (lightness[outside_start:] <= paper_lightness - BAND_DARKER_L) & (
            np.linalg.norm(outside_colors - cover_lab[None, :], axis=1) > BAND_COVER_DIFFERENT_DELTA_E)
        band_start = next((index for index in range(max_start + 1) if dark[index]), None)
        # CASE: 변 바로 바깥에 어두운 띠가 없음
        if band_start is None:
            continue
        band_end = band_start
        while band_end < len(dark) and dark[band_end]:
            band_end += 1
        beyond_start = outside_start + band_end + int(round(BAND_BEYOND_MM[0] / BAND_STEP_MM))
        beyond_end = outside_start + band_end + int(round(BAND_BEYOND_MM[1] / BAND_STEP_MM))
        # CASE: 띠가 재는 범위 끝이나 이미지 끝까지 이어짐 → 띠 바깥 끝을 모른다
        if beyond_end > len(offsets) or np.isnan(lightness[outside_start + band_start:beyond_end]).any():
            continue
        band = lightness[outside_start + band_start:outside_start + band_end]
        band_mm = len(band) * BAND_STEP_MM
        # CASE: 띠 폭이 범위 밖
        if not BAND_WIDTH_MM[0] <= band_mm <= BAND_WIDTH_MM[1]:
            continue
        beyond = colors[beyond_start:beyond_end]
        ends.append((band_end - 0.5) * BAND_STEP_MM + offsets[outside_start])
        dark_ratios.append(float(np.median(band)) / max(paper_lightness, 1e-6))
        flatness.append(abs(float(band[int(len(band) * 0.75)]) - float(band[int(len(band) * 0.25)])))
        steps.append(abs(float(np.median(beyond[:, 0])) - float(np.median(band))))
        cover_distances.append(float(np.linalg.norm(np.median(beyond, axis=0) - cover_lab)))
    # CASE: 잴 수 있는 곳이 적거나, 띠가 있는 곳이 적음
    if measured < BAND_SAMPLES // 2 or len(ends) < BAND_MIN_RATIO * measured:
        return None
    # CASE: 띠 바깥 끝이 곧지 않음, 띠가 옅음, 띠 밝기가 고르지 않음, 띠 끝 밝기 차이가 작음, 띠 바깥이 여백 색이 아님 → 인쇄된 띠가 아니다
    if (np.std(ends) > BAND_MAX_END_STD_MM or np.median(dark_ratios) > BAND_MAX_DARK_RATIO or np.median(flatness) > BAND_MAX_FLAT_L
            or np.median(steps) < BAND_MIN_STEP_L or np.median(cover_distances) > BAND_COVER_DELTA_E):
        return None
    return float(np.median(ends))


def extend_over_printed_bands(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """찾은 변 바로 바깥의 인쇄된 어두운 띠(복사본 띠)를 종이로 보아 변을 띠 바깥 끝으로 옮긴다.

    돌려주는 값: (바꾼 문서 찾기 결과, 옮긴 변 이름 → 옮긴 거리(mm)). 옮긴 변이 없으면 받은 결과 그대로.
    옮긴 변은 그림자로 보지 않고(그림자 띠를 지움), 띠는 종이 영역에 넣는다.
    """
    # CASE: 네 변 사각형이 없음
    if detection.quad is None:
        return detection, {}
    quad = np.asarray(detection.quad, dtype=np.float64)
    lab = detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    cover_lab = np.asarray(detection.background.mean_lab, dtype=np.float64)
    center = quad.mean(axis=0)
    lines = {side: side_line_from_quad(quad, side) for side in CORNERS_OF_SIDE}
    moved = {}
    for side in CORNERS_OF_SIDE:
        side_line = detection.sides.get(side)
        # CASE: 기울기 기준으로 쓰지 않는 변(이미지 끝 등) → 보지 않는다
        if side_line is None or not side_line.valid:
            continue
        distance = printed_band_width_mm(lab, quad, side, cover_lab, px_per_mm)
        # CASE: 인쇄된 띠가 있음 → 변을 띠 바깥 끝으로 옮긴다
        if distance is not None and distance > 0:
            lines[side] = lines[side].offset(-distance * px_per_mm, toward=center)
            moved[side] = round(distance, 2)
    # CASE: 옮긴 변이 없음
    if not moved:
        return detection, {}
    new_quad = build_quad(lines)
    # CASE: 옮긴 변으로 사각형을 만들 수 없음 → 그대로
    if new_quad is None:
        return detection, {}
    shape = work_bgr.shape[:2]
    new_quad_mask = polygon_to_mask(new_quad, shape)
    added = cv2.bitwise_and(new_quad_mask, cv2.bitwise_not(polygon_to_mask(quad, shape)))
    sides = dict(detection.sides)
    for side in moved:
        sides[side] = replace(sides[side], line=lines[side], has_shadow=False, shadow_width_mm=0.0, shadow_outer_line=None)
    # 옮긴 변의 띠는 이제 종이라 지우고, 옮기지 않은 변의 띠는 옮긴 이웃 변의 새 꼭짓점까지 늘린다
    moved_px = {side: distance * px_per_mm for side, distance in moved.items()}
    edge_bands = {side: slide_band_to_moved_corners(band, quad, side, moved_px, new_quad_mask)
                  for side, band in detection.edge_band_masks.items() if side not in moved}
    transition_bands = {side: slide_band_to_moved_corners(band, quad, side, moved_px, new_quad_mask)
                        for side, band in detection.transition_band_masks.items() if side not in moved}
    return replace(
        detection,
        quad=new_quad,
        sides=sides,
        paper_mask=cv2.bitwise_or(detection.paper_mask, added),
        component_mask=cv2.bitwise_or(detection.component_mask, added),
        edge_band_masks=edge_bands,
        transition_band_masks=transition_bands,
    ), moved
