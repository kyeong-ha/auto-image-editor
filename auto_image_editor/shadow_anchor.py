"""종이와 덮개 색이 거의 같을 때(흰 덮개 위 흰 종이) 한 변의 그림자(경계선)를 기준으로 종이 네 변을 찾는다.

색으로 종이 덩어리를 찾을 수 없으므로 순서를 바꿔 그림자에서 시작한다.
1. 주변보다 어둡고 길며(60mm 이상) 가는(8mm 이하) 덩어리를 그림자로 찾는다.
2. 그림자의 종이 쪽 경계에 직선을 맞춘다 → 종이 기울기와 종이 한 변. 종이는 글자가 있는 쪽이다.
3. 그림자 방향을 따라 줄마다 종이 폭 구간의 중간 색(글자 제외)을 구해, 종이 색에서 덮개 색으로 바뀌는 곳을 반대쪽 변으로 본다.
   수백 픽셀을 모아 보므로 눈으로는 안 보이는 작은 색 차이(ΔE 1 안팎)도 잡힌다.
4. 같은 방법으로 열마다 중간 색을 구해, 그림자 양 끝 가까이에서 바뀌는 곳을 이웃한 두 변으로 본다
   (그림자는 그 변 전체를 따라 생기므로 그림자 양 끝이 종이 모서리 근처다).
5. 세 변 모두 색이 바뀌는 크기가 충분하고 둘레의 다른 변화보다 뚜렷해야 쓴다. 하나라도 아니면 찾지 못한 것으로 본다.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import Line, side_angle_deg

# 그림자로 볼 덩어리: 주변(8mm 안 가장 밝은 곳)보다 이만큼(L*) 어둡고, 이 길이 이상, 이 두께 이하
SHADOW_DARKNESS = 5.0
SHADOW_MIN_LENGTH_MM = 60.0
SHADOW_MAX_THICKNESS_MM = 8.0
# 글자로 볼 어두움 (L*). 종이 쪽을 정하고 색을 잴 때 글자를 빼는 데 쓴다
INK_DARKNESS = 12.0
# 변으로 인정할 색 변화: 양쪽 4mm 평균 색 차이가 이 값(ΔE) 이상이고, 둘레의 다른 변화보다 이 배수 이상 커야 한다
EDGE_STEP_MIN = 0.5
EDGE_STEP_DISTINCT = 2.0
EDGE_WINDOW_MM = 4.0
# 이웃한 두 변은 그림자 끝에서 이 거리(mm) 안에 있어야 한다 (그림자 끝은 흐려져 1~3mm 짧게 잡힌다)
SIDE_NEAR_SHADOW_END_MM = 4.0
# 그림자 반대쪽(덮개 쪽)이나 찾은 종이 바깥에 글자가 이 비율보다 많으면 쓰지 않는다
# (문서 안에 인쇄된 긴 선을 그림자로 잘못 보면 선 양쪽에 글자가 있다)
STRAY_INK_LIMIT = 0.01


@dataclass
class ShadowAnchor:
    """그림자를 기준으로 찾은 종이 네 변."""

    lines: dict  # 변 이름 → Line
    shadow_side: str  # 그림자가 있는 변 이름
    shadow_mask: np.ndarray  # 그림자 덩어리 (작업 좌표)
    shadow_width_mm: float
    angle_deg: float
    edge_steps: dict  # 반대쪽 변 이름 / "neighbors"(이웃한 두 변 중 작은 쪽) → 색 변화 크기 (ΔE)


def darkness_map(lab: np.ndarray, px_per_mm: float) -> np.ndarray:
    """각 픽셀이 주변(8mm 안 가장 밝은 곳)보다 얼마나 어두운지 (L*)."""
    lightness = lab[..., 0].astype(np.float32)
    size = int(round(8 * px_per_mm)) | 1
    background = cv2.morphologyEx(lightness, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (size, size)))
    return background - lightness


def find_shadow_band(darkness: np.ndarray, px_per_mm: float) -> np.ndarray | None:
    """길고 가는 어두운 덩어리 중 가장 긴 것(그림자)의 픽셀 좌표 (N×2, x·y). 없으면 None."""
    dark = (darkness > SHADOW_DARKNESS).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    best_length, best_points = 0.0, None
    for label in range(1, count):
        # CASE: 너무 작은 덩어리 → 그림자가 아님
        if stats[label, cv2.CC_STAT_AREA] < SHADOW_MIN_LENGTH_MM * px_per_mm:
            continue
        points = np.argwhere(labels == label)[:, ::-1].astype(np.float32)
        (_, _), (width, height), _ = cv2.minAreaRect(points)
        long_side, short_side = max(width, height) / px_per_mm, min(width, height) / px_per_mm
        # CASE: 길고 가는 덩어리 중 지금까지 가장 김 → 그림자 후보
        if long_side >= SHADOW_MIN_LENGTH_MM and short_side <= SHADOW_MAX_THICKNESS_MM and long_side > best_length:
            best_length, best_points = long_side, points
    return best_points


def robust_line_fit(along: np.ndarray, across: np.ndarray) -> tuple:
    """across = 기울기 × along + 절편 을 벗어난 점을 두 번 걸러 가며 맞춘다. 돌려주는 값: (기울기, 절편)."""
    keep = np.ones(len(along), dtype=bool)
    slope, intercept = 0.0, float(np.median(across))
    for _ in range(3):
        slope, intercept = np.polyfit(along[keep], across[keep], 1)
        residual = np.abs(across - (slope * along + intercept))
        limit = max(2.0, 3.0 * 1.4826 * float(np.median(residual[keep])))
        keep = residual <= limit
        # CASE: 남은 점이 너무 적음 → 그대로 끝낸다
        if keep.sum() < 10:
            break
    return float(slope), float(intercept)


def strongest_step(profile: np.ndarray, low: int, high: int, window: int, exclude: int) -> tuple:
    """profile(위치 × Lab)에서 low~high 사이, 양쪽 window 평균 색 차이가 가장 큰 위치를 찾는다.

    돌려주는 값: (위치 또는 None, 그 색 차이, 그 위치 ±exclude 밖에서 가장 큰 색 차이)
    """
    scores = np.zeros(len(profile))
    for index in range(max(low, window), min(high, len(profile) - window)):
        before = profile[index - window:index]
        after = profile[index:index + window]
        # (빈 줄이 섞여도 평균을 내도록 nan을 뺀다)
        # CASE: 양쪽 구간이 대부분 비어 있음 (이미지 밖) → 건너뜀
        if np.isnan(before[:, 0]).mean() > 0.5 or np.isnan(after[:, 0]).mean() > 0.5:
            continue
        scores[index] = float(np.linalg.norm(np.nanmean(before, axis=0) - np.nanmean(after, axis=0)))
    best = int(np.argmax(scores))
    # CASE: 변화가 전혀 없음
    if scores[best] <= 0:
        return None, 0.0, 0.0
    others = scores.copy()
    others[max(0, best - exclude):best + exclude + 1] = 0
    return best, float(scores[best]), float(others.max())


def side_name(direction: np.ndarray, paper_direction: np.ndarray) -> str:
    """그림자 직선 방향과 종이가 있는 쪽 방향으로 그림자가 있는 변 이름을 정한다."""
    # CASE 1: 수평에 가까운 직선 → 종이가 아래에 있으면 위 변, 위에 있으면 아래 변
    if abs(direction[0]) >= abs(direction[1]):
        return "top" if paper_direction[1] > 0 else "bottom"
    # CASE 2: 수직에 가까운 직선 → 종이가 오른쪽에 있으면 왼쪽 변, 왼쪽에 있으면 오른쪽 변
    return "left" if paper_direction[0] > 0 else "right"


def find_paper_by_shadow(lab: np.ndarray, px_per_mm: float, diagnostics: dict | None = None) -> ShadowAnchor | None:
    """한 변 그림자를 기준으로 종이 네 변을 찾는다. 확실하지 않으면 None.

    diagnostics: 사전을 주면 찾지 못한 이유("reason")와 단계별 값을 적어 준다 (검수필요 사유·진단용)
    """
    notes = diagnostics if diagnostics is not None else {}
    darkness = darkness_map(lab, px_per_mm)
    shadow = find_shadow_band(darkness, px_per_mm)
    # CASE: 그림자를 찾지 못함
    if shadow is None:
        notes["reason"] = "그림자(경계선)를 찾지 못함"
        return None
    vx, vy, x0, y0 = cv2.fitLine(shadow, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    direction = np.array([vx, vy], dtype=np.float64)
    origin = np.array([x0, y0], dtype=np.float64)
    normal = np.array([-vy, vx], dtype=np.float64)
    shadow_mask = np.zeros(lab.shape[:2], dtype=np.uint8)
    shadow_mask[shadow[:, 1].astype(int), shadow[:, 0].astype(int)] = 255
    ink_points = np.argwhere((darkness > INK_DARKNESS) & (shadow_mask == 0))[:, ::-1].astype(np.float64)
    # CASE: 글자가 거의 없음 → 종이가 어느 쪽인지 정할 수 없음
    if len(ink_points) < 200:
        notes["reason"] = "글자가 거의 없어 종이 쪽을 정할 수 없음"
        return None
    # 종이는 글자가 있는 쪽 (법선이 종이 쪽을 향하게 맞춘다)
    if np.median((ink_points - origin) @ normal) < 0:
        normal = -normal
    # CASE: 그림자 반대쪽에도 글자가 있음 → 그림자가 아니라 문서 안에 인쇄된 선일 수 있음
    if np.mean((ink_points - origin) @ normal < -2.0 * px_per_mm) > STRAY_INK_LIMIT:
        notes["reason"] = "그림자로 본 선의 양쪽에 글자가 있음 (문서 안에 인쇄된 선일 수 있음)"
        return None

    # 그림자의 종이 쪽 경계 = 종이 한 변: 그림자 방향 1픽셀마다 가장 종이 쪽 그림자 점을 모아 직선을 맞춘다
    along = (shadow - origin) @ direction
    across = (shadow - origin) @ normal
    bins = np.round(along).astype(int)
    order = np.lexsort((across, bins))
    last_of_bin = np.r_[bins[order][1:] != bins[order][:-1], True]
    edge_along, edge_across = along[order][last_of_bin], across[order][last_of_bin]
    slope, intercept = robust_line_fit(edge_along, edge_across)
    edge_point = origin + normal * intercept
    edge_direction = direction + normal * slope
    edge_direction /= np.linalg.norm(edge_direction)
    edge_normal = np.array([-edge_direction[1], edge_direction[0]])
    # CASE: 법선이 종이 반대쪽 → 뒤집는다
    if np.dot(edge_normal, normal) < 0:
        edge_normal = -edge_normal
    u_min, u_max = np.percentile(along, 0.5), np.percentile(along, 99.5)
    shadow_width_mm = float(np.median(np.abs((shadow - edge_point) @ edge_normal))) * 2 / px_per_mm

    # 그림자 기준 좌표로 다시 뽑기: u = 그림자 방향, v = 종이 쪽 (0 = 종이 한 변)
    height, width = lab.shape[:2]
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)
    v_max = float(((corners - edge_point) @ edge_normal).max())
    margin_px = 20 * px_per_mm
    u_grid = np.arange(u_min - margin_px, u_max + margin_px, 1.0)
    v_grid = np.arange(0.0, v_max, 1.0)
    # CASE: 종이 쪽으로 남은 영역이 너무 좁음
    if len(v_grid) < 40 * px_per_mm:
        notes["reason"] = "그림자 너머 종이 쪽 영역이 너무 좁음"
        return None
    map_x = (edge_point[0] + u_grid[None, :] * edge_direction[0] + v_grid[:, None] * edge_normal[0]).astype(np.float32)
    map_y = (edge_point[1] + u_grid[None, :] * edge_direction[1] + v_grid[:, None] * edge_normal[1]).astype(np.float32)
    sampled = cv2.remap(lab.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(np.nan, np.nan, np.nan))
    ink = cv2.dilate((darkness > INK_DARKNESS).astype(np.uint8), np.ones((5, 5), np.uint8))
    sampled_ink = cv2.remap(ink.astype(np.float32), map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    sampled[sampled_ink] = np.nan
    window = int(round(EDGE_WINDOW_MM * px_per_mm))
    exclude = int(round(10 * px_per_mm))

    # 반대쪽 변: 그림자 양 끝에서 5mm 안쪽 구간의 줄마다 중간 색
    inner = (u_grid > u_min + 5 * px_per_mm) & (u_grid < u_max - 5 * px_per_mm)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 이미지 밖이라 값이 없는 줄은 nan
        row_profile = np.nanmedian(sampled[:, inner], axis=1)
    ink_rows = np.where(sampled_ink[:, inner].mean(axis=1) > 0.002)[0]
    content_end = int(ink_rows.max()) if len(ink_rows) else 0
    far, far_step, far_other = strongest_step(row_profile, content_end + int(0.3 * px_per_mm), len(v_grid), window, exclude)
    notes["far"] = (None if far is None else round(far / px_per_mm, 1), round(far_step, 2), round(far_other, 2))
    # CASE: 반대쪽 변의 색 변화가 약하거나 뚜렷하지 않음 → 찾지 못함
    if far is None or far_step < EDGE_STEP_MIN or far_step < EDGE_STEP_DISTINCT * far_other:
        notes["reason"] = "그림자 반대쪽 변을 찾지 못함 (종이와 덮개 색 차이가 너무 작음)"
        return None

    # 이웃한 두 변: 종이 쪽 3mm ~ 반대쪽 변 3mm 앞 구간의 열마다 중간 색, 그림자 끝 ±15mm 안에서 바뀌는 곳
    rows = slice(int(3 * px_per_mm), max(int(3 * px_per_mm) + 1, int(far - 3 * px_per_mm)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 이미지 밖이라 값이 없는 열은 nan
        column_profile = np.nanmedian(sampled[rows], axis=0)
    reach = int(round(15 * px_per_mm))
    near_limit = SIDE_NEAR_SHADOW_END_MM * px_per_mm
    side_positions = []
    side_steps = []
    for end in (u_min, u_max):
        center = int(np.argmin(np.abs(u_grid - end)))
        position, step, other = strongest_step(column_profile, center - reach, center + reach, window, exclude)
        notes.setdefault("neighbors", []).append(
            (None if position is None else round((u_grid[position] - end) / px_per_mm, 1), round(step, 2), round(other, 2))
        )
        # CASE: 이웃한 변의 색 변화가 약하거나, 뚜렷하지 않거나, 그림자 끝에서 멀리 있음 → 찾지 못함
        if position is None or step < EDGE_STEP_MIN or step < EDGE_STEP_DISTINCT * other or abs(u_grid[position] - end) > near_limit:
            notes["reason"] = "그림자 양 끝의 이웃한 변을 찾지 못함 (종이와 덮개 색 차이가 너무 작음)"
            return None
        side_positions.append(float(u_grid[position]))
        side_steps.append(step)

    # CASE: 찾은 종이 바깥(2mm 넘게)에 글자가 있음 → 종이 외곽이 틀렸을 수 있음
    ink_u = (ink_points - edge_point) @ edge_direction
    ink_v = (ink_points - edge_point) @ edge_normal
    margin = 2.0 * px_per_mm
    outside = (ink_v < -margin) | (ink_v > far + margin) | (ink_u < side_positions[0] - margin) | (ink_u > side_positions[1] + margin)
    if np.mean(outside) > STRAY_INK_LIMIT:
        notes["reason"] = "찾은 종이 바깥에 글자가 있음"
        return None

    # 네 변 직선 만들기
    shadow_side = side_name(edge_direction, edge_normal)
    opposite = {"top": "bottom", "bottom": "top", "left": "right", "right": "left"}[shadow_side]
    edge_line = Line(point=edge_point.copy(), direction=edge_direction.copy())
    far_line = Line(point=edge_point + edge_normal * far, direction=edge_direction.copy())
    first_side = Line(point=edge_point + edge_direction * side_positions[0], direction=edge_normal.copy())
    second_side = Line(point=edge_point + edge_direction * side_positions[1], direction=edge_normal.copy())
    lines = {shadow_side: edge_line, opposite: far_line}
    # CASE 1: 그림자가 위/아래 변 → 이웃한 변은 왼쪽/오른쪽 (그림자 방향의 앞쪽 끝이 어느 쪽인지로 나눈다)
    if shadow_side in ("top", "bottom"):
        first_is_left = (first_side.point[0] < second_side.point[0])
        lines["left"], lines["right"] = (first_side, second_side) if first_is_left else (second_side, first_side)
    # CASE 2: 그림자가 왼쪽/오른쪽 변 → 이웃한 변은 위/아래
    else:
        first_is_top = (first_side.point[1] < second_side.point[1])
        lines["top"], lines["bottom"] = (first_side, second_side) if first_is_top else (second_side, first_side)
    return ShadowAnchor(
        lines=lines,
        shadow_side=shadow_side,
        shadow_mask=shadow_mask,
        shadow_width_mm=shadow_width_mm,
        angle_deg=side_angle_deg(edge_direction, shadow_side),
        edge_steps={opposite: far_step, "neighbors": min(side_steps)},
    )
