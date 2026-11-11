"""1차 탐색 모델: 문서(종이) 영역 찾기 (처리 흐름에서 늘 먼저 돈다. 2차 탐색 모델은 second_search_model.py).

처리 순서:
1. 여백(스캐너 덮개) 색 알아내기
2. 여백 색과 다른 영역을 문서 후보로 잡기
3. 외곽선을 위/아래/왼쪽/오른쪽 네 변으로 나누고 각 변에 직선 맞추기
4. 각 변을 가로지르는 밝기 변화를 재서 종이 끝을 정밀하게 다시 찾고, 그림자(경계선)를 판정
5. 네 변으로 종이 모양을 만들고, 그 바깥으로 크게 튀어나온 영역이 있으면 겹친 문서로 의심
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import Line, fit_line_ransac, rotation_matrix, side_angle_deg, wrap_angle_90
from .shadow_anchor import ShadowAnchor, find_paper_by_shadow

SIDES = ("top", "bottom", "left", "right")

# 종이 색 재기 (2026-11-01): 그림·표 등이 종이 대부분을 차지하면 종이 안쪽 전체의 중앙값이 그림 색이 되므로,
# 종이 끝 안쪽 띠(보통 비어 있는 여백 자리)의 색과 비교한다
PAPER_EDGE_BAND_NEAR_MM = 2.0  # 띠 시작: 종이 끝에서 이만큼 안쪽 (종이 끝의 흐린 경계·그림자를 피함)
PAPER_EDGE_BAND_FAR_MM = 12.0  # 띠 끝: 종이 끝에서 이만큼 안쪽
PAPER_COLOR_SAME_DELTA_E = 10.0  # 두 색이 이 색 차이(ΔE) 안이면 같은 색으로 본다
PAPER_EDGE_SIDE_MIN_PIXELS = 50  # 변 하나의 띠에 이만큼 픽셀이 있어야 그 변의 색을 잰다

# 여백 색과의 거리(마할라노비스, 여백 색 흔들림의 몇 배인지)가 이 값보다 크면 여백이 아닌 것으로 본다
BACKGROUND_DISTANCE_LIMIT = 4.0
# 종이 색이 여백 색에서 이 값(같은 단위)보다 가까우면 "색 차이가 작은 경우"로 보고 따로 처리한다 (미농지 등)
LOW_CONTRAST_SCORE = 6.0
# 이보다 가까우면 종이와 여백을 구별할 수 없으므로 "색 차이가 작은 경우" 처리를 하지 않는다
MIN_SEPARABLE_SCORE = 1.5
# 색 차이가 작은 경우, 종이로 볼 최소 점수
LOW_CONTRAST_MIN_THRESHOLD = 1.8
# 이미지 끝의 스캐너 띠(유리 바깥이 찍힌 검은 띠)로 볼 최대 폭 (mm)
SCANNER_STRIP_MAX_MM = 15.0
# 덮개 밝기(L*)가 이미지 가장자리에서 이만큼 넘게 달라지면 조명이 고르지 않은 것으로 보고 평평하게 고친 뒤 찾는다
LIGHTING_MIN_RANGE = 8.0
# 찢어진 곳으로 볼 최소 넓이 (mm²). 미농지 변의 작은 홈(폭 4mm·깊이 2mm 안팎, 약 6~10mm²)도 찾도록 6으로 둔다
# (10이었을 때 여백 색이 확실한 9.6mm² 홈을 종이로 보고 홈 옆 여백 2mm 넘게 남긴 채 완료로 보냈다)
TEAR_MIN_AREA_MM2 = 6.0
# 조명 곡면을 맞출 덮개 조각 고르기: 고른 덮개 색에서 이만큼(ΔE) 안이면 시작 조각,
# 이웃한 3mm 조각끼리 이만큼보다 덜 다르면 조명 변화로 보고 덮개로 넓혀 간다 (종이·포스트잇은 갑자기 달라짐)
LIGHTING_SEED_DELTA = 6.0
LIGHTING_STEP_DELTA = 3.0
# 조명으로 고친 뒤 찾은 종이가 덮개의 밝기 변화를 이 비율 이상 따라가야 조명으로 본다.
# 덮개만 어두워진 경우(덮개가 들뜨거나 덮개 자체가 고르지 않음)에는 종이가 따라가지 않는데(비율 0 안팎),
# 그때 고치면 종이에 없던 밝기 변화가 생겨, 색 차이가 작은 미농지는 한쪽이 여백으로 잡힌다.
# 합성 세트 약 3,000장 중 보정이 켜진 273장: 덮개만 어두워짐 0.10 이하, 조명 0.39 이상
# (약한 조명에 덮개 자체의 밝기 변화가 섞이면 0.4 안팎까지 내려간다) → 그 사이인 0.25
LIGHTING_PAPER_FOLLOW_MIN = 0.25
# 변 끝 너머로 이어진 외곽선이 이 기울기(tan 24° ≈ 0.45)보다 크게 벌어지면 다른 종이가 아니라 같은 종이가 좁아지는 모양으로 본다
# (펼친 돈봉투의 뾰족한 덮개는 약 50°, 붙어 있는 다른 종이의 변은 기울기 차이 2~10°)
TAPER_MIN_SLOPE = 0.45


@dataclass
class BackgroundModel:
    """여백 색의 통계 (Lab 색공간)."""

    mean_lab: np.ndarray
    inverse_covariance: np.ndarray
    color_bgr: tuple  # 빈 영역을 채울 여백 색
    # 여백 색 → 종이 색 방향 (이 방향 점수는 여백에서 0 근처, 종이에서 paper_score 근처)
    separation_direction: np.ndarray | None = None
    paper_score: float = 0.0
    # 종이와 여백 색 차이가 작은 경우 (미농지 등): 종이 색 쪽으로 치우친 정도로 종이를 찾는다
    low_contrast: bool = False

    def low_contrast_threshold(self) -> float:
        """색 차이가 작은 경우, 이 점수보다 크면 종이로 본다 (여백과 종이의 중간쯤)."""
        return max(LOW_CONTRAST_MIN_THRESHOLD, 0.5 * self.paper_score)


@dataclass
class SideLine:
    """종이 한 변의 직선 정보 (작업 이미지 좌표)."""

    side: str
    line: Line
    angle_deg: float  # 이 변이 나타내는 종이 기울기
    inlier_ratio: float  # 변의 점들 중 직선에 맞는 비율 (곧은 정도)
    span_mm: float  # 직선에 맞는 부분의 길이
    length_mm: float  # 변 전체 길이 (추정)
    valid: bool  # 기울기 기준으로 쓸 수 있는지
    refined: bool = False  # 밝기 변화로 정밀하게 다시 찾았는지
    has_shadow: bool = False
    shadow_width_mm: float = 0.0
    shadow_outer_line: Line | None = None
    # 여백 색이 끝나는 곳과 종이 색이 시작되는 곳 사이 폭의 중앙값 (mm). 그림자·종이 위 옅은 그림자가 있으면 넓다
    transition_width_mm: float = 0.0


@dataclass
class PaperDetection:
    """문서 찾기 결과."""

    paper_mask: np.ndarray  # 종이 영역 (그림자·포스트잇·겹친 문서 제외)
    component_mask: np.ndarray  # 여백과 다른 색으로 잡힌 덩어리 전체
    sides: dict
    quad: np.ndarray  # 네 변으로 만든 종이 모양 꼭짓점 (위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)
    coarse_angle_deg: float
    paper_lab: np.ndarray
    background: BackgroundModel
    overlap_suspected: bool = False
    overlap_detail: str = ""
    # 겹친 문서로 본 검사 (protrusion: 바깥으로 튀어나온 영역, foreign_edge: 네 변과 다른 긴 직선 테두리,
    # continuation: 변이 끝난 뒤 이어짐, separate: 떨어진 종이 조각, outside_text: 문서 밖 글자). 겹치지 않았으면 ""
    overlap_kind: str = ""
    # 주 덩어리와 떨어져 보이는 다른 덩어리들 (떨어진 종이 조각 판정에 쓴다). 그림자 기준으로 찾았으면 None
    other_blobs_mask: np.ndarray | None = None
    border_touch_ratio: float = 0.0  # 문서 외곽선 중 이미지 끝에 닿은 비율
    shape_reliable: bool = True  # 네 변으로 만든 종이 모양이 정상인지
    edge_band_masks: dict = field(default_factory=dict)  # 변 이름 → 종이 바로 바깥 가장자리 띠 마스크
    # 변 이름 → 종이 바로 바깥, 여백 색이 끝나는 곳까지의 띠 (그림자·옅은 그림자. 결과에 남은 여백을 잴 때 여백으로 세지 않음)
    transition_band_masks: dict = field(default_factory=dict)
    # 고르지 않은 조명을 평평하게 고친 양 (작업 이미지 크기 Lab, 픽셀 Lab에서 빼서 쓴다). 조명이 고르면 None
    lab_correction: np.ndarray | None = None
    # 종이·여백 색이 거의 같아 한 변 그림자(경계선)를 기준으로 네 변을 찾았는지
    shadow_anchored: bool = False
    # 그림자 기준으로 찾아 봤지만 찾지 못했을 때 그 이유 (확인용 이미지·참고에 적는다)
    shadow_anchor_note: str = ""
    # 그림·표 등이 종이 대부분을 차지해, 종이 색을 종이 끝 안쪽 띠에서 쟀는지
    paper_color_from_edge: bool = False
    # 종이 모양·네 변을 2차 탐색 모델(second_search_model)로 찾았는지 (확실하다고 나온 사각형을 썼음)
    found_by_second_search: bool = False
    # 실제 종이 끝을 따라 종이 모양을 바꾼 심하게 울퉁불퉁한 변 이름들 (rough_edges.follow_rough_edges)
    rough_sides: tuple = ()
    # 울퉁불퉁한 변의 종이 끝 띠 (rough_edges.follow_rough_edges). 글자 찾기에서 이 띠 안 종이를 더 깎는다
    rough_zone_mask: np.ndarray | None = None
    # 종이와 덮개 색이 같아 외곽을 못 찾아 이미지 전체를 문서로 봤으면 그 이유 (whole_image.document_fills_image). 아니면 ""
    whole_image_reason: str = ""

    def corrected_lab(self, work_bgr: np.ndarray) -> np.ndarray:
        """작업 이미지(BGR)를 Lab으로 바꾸고, 고르지 않은 조명을 문서 찾기 때와 같게 평평하게 고친다."""
        lab = to_lab(work_bgr)
        # CASE: 조명을 고쳤음 → 같은 양을 뺀다
        if self.lab_correction is not None and self.lab_correction.shape == lab.shape:
            lab = lab - self.lab_correction
        return lab


def to_lab(bgr: np.ndarray) -> np.ndarray:
    """BGR(0~255) 이미지를 실수 Lab(L 0~100)으로 바꾼다."""
    return cv2.cvtColor(bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)


def border_band_pixels(image: np.ndarray, band: int) -> np.ndarray:
    """이미지 네 가장자리 띠의 픽셀들을 모은다."""
    pieces = [
        image[:band].reshape(-1, image.shape[2]),
        image[-band:].reshape(-1, image.shape[2]),
        image[band:-band, :band].reshape(-1, image.shape[2]),
        image[band:-band, -band:].reshape(-1, image.shape[2]),
    ]
    return np.concatenate(pieces, axis=0)


def border_ring_segments(work_lab: np.ndarray, band: int, segment_px: int) -> tuple:
    """이미지 가장자리 띠를 시계 방향으로 한 바퀴 돌며 짧은 조각으로 나눈다.

    돌려주는 값: (조각별 중간 색 Lab N×3, 조각별 중심 위치 (x, y) N×2, 조각별 이미지 끝 이름 목록)
    조각 순서가 고리 순서라 앞뒤 조각이 서로 이웃이다 (마지막 조각과 첫 조각도 이웃).
    """
    height, width = work_lab.shape[:2]
    colors, centers, sides = [], [], []

    def add(region: np.ndarray, center: tuple, side: str) -> None:
        """조각 하나를 더한다 (비어 있으면 건너뜀)."""
        # CASE: 조각이 비어 있음 (이미지가 아주 작음)
        if region.size == 0:
            return
        colors.append(np.median(region.reshape(-1, 3), axis=0))
        centers.append(center)
        sides.append(side)

    for x in range(0, width, segment_px):
        add(work_lab[:band, x:x + segment_px], (x + segment_px / 2, band / 2), "top")
    for y in range(0, height, segment_px):
        add(work_lab[y:y + segment_px, width - band:], (width - band / 2, y + segment_px / 2), "right")
    for x in range(width, 0, -segment_px):
        add(work_lab[height - band:, max(0, x - segment_px):x], (x - segment_px / 2, height - band / 2), "bottom")
    for y in range(height, 0, -segment_px):
        add(work_lab[max(0, y - segment_px):y, :band], (band / 2, y - segment_px / 2), "left")
    return np.array(colors, dtype=np.float64), np.array(centers, dtype=np.float64), sides


def lighting_design(positions: np.ndarray, height: int, width: int, terms: int) -> np.ndarray:
    """조명 곡면 계산용 행렬. terms=6: 1, u, v, u², v², uv (2차) / terms=3: 1, u, v (1차).
    u, v는 이미지 가로·세로를 -1~1로 맞춘 위치."""
    u = positions[:, 0] / max(width - 1, 1) * 2 - 1
    v = positions[:, 1] / max(height - 1, 1) * 2 - 1
    columns = [np.ones_like(u), u, v, u * u, v * v, u * v]
    return np.stack(columns[:terms], axis=1).astype(np.float64)


def lighting_correction(work_lab: np.ndarray, cover_lab: np.ndarray, px_per_mm: float) -> np.ndarray | None:
    """덮개(여백) 색이 이미지 위치에 따라 크게 달라지면(고르지 않은 조명) 그 변화량 지도를 돌려준다. 고르면 None.

    cover_lab: 여백 색 알아내기(estimate_background)에서 고른 덮개 색 (조명이 고르지 않으면 덮개 일부의 색)
    1. 이미지 가장자리 띠를 3mm 조각으로 나눠 한 바퀴 돈다.
    2. 덮개 색과 가까운 조각에서 시작해, 이웃 조각과 색이 조금씩만 다르면(조명 변화) 덮개로 넓혀 간다.
       이미지 끝에 걸린 종이·겹친 종이·포스트잇은 덮개와 색이 갑자기 달라져 넓혀 가지 않는다.
    3. 덮개 조각들에 곡면을 맞춘다 (덮개가 세 변 이상에 보이면 2차, 두 변이면 1차, 그보다 적으면 고치지 않음).
    곡면이 가장자리 안에서 L* 기준 LIGHTING_MIN_RANGE 넘게 달라질 때만 고친다 (보통 스캔은 그대로 둔다).
    돌려주는 값은 '그 자리 덮개 색 - 덮개 평균 색'이며, 이것을 이미지 전체(종이 포함)에서 빼면 조명이 평평해진다.
    """
    height, width = work_lab.shape[:2]
    band = max(3, int(round(1.5 * px_per_mm)))
    colors, centers, sides = border_ring_segments(work_lab, band, max(3, int(round(3.0 * px_per_mm))))
    count = len(colors)
    # CASE: 조각이 너무 적음 (아주 작은 이미지) → 고치지 않는다
    if count < 20:
        return None
    is_cover = np.linalg.norm(colors - cover_lab, axis=1) < LIGHTING_SEED_DELTA
    # 덮개 조각에서 이웃으로 넓혀 간다 (고리를 앞뒤로 몇 번 훑어 끝까지 퍼지게 한다)
    for _ in range(4):
        changed = False
        for index in list(range(count)) + list(range(count - 1, -1, -1)):
            # CASE: 이미 덮개 조각 → 건너뜀
            if is_cover[index]:
                continue
            for neighbor in ((index - 1) % count, (index + 1) % count):
                # CASE: 이웃이 덮개이고 색 차이가 조명 변화 정도로 작음 → 이 조각도 덮개
                if is_cover[neighbor] and np.linalg.norm(colors[index] - colors[neighbor]) < LIGHTING_STEP_DELTA:
                    is_cover[index] = True
                    changed = True
                    break
        # CASE: 더 넓혀지지 않음 → 끝
        if not changed:
            break
    covered_sides = sum(1 for side in SIDES if np.mean([cover for cover, name in zip(is_cover, sides) if name == side]) >= 0.3)
    # CASE 1: 덮개가 세 변 이상에 보임 → 2차 곡면
    if covered_sides >= 3:
        terms = 6
    # CASE 2: 두 변에만 보임 → 1차 평면 (2차는 덮개가 없는 쪽에서 크게 휠 수 있음)
    elif covered_sides == 2:
        terms = 3
    # CASE 3: 덮개가 한 변 이하 → 조명 변화를 알 수 없어 고치지 않는다
    else:
        return None
    design = lighting_design(centers[is_cover], height, width, terms)
    coefficients = np.linalg.lstsq(design, colors[is_cover], rcond=None)[0]
    predicted = design @ coefficients
    # CASE: 덮개 색이 위치에 따라 별로 달라지지 않음 → 고칠 필요 없음
    if np.ptp(predicted[:, 0]) < LIGHTING_MIN_RANGE:
        return None
    # CASE: 밝기보다 색(a·b)이 크게 달라짐 → 조명이 아니라 덮개로 잘못 넓혀 간 종이 등이 섞인 것으로 보고 고치지 않는다
    # (조명은 주로 밝기만 바꾼다. 색 차이가 작은 미농지가 이미지 끝에 걸리면 덮개로 넓혀 갈 수 있다)
    if max(np.ptp(predicted[:, 1]), np.ptp(predicted[:, 2])) > max(2.5, 0.25 * np.ptp(predicted[:, 0])):
        return None
    coefficients = np.vstack([coefficients, np.zeros((6 - terms, 3))])
    cover_mean = predicted.mean(axis=0)
    # 이미지 전체의 곡면 값 (큰 행렬을 만들지 않도록 가로·세로를 따로 계산해 더한다)
    u = (np.arange(width, dtype=np.float32) / max(width - 1, 1) * 2 - 1)[None, :, None]
    v = (np.arange(height, dtype=np.float32) / max(height - 1, 1) * 2 - 1)[:, None, None]
    c = coefficients.astype(np.float32)
    correction = c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * v * v + c[5] * u * v - cover_mean.astype(np.float32)
    # 가장자리로 맞춘 곡면이 가운데에서 지나치게 커지지 않도록 가장자리에서 본 범위 안으로 제한한다
    low = (predicted - cover_mean).min(axis=0)
    high = (predicted - cover_mean).max(axis=0)
    return np.clip(correction, low, high).astype(np.float32)


def paper_follows_lighting(
    original_lab: np.ndarray,
    correction: np.ndarray,
    component: np.ndarray,
    cover_lightness: float,
    px_per_mm: float,
) -> bool:
    """조명 곡면(correction)의 밝기 변화를 종이도 따라가는지 본다 (덮개만 어두워진 것이 아닌지).

    종이 안쪽(덩어리를 5mm 깎은 곳)을 10mm 칸으로 나눠 칸마다 고치기 전 밝기(L*)와 보정량의 중간값을 구한다
    (글자는 중간값에서 빠진다). 조명은 밝기를 곱으로 바꾸므로, 덮개가 보정량만큼 어두워진 자리에서 종이는
    보정량 × (종이 L*+16)/(덮개 L*+16) 만큼 어두워질 것으로 보고, 실제 종이 밝기가 이 기대값을 따라가는 비율을 맞춘다.
    조명이면 비율이 0.4~1 (덮개 자체의 밝기 변화가 섞이면 1보다 작다), 덮개만 어두워졌으면 0 안팎이다.
    """
    erode_size = max(3, int(round(5 * px_per_mm)) | 1)
    inner = cv2.erode(component, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size))) > 0
    tile = max(4, int(round(10 * px_per_mm)))
    height, width = inner.shape
    lightness, amount = [], []
    for y in range(0, height - tile + 1, tile):
        for x in range(0, width - tile + 1, tile):
            cell = inner[y:y + tile, x:x + tile]
            # CASE: 칸 대부분이 종이 안쪽일 때만 쓴다 (종이 가장자리·여백이 섞인 칸은 뺀다)
            if cell.mean() < 0.8:
                continue
            lightness.append(np.median(original_lab[y:y + tile, x:x + tile, 0][cell]))
            amount.append(np.median(correction[y:y + tile, x:x + tile, 0][cell]))
    lightness = np.array(lightness, dtype=np.float64)
    amount = np.array(amount, dtype=np.float64)
    # CASE: 종이 칸이 너무 적거나, 종이 안에서 보정량이 거의 같음 → 고쳐도 종이에 주는 영향이 작아 그대로 고친다
    if len(amount) < 6 or np.ptp(amount) < 2.0:
        return True
    expected = amount * (np.median(lightness) + 16.0) / (cover_lightness + 16.0)
    slope, intercept = np.polyfit(expected, lightness, 1)
    residual = lightness - (slope * expected + intercept)
    spread = 1.4826 * np.median(np.abs(residual - np.median(residual)))
    keep = np.abs(residual) <= max(3.0 * spread, 1.0)
    # CASE: 사진·표처럼 종이 밝기에서 크게 벗어난 칸이 있음 → 그 칸을 빼고 다시 맞춘다
    if keep.sum() >= 6 and not keep.all():
        slope = np.polyfit(expected[keep], lightness[keep], 1)[0]
    return bool(slope >= LIGHTING_PAPER_FOLLOW_MIN)


def estimate_background(work_bgr: np.ndarray, work_lab: np.ndarray, px_per_mm: float) -> BackgroundModel:
    """이미지 가장자리에서 여백 색을 알아낸다.

    여백이 일부 변에만 있을 수 있으므로, 가장자리 픽셀을 색으로 묶은 뒤
    가운데(문서일 가능성이 높은 곳) 색과 확실히 다른 묶음을 여백으로 고른다.
    """
    height, width = work_lab.shape[:2]
    band = max(3, int(round(1.5 * px_per_mm)))
    center = work_lab[int(height * 0.35):int(height * 0.65), int(width * 0.35):int(width * 0.65)]
    paper_guess = np.median(center.reshape(-1, 3), axis=0)

    border_lab = border_band_pixels(work_lab, band)
    border_bgr = border_band_pixels(work_bgr, band)
    step = max(1, len(border_lab) // 20000)
    samples = border_lab[::step].astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    # k-평균은 OpenCV 공용 난수를 쓰므로, 같은 파일은 처리 순서와 상관없이 항상 같은 결과가 나오도록 고정한다
    cv2.setRNGSeed(12345)
    _, labels, centers = cv2.kmeans(samples, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    shares = np.bincount(labels, minlength=3) / len(labels)
    distances = np.linalg.norm(centers - paper_guess, axis=1)

    # 여백 묶음 고르기: 충분히 큰 묶음 중 가운데 색과 가장 다른 쪽을 기준으로,
    # 그와 비슷하게 먼 묶음들 가운데 가장 큰 묶음
    candidates = [index for index in range(3) if shares[index] >= 0.08]
    # CASE: 충분히 큰 묶음이 없음 → 모든 묶음을 후보로
    if not candidates:
        candidates = list(range(3))
    farthest = max(distances[index] for index in candidates)
    far_candidates = [index for index in candidates if distances[index] >= 0.6 * farthest]
    chosen = max(far_candidates, key=lambda index: shares[index])
    chosen_center = centers[chosen]

    separation = max(float(np.linalg.norm(chosen_center - paper_guess)), 1.0)
    tolerance = max(4.0, 0.4 * separation)
    inlier_mask = np.linalg.norm(border_lab - chosen_center, axis=1) < tolerance
    inliers = border_lab[inlier_mask]
    # CASE: 여백 색 픽셀이 너무 적음 → 묶음 전체를 쓴다
    if len(inliers) < 50:
        inliers = samples[labels == chosen]
        inlier_bgr = border_bgr[::step][labels == chosen]
    # CASE: 충분함 → 여백 색에 가까운 픽셀만 쓴다
    else:
        inlier_bgr = border_bgr[inlier_mask]

    mean_lab = inliers.mean(axis=0)
    covariance = np.cov(inliers.T) + np.eye(3) * 1.0
    inverse_covariance = np.linalg.inv(covariance)
    color_bgr = tuple(int(v) for v in np.median(inlier_bgr, axis=0))

    # 여백 → 종이 방향: 여백 색의 흔들림을 고려해 두 색을 가장 잘 가르는 방향 (여백 흔들림 1배 = 점수 1)
    direction = inverse_covariance @ (paper_guess - mean_lab)
    direction_scale = float(np.sqrt(max(direction @ covariance @ direction, 1e-12)))
    direction = direction / direction_scale
    paper_score = float(direction @ (paper_guess - mean_lab))
    low_contrast = MIN_SEPARABLE_SCORE <= paper_score < LOW_CONTRAST_SCORE
    return BackgroundModel(
        mean_lab=mean_lab,
        inverse_covariance=inverse_covariance,
        color_bgr=color_bgr,
        separation_direction=direction,
        paper_score=paper_score,
        low_contrast=low_contrast,
    )


def background_distance(lab: np.ndarray, background: BackgroundModel) -> np.ndarray:
    """각 픽셀이 여백 색에서 얼마나 떨어져 있는지 (마할라노비스 거리)."""
    difference = lab.reshape(-1, 3) - background.mean_lab
    squared = np.einsum("ij,jk,ik->i", difference, background.inverse_covariance, difference)
    return np.sqrt(np.maximum(squared, 0)).reshape(lab.shape[:2])


def paper_side_score(lab: np.ndarray, background: BackgroundModel) -> np.ndarray:
    """각 픽셀이 여백 색에서 종이 색 쪽으로 얼마나 치우쳤는지 (여백 0 근처, 종이 paper_score 근처)."""
    difference = lab.reshape(-1, 3) - background.mean_lab
    return (difference @ background.separation_direction).reshape(lab.shape[:-1]).astype(np.float32)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """마스크 안쪽의 구멍(이미지 끝과 이어지지 않은 빈 곳)을 메운다."""
    inverse = (mask == 0).astype(np.uint8)
    count, labels = cv2.connectedComponents(inverse, connectivity=4)
    border_labels = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])))
    filled = mask.copy()
    for label in range(1, count):
        # CASE: 이미지 끝과 이어지지 않은 빈 곳 = 구멍 → 메운다
        if label not in border_labels:
            filled[labels == label] = 255
    return filled


def segment_paper(work_lab: np.ndarray, background: BackgroundModel, px_per_mm: float) -> tuple:
    """여백 색과 다른 가장 큰 덩어리(문서 후보)의 마스크, 픽셀별 여백 색과의 거리, 나머지 덩어리 마스크를 돌려준다."""
    distance = background_distance(work_lab, background)
    not_background = distance > BACKGROUND_DISTANCE_LIMIT
    # CASE: 종이와 여백 색 차이가 작음 (미농지 등) → 종이 색 쪽으로 치우친 곳도 종이로 잡는다
    # (색 차이가 작으면 종이 픽셀 상당수가 여백 거리 기준을 넘지 못해 종이가 조각나기 때문.
    #  종이의 섬유 무늬·잡음에 흔들리지 않도록 5x5 중간값으로 다듬은 점수를 쓴다)
    if background.low_contrast:
        score = cv2.medianBlur(paper_side_score(work_lab, background), 5)
        not_background |= score > background.low_contrast_threshold()
    mask = not_background.astype(np.uint8) * 255

    small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small)
    close_size = max(3, int(round(1.5 * px_per_mm)) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_size, close_size)))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # CASE: 여백과 다른 영역이 전혀 없음
    if count <= 1:
        raise ValueError("문서 영역을 찾지 못했습니다")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    component = (labels == largest).astype(np.uint8) * 255
    others = ((labels > 0) & (labels != largest)).astype(np.uint8) * 255
    return fill_holes(component), distance, others


def contour_points_and_tangents(component: np.ndarray) -> tuple:
    """덩어리의 바깥 외곽선 점과 각 점의 접선 각도(도), 이미지 끝에 닿은 점 표시를 구한다."""
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    step = 4
    forward = np.roll(contour, -step, axis=0)
    backward = np.roll(contour, step, axis=0)
    tangent = forward - backward
    tangent_angle = np.degrees(np.arctan2(-tangent[:, 1], tangent[:, 0]))
    height, width = component.shape
    on_border = (contour[:, 0] <= 1) | (contour[:, 1] <= 1) | (contour[:, 0] >= width - 2) | (contour[:, 1] >= height - 2)
    return contour, tangent_angle, on_border


def dominant_angle(tangent_angle: np.ndarray) -> float:
    """접선 각도들의 90도 주기 히스토그램에서 가장 많은 방향(문서의 대략적인 기울기)을 찾는다."""
    folded = np.array([wrap_angle_90(value) for value in tangent_angle])
    bins = np.arange(-45.0, 45.0 + 0.25, 0.25)
    histogram, _ = np.histogram(folded, bins=bins)
    histogram = histogram.astype(np.float64)
    # 원형(±45도가 이어짐)으로 부드럽게 만든다
    kernel = np.array([1, 2, 3, 4, 3, 2, 1], dtype=np.float64)
    padded = np.concatenate([histogram[-3:], histogram, histogram[:3]])
    smooth = np.convolve(padded, kernel, mode="valid")
    peak = (bins[int(np.argmax(smooth))] + 0.125)
    near = np.abs(np.array([wrap_angle_90(value - peak) for value in folded])) < 2.0
    # CASE: 가장 많은 방향 근처의 점이 없음 → 막대 중심값 사용
    if near.sum() == 0:
        return float(peak)
    offsets = np.array([wrap_angle_90(value - peak) for value in folded[near]])
    return float(wrap_angle_90(peak + offsets.mean()))


def fit_sides(component: np.ndarray, px_per_mm: float, rng: np.random.Generator) -> tuple:
    """외곽선을 네 변으로 나누고 변마다 직선을 맞춘다.

    돌려주는 값: (변 이름 → SideLine, 대략적인 기울기, 이미지 끝에 닿은 외곽선 비율)
    """
    contour, tangent_angle, on_border = contour_points_and_tangents(component)
    usable = ~on_border
    coarse_angle = dominant_angle(tangent_angle[usable]) if usable.sum() > 20 else 0.0

    # 대략적인 기울기만큼 되돌린 좌표계에서 변을 나눈다
    center = contour.mean(axis=0)
    unrotate = rotation_matrix(-coarse_angle)
    local = (contour - center) @ unrotate.T
    local_angle = np.array([((value - coarse_angle + 90.0) % 180.0) - 90.0 for value in tangent_angle])
    horizontal = np.abs(local_angle) < 25
    vertical = np.abs(local_angle) > 65
    local_center = np.median(local, axis=0)

    side_selectors = {
        "top": usable & horizontal & (local[:, 1] < local_center[1]),
        "bottom": usable & horizontal & (local[:, 1] > local_center[1]),
        "left": usable & vertical & (local[:, 0] < local_center[0]),
        "right": usable & vertical & (local[:, 0] > local_center[0]),
    }
    extent_x = np.ptp(local[:, 0]) / px_per_mm
    extent_y = np.ptp(local[:, 1]) / px_per_mm
    rotate_back = rotation_matrix(coarse_angle)

    sides = {}
    for side, selector in side_selectors.items():
        is_horizontal = side in ("top", "bottom")
        length_mm = extent_x if is_horizontal else extent_y
        points = local[selector]
        fitted = fit_line_ransac(points, is_horizontal, tolerance=1.5, rng=rng)
        # CASE 1: 이 변에 점이 거의 없음 (이미지 끝에 걸렸거나 심하게 찢어짐)
        if fitted is None:
            continue
        slope, intercept, inliers = fitted
        along = points[inliers][:, 0] if is_horizontal else points[inliers][:, 1]
        middle = float(np.median(along))
        # CASE 2: 수평에 가까운 변 → y = a·x + b
        if is_horizontal:
            local_point = np.array([middle, slope * middle + intercept])
            local_direction = np.array([1.0, slope])
        # CASE 3: 수직에 가까운 변 → x = a·y + b
        else:
            local_point = np.array([slope * middle + intercept, middle])
            local_direction = np.array([slope, 1.0])
        local_direction /= np.linalg.norm(local_direction)
        line = Line(point=local_point @ rotate_back.T + center, direction=local_direction @ rotate_back.T)
        inlier_ratio = float(inliers.mean())
        span_mm = float(np.ptp(along)) / px_per_mm
        valid = inlier_ratio >= 0.4 and span_mm >= 40.0 and span_mm >= 0.3 * length_mm
        sides[side] = SideLine(
            side=side,
            line=line,
            angle_deg=side_angle_deg(line.direction, side),
            inlier_ratio=inlier_ratio,
            span_mm=span_mm,
            length_mm=length_mm,
            valid=valid,
        )
    border_ratio = float(on_border.mean())
    return sides, coarse_angle, border_ratio


def sample_along_normals(image: np.ndarray, bases: np.ndarray, normal: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """여러 기준점에서 법선 방향으로 늘어선 위치의 픽셀 값을 읽는다 (보간)."""
    map_x = (bases[:, 0:1] + offsets[None, :] * normal[0]).astype(np.float32)
    map_y = (bases[:, 1:2] + offsets[None, :] * normal[1]).astype(np.float32)
    return cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)


def first_run(flags: np.ndarray, start: int, run_length: int) -> int:
    """start부터 앞으로 가며 True가 run_length번 이어지는 첫 위치. 없으면 -1."""
    count = 0
    for index in range(start, len(flags)):
        count = count + 1 if flags[index] else 0
        # CASE: 필요한 만큼 이어짐 → 시작 위치를 돌려준다
        if count >= run_length:
            return index - run_length + 1
    return -1


def paper_start_from_inside(
    paper_like: np.ndarray,
    outer: int,
    run_length: int,
    real_paper: np.ndarray | None = None,
    real_run_length: int = 0,
) -> int:
    """종이가 시작되는 위치를 찾는다 (paper_like는 바깥(0번)→안쪽 순서). 없으면 -1.

    바깥에서 들어오며 처음 종이 색을 만나는 곳을 쓰면, 종이보다 밝은 여백에 생긴 그림자가 어두워지다가
    종이 색과 같아지는 지점을 종이 끝으로 착각한다 (예: 흰 여백 위 회색 종이). 그래서
    1. 안쪽 끝에서 바깥으로 나가며 종이 색이 run_length칸 넘게 끊기는 곳(그림자·여백)을 찾고,
    2. 그 끊긴 곳부터 다시 안쪽으로 들어가며 종이 색이 run_length칸 이어지는 첫 위치를 종이 시작으로 본다
       (2번은 바깥에서 찾던 기준과 같아, 그림자가 없는 보통 문서에서는 결과가 같다).
    real_paper: 그 자리 종이 색과 아주 가까운 '확실한 종이' 표시. 끊긴 곳 바깥에 확실한 종이가 real_run_length칸 넘게
    이어지면, 그 끊김은 그림자가 아니라 종이 안의 가는 선·글자 줄이므로 무시하고 더 바깥을 본다.
    (그림자가 종이 색을 지나며 생기는 가짜 종이 구간은 색이 계속 변해 확실한 종이로 길게 이어지지 않는다)
    """
    count = len(paper_like)
    # 끊긴 곳 바깥에 확실한 종이가 있는지 빠르게 보려고, 가장 바깥의 확실한 종이 구간 시작을 미리 찾는다
    first_real = -1
    # CASE: 확실한 종이 표시를 받음 → 가장 바깥의 확실한 종이 구간
    if real_paper is not None and real_run_length > 0:
        first_real = first_run(real_paper, outer, real_run_length)
    # 안쪽 끝부터 종이 색이 run_length칸 이어지는 첫 위치 (안쪽 끝에 글자가 있으면 그 바깥부터)
    start = -1
    run = 0
    for index in range(count - 1, outer - 1, -1):
        run = run + 1 if paper_like[index] else 0
        # CASE: 종이 색이 충분히 이어짐 → 여기서부터 바깥으로 나간다
        if run >= run_length:
            start = index
            break
    # CASE: 안쪽에서 종이 색을 찾지 못함
    if start < 0:
        return -1
    gap = 0
    for index in range(start - 1, outer - 1, -1):
        gap = gap + 1 if not paper_like[index] else 0
        # CASE: 종이 색이 run_length칸 끊김
        if gap >= run_length:
            # CASE 1: 끊긴 곳 바깥에 확실한 종이가 있음 → 종이 안의 선·글자 줄이라 무시하고 더 바깥을 본다
            if 0 <= first_real and first_real + real_run_length <= index:
                continue
            # CASE 2: 그림자·여백 → 끊긴 곳부터 안쪽으로 종이가 시작되는 곳을 찾는다
            return first_run(paper_like, index, run_length)
    # CASE: 바깥 경계까지 (그림자로 볼) 끊긴 곳이 없음 → 바깥 경계부터 찾는다
    return first_run(paper_like, outer, run_length)


def refine_side(
    side_line: SideLine,
    work_lab: np.ndarray,
    background: BackgroundModel,
    paper_lab: np.ndarray,
    paper_center: np.ndarray,
    px_per_mm: float,
    shadow_min_width_mm: float,
    rng: np.random.Generator,
) -> SideLine:
    """변을 가로지르는 색 변화를 재서 종이 끝을 정밀하게 다시 찾고 그림자를 판정한다.

    바깥(여백)에서 안쪽(종이)으로 가며
    - 여백 색이 끝나는 곳(바깥 경계)과
    - 종이 색이 시작되는 곳(안쪽 경계 = 실제 종이 끝)을 찾는다.
    두 경계 사이가 넓으면 그 사이가 그림자다.
    """
    line = side_line.line
    normal = line.normal()
    # 법선이 종이 바깥쪽을 향하게 맞춘다
    if np.dot(paper_center - line.point, normal) > 0:
        normal = -normal

    half_span = side_line.span_mm * px_per_mm / 2
    sample_count = 120
    positions = np.linspace(-half_span * 0.95, half_span * 0.95, sample_count)
    bases = line.point[None, :] + positions[:, None] * line.direction[None, :]

    step = 0.5
    # 바깥 6mm → 안쪽 8mm (종이 위까지 걸친 그림자도 지나갈 수 있게 안쪽을 넉넉히 본다)
    offsets = np.arange(6.0 * px_per_mm, -8.0 * px_per_mm, -step)
    # CASE 1: 색 차이가 작음 → 변을 따라 ±1.5mm 범위의 단면 7개를 평균해 종이 무늬·잡음을 줄인다
    # (변과 같은 방향으로만 평균하므로 종이 끝의 위치는 흐려지지 않는다)
    if background.low_contrast:
        along_shifts = np.linspace(-1.5, 1.5, 7) * px_per_mm
    # CASE 2: 보통 → 단면 하나
    else:
        along_shifts = np.zeros(1)
    profiles = np.mean(
        [sample_along_normals(work_lab, bases + shift * line.direction[None, :], normal, offsets) for shift in along_shifts],
        axis=0,
    )  # (표본 수, 위치 수, 3)

    valid_values = ~np.isnan(profiles[..., 0])
    lab_values = np.nan_to_num(profiles)
    difference = lab_values.reshape(-1, 3) - background.mean_lab
    squared = np.einsum("ij,jk,ik->i", difference, background.inverse_covariance, difference)
    background_distances = np.sqrt(np.maximum(squared, 0)).reshape(profiles.shape[:2])
    background_like = (background_distances < BACKGROUND_DISTANCE_LIMIT) & valid_values
    separation = float(np.linalg.norm(background.mean_lab - paper_lab))
    paper_tolerance = float(np.clip(0.35 * separation, 4.0, 12.0))
    paper_like = (np.linalg.norm(lab_values - paper_lab, axis=2) < paper_tolerance) & valid_values
    # CASE: 색 차이가 작음 → 여백 거리만으로는 종이도 여백처럼 보이므로,
    # 여백과 종이의 중간 점수를 기준으로 여백 쪽/종이 쪽을 나눈다
    if background.low_contrast:
        score = paper_side_score(lab_values, background)
        middle = 0.5 * background.paper_score
        background_like &= score < middle
        paper_like = (score >= middle) & (np.linalg.norm(lab_values - paper_lab, axis=2) < max(paper_tolerance, 6.0)) & valid_values

    # 위치마다 종이 안쪽 4~8mm의 색을 그 자리 종이 기준으로 삼은 '엄격한' 종이 판정도 만든다.
    # 종이 위에 걸친 옅은 그림자는 문서 전체 기준 허용치 안에 들어 종이로 잘못 보이기 때문이다.
    # 허용치는 그 자리 종이 자체의 흔들림(결·잡음)에 맞춘다 (미농지처럼 결이 있는 종이는 넉넉하게).
    deep = (offsets <= -4.0 * px_per_mm) & (offsets >= -8.0 * px_per_mm)
    deep_values = np.where(valid_values[:, deep, None], lab_values[:, deep, :], np.nan)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # 안쪽이 모두 이미지 밖인 위치는 기준 없음(nan)
        local_paper = np.nanmedian(deep_values, axis=1)  # (표본 수, 3)
        spread = np.nanmedian(np.linalg.norm(deep_values - local_paper[:, None, :], axis=2), axis=1)
    local_tolerance = np.maximum(3.0, 4.0 * np.nan_to_num(spread, nan=3.0))
    near_local_paper = np.linalg.norm(lab_values - np.nan_to_num(local_paper)[:, None, :], axis=2) < local_tolerance[:, None]
    has_local = ~np.isnan(local_paper[:, 0])
    # CASE: 안쪽에서 종이 색을 못 잰 위치 → 문서 전체 기준만 쓴다
    strict_paper_like = paper_like & (near_local_paper | ~has_local[:, None])
    # 엄격한 판정은 종이 끝을 이만큼 넘게 안쪽으로 옮길 때만 쓴다
    # (종이 위 그림자는 1mm 넘게 넓고, 보통 종이 끝의 어두운 테두리는 0.3mm 안쪽이라 보통 문서는 그대로 둔다)
    strict_shift_limit = 0.6 * px_per_mm / step

    paper_run = max(2, int(round(0.5 * px_per_mm / step)))
    # 끊긴 곳 바깥에 이만큼(1mm) 확실한 종이가 이어지면 그 끊김은 종이 안의 선·글자 줄로 본다
    real_paper_run = max(paper_run + 1, int(round(1.0 * px_per_mm / step)))
    inner_points, outer_points, widths, darkness = [], [], [], []
    for index in range(sample_count):
        # CASE 1: 가장 바깥 위치가 여백이 아님 (문서가 이미지 끝에 닿았거나 포스트잇 등) → 이 위치는 쓰지 않음
        if not background_like[index, 0]:
            continue
        outer = first_run(~background_like[index], 0, 2)
        # CASE: 여백 색이 끝나는 곳이 없음 → 쓰지 않음
        if outer < 0:
            continue
        # 종이 시작 위치는 안쪽에서 바깥으로 종이 색이 끊긴 곳을 찾은 뒤 정한다 (그림자에 속지 않도록)
        inner = paper_start_from_inside(paper_like[index], outer, paper_run, strict_paper_like[index], real_paper_run)
        strict_inner = paper_start_from_inside(strict_paper_like[index], outer, paper_run, strict_paper_like[index], real_paper_run)
        # CASE: 엄격한 판정의 종이 시작이 0.6mm 넘게 안쪽 → 종이 위에 넓고 옅은 그림자가 있음 → 그 안쪽을 종이 끝으로 본다
        if inner >= 0 and strict_inner - inner >= strict_shift_limit:
            inner = strict_inner
        # CASE 2: 종이 색이 나타나지 않음 (글자가 끝에 붙어 있거나 어두운 영역) → 쓰지 않음
        if inner < 0:
            continue
        inner_points.append(bases[index] + offsets[inner] * normal)
        outer_points.append(bases[index] + offsets[outer] * normal)
        widths.append((offsets[outer] - offsets[inner]) / px_per_mm)
        # 경계 사이 구간이 여백·종이 양쪽보다 얼마나 어두운지 (그림자는 둘 다보다 어둡다)
        lightness = lab_values[index, :, 0]
        background_lightness = lightness[max(outer - 1, 0)]
        paper_lightness = lightness[min(inner + paper_run, len(lightness) - 1)]
        zone_darkest = lightness[outer:inner + 1].min()
        darkness.append(min(background_lightness, paper_lightness) - zone_darkest)

    # CASE: 쓸 만한 위치가 너무 적음 → 처음 직선 유지
    if len(inner_points) < sample_count * 0.25:
        return side_line

    inner_points = np.array(inner_points)
    outer_points = np.array(outer_points)
    widths = np.array(widths)
    darkness = np.array(darkness)
    is_horizontal = side_line.side in ("top", "bottom")
    fitted = fit_line_ransac(inner_points, is_horizontal, tolerance=1.0, rng=rng)
    # CASE: 직선을 맞추지 못함 → 처음 직선 유지
    if fitted is None:
        return side_line
    slope, intercept, inliers = fitted
    # CASE: 직선에 맞는 위치가 절반 미만 → 처음 직선 유지
    if inliers.mean() < 0.5:
        return side_line

    refined_line = line_from_fit(slope, intercept, inner_points[inliers], is_horizontal)
    side_line.line = refined_line
    side_line.angle_deg = side_angle_deg(refined_line.direction, side_line.side)
    side_line.refined = True
    # 직선에 맞는 위치만 써서, 찢어진 홈처럼 한 군데만 깊은 곳에 끌려가지 않게 한다
    side_line.transition_width_mm = float(np.median(widths[inliers]))

    # 그림자 판정: 바깥 경계와 안쪽 경계 사이가 대부분의 위치에서 넓고, 여백·종이 양쪽보다 어두우면 그림자
    # (단순히 흐려진 경계는 여백과 종이의 중간 밝기라서 양쪽보다 어둡지 않다)
    wide_ratio = float((widths >= shadow_min_width_mm * 0.6).mean())
    dark_ratio = float((darkness >= 4.0).mean())
    # CASE: 그림자로 판정
    if np.median(widths) >= shadow_min_width_mm and wide_ratio >= 0.6 and dark_ratio >= 0.6:
        side_line.has_shadow = True
        side_line.shadow_width_mm = float(np.percentile(widths, 95))
        outer_fit = fit_line_ransac(outer_points, is_horizontal, tolerance=2.0, rng=rng)
        # CASE: 그림자 바깥 경계 직선도 찾음
        if outer_fit is not None:
            outer_slope, outer_intercept, outer_inliers = outer_fit
            side_line.shadow_outer_line = line_from_fit(outer_slope, outer_intercept, outer_points[outer_inliers], is_horizontal)
    return side_line


def line_from_fit(slope: float, intercept: float, points: np.ndarray, horizontal: bool) -> Line:
    """y=a·x+b 또는 x=a·y+b 꼴의 직선을 Line으로 바꾼다."""
    # CASE 1: 수평에 가까운 직선
    if horizontal:
        middle = float(np.median(points[:, 0]))
        point = np.array([middle, slope * middle + intercept])
        direction = np.array([1.0, slope])
    # CASE 2: 수직에 가까운 직선
    else:
        middle = float(np.median(points[:, 1]))
        point = np.array([slope * middle + intercept, middle])
        direction = np.array([slope, 1.0])
    return Line(point=point, direction=direction / np.linalg.norm(direction))


def extreme_line(component: np.ndarray, side: str, coarse_angle: float) -> Line:
    """변을 못 찾았을 때 대신 쓸 직선: 대략적인 기울기 방향으로 덩어리의 가장 바깥 점을 지나는 직선."""
    points = np.argwhere(component > 0)[:, ::-1].astype(np.float64)
    center = points.mean(axis=0)
    unrotate = rotation_matrix(-coarse_angle)
    rotate_back = rotation_matrix(coarse_angle)
    local = (points - center) @ unrotate.T
    # CASE: 변에 따라 가장 바깥 좌표와 방향을 정한다
    if side == "top":
        local_point, local_direction = np.array([0.0, local[:, 1].min()]), np.array([1.0, 0.0])
    # 아래 변
    elif side == "bottom":
        local_point, local_direction = np.array([0.0, local[:, 1].max() + 1]), np.array([1.0, 0.0])
    # 왼쪽 변
    elif side == "left":
        local_point, local_direction = np.array([local[:, 0].min(), 0.0]), np.array([0.0, 1.0])
    # 오른쪽 변
    else:
        local_point, local_direction = np.array([local[:, 0].max() + 1, 0.0]), np.array([0.0, 1.0])
    return Line(point=local_point @ rotate_back.T + center, direction=local_direction @ rotate_back.T)


def build_quad(lines: dict) -> np.ndarray | None:
    """네 직선의 교점으로 종이 모양(위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)을 만든다."""
    corners = [
        lines["top"].intersect(lines["left"]),
        lines["top"].intersect(lines["right"]),
        lines["bottom"].intersect(lines["right"]),
        lines["bottom"].intersect(lines["left"]),
    ]
    # CASE: 이웃한 두 변이 평행해 교점이 없음
    if any(corner is None for corner in corners):
        return None
    return np.array(corners)


def polygon_to_mask(polygon: np.ndarray, shape: tuple) -> np.ndarray:
    """다각형 내부를 채운 마스크."""
    mask = np.zeros(shape, dtype=np.uint8)
    shift = 4
    cv2.fillPoly(mask, [np.round(polygon * (1 << shift)).astype(np.int32)], 255, shift=shift)
    return mask


def remove_false_tears(
    missing: np.ndarray,
    distance_map: np.ndarray,
    px_per_mm: float,
    score_map: np.ndarray | None = None,
    score_limit: float = 0.0,
) -> np.ndarray:
    """종이 모양 안에서 빠진 영역 중 진짜 찢어진 곳만 남긴다.

    여백과 종이 색이 비슷하면 종이 가장자리 질감 일부가 여백으로 잘못 잡혀 얕은 홈이 생긴다.
    진짜 찢어진 곳은 여백 색 그대로라서 여백 색과의 거리가 아주 작고, 잘못 잡힌 홈은 경계값 근처다.
    score_map이 있으면(색 차이가 작은 경우) 여백 거리 대신 종이 쪽으로 치우친 점수가 score_limit 미만인지로 판단한다.
    종이 모양의 변을 따라 생기는 1~2픽셀 폭의 가는 틈은 찢어진 곳(접힌 모서리 등)과 이어 붙어 한 영역이 되면
    영역의 색 판단을 흐리므로(경계 픽셀은 여백 거리가 커서 진짜 찢어진 곳까지 종이로 되돌림), 떼어 내고 판단한 뒤 되살린다.
    """
    sliver_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    separated = cv2.morphologyEx(missing, cv2.MORPH_OPEN, sliver_kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(separated, connectivity=8)
    _, raw_labels, raw_stats, _ = cv2.connectedComponentsWithStats(missing, connectivity=8)
    kept = np.zeros_like(missing)
    min_area_px = TEAR_MIN_AREA_MM2 * px_per_mm * px_per_mm
    min_core_px = 2.0 * px_per_mm * px_per_mm
    for label in range(1, count):
        region = labels == label
        # 크기는 떼어 내기 전 영역으로 본다 (작은 홈은 떼어 내며 깎이면 기준보다 작아진다). 떼어 낸 뒤에도 2mm² 이상 남아야 한다
        raw_area = raw_stats[raw_labels[region][0], cv2.CC_STAT_AREA]
        # CASE: 작은 영역 → 무시
        if raw_area < min_area_px or stats[label, cv2.CC_STAT_AREA] < min_core_px:
            continue
        # CASE 1: 색 차이가 작은 경우 → 종이 쪽 점수가 여백 수준이면 찢어진 곳으로 인정
        if score_map is not None:
            is_tear = np.median(score_map[region]) < score_limit
        # CASE 2: 보통 → 여백 색이 확실하면 찢어진 곳으로 인정
        else:
            is_tear = np.median(distance_map[region]) < 2.0
        # CASE: 찢어진 곳 → 남긴다 (아니면 종이 질감이 여백으로 잘못 잡힌 것으로 보고 종이로 되돌린다)
        if is_tear:
            kept[region] = 255
        # CASE: 영역 전체로는 아니지만, 여백 색이 확실한 부분이 영역의 30% 이상이고 넓음 → 그 부분만 찢어진 곳으로 인정
        # (접혀 올라온 뒷면처럼 여백과 비슷한 어두운 종이가 찢어진 모서리와 붙어 한 영역이 된 경우.
        #  종이 질감이 잘못 잡힌 홈은 여백 색이 확실한 부분이 흩어져 있어 해당하지 않는다)
        elif score_map is None:
            core = cv2.morphologyEx(((distance_map < 1.5) & region).astype(np.uint8) * 255, cv2.MORPH_OPEN, sliver_kernel)
            core_area = int((core > 0).sum())
            if core_area >= max(min_area_px, 0.3 * stats[label, cv2.CC_STAT_AREA]):
                kept[core > 0] = 255
    # 떼어 낼 때 깎인 찢어진 곳의 가장자리 1~2픽셀을 원래 영역 안에서 되살린다
    return cv2.bitwise_and(missing, cv2.dilate(kept, sliver_kernel))


def detect_overlap(
    component: np.ndarray,
    sides: dict,
    lines: dict,
    work_lab: np.ndarray,
    background: BackgroundModel,
    paper_lab: np.ndarray,
    px_per_mm: float,
) -> tuple:
    """종이 모양 바깥으로 크게 튀어나온 영역이 있는지 보고 겹친 문서인지 판단한다.

    포스트잇은 작고(85mm 이하) 종이와 색이 확실히 달라서 겹친 문서와 구별한다.
    """
    center = np.mean([line.point for line in lines.values()], axis=0)
    expanded = {}
    for side, line in lines.items():
        side_line = sides.get(side)
        margin_mm = 1.5
        # CASE 1: 그림자가 있는 변 → 그림자 폭만큼 더 넓혀서 그림자를 겹침으로 오해하지 않게 한다
        if side_line is not None and side_line.has_shadow:
            margin_mm = side_line.shadow_width_mm + 1.5
        expanded[side] = line.offset(-margin_mm * px_per_mm, toward=center)
    quad = build_quad(expanded)
    # CASE: 넓힌 종이 모양을 만들 수 없음 → 판단하지 않음
    if quad is None:
        return False, ""
    residual = cv2.bitwise_and(component, cv2.bitwise_not(polygon_to_mask(quad, component.shape)))
    open_size = max(3, int(round(3.0 * px_per_mm)) | 1)
    residual = cv2.morphologyEx(residual, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size)))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(residual, connectivity=8)
    min_area_px = 150.0 * px_per_mm * px_per_mm
    for label in range(1, count):
        # CASE: 작은 영역 → 무시
        if stats[label, cv2.CC_STAT_AREA] < min_area_px:
            continue
        blob = labels == label
        points = np.argwhere(blob)[:, ::-1].astype(np.float32)
        long_side_mm = max(cv2.minAreaRect(points)[1]) / px_per_mm
        blob_lab = np.median(work_lab[blob], axis=0)
        difference_to_paper = float(np.linalg.norm(blob_lab - paper_lab))
        difference = blob_lab - background.mean_lab
        distance_to_background = float(np.sqrt(max(difference @ background.inverse_covariance @ difference, 0)))
        # CASE 1: 여백 색과 거의 같음 → 문서 영역이 여백으로 조금 번진 것
        # (색 차이가 작은 경우에는 여백 거리 대신 종이 쪽으로 치우친 점수로 판단: 여백 기준과 종이 색의 중간 미만이면 번진 것)
        if background.low_contrast:
            blob_score = float(np.median(paper_side_score(work_lab[blob][None, :, :], background)))
            # CASE: 색 차이가 작고 여백 쪽에 가까움 → 번진 것
            if blob_score < (background.low_contrast_threshold() + background.paper_score) / 2:
                continue
        elif distance_to_background < 6.0:
            continue
        # CASE 2: 작고 종이와 색이 확실히 다름 → 포스트잇 같은 부착물
        if long_side_mm <= 85.0 and difference_to_paper >= 12.0:
            continue
        # CASE 3: 크거나 종이와 색이 비슷함 → 겹친 문서로 의심
        area_mm2 = stats[label, cv2.CC_STAT_AREA] / (px_per_mm * px_per_mm)
        return True, f"문서 바깥에 다른 종이로 보이는 영역 (약 {area_mm2:.0f}mm², 길이 {long_side_mm:.0f}mm)"
    return False, ""


def detect_side_continuation(component: np.ndarray, sides: dict, px_per_mm: float) -> tuple:
    """곧은 변이 끝난 뒤에도 덩어리가 그 방향으로 계속 이어지는지 확인한다.

    색이 비슷한 종이가 붙어 한 덩어리가 되면, 주 문서의 변은 모서리에서 끝나는데
    덩어리는 두 번째 종이만큼 더 이어지고, 그쪽 이웃 변은 찾지 못한다.
    (이미지 끝에 걸려 잘린 정상 문서는 곧은 변이 이미지 끝까지 이어지므로 해당하지 않는다)
    """
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    # 이미지 끝에서 3mm 안의 외곽선 점은 빼고 본다 (이미지 끝에 걸려 잘린 문서를 겹침으로 오인하지 않도록.
    # 문서가 이미지 끝에 살짝 걸리면 종이 끝이 이미지 끝 바로 안쪽을 따라 가늘게 보여, 변이 이어지는 것처럼 보인다)
    height, width = component.shape
    edge = max(2.0, 3.0 * px_per_mm)
    inside_image = (points[:, 0] > edge) & (points[:, 1] > edge) & (points[:, 0] < width - 1 - edge) & (points[:, 1] < height - 1 - edge)
    points = points[inside_image]
    # CASE: 이미지 안쪽 외곽선 점이 거의 없음 → 판단하지 않음
    if len(points) < 20:
        return False, ""
    neighbors = {"top": ("left", "right"), "bottom": ("left", "right"), "left": ("top", "bottom"), "right": ("top", "bottom")}
    min_gap_mm = 8.0
    for side, side_line in sides.items():
        # CASE: 기울기 기준으로 쓸 수 없는 변은 판단에 쓰지 않음
        if not side_line.valid:
            continue
        direction = side_line.line.direction.copy()
        # 위/아래 변은 오른쪽, 왼쪽/오른쪽 변은 아래쪽을 향하게 맞춘다 (시작 = 왼쪽·위쪽 끝)
        horizontal = side in ("top", "bottom")
        if (horizontal and direction[0] < 0) or (not horizontal and direction[1] < 0):
            direction = -direction
        along = (points - side_line.line.point) @ direction
        across = np.abs(side_line.line.signed_distance(points))
        near = across <= (1.5 + side_line.shadow_width_mm) * px_per_mm
        # CASE: 변 위의 외곽선 점이 너무 적음
        if near.sum() < 20:
            continue
        # 변 직선 가까이(30mm 이내)에 있는 외곽선만 이어짐으로 본다 (반대편 변 끝을 이어짐으로 오인하지 않도록)
        close = across <= 30.0 * px_per_mm
        side_start = np.percentile(along[near], 1)
        side_end = np.percentile(along[near], 99)
        start_gap = (side_start - along[close].min()) / px_per_mm
        end_gap = (along[close].max() - side_end) / px_per_mm
        start_neighbor, end_neighbor = neighbors[side]
        beyond_start = close & (along < side_start)
        beyond_end = close & (along > side_end)
        for gap, neighbor, beyond, offsets in (
            (start_gap, start_neighbor, beyond_start, side_start - along),
            (end_gap, end_neighbor, beyond_end, along - side_end),
        ):
            neighbor_line = sides.get(neighbor)
            neighbor_found = neighbor_line is not None and neighbor_line.valid
            # CASE: 이웃 변을 못 찾았는데 덩어리가 변 끝보다 한참 더 이어짐 → 다른 종이가 붙어 있음
            # (단, 변 끝에서 비스듬히 크게 좁아지며 이어지면 같은 종이의 모양이다: 펼친 봉투 덮개처럼 뾰족한 부분)
            if not neighbor_found and gap >= min_gap_mm and not tapers_from_side(offsets[beyond], across[beyond], px_per_mm):
                return True, f"문서 변이 끝난 뒤에도 다른 종이가 이어짐 (약 {gap:.0f}mm)"
    return False, ""


def tapers_from_side(offsets: np.ndarray, distances: np.ndarray, px_per_mm: float) -> bool:
    """변 끝 너머로 이어진 외곽선이 변 끝에서 시작해 비스듬히 크게(24° 넘게) 벌어지는지 본다.

    offsets: 변 끝에서 더 나아간 거리, distances: 변 직선에서 떨어진 거리 (픽셀).
    펼친 봉투 덮개처럼 같은 종이가 좁아지는 모양은 변 끝(모서리)에서 시작해 크게 벌어진다.
    붙어 있는 다른 종이의 변은 기울기 차이가 작아(2~10°) 거의 나란히 이어진다.
    """
    # CASE: 이어진 외곽선 점이 너무 적음 → 판단할 수 없어 좁아지는 모양으로 보지 않는다
    if len(offsets) < 10 or np.ptp(offsets) < 3 * px_per_mm:
        return False
    slope, intercept = np.polyfit(offsets, distances, 1)
    return bool(slope >= TAPER_MIN_SLOPE and abs(intercept) <= 3.0 * px_per_mm)


def detect_outside_text(work_bgr: np.ndarray, quad: np.ndarray, sides: dict, px_per_mm: float) -> tuple:
    """문서 밖(여백 자리)에 글자 같은 잉크가 많이 보이는지 확인한다.

    두 번째 종이가 여백과 색이 비슷하면 종이 모양으로는 구분되지 않지만, 그 위의 글자는 보인다.
    스캐너 덮개에는 글자가 없으므로 문서 밖 글자는 다른 종이가 있다는 뜻이다.
    문서 가장자리(그림자·흐림)와 이미지 가장자리(스캐너 테두리)는 검사하지 않는다.
    """
    height, width = work_bgr.shape[:2]
    # 문서 가장자리에서 6mm(그림자가 있는 변은 그림자 폭만큼 더) 안은 검사하지 않는다
    center = quad.mean(axis=0)
    corner_pairs = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
    widened = {}
    for side, (first, second) in corner_pairs.items():
        direction = quad[second] - quad[first]
        length = np.linalg.norm(direction)
        # CASE: 꼭짓점이 겹쳐 변 방향을 알 수 없음 → 판단하지 않음
        if length < 1e-6:
            return False, ""
        side_line = sides.get(side)
        margin_mm = 6.0 + (side_line.shadow_width_mm if side_line is not None else 0.0)
        widened[side] = Line(quad[first].copy(), direction / length).offset(-margin_mm * px_per_mm, toward=center)
    widened_quad = build_quad(widened)
    # CASE: 넓힌 모양을 만들 수 없음 → 판단하지 않음
    if widened_quad is None:
        return False, ""
    paper_zone = polygon_to_mask(widened_quad, (height, width))
    outside = cv2.bitwise_not(paper_zone)
    edge = max(1, int(round(2.0 * px_per_mm)))
    outside[:edge] = 0
    outside[-edge:] = 0
    outside[:, :edge] = 0
    outside[:, -edge:] = 0

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    kernel_size = max(5, int(round(2.5 * px_per_mm)) | 1)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
    ink = ((blackhat > 25) & (outside > 0)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    min_piece_px = 0.15 * px_per_mm * px_per_mm
    large_enough = np.zeros(count, dtype=bool)
    large_enough[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_piece_px
    # 글자는 옆 글자와 붙어 줄을 이루므로, 2.5mm 안에 다른 조각이 있는 조각만 센다
    # (덮개 먼지·머리카락은 여기저기 흩어져 있어 세지 않는다)
    gap_size = max(3, int(round(2.5 * px_per_mm)) * 2 + 1)
    pieces_mask = large_enough[labels].astype(np.uint8)
    groups_count, groups = cv2.connectedComponents(cv2.dilate(pieces_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap_size, gap_size))), connectivity=8)
    pieces_per_group = np.zeros(groups_count, dtype=np.int64)
    piece_group = np.zeros(count, dtype=np.int64)
    for label in np.where(large_enough)[0]:
        x, y = stats[label, cv2.CC_STAT_LEFT], stats[label, cv2.CC_STAT_TOP]
        piece_pixels = labels[y:y + stats[label, cv2.CC_STAT_HEIGHT], x:x + stats[label, cv2.CC_STAT_WIDTH]] == label
        piece_group[label] = groups[y:y + stats[label, cv2.CC_STAT_HEIGHT], x:x + stats[label, cv2.CC_STAT_WIDTH]][piece_pixels][0]
        pieces_per_group[piece_group[label]] += 1
    clustered = large_enough & (pieces_per_group[piece_group] >= 2)
    pieces = stats[clustered, cv2.CC_STAT_AREA]
    ink_area_mm2 = float(pieces.sum()) / (px_per_mm * px_per_mm)
    # CASE: 글자 조각이 여럿이고 잉크 양도 많음 → 문서 밖에 글자가 있는 다른 종이
    if len(pieces) >= 20 and ink_area_mm2 >= 30.0:
        return True, f"문서 밖에 글자가 보임 (다른 종이 의심, 잉크 약 {ink_area_mm2:.0f}mm²)"
    return False, ""


def is_reasonable_quad(quad: np.ndarray | None, component: np.ndarray, px_per_mm: float) -> bool:
    """네 변으로 만든 종이 모양이 말이 되는지 확인한다.

    변을 잘못 찾으면 마주 보는 두 변이 거의 겹쳐 아주 가는 모양이 되거나, 덩어리보다 훨씬 작아진다.
    """
    # CASE: 이웃한 변이 평행해 꼭짓점을 못 구함
    if quad is None:
        return False
    quad_area = abs(cv2.contourArea(quad.astype(np.float32)))
    component_area = float((component > 0).sum())
    top_left, top_right, bottom_right, bottom_left = quad
    width_mm = min(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)) / px_per_mm
    height_mm = min(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)) / px_per_mm
    return quad_area >= 0.5 * component_area and width_mm >= 40.0 and height_mm >= 40.0


def min_area_quad(component: np.ndarray) -> np.ndarray:
    """덩어리를 감싸는 최소 넓이 사각형의 꼭짓점 (위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)."""
    points = np.argwhere(component > 0)[:, ::-1].astype(np.float32)
    corners = cv2.boxPoints(cv2.minAreaRect(points)).astype(np.float64)
    sums = corners.sum(axis=1)
    differences = corners[:, 0] - corners[:, 1]
    return np.array([
        corners[np.argmin(sums)],
        corners[np.argmax(differences)],
        corners[np.argmax(sums)],
        corners[np.argmin(differences)],
    ])


def detect_separate_paper(other_blobs: np.ndarray, px_per_mm: float) -> tuple:
    """문서와 떨어져 보이는 큰 덩어리가 있으면 겹친 다른 종이로 의심한다.

    문서가 떨어져 스캔되는 경우는 없으므로, 문서 옆에 보이는 큰 종이 조각은
    겹친 문서의 일부(여백 색 틈 때문에 떨어져 보이는 것)로 본다.
    스캐너 가장자리의 가는 줄무늬는 폭이 좁아서 제외한다.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(other_blobs, connectivity=8)
    min_area_px = 600.0 * px_per_mm * px_per_mm
    for label in range(1, count):
        # CASE: 작은 영역 → 무시
        if stats[label, cv2.CC_STAT_AREA] < min_area_px:
            continue
        points = np.argwhere(labels == label)[:, ::-1].astype(np.float32)
        short_side_mm = min(cv2.minAreaRect(points)[1]) / px_per_mm
        long_side_mm = max(cv2.minAreaRect(points)[1]) / px_per_mm
        # CASE 1: 가늘고 긴 줄무늬 (스캐너 가장자리 등) → 제외
        if short_side_mm < 4.0:
            continue
        # CASE 2: 충분히 큰 종이 조각 → 겹친 문서 의심
        area_mm2 = stats[label, cv2.CC_STAT_AREA] / (px_per_mm * px_per_mm)
        return True, f"문서 옆에 다른 종이로 보이는 영역 (약 {area_mm2:.0f}mm², 길이 {long_side_mm:.0f}mm)"
    return False, ""


def detect_foreign_edges(component: np.ndarray, sides: dict, px_per_mm: float) -> tuple:
    """문서 외곽선에서 네 변 어디에도 맞지 않는 긴 직선 테두리를 찾는다.

    색이 비슷한 두 장이 붙어 한 덩어리로 잡히면 두 번째 종이의 가장자리가
    문서의 네 변과 다른 위치·각도의 긴 직선으로 나타난다.
    정상 문서의 긴 직선 테두리는 모두 네 변(그림자가 있으면 그림자 바깥선 포함) 위에 있다.
    """
    contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea)
    vertices = cv2.approxPolyDP(contour, 1.0 * px_per_mm, True).reshape(-1, 2).astype(np.float64)
    height, width = component.shape
    min_length = 90.0 * px_per_mm

    reference_lines = []
    for side_line in sides.values():
        reference_lines.append((side_line.line, side_line.shadow_width_mm))
        if side_line.shadow_outer_line is not None:
            reference_lines.append((side_line.shadow_outer_line, 0.0))

    for index in range(len(vertices)):
        start = vertices[index]
        end = vertices[(index + 1) % len(vertices)]
        length = float(np.linalg.norm(end - start))
        # CASE: 짧은 선분 (찢어진 가장자리, 포스트잇 등) → 판단하지 않음
        if length < min_length:
            continue
        middle = (start + end) / 2
        # CASE: 이미지 끝을 따라가는 선분 → 문서 테두리가 아님
        if min(middle[0], middle[1], width - 1 - middle[0], height - 1 - middle[1]) < 3:
            continue
        direction = (end - start) / length
        matched = False
        for line, extra_mm in reference_lines:
            angle_difference = np.degrees(np.arccos(min(1.0, abs(float(np.dot(direction, line.direction))))))
            distance = abs(float(line.signed_distance(middle[None, :])[0]))
            # CASE: 변 직선과 각도가 같고 가까움 → 정상 테두리 (그림자로 판정되지 않은 옅은 그림자 바깥선 포함)
            if angle_difference <= 1.0 and distance <= (6.0 + extra_mm) * px_per_mm:
                matched = True
                break
        # CASE: 어느 변과도 맞지 않는 긴 직선 → 다른 종이의 가장자리로 의심
        if not matched:
            return True, f"문서 변과 다른 긴 직선 테두리 (길이 {length / px_per_mm:.0f}mm)"
    return False, ""


def image_edge_line(lab: np.ndarray, side: str, depth: int) -> np.ndarray:
    """이미지 끝(side)에서 depth번째 안쪽 줄의 픽셀들 (Lab, N×3)."""
    # CASE: 위쪽 끝 → 위에서 depth번째 가로줄
    if side == "top":
        return lab[depth]
    # CASE: 아래쪽 끝 → 아래에서 depth번째 가로줄
    if side == "bottom":
        return lab[lab.shape[0] - 1 - depth]
    # CASE: 왼쪽 끝 → 왼쪽에서 depth번째 세로줄
    if side == "left":
        return lab[:, depth]
    # CASE: 오른쪽 끝 → 오른쪽에서 depth번째 세로줄
    return lab[:, lab.shape[1] - 1 - depth]


def find_scanner_strips(work_bgr: np.ndarray, px_per_mm: float) -> dict:
    """이미지 끝에 스캐너 유리 바깥이 찍힌 어둡고 고른 띠가 있는지 찾는다.

    돌려주는 값: 이미지 끝 이름 → (띠 폭(픽셀), 띠 바로 안쪽 덮개 색 BGR). 띠가 없으면 빈 사전.
    띠로 보는 조건:
    - 그 끝의 줄들이 처음부터 어둡고(L 40 미만) 고르게 같은 색이다 (종이가 걸린 줄은 고르지 않다)
    - 띠가 끝난 바로 안쪽 색이 다른 이미지 끝(덮개)의 색과 같고, 띠 색과는 확실히 다르다
      (덮개 자체가 검정이면 띠와 안쪽 색이 같아 띠로 보지 않는다)
    """
    lab = to_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    height, width = lab.shape[:2]
    outer_colors = {side: np.median(image_edge_line(lab, side, 0), axis=0) for side in SIDES}
    strips = {}
    for side in SIDES:
        outer = outer_colors[side]
        # CASE: 가장 바깥 줄이 어둡지 않음 → 띠 아님
        if outer[0] >= 40.0:
            continue
        side_length = height if side in ("top", "bottom") else width
        limit = min(int(SCANNER_STRIP_MAX_MM * px_per_mm), side_length // 4)
        depth = 0
        while depth < limit:
            same_color = np.linalg.norm(image_edge_line(lab, side, depth) - outer, axis=1) < 12.0
            # CASE: 띠 색과 다른 픽셀이 10% 넘게 나옴 → 띠가 끝남
            if same_color.mean() < 0.9:
                break
            depth += 1
        # CASE: 띠가 너무 얇거나, 찾는 폭 끝까지 이어짐(덮개 자체가 어두움) → 띠 아님
        if depth < 2 or depth >= limit:
            continue
        inner_start = depth + max(2, int(round(0.3 * px_per_mm)))
        inner_end = min(inner_start + max(2, int(round(1.0 * px_per_mm))), side_length // 2)
        inner_lab = np.median(np.concatenate([image_edge_line(lab, side, index) for index in range(inner_start, inner_end)]), axis=0)
        other_colors = [outer_colors[other] for other in SIDES if other != side]
        matches_cover = min(np.linalg.norm(inner_lab - color) for color in other_colors) < 12.0
        # CASE: 띠 안쪽이 다른 끝의 덮개 색과 같고 띠와는 확실히 다름 → 스캐너 유리 바깥 띠
        if matches_cover and np.linalg.norm(inner_lab - outer) > 15.0:
            inner_pixels = [image_edge_line_bgr(work_bgr, side, index) for index in range(inner_start, inner_end)]
            strips[side] = (inner_start, tuple(int(value) for value in np.median(np.concatenate(inner_pixels), axis=0)))
    return strips


def image_edge_line_bgr(work_bgr: np.ndarray, side: str, depth: int) -> np.ndarray:
    """이미지 끝(side)에서 depth번째 안쪽 줄의 픽셀들 (BGR, N×3)."""
    # CASE: 위쪽 끝 → 위에서 depth번째 가로줄
    if side == "top":
        return work_bgr[depth]
    # CASE: 아래쪽 끝 → 아래에서 depth번째 가로줄
    if side == "bottom":
        return work_bgr[work_bgr.shape[0] - 1 - depth]
    # CASE: 왼쪽 끝 → 왼쪽에서 depth번째 세로줄
    if side == "left":
        return work_bgr[:, depth]
    # CASE: 오른쪽 끝 → 오른쪽에서 depth번째 세로줄
    return work_bgr[:, work_bgr.shape[1] - 1 - depth]


def hide_scanner_strips(work_bgr: np.ndarray, px_per_mm: float) -> np.ndarray:
    """이미지 끝의 스캐너 띠(유리 바깥이 찍힌 검은 띠)를 바로 안쪽 덮개 색으로 덮은 이미지를 돌려준다.

    띠를 그대로 두면 여백 색을 띠 색으로 잘못 알거나, 띠를 문서 옆의 다른 종이로 오인한다.
    띠가 없으면 원래 이미지를 그대로 돌려준다.
    """
    strips = find_scanner_strips(work_bgr, px_per_mm)
    # CASE: 띠가 없음
    if not strips:
        return work_bgr
    cleaned = work_bgr.copy()
    for side, (width, cover_bgr) in strips.items():
        # CASE: 위쪽 끝의 띠 → 위에서부터 width줄
        if side == "top":
            cleaned[:width] = cover_bgr
        # CASE: 아래쪽 끝의 띠
        elif side == "bottom":
            cleaned[-width:] = cover_bgr
        # CASE: 왼쪽 끝의 띠
        elif side == "left":
            cleaned[:, :width] = cover_bgr
        # CASE: 오른쪽 끝의 띠
        else:
            cleaned[:, -width:] = cover_bgr
    return cleaned


def detection_from_shadow_anchor(
    anchor: ShadowAnchor,
    work_lab: np.ndarray,
    background: BackgroundModel,
    correction: np.ndarray | None,
    px_per_mm: float,
) -> PaperDetection | None:
    """그림자를 기준으로 찾은 네 변으로 문서 찾기 결과를 만든다. 네 변으로 모양을 만들 수 없으면 None."""
    quad = build_quad(anchor.lines)
    # CASE: 네 변으로 종이 모양을 만들 수 없음
    if quad is None:
        return None
    shape = work_lab.shape[:2]
    paper_mask = polygon_to_mask(quad, shape)
    erode_size = max(3, int(round(5 * px_per_mm)) | 1)
    inner = cv2.erode(paper_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size)))
    paper_lab, paper_color_from_edge = estimate_paper_lab(work_lab, inner if inner.any() else paper_mask, paper_mask, px_per_mm)
    corner_of = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
    sides = {}
    for side, line in anchor.lines.items():
        first, second = corner_of[side]
        length_mm = float(np.linalg.norm(quad[first] - quad[second])) / px_per_mm
        is_shadow = side == anchor.shadow_side
        sides[side] = SideLine(
            side=side,
            line=line,
            angle_deg=side_angle_deg(line.direction, side),
            inlier_ratio=1.0,
            span_mm=length_mm,
            length_mm=length_mm,
            valid=True,
            refined=True,
            has_shadow=is_shadow,
            shadow_width_mm=anchor.shadow_width_mm if is_shadow else 0.0,
            transition_width_mm=anchor.shadow_width_mm if is_shadow else 0.0,
        )
    # 그림자 띠 (종이 바깥 부분): 그림자 아래 글자를 찾고, 남긴 그림자를 여백으로 세지 않는 데 쓴다
    band_size = max(3, int(round(1.0 * px_per_mm)) | 1)
    shadow_band = cv2.dilate(anchor.shadow_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (band_size, band_size)))
    shadow_band = cv2.bitwise_and(shadow_band, cv2.bitwise_not(paper_mask))
    return PaperDetection(
        paper_mask=paper_mask,
        component_mask=cv2.bitwise_or(paper_mask, shadow_band),
        sides=sides,
        quad=quad,
        coarse_angle_deg=anchor.angle_deg,
        paper_lab=paper_lab,
        background=background,
        edge_band_masks={anchor.shadow_side: shadow_band},
        transition_band_masks={anchor.shadow_side: shadow_band},
        shape_reliable=True,
        lab_correction=correction,
        shadow_anchored=True,
        paper_color_from_edge=paper_color_from_edge,
    )


def edge_band_sides(region: np.ndarray, px_per_mm: float) -> dict:
    """종이 끝 안쪽 띠(끝에서 2~12mm)를 변 4개(종이를 감싸는 기울어진 직사각형 기준 위·아래·왼쪽·오른쪽)로 나눈 픽셀 위치를 돌려준다.

    돌려주는 값: 변 이름 → (행 번호 배열, 열 번호 배열). 띠가 거의 없는 변은 빠진다.
    """
    near_size = max(3, int(round(2 * PAPER_EDGE_BAND_NEAR_MM * px_per_mm)) | 1)
    far_size = max(near_size + 2, int(round(2 * PAPER_EDGE_BAND_FAR_MM * px_per_mm)) | 1)
    near = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_size, near_size)))
    far = cv2.erode(region, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (far_size, far_size)))
    rows, columns = np.nonzero((near > 0) & (far == 0))
    # CASE: 문서가 작아 띠가 거의 없음
    if len(rows) < PAPER_EDGE_SIDE_MIN_PIXELS:
        return {}
    region_points = np.argwhere(region > 0)[:, ::-1].astype(np.float32)
    (center_x, center_y), (rect_w, rect_h), angle = cv2.minAreaRect(region_points)
    radians = np.deg2rad(angle)
    dx, dy = columns - center_x, rows - center_y
    # 직사각형 축 방향 좌표 (u: 가로축, v: 세로축)를 반 폭·반 높이로 나눠, 어느 변에 더 가까운지 본다
    u = (dx * np.cos(radians) + dy * np.sin(radians)) / max(rect_w / 2, 1.0)
    v = (-dx * np.sin(radians) + dy * np.cos(radians)) / max(rect_h / 2, 1.0)
    groups = {
        "u_low": (np.abs(u) >= np.abs(v)) & (u < 0),
        "u_high": (np.abs(u) >= np.abs(v)) & (u >= 0),
        "v_low": (np.abs(u) < np.abs(v)) & (v < 0),
        "v_high": (np.abs(u) < np.abs(v)) & (v >= 0),
    }
    return {name: (rows[chosen], columns[chosen]) for name, chosen in groups.items() if chosen.sum() >= PAPER_EDGE_SIDE_MIN_PIXELS}


def estimate_paper_lab(work_lab: np.ndarray, inner: np.ndarray, region: np.ndarray, px_per_mm: float) -> tuple:
    """종이 색(Lab)을 잰다.

    보통은 종이 안쪽 전체(inner)의 중앙값을 쓴다. 그림·표 등이 종이 대부분을 차지하면 그 중앙값이 내용 색이 되므로,
    종이 끝 안쪽 띠(region 끝에서 2~12mm)를 변마다 나눠 색을 재고, 가장 많은 변이 같은 색(ΔE 10 이내)으로 보이는 쪽을 고른다.
    같은 색 변 수가 같으면 띠 안 색이 더 고른(빈 종이에 가까운) 쪽을 고른다. 이렇게 고른 띠 색이 안쪽 중앙값과 ΔE 10 넘게
    다를 때만 띠 색을 쓴다 (보통 문서에서는 이전과 똑같이 안쪽 중앙값).
    돌려주는 값: (종이 색 Lab, 띠 색을 썼는지)
    """
    interior_lab = np.median(work_lab[inner > 0], axis=0)
    return paper_lab_from_bands(work_lab, interior_lab, edge_band_sides(region, px_per_mm))


def paper_lab_from_bands(work_lab: np.ndarray, interior_lab: np.ndarray, sides: dict) -> tuple:
    """종이 안쪽 중앙값(interior_lab)과 종이 끝 안쪽 띠(변 이름 → (행 번호, 열 번호))로 종이 색을 고른다 (estimate_paper_lab 참고).

    돌려주는 값: (종이 색 Lab, 띠 색을 썼는지)
    """
    # CASE: 띠를 잴 수 있는 변이 없음 (작은 문서) → 안쪽 중앙값
    if not sides:
        return interior_lab, False
    side_labs = {}
    side_spreads = {}
    for name, (rows, columns) in sides.items():
        values = work_lab[rows, columns]
        side_labs[name] = np.median(values, axis=0)
        side_spreads[name] = float(np.median(np.linalg.norm(values - side_labs[name], axis=1)))
    best_members = None
    best_key = None
    for name in side_labs:
        members = [other for other in side_labs if np.linalg.norm(side_labs[other] - side_labs[name]) <= PAPER_COLOR_SAME_DELTA_E]
        # 같은 색으로 보이는 변이 많을수록, 같으면 띠 안 색이 고를수록(빈 종이) 좋다
        key = (len(members), -float(np.mean([side_spreads[member] for member in members])))
        # CASE: 지금까지 본 것보다 나은 묶음 → 이것으로 바꾼다
        if best_key is None or key > best_key:
            best_members, best_key = members, key
    rows = np.concatenate([sides[member][0] for member in best_members])
    columns = np.concatenate([sides[member][1] for member in best_members])
    edge_lab = np.median(work_lab[rows, columns], axis=0)
    # CASE: 띠 색과 안쪽 중앙값이 같은 색 → 보통 문서이므로 이전과 같이 안쪽 중앙값
    if np.linalg.norm(edge_lab - interior_lab) <= PAPER_COLOR_SAME_DELTA_E:
        return interior_lab, False
    # CASE: 크게 다름 (그림·표 등이 종이 대부분을 차지) → 종이 끝 안쪽 띠의 색
    return edge_lab, True


def run_first_search(work_bgr: np.ndarray, px_per_mm: float, shadow_min_width_mm: float, shadow_anchor_below_score: float = 0.0) -> PaperDetection:
    """작업 이미지에서 종이를 찾는다.

    shadow_anchor_below_score: 종이·여백 색 차이 점수가 이보다 작으면(색으로는 종이를 가려내기 어려움) 한 변 그림자(경계선)를
    기준으로도 찾아 보고, 네 변을 확실히 찾았으면 그 결과를 쓴다 (흰 덮개 위 흰 종이). 0이면 하지 않는다.
    """
    rng = np.random.default_rng(12345)
    # 이미지 끝의 스캐너 띠는 덮개 색으로 덮고 찾는다
    work_bgr = hide_scanner_strips(work_bgr, px_per_mm)
    smooth_bgr = cv2.GaussianBlur(work_bgr, (0, 0), 1.0)
    work_lab = to_lab(smooth_bgr)
    background = estimate_background(work_bgr, work_lab, px_per_mm)
    correction = lighting_correction(work_lab, background.mean_lab, px_per_mm)
    original_lab, original_background = work_lab, background
    # CASE: 조명이 고르지 않음 → 덮개 색 변화를 이미지 전체에서 빼 평평하게 한 뒤 여백 색부터 다시 알아낸다
    # (한쪽이 어두워진 덮개가 종이 색과 비슷해져 종이로 잡히는 것을 막는다)
    if correction is not None:
        work_lab = work_lab - correction
        background = estimate_background(work_bgr, work_lab, px_per_mm)
    component, background_distance_map, other_blobs = segment_paper(work_lab, background, px_per_mm)
    # CASE: 고쳐서 찾은 종이가 그 밝기 변화를 따라가지 않음 → 조명이 아니라 덮개만 어두워진 것이므로 고치지 않고 다시 찾는다
    if correction is not None and not paper_follows_lighting(original_lab, correction, component, original_background.mean_lab[0], px_per_mm):
        correction = None
        work_lab, background = original_lab, original_background
        component, background_distance_map, other_blobs = segment_paper(work_lab, background, px_per_mm)

    erode_size = max(3, int(round(5 * px_per_mm)) | 1)
    inner = cv2.erode(component, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size)))
    # CASE: 문서가 너무 작아 안쪽이 남지 않음 → 덩어리 전체로 종이 색을 잰다
    if inner.sum() == 0:
        inner = component
    paper_lab, paper_color_from_edge = estimate_paper_lab(work_lab, inner, component, px_per_mm)

    sides, coarse_angle, border_ratio = fit_sides(component, px_per_mm, rng)
    paper_center = np.argwhere(component > 0)[:, ::-1].mean(axis=0)
    for side, side_line in sides.items():
        sides[side] = refine_side(side_line, work_lab, background, paper_lab, paper_center, px_per_mm, shadow_min_width_mm, rng)

    # 종이 모양 만들기: 기울기 기준으로 쓸 수 있는 변은 그 직선을, 아니면 덩어리의 가장 바깥선을 쓴다
    lines = {}
    for side in SIDES:
        side_line = sides.get(side)
        # CASE 1: 곧은 변을 찾음
        if side_line is not None and side_line.valid:
            lines[side] = side_line.line
        # CASE 2: 변을 못 찾았거나 찢어짐 → 덩어리 가장 바깥선 (찢어진 모양은 덩어리 마스크가 결정)
        else:
            lines[side] = extreme_line(component, side, coarse_angle)
    quad = build_quad(lines)
    shape_reliable = is_reasonable_quad(quad, component, px_per_mm)
    # CASE: 네 변으로 만든 모양이 비정상 (변을 잘못 찾음) → 덩어리를 감싸는 최소 사각형으로 대신하고 검수 대상으로 표시
    if not shape_reliable:
        quad = min_area_quad(component)
    quad_mask = polygon_to_mask(quad, component.shape)
    missing_candidates = cv2.bitwise_and(quad_mask, cv2.bitwise_not(component))
    # CASE 1: 색 차이가 작음 (미농지 등) → 종이 쪽 점수로 찢어진 곳을 가린다 (여백 수준: 종이 기준 점수의 절반 미만)
    if background.low_contrast:
        score_map = paper_side_score(work_lab, background)
        missing = remove_false_tears(missing_candidates, background_distance_map, px_per_mm, score_map, 0.5 * background.low_contrast_threshold())
    # CASE 2: 보통
    else:
        missing = remove_false_tears(missing_candidates, background_distance_map, px_per_mm)
    paper_mask = cv2.bitwise_and(quad_mask, cv2.bitwise_not(missing))

    # 가장자리 띠 마스크: 종이 모양 바로 바깥의 좁은 띠 중 여백이 아닌 곳.
    # 종이 위까지 걸친 그림자(검정 바탕에서는 그림자로 판정되지 않을 수 있음) 아래의 글자를 찾을 때 쓴다.
    edge_band_masks = {}
    quad_area_mask = polygon_to_mask(quad, component.shape)
    for side, line in lines.items():
        side_line = sides.get(side)
        has_shadow = side_line is not None and side_line.has_shadow
        band_width_mm = side_line.shadow_width_mm + 0.5 if has_shadow else 3.0
        band_lines = dict(lines)
        band_lines[side] = line.offset(-band_width_mm * px_per_mm, toward=paper_center)
        band_quad = build_quad(band_lines)
        # CASE: 띠 모양을 만들 수 있을 때만
        if band_quad is not None:
            band = polygon_to_mask(band_quad, component.shape)
            band = cv2.bitwise_and(band, cv2.bitwise_not(quad_area_mask))
            band = cv2.bitwise_and(band, component)
            # 다른 변을 따라 생기는 1픽셀 폭 찌꺼기를 지운다
            edge_band_masks[side] = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # 여백 색이 끝나는 곳까지의 띠: 종이와 여백 색이 비슷하면 위 띠(덩어리 안쪽만)가 옅은 그림자를 놓치므로 따로 만든다
    transition_band_masks = {}
    for side, line in lines.items():
        side_line = sides.get(side)
        # CASE: 정밀하게 다시 찾은 변이 아니거나 폭이 없음 → 띠 없음
        if side_line is None or side_line.transition_width_mm <= 0:
            continue
        band_lines = dict(lines)
        band_lines[side] = line.offset(-side_line.transition_width_mm * px_per_mm, toward=paper_center)
        band_quad = build_quad(band_lines)
        # CASE: 띠 모양을 만들 수 있을 때만
        if band_quad is not None:
            band = polygon_to_mask(band_quad, component.shape)
            band = cv2.bitwise_and(band, cv2.bitwise_not(quad_area_mask))
            # 실제 종이 바로 옆만 남긴다 (찢어진 모서리 옆은 종이가 없으니 띠도 없다)
            reach = int(np.ceil(side_line.transition_width_mm * px_per_mm)) + 1
            near_paper = cv2.dilate(paper_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1)))
            transition_band_masks[side] = cv2.bitwise_and(band, near_paper)

    overlap, overlap_detail = detect_overlap(component, sides, lines, work_lab, background, paper_lab, px_per_mm)
    overlap_kind = "protrusion" if overlap else ""
    # CASE: 바깥으로 튀어나온 영역이 없으면, 색이 비슷해 한 덩어리로 붙은 종이의 가장자리를 확인
    if not overlap:
        overlap, overlap_detail = detect_foreign_edges(component, sides, px_per_mm)
        overlap_kind = "foreign_edge" if overlap else ""
    # CASE: 그래도 없으면, 곧은 변이 끝난 뒤에도 덩어리가 이어지는지 확인
    if not overlap:
        overlap, overlap_detail = detect_side_continuation(component, sides, px_per_mm)
        overlap_kind = "continuation" if overlap else ""
    # CASE: 그래도 없으면 떨어져 보이는 종이 조각도 확인
    if not overlap:
        overlap, overlap_detail = detect_separate_paper(other_blobs, px_per_mm)
        overlap_kind = "separate" if overlap else ""
    # CASE: 그래도 없으면 문서 밖에 글자가 보이는지 확인 (여백과 색이 비슷한 종이)
    if not overlap:
        overlap, overlap_detail = detect_outside_text(work_bgr, quad, sides, px_per_mm)
        overlap_kind = "outside_text" if overlap else ""
    detection = PaperDetection(
        paper_mask=paper_mask,
        component_mask=component,
        sides=sides,
        quad=quad,
        coarse_angle_deg=coarse_angle,
        paper_lab=paper_lab,
        background=background,
        overlap_suspected=overlap,
        overlap_detail=overlap_detail,
        overlap_kind=overlap_kind,
        other_blobs_mask=other_blobs,
        border_touch_ratio=border_ratio,
        edge_band_masks=edge_band_masks,
        transition_band_masks=transition_band_masks,
        shape_reliable=shape_reliable,
        lab_correction=correction,
        paper_color_from_edge=paper_color_from_edge,
    )
    # CASE: 종이·여백 색이 거의 같음 → 한 변 그림자(경계선)를 기준으로 찾아 보고, 확실히 찾았으면 그 결과를 쓴다
    if background.paper_score < shadow_anchor_below_score:
        notes = {}
        anchor = find_paper_by_shadow(work_lab, px_per_mm, notes)
        anchored = None if anchor is None else detection_from_shadow_anchor(anchor, work_lab, background, correction, px_per_mm)
        # CASE: 그림자 기준으로 네 변을 찾음 → 그 결과를 쓴다
        if anchored is not None:
            return anchored
        detection.shadow_anchor_note = notes.get("reason", "네 변으로 종이 모양을 만들 수 없음")
    return detection
