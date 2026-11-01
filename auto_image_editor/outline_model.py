"""문서 외곽 모형 맞추기 (2026-11-01 1단계 시험용. 아직 프로그램 처리 흐름에는 쓰지 않는다).

지금의 문서 찾기(paper_detector)는 색으로 종이 영역을 먼저 가려낸 뒤 그 테두리에서 변을 찾는다. 색으로 가려내기가 틀리면
(종이와 덮개 색이 비슷함, 종이 대부분을 그림이 차지함, 조명이 고르지 않음) 뒤가 모두 틀린다. 이 모듈은 색으로 먼저 가려내지 않고
"문서는 곧은 변 네 개로 둘러싸인 사각형"이라는 모형을 이미지 전체의 증거로 직접 맞춘다.

1. 기울기 후보: 이미지를 여러 각도로 돌려 가로·세로 방향의 '계단'(밝기·색이 한쪽으로 바뀌는 곳)이 가장 또렷한 각도를 찾는다.
2. 변 후보: 그 각도로 돌린 좌표에서 줄(행)·칸(열)마다 계단 크기를 변 방향으로 길게 더한다. 길게 더하면 한 점에서는
   안 보이는 약한 경계(흰 종이 + 흰 덮개)도 잡음보다 커진다. 변을 8mm 토막으로 나눠 토막마다의 계단도 남긴다.
3. 변 후보 거르기: 바깥 가까이에 글자·그림이 없어야 한다 (내용은 모두 문서 안).
4. 변 하나 검사: 경계가 보이는 토막 비율(지지율), 바깥이 (그림자를 지나) 덮개 색인지, 안쪽이 (그림자를 지나) 종이 색인지 본다.
   조건을 모두 통과한 사각형 중 가장 큰 것을 고른다 (문서 안의 그림·표·글자 덩어리는 항상 종이 안쪽에 있으므로 더 작다).
5. 고른 변을 토막마다 정밀하게 다시 찾아 직선으로 맞춘다 (사다리꼴처럼 변마다 기울기가 다를 수 있음).
   변 안쪽에 그림자가 걸쳐 있으면 그림자가 끝나는 곳까지 들어간 선을 자를 선으로 쓴다.

좌표: '바로 세운 좌표'는 작업 이미지를 -기울기만큼 돌린 캔버스(crop_planner.make_rotated_frame)의 좌표이고,
픽셀 중심이 정수 좌표다 (OpenCV와 같음).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cv2
import numpy as np

from .crop_planner import make_rotated_frame
from .geometry import Line, invert_affine, transform_points
from .paper_detector import background_distance, estimate_background, hide_scanner_strips, lighting_correction, to_lab

SIDE_NAMES = ("top", "bottom", "left", "right")

# 계단 크기를 잴 때 경계 양쪽에서 평균 내는 폭 (mm). 종이 끝은 날카롭고(1~2픽셀) 종이 결은 완만하므로 좁게 잰다
STEP_HALF_WIDTH_MM = 0.4
# 변을 나누는 토막 길이 (mm). 토막마다 경계가 보이는지 세어 지지율을 낸다
SEGMENT_MM = 8.0
# 기울기 찾기 단계: (축소 해상도 1픽셀 = mm, 앞 단계 각도 둘레 찾는 범위 ± 도 (None = 전체), 간격 도)
ANGLE_SEARCH_STAGES = ((1.5, None, 2.0), (1.0, 1.6, 0.4), (0.5, 0.3, 0.1))
# 토막 하나에서 '경계가 보인다'고 치는 계단 크기 (잡음의 몇 배)
SEGMENT_EDGE_Z = 2.5
# 변 후보로 남길 최소 세기 (변 전체를 더한 계단이 잡음의 몇 배인지)
CANDIDATE_MIN_Z = 5.0
# 변 후보 봉우리끼리 최소 간격 (mm)
CANDIDATE_GAP_MM = 1.2
# 방향마다 남기는 변 후보 수
CANDIDATES_PER_SIDE = 12
# 잉크(글자) 찾기: 주변보다 이만큼 어두우면 잉크 (회색 0~255), 이보다 작은 점은 먼지로 본다 (mm²)
INK_THRESHOLD = 18
INK_MIN_AREA_MM2 = 0.3
# 길고 가는 잉크 덩어리(그림자 띠·긴 선)는 '바깥 글자' 검사에서 뺀다: 긴 쪽이 이보다 길고 (mm) 가는 쪽이 이보다 가늘거나 (mm)
# 덩어리가 감싸는 사각형의 이 비율보다 적게 차 있으면 (ㄱ자 그림자) 선으로 본다
LINE_STRUCTURE_MIN_LENGTH_MM = 20.0
LINE_STRUCTURE_MAX_WIDTH_MM = 3.0
LINE_STRUCTURE_MAX_FILL = 0.15
# 바깥 글자 검사: 변 바깥 이 거리(mm)까지에서, 잉크가 이 넓이(mm²)보다 많은 토막이 이 비율을 넘으면 변이 아니다
OUTSIDE_INK_REACH_MM = 20.0
OUTSIDE_INK_SEGMENT_MM2 = 1.0
OUTSIDE_INK_MAX_SEGMENT_RATIO = 0.3
# 바깥 검사: 변에서 이 범위(mm) 안에서 덮개 색이 시작되어야 한다 (그 사이는 그림자). 덮개 색 판정 창 폭 (mm)
OUTSIDE_COVER_START_MM = (1.0, 8.0)
COVER_WINDOW_MM = 2.0
# 덮개 색으로 보는 기준 (덮개 색에서의 마할라노비스 거리 중앙값)
COVER_MAX_DISTANCE = 3.0
# 덮개 색 모형에서 조금 벗어나도 (조명·얼룩), 안쪽 종이까지 거리의 이 비율 안이면 덮개로 본다
COVER_RELATIVE_DISTANCE = 0.5
# 그림자로 보는 띠는 덮개(바깥)나 종이(안쪽)보다 이만큼 어두워야 한다 (L)
SHADOW_DARKER_L = 1.5
# 그림자가 끝났다고 보려면 이 길이(mm) 동안 종이보다 어둡지 않아야 한다
SHADOW_SETTLE_MM = 0.5
# 안쪽 검사: 변에서 이 범위(mm) 안에서 종이 색이 시작되어야 한다 (그 사이는 바깥 그림자 + 종이 위 그림자). 깊은 안쪽 띠 (mm)
INSIDE_PAPER_START_MM = (0.6, 8.0)
INSIDE_DEEP_RING_MM = (5.0, 15.0)
# 종이 색으로 보는 기준 (깊은 안쪽 색과의 차이 ΔE)
INSIDE_NEAR_MAX_DELTA_E = 6.0
# 종이 바로 안쪽이 덮개 색과 구별되지 않는 변(흰 종이 + 흰 덮개)은 지지율이 이만큼은 되어야 변으로 인정한다
INVISIBLE_PAPER_MIN_SUPPORT = 0.7
# 변 하나로 인정하는 최소 지지율 (경계가 보이는 토막 비율), 지지율을 낼 최소 토막 수
SIDE_MIN_SUPPORT = 0.5
SIDE_MIN_SEGMENTS = 3
# 이미지 끝에 걸린 변: 이미지 끝 바로 안쪽 띠(mm)가 종이 색인 토막이 이 비율 이상이면 종이가 이미지 밖으로 이어진다고 본다
IMAGE_EDGE_STRIP_MM = (0.5, 2.5)
IMAGE_EDGE_MIN_TOUCH = 0.6
# 한 줄씩 볼 때는 이미지 끝 바로 안쪽 이 폭(mm)만 본다 (종이 끝과 이미지 끝 사이에 좁은 덮개 틈이 있는 줄을 빼려고)
IMAGE_EDGE_PIXEL_STRIP_MM = 0.7
# 이미지 끝 변 후보 표시 (위치 대신 씀)
IMAGE_EDGE = -1
# 확실하다고 보는 지지율
CONFIDENT_SUPPORT = 0.7
# 문서 최소 크기 (mm)
MIN_DOCUMENT_MM = 40.0
# 정밀하게 다시 찾을 때 변 위치 둘레에서 찾는 범위 (mm), 직선 맞추기 허용 오차 (mm)
REFINE_SEARCH_MM = 1.5
REFINE_TOLERANCE_MM = 0.6


@dataclass
class SideCheck:
    """변 후보 하나를 사각형의 한 변으로 검사한 결과."""

    support: float  # 경계가 보이는 토막 비율 (0~1)
    strength: float  # 토막 계단을 모두 더한 세기
    outside_gap_mm: float | None  # 변에서 덮개 색이 시작되는 곳까지 (바깥 그림자 폭 포함). 바깥이 이미지 밖이면 None
    inner_shadow_mm: float  # 변 안쪽에 걸친 그림자 폭 (자를 선은 변에서 이만큼 안쪽)
    paper_visible: bool  # 변 바로 안쪽 종이가 덮개 색과 구별되는지
    # 변 안쪽 그림자와 종이 사이에 또렷한 계단이 있으면 그 계단 방향 (정밀하게 다시 찾을 때 씀). 없으면 None
    paper_edge_direction: np.ndarray | None = None
    image_edge: bool = False  # 변 전체가 이미지 밖으로 나가 이미지 끝을 변으로 쓴 경우
    paper_lab: np.ndarray | None = None  # 변 안쪽 종이 색 (경계 변: 깊은 안쪽, 이미지 끝 변: 이미지 끝 바로 안쪽 띠)


@dataclass
class SideFit:
    """찾은 변 하나."""

    name: str
    kind: str  # edge(곧은 경계를 찾음) / image_edge(문서가 이미지 끝에 걸림)
    line: Line | None  # 작업 이미지 좌표의 자를 선 (변 안쪽 그림자를 뺀 선)
    support: float = 0.0
    outside_gap_mm: float | None = None
    inner_shadow_mm: float = 0.0
    paper_visible: bool = True


@dataclass
class OutlineFit:
    """외곽 모형 맞추기 결과."""

    angle_deg: float  # 문서 기울기 (crop_planner와 같은 부호)
    quad: np.ndarray | None  # 작업 좌표 꼭짓점 (위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)
    sides: dict = field(default_factory=dict)  # 변 이름 → SideFit
    confident: bool = False  # 네 변을 모두 확실히 찾았는지
    reasons: list = field(default_factory=list)  # 확실하지 않은 이유
    candidate_count: int = 0  # 조건을 통과한 사각형 후보 수


@dataclass
class Evidence:
    """한 번만 계산하는 증거 지도 (작업 이미지 좌표)."""

    lab: np.ndarray  # 조명을 평평하게 고친 Lab (float32)
    cover_distance: np.ndarray  # 덮개 색에서의 마할라노비스 거리
    ink: np.ndarray  # 잉크(글자·그림 결) 표시 (uint8 0/255). 길고 가는 선 구조는 뺐다
    px_per_mm: float


@dataclass
class AxisProfile:
    """바로 세운 좌표의 한 방향(행 또는 열) 단면. 위치 = 행(위·아래 변) 또는 열(왼쪽·오른쪽 변)."""

    step_z: np.ndarray  # (위치, 토막, 채널) 토막마다 계단 크기 / 채널 잡음
    valid: np.ndarray  # (위치, 토막) 계단을 잴 수 있는 칸인지
    total_z: np.ndarray  # (위치, 채널) 토막을 모두 더한 계단 (잡음 1 단위로 맞춤)
    segment_px: int
    means: np.ndarray | None = None  # (위치, 토막, 3) 칸 평균 Lab
    full: np.ndarray | None = None  # (위치, 토막) 칸이 이미지 안에 거의 다 있는지
    distance: np.ndarray | None = None  # (위치, 토막) 칸 평균 덮개 거리
    ink: np.ndarray | None = None  # (위치, 토막) 칸의 잉크 픽셀 수
    first_valid: np.ndarray | None = None  # (토막,) 토막마다 칸이 이미지 안에 다 들어오기 시작하는 위치 (없으면 큰 값)
    last_valid: np.ndarray | None = None  # (토막,) 토막마다 그런 칸이 끝나는 위치 (없으면 -1)
    line_first: np.ndarray | None = None  # (길이,) 변 방향 한 줄(열 또는 행)마다 이미지가 시작되는 위치 (없으면 큰 값)
    line_last: np.ndarray | None = None  # (길이,) 한 줄마다 이미지가 끝나는 위치 (없으면 -1)
    pixel_distance: np.ndarray | None = None  # (위치, 길이) 픽셀마다 덮개 거리 (방향에 맞게 뒤집은 것)


def prepare_evidence(work_bgr: np.ndarray, px_per_mm: float) -> Evidence:
    """덮개 색 모형, 조명을 고친 Lab, 잉크 표시를 만든다."""
    cleaned = hide_scanner_strips(work_bgr, px_per_mm)
    lab = to_lab(cv2.GaussianBlur(cleaned, (0, 0), 0.7))
    background = estimate_background(cleaned, lab, px_per_mm)
    correction = lighting_correction(lab, background.mean_lab, px_per_mm)
    # CASE: 조명이 고르지 않음 → 덮개 색 변화를 빼서 평평하게 한 뒤 덮개 색을 다시 잰다
    if correction is not None:
        lab = (lab - correction).astype(np.float32)
        background = estimate_background(cleaned, lab, px_per_mm)
    cover_distance = background_distance(lab, background).astype(np.float32)
    ink = find_ink(cleaned, px_per_mm)
    return Evidence(lab=lab.astype(np.float32), cover_distance=cover_distance, ink=ink, px_per_mm=px_per_mm)


def find_ink(work_bgr: np.ndarray, px_per_mm: float) -> np.ndarray:
    """주변보다 어두운 작은 무늬(글자·도장·그림 결)를 찾는다. 먼지 같은 작은 점과 길고 가는 선(그림자 띠·긴 선)은 뺀다."""
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    kernel_size = max(5, int(round(2.5 * px_per_mm)) | 1)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
    ink = (blackhat > INK_THRESHOLD).astype(np.uint8) * 255
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    remove = np.zeros(count, dtype=bool)
    min_area = max(2, int(round(INK_MIN_AREA_MM2 * px_per_mm * px_per_mm)))
    remove[1:] = stats[1:, cv2.CC_STAT_AREA] < min_area
    long_px = LINE_STRUCTURE_MIN_LENGTH_MM * px_per_mm
    for index in range(1, count):
        # CASE: 감싸는 상자가 짧음 → 선 구조일 수 없음 (빠르게 건너뜀)
        if max(stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]) < long_px:
            continue
        x, y, width, height = stats[index, :4]
        points = np.column_stack(np.nonzero(labels[y:y + height, x:x + width] == index))[:, ::-1].astype(np.float32)
        (_, _), (side_a, side_b), _ = cv2.minAreaRect(points)
        long_side, short_side = max(side_a, side_b), max(min(side_a, side_b), 1.0)
        fill = stats[index, cv2.CC_STAT_AREA] / (long_side * short_side)
        # CASE: 길고 가늘거나, 길고 속이 빈(ㄱ자 등) 덩어리 → 글자가 아니라 선 구조
        if long_side >= long_px and (short_side <= LINE_STRUCTURE_MAX_WIDTH_MM * px_per_mm or fill <= LINE_STRUCTURE_MAX_FILL):
            remove[index] = True
    ink[remove[labels]] = 0
    return ink


def rotate_to_frame(image: np.ndarray, angle_deg: float, nearest: bool = False) -> tuple:
    """이미지를 바로 세운 좌표로 돌린다. 돌려주는 값: (돌린 이미지, 유효 표시, 좌표계)"""
    frame = make_rotated_frame(image.shape, angle_deg)
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    rotated = cv2.warpAffine(image, frame.matrix, frame.size, flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = cv2.warpAffine(np.full(image.shape[:2], 255, dtype=np.uint8), frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
    # 돌린 캔버스 가장자리(보간으로 섞인 곳)는 빼고 잰다
    valid = cv2.erode(valid, np.ones((3, 3), np.uint8)) > 0
    return rotated, valid, frame


def segment_means(values: np.ndarray, weights: np.ndarray, segment_px: int) -> tuple:
    """(위치, 길이[, 채널]) 값을 길이 방향으로 토막 내어 칸마다 유효 픽셀 평균과 유효 픽셀 수를 낸다 (마지막 토막은 짧을 수 있음)."""
    width = weights.shape[1]
    starts = np.arange(0, width, segment_px)
    weights = weights.astype(np.float32)
    counts = np.add.reduceat(weights, starts, axis=1)
    # CASE: 채널이 있는 값 (Lab)
    if values.ndim == 3:
        sums = np.add.reduceat(values.astype(np.float32) * weights[..., None], starts, axis=1)
        return sums / np.maximum(counts, 1)[..., None], counts
    # CASE: 채널이 없는 값 (덮개 거리·잉크)
    sums = np.add.reduceat(values.astype(np.float32) * weights, starts, axis=1)
    return sums / np.maximum(counts, 1), counts


def axis_profile(rotated_lab: np.ndarray, valid: np.ndarray, px_per_mm: float, along_rows: bool,
                 distance: np.ndarray | None = None, ink: np.ndarray | None = None) -> AxisProfile:
    """바로 세운 좌표에서 한 방향의 계단 단면을 만든다.

    along_rows=True면 가로 경계(위·아래 변)용: 행마다, 열을 토막으로 나눠 위아래 계단을 잰다.
    False면 세로 경계(왼쪽·오른쪽 변)용으로 이미지를 뒤집어(전치) 같은 계산을 한다.
    distance·ink를 주면 칸마다 덮개 거리 평균과 잉크 픽셀 수도 남긴다 (변 검사용).
    """

    def oriented(image):
        """방향에 맞게 뒤집는다 (열 방향이면 전치)."""
        # CASE: 행 방향 → 그대로
        if along_rows:
            return image
        # CASE: 열 방향 → 전치 (채널은 그대로)
        return np.swapaxes(image, 0, 1)

    lab = oriented(rotated_lab)
    mask = oriented(valid)
    height, width = mask.shape
    segment_px = max(4, int(round(SEGMENT_MM * px_per_mm)))
    means, counts = segment_means(lab, mask, segment_px)
    segments = means.shape[1]
    full = counts >= 0.8 * segment_px
    means = np.where(full[..., None], means, 0.0).astype(np.float32)

    half = max(1, int(round(STEP_HALF_WIDTH_MM * px_per_mm)))
    cumulative = np.concatenate([np.zeros((1, segments, 3), np.float32), np.cumsum(means, axis=0)], axis=0)
    full_cumulative = np.concatenate([np.zeros((1, segments)), np.cumsum(full, axis=0)], axis=0)
    rows = np.arange(height)
    start_above = np.clip(rows - half, 0, height)
    end_below = np.clip(rows + 1 + half, 0, height)
    # 경계 바로 위 half행 평균, 바로 아래 half행 평균 (경계 행 자체는 빼서 흐린 경계에 덜 흔들리게 한다)
    above = (cumulative[rows] - cumulative[start_above]) / half
    below = (cumulative[end_below] - cumulative[np.clip(rows + 1, 0, height)]) / half
    valid_above = (full_cumulative[rows] - full_cumulative[start_above]) == half
    valid_below = (full_cumulative[end_below] - full_cumulative[np.clip(rows + 1, 0, height)]) == half
    step = below - above
    step_valid = valid_above & valid_below & full
    samples = step[step_valid]
    # CASE: 잴 칸이 거의 없음 → 기본 잡음값
    if len(samples) < 100:
        noise = np.array([0.5, 0.3, 0.3], dtype=np.float32)
    # CASE: 대부분의 칸은 경계가 아니므로 중앙값 절대편차로 잡음을 잰다
    else:
        noise = 1.4826 * np.median(np.abs(samples - np.median(samples, axis=0)), axis=0)
        noise = np.maximum(noise, np.array([0.05, 0.03, 0.03], dtype=np.float32))
    step_z = np.where(step_valid[..., None], step / noise, 0.0).astype(np.float32)
    valid_count = step_valid.sum(axis=1)
    total_z = step_z.sum(axis=1) / np.sqrt(np.maximum(valid_count, 1))[:, None]
    profile = AxisProfile(step_z=step_z, valid=step_valid, total_z=total_z, segment_px=segment_px)
    # CASE: 변 검사용 값을 달라고 함
    if distance is not None:
        profile.means = means
        profile.full = full
        profile.distance = np.where(full, segment_means(oriented(distance), mask, segment_px)[0], 0.0).astype(np.float32)
        ink_sum = segment_means(oriented(ink.astype(np.float32)), mask, segment_px)
        profile.ink = (ink_sum[0] * ink_sum[1]).astype(np.float32)
        any_full = full.any(axis=0)
        profile.first_valid = np.where(any_full, np.argmax(full, axis=0), height + 1)
        profile.last_valid = np.where(any_full, height - 1 - np.argmax(full[::-1], axis=0), -1)
        any_valid = mask.any(axis=0)
        profile.line_first = np.where(any_valid, np.argmax(mask, axis=0), height + 1)
        profile.line_last = np.where(any_valid, height - 1 - np.argmax(mask[::-1], axis=0), -1)
        profile.pixel_distance = oriented(distance)
    return profile


def profile_sharpness(rotated_lab: np.ndarray, valid: np.ndarray, px_per_mm: float) -> float:
    """가로·세로 계단 단면이 얼마나 또렷한지 (기울기가 맞을수록 경계가 한 줄에 모여 커진다)."""
    total = 0.0
    for along_rows in (True, False):
        profile = axis_profile(rotated_lab, valid, px_per_mm, along_rows)
        strength = np.linalg.norm(profile.total_z, axis=1)
        total += float(np.sort(strength)[-8:].sum())
    return total


def sharpness_scores(lab: np.ndarray, px_per_mm: float, pixel_mm: float, angles: np.ndarray) -> np.ndarray:
    """이미지를 1픽셀 = pixel_mm로 줄여 각도마다 계단 단면의 또렷함을 잰다."""
    scale = 1.0 / (pixel_mm * px_per_mm)
    small = cv2.resize(lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    scores = []
    for angle in angles:
        rotated, valid, _ = rotate_to_frame(small, float(angle))
        scores.append(profile_sharpness(rotated, valid, px_per_mm * scale))
    return np.array(scores)


def search_angle(lab: np.ndarray, px_per_mm: float) -> float:
    """가로·세로 계단이 가장 또렷해지는 기울기를 찾는다 (거친 → 중간 → 세밀)."""
    angle = 0.0
    for pixel_mm, half_range, step in ANGLE_SEARCH_STAGES:
        # CASE: 첫 단계 → -45°~45° 전체 (90°마다 같은 모양이므로)
        if half_range is None:
            angles = np.arange(-45.0, 45.0, step)
        # CASE: 다음 단계 → 앞 단계 각도 둘레
        else:
            angles = angle + np.arange(-half_range, half_range + 1e-6, step)
        scores = sharpness_scores(lab, px_per_mm, pixel_mm, angles)
        angle = float(angles[int(np.argmax(scores))])
    return angle


def find_peaks(strength: np.ndarray, px_per_mm: float) -> list:
    """세기 단면에서 봉우리 위치들을 센 순서로 찾는다 (가까운 봉우리는 하나만 남김)."""
    gap = max(1, int(round(CANDIDATE_GAP_MM * px_per_mm)))
    order = np.argsort(strength)[::-1]
    taken = np.zeros(len(strength), dtype=bool)
    peaks = []
    for position in order:
        # CASE: 기준보다 약함 → 더 볼 필요 없음
        if strength[position] < CANDIDATE_MIN_Z:
            break
        # CASE: 이미 고른 봉우리 가까이 → 건너뜀
        if taken[max(0, position - gap):position + gap + 1].any():
            continue
        taken[position] = True
        peaks.append(int(position))
    return peaks


def outward_rows(position: int, low_side: bool, start_mm: float, end_mm: float, px_per_mm: float, length: int) -> np.ndarray:
    """변에서 바깥쪽으로 start~end mm 떨어진 위치들 (가까운 것부터). 단면 밖은 뺀다."""
    offsets = np.arange(int(round(start_mm * px_per_mm)), int(round(end_mm * px_per_mm)) + 1)
    rows = position - offsets if low_side else position + offsets
    return rows[(rows >= 0) & (rows < length)]


def inward_rows(position: int, low_side: bool, start_mm: float, end_mm: float, px_per_mm: float, length: int) -> np.ndarray:
    """변에서 안쪽으로 start~end mm 떨어진 위치들 (가까운 것부터). 단면 밖은 뺀다."""
    return outward_rows(position, not low_side, start_mm, end_mm, px_per_mm, length)


def row_medians(profile: AxisProfile, rows: np.ndarray, extent: slice) -> tuple:
    """위치마다 토막들(변의 길이 범위)의 중앙값 Lab·덮개 거리. 이미지 밖 칸은 뺀다. 돌려주는 값: (Lab (n,3), 거리 (n,), 유효 (n,))"""
    full = profile.full[rows, extent]
    # CASE: 모든 칸이 이미지 안 → 빠른 중앙값
    if full.all():
        lab_median = np.median(profile.means[rows, extent], axis=1)
        distance_median = np.median(profile.distance[rows, extent], axis=1)
    # CASE: 이미지 밖 칸이 있음 → 그 칸을 빼고 중앙값
    else:
        lab = np.where(full[..., None], profile.means[rows, extent], np.nan)
        distance = np.where(full, profile.distance[rows, extent], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            lab_median = np.nanmedian(lab, axis=1)
            distance_median = np.nanmedian(distance, axis=1)
    usable = full.sum(axis=1) >= max(1, min(SIDE_MIN_SEGMENTS, full.shape[1]) // 2 + 1)
    return lab_median, distance_median, usable


def window_median(values: np.ndarray, usable: np.ndarray, start: int, width: int):
    """values[start:start+width] 중 쓸 수 있는 값들의 중앙값 (절반 넘게 비면 None)."""
    chunk = values[start:start + width]
    flags = usable[start:start + width]
    # CASE: 쓸 수 있는 값이 창의 절반 이하
    if flags.sum() * 2 <= width:
        return None
    return np.median(chunk[flags], axis=0)


def segment_range(start: float, end: float, segment_px: int, segments: int) -> slice:
    """[start, end) 픽셀 범위 안에 온전히 들어가는 토막들."""
    first = int(np.ceil(start / segment_px))
    last = int(np.floor(end / segment_px))
    return slice(max(0, first), min(segments, max(first, last)))


def side_support(profile: AxisProfile, position: int, extent: slice) -> tuple:
    """변 후보의 지지율(경계가 보이는 토막 비율)과 세기를 잰다. 돌려주는 값: (지지율, 세기, 잴 수 있는 토막 수)"""
    window = profile.step_z[max(0, position - 1):position + 2, extent]  # 위치 ±1행 중 가장 센 곳
    valid = profile.valid[max(0, position - 1):position + 2, extent].any(axis=0)
    direction = profile.total_z[position]
    size = float(np.linalg.norm(direction))
    # CASE: 잴 수 있는 토막이 없거나 세기가 없음
    if not valid.any() or size == 0:
        return 0.0, 0.0, 0
    projected = (window @ (direction / size)).max(axis=0)
    seen = (projected >= SEGMENT_EDGE_Z) & valid
    strength = float(projected[valid].sum() / np.sqrt(valid.sum()))
    return float(seen.sum() / valid.sum()), strength, int(valid.sum())


def projected_steps(profile: AxisProfile, rows: np.ndarray, extent: slice, direction: np.ndarray) -> np.ndarray:
    """위치마다 변의 길이 범위 토막 계단을 한 방향으로 모아 더한 세기 (잡음 1 단위)."""
    steps = profile.step_z[rows, extent] @ direction
    counts = profile.valid[rows, extent].sum(axis=1)
    return steps.sum(axis=1) / np.sqrt(np.maximum(counts, 1))


def outside_inked(profile: AxisProfile, low_side: bool, position: int, extent: slice, start_mm: float, px_per_mm: float) -> bool:
    """변 바깥 start~start+20mm에 잉크(글자·그림)가 있는 토막이 많은지."""
    rows = outward_rows(position, low_side, start_mm, start_mm + OUTSIDE_INK_REACH_MM, px_per_mm, profile.full.shape[0])
    # CASE: 바깥에 잴 곳이 없음 (이미지 끝)
    if len(rows) == 0:
        return False
    ink_per_segment = profile.ink[rows, extent].sum(axis=0)
    inked = ink_per_segment > OUTSIDE_INK_SEGMENT_MM2 * px_per_mm * px_per_mm
    return bool(inked.mean() > OUTSIDE_INK_MAX_SEGMENT_RATIO)


def examine_side(profile: AxisProfile, low_side: bool, position: int, extent: slice, px_per_mm: float) -> SideCheck | None:
    """변 후보 하나를 검사한다. 종이 끝이 아니면 None.

    low_side=True면 위(또는 왼쪽) 변: 바깥은 위치가 작아지는 쪽.
    """
    length = profile.full.shape[0]
    support, strength, segment_count = side_support(profile, position, extent)
    # CASE: 경계가 보이는 토막이 적음 → 곧은 변이 아니다
    if segment_count < SIDE_MIN_SEGMENTS or support < SIDE_MIN_SUPPORT:
        return None
    window = max(2, int(round(COVER_WINDOW_MM * px_per_mm)))
    # 빠른 거르기: 그림자가 끝날 만한 거리(8mm) 밖에 글자가 많으면 바로 버린다 (아래에서 그림자 폭을 안 뒤 다시 정확히 검사)
    if outside_inked(profile, low_side, position, extent, OUTSIDE_COVER_START_MM[1], px_per_mm):
        return None

    # 안쪽: 변에서 0.6~8mm 안에 종이 색(깊은 안쪽 색)이 시작되어야 한다 (그 사이는 종이보다 어두운 그림자)
    inside = inward_rows(position, low_side, 0, INSIDE_DEEP_RING_MM[1], px_per_mm, length)
    inside_lab, inside_distance, inside_usable = row_medians(profile, inside, extent)
    deep_start = int(round(INSIDE_DEEP_RING_MM[0] * px_per_mm))
    deep = window_median(inside_lab, inside_usable, deep_start, len(inside) - deep_start)
    deep_distance = window_median(inside_distance, inside_usable, deep_start, len(inside) - deep_start)
    # CASE: 깊은 안쪽을 잴 수 없음
    if deep is None or deep_distance is None:
        return None
    first = int(round(INSIDE_PAPER_START_MM[0] * px_per_mm))
    last = min(int(round(INSIDE_PAPER_START_MM[1] * px_per_mm)), len(inside) - window)
    settle = max(2, int(round(SHADOW_SETTLE_MM * px_per_mm)))
    lightness = np.where(inside_usable, inside_lab[:, 0], np.nan)
    with np.errstate(invalid="ignore"):
        dark = lightness < deep[0] - SHADOW_DARKER_L
    paper_start = None
    for offset in range(first, last + 1):
        # CASE: 여기부터 한동안 종이보다 어둡지 않고, 창의 색이 종이 색 → 여기서 종이가 시작된다
        if not dark[offset:offset + settle].any():
            median = window_median(inside_lab, inside_usable, offset, window)
            if median is not None and np.linalg.norm(median - deep) <= INSIDE_NEAR_MAX_DELTA_E:
                paper_start = offset
                break
    # CASE: 안쪽 가까이에 종이 색이 없음 → 종이 끝이 아니다 (그림 테두리 등)
    if paper_start is None:
        return None
    inner_shadow_px = 0.0
    paper_edge_direction = None
    # CASE: 종이 색이 늦게 시작함 → 그 사이는 그림자. 그림자와 종이 사이 계단이 또렷하면 그 계단을 종이 시작으로 쓴다
    if paper_start > first:
        shade = window_median(inside_lab, inside_usable, first, paper_start - first)
        inner_shadow_px = float(paper_start)
        # CASE: 그림자 색을 잴 수 있음 → 그림자 → 종이 방향 계단을 찾는다
        if shade is not None:
            toward_paper = deep - shade
            size = float(np.linalg.norm(toward_paper))
            # CASE: 그림자와 종이 색이 다름 → 계단 방향으로 찾는다
            if size > 0:
                # 단면의 계단은 '위치가 커지는 쪽 - 작아지는 쪽'이므로 위·왼쪽 변은 그대로, 아래·오른쪽 변은 뒤집는다
                direction = toward_paper / size if low_side else -toward_paper / size
                rows = inside[max(0, first - 2):min(len(inside), paper_start + 3)]
                steps = projected_steps(profile, rows, extent, direction)
                best = int(np.argmax(steps))
                # CASE: 또렷한 계단 → 그 위치가 종이 시작 (정밀하게 다시 찾을 때도 이 계단을 쓴다)
                if steps[best] >= CANDIDATE_MIN_Z:
                    inner_shadow_px = float(abs(int(rows[best]) - position))
                    paper_edge_direction = direction

    # 바깥: 변에서 1~8mm 안에 덮개 색이 시작되어야 한다 (그 사이는 덮개보다 어두운 그림자).
    # 덮개 색 판정: 덮개 색 모형에 가깝거나 (거리 3 이하), 안쪽 종이보다 덮개 쪽에 훨씬 가까움 (조명·덮개 얼룩으로 모형에서 조금 벗어난 덮개)
    cover_limit = max(COVER_MAX_DISTANCE, COVER_RELATIVE_DISTANCE * float(deep_distance))
    outside = outward_rows(position, low_side, 0, OUTSIDE_COVER_START_MM[1] + COVER_WINDOW_MM, px_per_mm, length)
    outside_lab, outside_distance, outside_usable = row_medians(profile, outside, extent)
    first = int(round(OUTSIDE_COVER_START_MM[0] * px_per_mm))
    last = int(round(OUTSIDE_COVER_START_MM[1] * px_per_mm))
    cover_start = None
    for offset in range(first, min(last, len(outside)) + 1):
        median = window_median(outside_distance, outside_usable, offset, window)
        # CASE: 이 창이 덮개 색 → 여기서 덮개가 시작된다
        if median is not None and median <= cover_limit:
            cover_start = offset
            break
    usable_outside = outside_usable[first:last + 1].mean() if len(outside) > first else 0.0
    # CASE: 바깥 대부분이 이미지 밖 → 바깥 색은 잴 수 없음 (변이 이미지 끝 가까이에 있음)
    if cover_start is None and usable_outside < 0.5:
        outside_gap_mm = None
    # CASE: 바깥이 이미지 안인데 덮개 색이 나오지 않음 → 종이 끝이 아니다 (글자 줄·그림 경계·종이 위 다른 선)
    elif cover_start is None:
        return None
    else:
        outside_gap_mm = cover_start / px_per_mm
        # CASE: 덮개까지 틈이 넓음 → 그 사이는 덮개보다 어두운 그림자여야 한다
        if cover_start > first + 2:
            gap = window_median(outside_lab[:, 0], outside_usable, first, cover_start - first)
            cover = window_median(outside_lab[:, 0], outside_usable, cover_start, window)
            # CASE: 틈이 덮개보다 어둡지 않음 → 그림자가 아니다 (종이 안의 선 등)
            if gap is None or cover is None or gap > cover - SHADOW_DARKER_L:
                return None

    # 바깥 글자: 덮개가 시작된 곳부터 20mm까지 잉크가 있는 토막이 많으면 이 위치는 문서 안쪽 경계다
    # CASE: 바깥에 글자·그림이 있음 → 종이 끝이 아니다
    if outside_inked(profile, low_side, position, extent, outside_gap_mm if outside_gap_mm is not None else 0.0, px_per_mm):
        return None

    paper_distance = window_median(inside_distance, inside_usable, int(round(inner_shadow_px)) + first, window)
    paper_visible = paper_distance is not None and paper_distance > COVER_MAX_DISTANCE
    # CASE: 종이 바로 안쪽이 덮개 색과 같음 (흰 종이 + 흰 덮개, 또는 덮개 위 엉뚱한 선) → 경계가 더 또렷해야 변으로 인정한다
    if not paper_visible and support < INVISIBLE_PAPER_MIN_SUPPORT:
        return None
    return SideCheck(support=support, strength=strength, outside_gap_mm=outside_gap_mm, inner_shadow_mm=inner_shadow_px / px_per_mm,
                     paper_visible=paper_visible, paper_edge_direction=paper_edge_direction, paper_lab=deep)


def examine_image_edge(profile: AxisProfile, low_side: bool, cross_start: int, cross_end: int, px_per_mm: float) -> tuple | None:
    """변 전체가 이미지 밖으로 나간 경우를 검사한다: 이미지 끝 바로 안쪽 띠가 종이 색이고 안쪽으로 같은 색이 이어지는지.

    돌려주는 값: (변 위치 = 길이 범위 안에서 이미지가 가장 바깥까지 나간 곳, SideCheck). 아니면 None.
    """
    extent = segment_range(cross_start, cross_end, profile.segment_px, profile.step_z.shape[1])
    length = profile.full.shape[0]
    strip_offsets = np.arange(int(round(IMAGE_EDGE_STRIP_MM[0] * px_per_mm)), int(round(IMAGE_EDGE_STRIP_MM[1] * px_per_mm)) + 1)
    deep_offsets = np.arange(int(round(INSIDE_DEEP_RING_MM[0] * px_per_mm)), int(round(INSIDE_DEEP_RING_MM[1] * px_per_mm)) + 1)
    touching, measured = 0, 0
    strip_colors = []
    touching_lines = []
    cover_limits = []
    for segment in range(extent.start, extent.stop):
        border = profile.first_valid[segment] if low_side else profile.last_valid[segment]
        # CASE: 이 토막은 이미지 안에 다 들어오는 칸이 없음
        if border < 0 or border >= length:
            continue
        sign = 1 if low_side else -1
        strip_rows = border + sign * strip_offsets
        deep_rows = border + sign * deep_offsets
        # CASE: 안쪽 띠가 이미지 밖으로 나감 (아주 작은 이미지)
        if strip_rows.min() < 0 or deep_rows.min() < 0 or strip_rows.max() >= length or deep_rows.max() >= length:
            continue
        strip_full = profile.full[strip_rows, segment]
        deep_full = profile.full[deep_rows, segment]
        # CASE: 칸이 비어 잴 수 없음
        if strip_full.mean() < 0.5 or deep_full.mean() < 0.5:
            continue
        measured += 1
        strip = np.median(profile.means[strip_rows[strip_full], segment], axis=0)
        deep = np.median(profile.means[deep_rows[deep_full], segment], axis=0)
        strip_distance = float(np.median(profile.distance[strip_rows[strip_full], segment]))
        deep_distance = float(np.median(profile.distance[deep_rows[deep_full], segment]))
        cover_limit = max(COVER_MAX_DISTANCE, COVER_RELATIVE_DISTANCE * deep_distance)
        # CASE: 이미지 끝 바로 안쪽이 덮개 색이 아니고, 안쪽 깊은 곳과 같은 색 → 종이가 이미지 끝에 걸려 있다
        if strip_distance > cover_limit and np.linalg.norm(strip - deep) <= INSIDE_NEAR_MAX_DELTA_E:
            touching += 1
            strip_colors.append(strip)
            touching_lines.append(np.arange(segment * profile.segment_px, (segment + 1) * profile.segment_px))
            cover_limits.append(cover_limit)
    # CASE: 잴 수 있는 토막이 적거나, 종이가 걸린 토막이 적음 → 이미지 끝 변이 아니다
    if measured < SIDE_MIN_SEGMENTS or touching < IMAGE_EDGE_MIN_TOUCH * measured:
        return None
    # 변 위치: 종이가 이미지 끝에 걸린 토막들 안에서 이미지가 가장 바깥까지 나간 곳
    # (기울어진 문서는 이미지 끝 일부에서만 종이가 걸리고 나머지에서는 종이 끝이 보인다. 종이 끝이 보이는 곳은 경계 변 후보가 맡는다)
    lines = np.concatenate(touching_lines)
    lines = lines[(lines >= max(0, cross_start)) & (lines < min(cross_end, len(profile.line_first)))]
    # 토막 안에서도 한 줄씩: 이미지 끝 바로 안쪽 픽셀이 덮개 색인 줄은 뺀다 (종이 끝이 이미지 끝과 엇갈리는 곳)
    borders = profile.line_first[lines] if low_side else profile.line_last[lines]
    sign = 1 if low_side else -1
    edge_offsets = np.arange(1, max(2, int(round(IMAGE_EDGE_PIXEL_STRIP_MM * px_per_mm))) + 1)
    rows = np.clip(borders[None, :] + sign * edge_offsets[:, None], 0, length - 1)
    line_distance = np.median(profile.pixel_distance[rows, lines[None, :]], axis=0)
    lines = lines[line_distance > float(np.median(cover_limits))]
    # CASE: 범위 안에 남은 줄이 없음
    if len(lines) == 0:
        return None
    position = int(profile.line_first[lines].min()) if low_side else int(profile.line_last[lines].max())
    check = SideCheck(support=touching / measured, strength=0.0, outside_gap_mm=None, inner_shadow_mm=0.0, paper_visible=True, image_edge=True,
                      paper_lab=np.median(np.array(strip_colors), axis=0))
    return position, check


def sides_match_paper(sides: dict) -> bool:
    """사각형의 네 변이 같은 종이를 둘러싸는지 본다.

    종이가 덮개와 구별되는 변(경계 변)들의 안쪽 종이 색 중앙값을 종이 색으로 삼고,
    - 이미지 끝 변: 이미지 끝 바로 안쪽 띠가 그 종이 색이어야 한다 (조명으로 어두워진 덮개를 종이로 보지 않도록)
    - 안쪽이 덮개 색과 구별되지 않는 변: 그 안쪽 색도 그 종이 색이어야 한다 (흰 덮개 위 흰 종이는 모든 변이 그렇다.
      다른 변에서 종이가 덮개와 확실히 다른데 이 변만 덮개 색이면, 덮개 안의 엉뚱한 선을 변으로 잡은 것이다)
    """
    visible = [value[1].paper_lab for value in sides.values()
               if not value[1].image_edge and value[1].paper_visible and value[1].paper_lab is not None]
    others = [value[1] for value in sides.values() if value[1].image_edge or not value[1].paper_visible]
    # CASE: 확인할 변이 없음
    if not others:
        return True
    # CASE: 종이가 덮개와 구별되는 변이 없음 → 이미지 끝 변이 있으면 종이 색을 알 수 없어 믿지 않는다 (흰 덮개 위 흰 종이는 그대로 둔다)
    if not visible:
        return not any(check.image_edge for check in others)
    paper = np.median(np.array(visible), axis=0)
    return all(check.paper_lab is not None and np.linalg.norm(check.paper_lab - paper) <= INSIDE_NEAR_MAX_DELTA_E for check in others)


def side_candidates(profile: AxisProfile, low_side: bool, px_per_mm: float) -> list:
    """한 방향의 변 후보 위치들을 고른다 (변 전체 길이로 검사해 통과한 것 먼저, 센 순서).

    변 전체 길이로 검사하면 다른 변 후보와 만나는 범위를 몰라 조금 다를 수 있으므로, 통과하지 못한 것도 뒤에 조금 남긴다.
    """
    strength = np.linalg.norm(profile.total_z, axis=1)
    everything = slice(0, profile.step_z.shape[1])
    passed, others = [], []
    for position in find_peaks(strength, px_per_mm):
        # CASE: 변 전체 길이로 검사해 통과
        if examine_side(profile, low_side, position, everything, px_per_mm) is not None:
            passed.append(position)
        # CASE: 통과하지 못함 → 예비 후보
        elif len(others) < CANDIDATES_PER_SIDE // 2:
            others.append(position)
        # CASE: 충분히 모음
        if len(passed) >= CANDIDATES_PER_SIDE:
            break
    return passed + others


def fit_outline(work_bgr: np.ndarray, px_per_mm: float, angle_deg: float | None = None) -> OutlineFit:
    """작업 이미지에서 문서 외곽 사각형을 맞춘다. angle_deg를 주면 기울기 찾기를 건너뛴다."""
    evidence = prepare_evidence(work_bgr, px_per_mm)
    angle = search_angle(evidence.lab, px_per_mm) if angle_deg is None else angle_deg
    rotated_lab, valid, frame = rotate_to_frame(evidence.lab, angle)
    rotated_distance = cv2.warpAffine(evidence.cover_distance, frame.matrix, frame.size, flags=cv2.INTER_LINEAR)
    rotated_ink = cv2.warpAffine(evidence.ink, frame.matrix, frame.size, flags=cv2.INTER_NEAREST) > 0
    profiles = {
        True: axis_profile(rotated_lab, valid, px_per_mm, True, rotated_distance, rotated_ink),
        False: axis_profile(rotated_lab, valid, px_per_mm, False, rotated_distance, rotated_ink),
    }
    candidates = {
        "top": side_candidates(profiles[True], True, px_per_mm),
        "bottom": side_candidates(profiles[True], False, px_per_mm),
        "left": side_candidates(profiles[False], True, px_per_mm),
        "right": side_candidates(profiles[False], False, px_per_mm),
    }
    # 이미지 끝 변 후보: 위치는 길이 범위에 따라 달라지므로, 크기 비교·다른 변 범위에는 이미지 전체의 가장 바깥 위치를 쓴다
    nominal_edge = {
        "top": int(profiles[True].line_first.min()), "bottom": int(profiles[True].line_last.max()),
        "left": int(profiles[False].line_first.min()), "right": int(profiles[False].line_last.max()),
    }
    for side in SIDE_NAMES:
        candidates[side] = [IMAGE_EDGE] + candidates[side]
    min_size = MIN_DOCUMENT_MM * px_per_mm
    checks = {}

    def nominal(side: str, candidate: int) -> int:
        """후보의 대표 위치 (이미지 끝 변 후보는 이미지 전체의 가장 바깥)."""
        return nominal_edge[side] if candidate == IMAGE_EDGE else candidate

    def check(side: str, candidate: int, cross_start: int, cross_end: int) -> tuple | None:
        """변 후보 하나를 사각형 범위로 검사한다 (같은 범위는 한 번만). 돌려주는 값: (위치, SideCheck) 또는 None"""
        horizontal = side in ("top", "bottom")
        profile = profiles[horizontal]
        low_side = side in ("top", "left")
        # CASE: 이미지 끝 변 후보 → 범위 안에서 이미지가 가장 바깥까지 나간 곳 (픽셀 단위 범위로 한 번만)
        if candidate == IMAGE_EDGE:
            key = (side, candidate, cross_start, cross_end)
            if key not in checks:
                checks[key] = examine_image_edge(profile, low_side, cross_start, cross_end, px_per_mm)
            return checks[key]
        extent = segment_range(cross_start, cross_end, profile.segment_px, profile.step_z.shape[1])
        key = (side, candidate, extent.start, extent.stop)
        # CASE: 아직 검사하지 않음
        if key not in checks:
            result = examine_side(profile, low_side, candidate, extent, px_per_mm)
            checks[key] = None if result is None else (candidate, result)
        return checks[key]

    best = None
    passing = 0
    for top in candidates["top"]:
        for bottom in candidates["bottom"]:
            # CASE: 위아래가 뒤집혔거나 너무 가까움
            if nominal("bottom", bottom) - nominal("top", top) < min_size:
                continue
            for left in candidates["left"]:
                for right in candidates["right"]:
                    # CASE: 좌우가 뒤집혔거나 너무 가까움
                    if nominal("right", right) - nominal("left", left) < min_size:
                        continue
                    horizontal_cross = (max(0, nominal("left", left)), nominal("right", right) + 1)
                    vertical_cross = (max(0, nominal("top", top)), nominal("bottom", bottom) + 1)
                    sides = {}
                    chosen_candidates = {"top": top, "bottom": bottom, "left": left, "right": right}
                    # 경계 변을 먼저 검사하고, 이미지 끝 변은 이웃한 경계 변의 자를 선 사이에서 검사한다 (이웃 변 그림자 띠를 빼려고)
                    order = sorted(SIDE_NAMES, key=lambda name: chosen_candidates[name] == IMAGE_EDGE)
                    for side in order:
                        candidate = chosen_candidates[side]
                        cross = horizontal_cross if side in ("top", "bottom") else vertical_cross
                        # CASE: 이미지 끝 변 → 이웃한 변 중 이미 찾은 경계 변의 자를 선으로 범위를 좁힌다
                        if candidate == IMAGE_EDGE:
                            neighbors = ("left", "right") if side in ("top", "bottom") else ("top", "bottom")
                            limits = list(cross)
                            for index, neighbor in enumerate(neighbors):
                                # CASE: 이웃 변을 경계로 찾음 → 그 자를 선
                                if neighbor in sides and not sides[neighbor][1].image_edge:
                                    inward = 1 if neighbor in ("top", "left") else -1
                                    limits[index] = int(round(sides[neighbor][0] + inward * sides[neighbor][1].inner_shadow_mm * px_per_mm))
                            cross = (max(0, limits[0]), limits[1])
                        result = check(side, candidate, cross[0], cross[1])
                        # CASE: 이 변이 종이 끝이 아님 → 이 사각형은 쓰지 않는다
                        if result is None:
                            break
                        sides[side] = result
                    # CASE: 네 변을 모두 통과하지 못함 / 네 변이 같은 종이를 둘러싸지 않음 (조명으로 어두워진 덮개, 덮개 안의 선 등)
                    if len(sides) < 4 or not sides_match_paper(sides):
                        continue
                    passing += 1
                    # 크기는 자를 선(변 안쪽 그림자를 뺀 선) 기준
                    edge = {side: sides[side][0] + (1 if side in ("top", "left") else -1) * sides[side][1].inner_shadow_mm * px_per_mm
                            for side in SIDE_NAMES}
                    area = (edge["bottom"] - edge["top"]) * (edge["right"] - edge["left"])
                    # CASE: 자를 선이 뒤집힘
                    if area <= 0:
                        continue
                    mean_support = float(np.mean([value[1].support for value in sides.values()]))
                    image_edges = sum(1 for value in sides.values() if value[1].image_edge)
                    key = (round(area), -image_edges, mean_support)
                    # CASE: 지금까지 중 가장 큰 사각형 (같으면 이미지 끝 변이 적고 지지율이 높은 쪽)
                    if best is None or key > best[0]:
                        best = (key, sides)

    # CASE: 조건을 통과한 사각형이 없음 → 확실하지 않은 결과로 돌려준다
    if best is None:
        return OutlineFit(angle_deg=angle, quad=None, confident=False, reasons=["조건을 통과한 사각형 없음"], candidate_count=0)

    chosen = best[1]
    inverse = invert_affine(frame.matrix)
    lines = {}
    side_fits = {}
    for side, (position, result) in chosen.items():
        horizontal = side in ("top", "bottom")
        cross = (chosen["left"][0], chosen["right"][0]) if horizontal else (chosen["top"][0], chosen["bottom"][0])
        # CASE: 이미지 끝 변 → 이미지가 가장 바깥까지 나간 곳을 지나는 곧은 선
        if result.image_edge:
            line = straight_line(position, cross, horizontal, inverse)
        # CASE: 경계를 찾은 변 → 토막마다 정밀하게 다시 찾는다
        else:
            line = refine_side_line(profiles[horizontal], side, position, cross, result, inverse, px_per_mm)
        lines[side] = line
        side_fits[side] = SideFit(side, "image_edge" if result.image_edge else "edge", line, result.support, result.outside_gap_mm,
                                  result.inner_shadow_mm, result.paper_visible)
    quad = corners_from_lines(lines)
    reasons = []
    # CASE: 지지율이 낮은 변이 있음
    if any(fit.support < CONFIDENT_SUPPORT for fit in side_fits.values()):
        reasons.append("지지율 낮은 변 있음")
    # CASE: 꼭짓점을 만들 수 없음
    if quad is None:
        reasons.append("꼭짓점을 만들 수 없음")
    return OutlineFit(angle_deg=angle, quad=quad, sides=side_fits, confident=not reasons, reasons=reasons, candidate_count=passing)


def refine_side_line(profile: AxisProfile, side: str, position: int, cross: tuple, check: SideCheck, inverse: np.ndarray,
                     px_per_mm: float) -> Line:
    """고른 변을 토막마다 정밀하게 다시 찾아 자를 선을 직선으로 맞춘다 (작업 이미지 좌표로 돌려준다).

    변 안쪽에 그림자가 걸쳐 있고 그림자와 종이 사이 계단이 또렷하면 그 계단을 찾는다.
    또렷하지 않으면(종이 위에서 서서히 옅어지는 그림자) 찾은 변에서 그림자 폭만큼 안쪽으로 옮긴 선을 쓴다.
    """
    horizontal = side in ("top", "bottom")
    low_side = side in ("top", "left")
    inner_shadow_px = check.inner_shadow_mm * px_per_mm
    inward = 1 if low_side else -1
    # CASE: 그림자와 종이 사이 계단이 또렷함 → 그 계단 둘레에서 찾고 더 옮기지 않는다
    if check.paper_edge_direction is not None:
        center = int(round(position + inward * inner_shadow_px))
        direction = check.paper_edge_direction
        shift = 0.0
    # CASE: 그 밖 → 찾은 변 둘레에서 찾고 그림자 폭만큼 안쪽으로 옮긴다
    else:
        center = position
        direction = profile.total_z[position]
        direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
        shift = inward * inner_shadow_px
    search = max(2, int(round(REFINE_SEARCH_MM * px_per_mm)))
    segments = profile.step_z.shape[1]
    extent = segment_range(cross[0], cross[1], profile.segment_px, segments)
    points = []
    for segment in range(extent.start, extent.stop):
        low, high = max(1, center - search), min(len(profile.step_z) - 1, center + search + 1)
        values = profile.step_z[low:high, segment] @ direction
        flags = profile.valid[low:high, segment]
        # CASE: 잴 수 없는 토막
        if not flags.any():
            continue
        values = np.where(flags, values, -np.inf)
        index = int(np.argmax(values))
        peak = values[index]
        # CASE: 이 토막에서는 경계가 안 보임
        if peak < SEGMENT_EDGE_Z:
            continue
        offset = 0.0
        # CASE: 양옆 값이 있으면 포물선으로 봉우리 위치를 세밀하게 잡는다
        if 0 < index < len(values) - 1 and np.isfinite(values[index - 1]) and np.isfinite(values[index + 1]):
            denominator = values[index - 1] - 2 * peak + values[index + 1]
            offset = 0.5 * (values[index - 1] - values[index + 1]) / denominator if denominator < 0 else 0.0
        along = (segment + 0.5) * profile.segment_px - 0.5
        points.append((along, low + index + offset))
    # CASE: 정밀하게 찾은 점이 없음 → 후보 위치의 곧은 선
    if not points:
        points = [(cross[0], float(center)), (cross[1], float(center))]
    (slope, intercept), _ = robust_line(np.array(points, dtype=np.float64), REFINE_TOLERANCE_MM * px_per_mm)
    intercept += shift
    # 바로 세운 좌표의 두 점 → 작업 이미지 좌표
    start = np.array([cross[0], slope * cross[0] + intercept])
    end = np.array([cross[1], slope * cross[1] + intercept])
    # CASE: 세로 변 → (가로, 세로)가 뒤바뀐 단면이었으므로 바꿔 놓는다
    if not horizontal:
        start, end = start[::-1], end[::-1]
    start_work, end_work = transform_points(inverse, [start, end])
    direction_work = end_work - start_work
    return Line(start_work, direction_work / np.linalg.norm(direction_work))


def straight_line(position: float, cross: tuple, horizontal: bool, inverse: np.ndarray) -> Line:
    """바로 세운 좌표의 축에 나란한 선(가로 변은 행, 세로 변은 열)을 작업 이미지 좌표 직선으로 만든다."""
    start = np.array([cross[0], position], dtype=np.float64)
    end = np.array([cross[1], position], dtype=np.float64)
    # CASE: 세로 변 → (가로, 세로)를 바꿔 놓는다
    if not horizontal:
        start, end = start[::-1], end[::-1]
    start_work, end_work = transform_points(inverse, [start, end])
    direction = end_work - start_work
    return Line(start_work, direction / np.linalg.norm(direction))


def robust_line(points: np.ndarray, tolerance: float) -> tuple:
    """점들에 직선 across = a·along + b를 맞춘다 (벗어난 점을 빼며 세 번 반복). 돌려주는 값: ((a, b), 쓴 점 표시)"""
    keep = np.ones(len(points), dtype=bool)
    coefficients = (0.0, float(np.median(points[:, 1])))
    for _ in range(3):
        # CASE: 점이 2개 미만 → 수평선
        if keep.sum() < 2:
            break
        coefficients = tuple(np.polyfit(points[keep, 0], points[keep, 1], 1))
        residual = np.abs(points[:, 1] - (coefficients[0] * points[:, 0] + coefficients[1]))
        keep = residual <= max(tolerance, np.median(residual) * 2)
    return coefficients, keep


def corners_from_lines(lines: dict) -> np.ndarray | None:
    """네 직선의 교점으로 꼭짓점(위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)을 만든다."""
    pairs = (("top", "left"), ("top", "right"), ("bottom", "right"), ("bottom", "left"))
    corners = []
    for first, second in pairs:
        point = lines[first].intersect(lines[second])
        # CASE: 평행해 교점이 없음
        if point is None:
            return None
        corners.append(point)
    return np.array(corners)
