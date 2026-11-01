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
from .geometry import Line, invert_affine, side_angle_deg, transform_points
from .paper_detector import (
    border_band_pixels,
    hide_scanner_strips,
    lighting_correction,
    to_lab,
)

SIDE_NAMES = ("top", "bottom", "left", "right")

# 계단 크기를 잴 때 경계 양쪽에서 평균 내는 폭 (mm). 종이 끝은 날카롭고(1~2픽셀) 종이 결은 완만하므로 좁게 잰다
STEP_HALF_WIDTH_MM = 0.4
# 변을 나누는 토막 길이 (mm). 토막마다 경계가 보이는지 세어 지지율을 낸다
SEGMENT_MM = 8.0
# 기울기 찾기 단계: (축소 해상도 1픽셀 = mm, 앞 단계 각도 둘레 찾는 범위 ± 도 (None = 전체), 간격 도)
ANGLE_SEARCH_STAGES = ((1.5, None, 2.0), (1.0, 1.6, 0.4), (0.5, 0.3, 0.1))
# 기울기 후보: 가장 또렷한 봉우리의 이 비율 이상인 봉우리를 이만큼 떨어진 것끼리 최대 몇 개까지
ANGLE_CANDIDATE_MIN_RATIO = 0.6
ANGLE_CANDIDATE_SEPARATION_DEG = 3.0
ANGLE_CANDIDATES = 3
# 다른 기울기 후보에서 찾은 사각형과 같은 각도로 보는 차이 (도)
SAME_ANGLE_DEG = 0.5
# 토막 하나에서 '경계가 보인다'고 치는 계단 크기 (잡음의 몇 배), 그리고 계단 자체의 최소 크기 (Lab ΔE).
# 흰 덮개처럼 아주 고른 곳은 잡음이 작아, 그러데이션이 끊겨 생긴 옅은 줄(ΔE 0.3 안팎)도 잡음의 몇 배가 된다
SEGMENT_EDGE_Z = 2.5
SEGMENT_EDGE_MIN_STEP = 0.6
# 변 후보로 남길 최소 세기 (변 전체를 더한 계단이 잡음의 몇 배인지)
CANDIDATE_MIN_Z = 5.0
# 변 후보 봉우리끼리 최소 간격 (mm)
CANDIDATE_GAP_MM = 1.2
# 방향마다 남기는 변 후보 수
CANDIDATES_PER_SIDE = 12
# 덮개 색을 재는 이미지 가장자리 띠 폭 (mm), 같은 덮개로 합치는 색 차이 (ΔE), 덮개 가설로 쓰는 최소 비율 (가장자리 띠 중)
COVER_BAND_MM = 1.5
COVER_MERGE_DELTA_E = 3.0
# 조명을 고친 뒤 덮개 색 분산을 다시 잴 때 덮개로 보는 색 차이 (ΔE)
COVER_NEAR_DELTA_E = 6.0
COVER_HYPOTHESIS_MIN_SHARE = 0.1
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
# 바깥 종이 검사: 덮개가 시작된 곳부터 이 거리(mm) 안에서 안쪽 종이 색인 행이 이 비율을 넘으면 종이 끝이 아니다
OUTSIDE_PAPER_REACH_MM = 20.0
OUTSIDE_PAPER_MAX_RATIO = 0.15
# 바깥 검사: 변에서 이 범위(mm) 안에서 덮개 색이 시작되어야 한다 (그 사이는 그림자). 덮개 색 판정 창 폭 (mm)
OUTSIDE_COVER_START_MM = (1.0, 8.0)
COVER_WINDOW_MM = 2.0
# 덮개 색으로 보는 기준 (덮개 색에서의 마할라노비스 거리 중앙값)
COVER_MAX_DISTANCE = 3.0
# 덮개 색 모형에서 조금 벗어나도 (조명·얼룩), 안쪽 종이까지 거리의 이 비율 안이면 덮개로 본다 (덮개 평균 색과 이 ΔE 안에서)
COVER_RELATIVE_DISTANCE = 0.5
COVER_RELATIVE_MAX_DELTA_E = 12.0
# 그림자로 보는 띠는 덮개(바깥)나 종이(안쪽)보다 이만큼 어두워야 한다 (L)
SHADOW_DARKER_L = 1.5
# 그림자 색: 바탕 색깔(a·b)을 옅게 한 쪽에서 이 ΔE 안 (채도는 바탕의 이 배까지. 그림자는 채도를 늘리지 않는다)
SHADOW_MAX_CHROMA_SHIFT = 3.0
SHADOW_MAX_CHROMA_GAIN = 1.0
# 빛바랜 종이: 종이 끝이 안쪽보다 이만큼(b)까지 누래도 같은 종이로 본다
AGED_YELLOWING_ALLOWANCE_B = 25.0
# 그림자로 보려면 가장 어두운 곳이 바탕(덮개·종이)보다 이만큼(L) 어두워야 한다 (완만한 밝기 변화와 구별)
SHADOW_MIN_DEPTH_L = 5.0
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
# 변마다 따로 찾는 기울기 범위 (바로 세운 좌표에서 ± 도)와 간격. 사다리꼴 변·찢어지거나 휜 변
SIDE_SLOPE_RANGE_DEG = 3.2
SIDE_SLOPE_STEP_DEG = 0.2
# 확실하다고 보려면 사각형 바깥의 이 비율 이상이 덮개 색이어야 한다. 바깥이 이보다 적은 픽셀이면 재지 않는다
CONFIDENT_OUTSIDE_COVER_RATIO = 0.9
OUTSIDE_RATIO_MIN_PIXELS = 2000
# 종이가 덮개와 구별되는 문서에서 확실하다고 보려면 사각형 안 덮개 색 비율이 이보다 작아야 한다
CONFIDENT_INSIDE_COVER_MAX = 0.5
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
    paper_edge_mm: float = 0.0  # 그 계단이 변 후보에서 안쪽으로 떨어진 거리 (자를 선은 inner_shadow_mm, 그 사이는 종이 위 그림자)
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
    outside_cover_ratio: float = 0.0  # 사각형 바깥(이미지 안)에서 덮개 색으로 설명되는 비율. 낮으면 덮개 가설이나 사각형이 틀렸다
    inside_cover_ratio: float = 0.0  # 사각형 안에서 덮개 색인 비율. 높으면 사각형이 덮개를 많이 품었다 (흰 덮개 위 흰 종이는 원래 높다)
    side_candidates: dict = field(default_factory=dict)  # 확인용: 변 이름 → 고른 후보 (바로 세운 좌표 위치, 기울기 도)


@dataclass
class Evidence:
    """한 번만 계산하는 증거 지도 (작업 이미지 좌표)."""

    lab: np.ndarray  # 조명을 평평하게 고친 Lab (float32)
    cover_distance: np.ndarray  # 덮개 색에서의 마할라노비스 거리
    cover_lab: np.ndarray  # 덮개 평균 색 (Lab)
    ink: np.ndarray  # 잉크(글자·그림 결) 표시 (uint8 0/255). 길고 가는 선 구조는 뺐다
    px_per_mm: float


@dataclass
class AxisProfile:
    """바로 세운 좌표의 한 방향(행 또는 열) 단면. 위치 = 행(위·아래 변) 또는 열(왼쪽·오른쪽 변)."""

    step_z: np.ndarray  # (위치, 토막, 채널) 토막마다 계단 크기 / 채널 잡음
    valid: np.ndarray  # (위치, 토막) 계단을 잴 수 있는 칸인지
    total_z: np.ndarray  # (위치, 채널) 토막을 모두 더한 계단 (잡음 1 단위로 맞춤)
    segment_px: int
    noise: np.ndarray | None = None  # (채널,) 토막 계단 잡음 (계단 크기 = step_z × noise)
    cover_lab: np.ndarray | None = None  # 덮개 평균 색 (Lab)
    means: np.ndarray | None = None  # (위치, 토막, 3) 칸 평균 Lab
    full: np.ndarray | None = None  # (위치, 토막) 칸이 이미지 안에 거의 다 있는지
    distance: np.ndarray | None = None  # (위치, 토막) 칸 평균 덮개 거리
    ink: np.ndarray | None = None  # (위치, 토막) 칸의 잉크 픽셀 수
    first_valid: np.ndarray | None = None  # (토막,) 토막마다 칸이 이미지 안에 다 들어오기 시작하는 위치 (없으면 큰 값)
    last_valid: np.ndarray | None = None  # (토막,) 토막마다 그런 칸이 끝나는 위치 (없으면 -1)
    line_first: np.ndarray | None = None  # (길이,) 변 방향 한 줄(열 또는 행)마다 이미지가 시작되는 위치 (없으면 큰 값)
    line_last: np.ndarray | None = None  # (길이,) 한 줄마다 이미지가 끝나는 위치 (없으면 -1)
    pixel_distance: np.ndarray | None = None  # (위치, 길이) 픽셀마다 덮개 거리 (방향에 맞게 뒤집은 것)
    shifts: np.ndarray | None = None  # (토막,) 기울여 놓은 단면이면 토막마다 민 행 수 (원래 행 = 이 단면의 행 + 민 수)


def prepare_evidences(work_bgr: np.ndarray, px_per_mm: float) -> list:
    """덮개 색 가설마다 증거 지도(조명을 고친 Lab, 덮개 거리)를 만든다. 잉크 표시는 함께 쓴다 (가설 순서: 가장자리에서 많이 보이는 색부터).

    덮개 색은 이미지 가장자리에서 잰다. 문서가 이미지 끝에 걸려 있으면 가장자리에 종이도 보여, 어느 쪽이 덮개인지
    가장자리만으로는 확실하지 않다 (가운데를 그림이 차지하면 '가운데 색과 가장 다른 색'도 종이일 수 있다).
    그래서 가장자리 색 묶음 중 충분히 보이는 것을 모두 덮개 가설로 두고, 사각형을 맞춰 본 결과로 고른다.
    """
    cleaned = hide_scanner_strips(work_bgr, px_per_mm)
    lab = to_lab(cv2.GaussianBlur(cleaned, (0, 0), 0.7)).astype(np.float32)
    ink = find_ink(cleaned, px_per_mm)
    evidences = []
    for cover_lab, inverse_covariance in cover_hypotheses(lab, px_per_mm):
        corrected = lab
        correction = lighting_correction(lab, cover_lab, px_per_mm)
        # CASE: 조명이 고르지 않음 → 덮개 색 변화를 빼서 평평하게 한 뒤 덮개 색 분산을 다시 잰다
        if correction is not None:
            corrected = (lab - correction).astype(np.float32)
            cover_lab, inverse_covariance = cover_statistics(corrected, cover_lab, px_per_mm)
        difference = corrected.reshape(-1, 3) - cover_lab
        squared = np.einsum("ij,jk,ik->i", difference, inverse_covariance, difference)
        distance = np.sqrt(np.maximum(squared, 0)).reshape(lab.shape[:2]).astype(np.float32)
        evidences.append(Evidence(lab=corrected, cover_distance=distance, cover_lab=np.asarray(cover_lab, dtype=np.float32), ink=ink,
                                  px_per_mm=px_per_mm))
    return evidences


def prepare_evidence(work_bgr: np.ndarray, px_per_mm: float) -> Evidence:
    """가장 그럴듯한 덮개 색 가설 하나의 증거 지도 (시험·확인용)."""
    return prepare_evidences(work_bgr, px_per_mm)[0]


def cover_hypotheses(lab: np.ndarray, px_per_mm: float) -> list:
    """이미지 가장자리 띠의 색을 묶어 덮개 색 가설들을 만든다. 돌려주는 값: [(평균 Lab, 공분산 역행렬)] (가장자리에서 많이 보이는 순서)."""
    band = max(3, int(round(COVER_BAND_MM * px_per_mm)))
    border = border_band_pixels(lab, band)
    step = max(1, len(border) // 20000)
    samples = border[::step].astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    # k-평균은 OpenCV 공용 난수를 쓰므로 같은 파일은 항상 같은 결과가 나오도록 고정한다
    cv2.setRNGSeed(12345)
    _, labels, centers = cv2.kmeans(samples, 3, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    # 가까운 묶음(조명 차이로 갈린 같은 덮개 등)은 합친다
    groups = list(range(3))
    for first in range(3):
        for second in range(first + 1, 3):
            # CASE: 두 묶음 색이 가까움 → 같은 묶음으로
            if np.linalg.norm(centers[first] - centers[second]) < COVER_MERGE_DELTA_E:
                old, new = groups[second], groups[first]
                groups = [new if group == old else group for group in groups]
    merged = np.array(groups)[labels]
    hypotheses = []
    for group in sorted(set(groups), key=lambda value: -(merged == value).sum()):
        members = samples[merged == group]
        # CASE: 가장자리에서 조금만 보이는 색 → 덮개 가설로 쓰지 않는다 (가장 많은 것은 항상 쓴다)
        if hypotheses and len(members) < COVER_HYPOTHESIS_MIN_SHARE * len(samples):
            continue
        center = np.median(members, axis=0)
        inliers = members[np.linalg.norm(members - center, axis=1) < max(4.0, 3.0 * float(np.median(np.linalg.norm(members - center, axis=1))))]
        inliers = inliers if len(inliers) >= 50 else members
        covariance = np.cov(inliers.T) + np.eye(3) * 1.0
        hypotheses.append((inliers.mean(axis=0), np.linalg.inv(covariance)))
    return hypotheses


def cover_statistics(lab: np.ndarray, cover_lab: np.ndarray, px_per_mm: float) -> tuple:
    """조명을 고친 Lab에서 가장자리 띠의 덮개 색(cover_lab 가까운 픽셀) 평균과 공분산 역행렬을 다시 잰다."""
    band = max(3, int(round(COVER_BAND_MM * px_per_mm)))
    border = border_band_pixels(lab, band)
    near = border[np.linalg.norm(border - cover_lab, axis=1) < COVER_NEAR_DELTA_E]
    # CASE: 덮개 픽셀이 너무 적음 → 받은 색을 그대로
    if len(near) < 50:
        return cover_lab, np.eye(3)
    return near.mean(axis=0), np.linalg.inv(np.cov(near.T) + np.eye(3) * 1.0)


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
    height = mask.shape[0]
    segment_px = max(4, int(round(SEGMENT_MM * px_per_mm)))
    means, counts = segment_means(lab, mask, segment_px)
    segments = means.shape[1]
    # 칸 전체가 이미지 안일 때만 쓴다 (돌린 이미지 끝에 걸친 칸은 덮개의 서로 다른 부분을 평균 내어 가짜 계단이 생긴다)
    full = counts >= segment_px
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
    profile = AxisProfile(step_z=step_z, valid=step_valid, total_z=total_z, segment_px=segment_px, noise=noise.astype(np.float32))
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


def search_angles(lab: np.ndarray, px_per_mm: float) -> list:
    """가로·세로 계단이 또렷해지는 기울기 후보들을 찾는다 (또렷한 순서).

    첫 단계(-45°~45°)에서 서로 떨어진 봉우리를 몇 개 골라 각각 중간·세밀 단계로 다듬는다.
    포스트잇·그림처럼 종이와 다른 각도의 또렷한 사각형이 있으면 가장 또렷한 각도가 종이 각도가 아닐 수 있어서다.
    """
    pixel_mm, _, step = ANGLE_SEARCH_STAGES[0]
    angles = np.arange(-45.0, 45.0, step)
    scores = sharpness_scores(lab, px_per_mm, pixel_mm, angles)
    # 봉우리: 양옆(90° 둘레로 이어짐)보다 크거나 같은 각도, 또렷한 순서로 서로 떨어진 것만
    peaks = [index for index in range(len(angles)) if scores[index] >= scores[index - 1] and scores[index] >= scores[(index + 1) % len(angles)]]
    peaks.sort(key=lambda index: -scores[index])
    chosen = []
    for index in peaks:
        # CASE: 가장 센 봉우리보다 많이 약함 → 더 보지 않는다
        if scores[index] < ANGLE_CANDIDATE_MIN_RATIO * scores[peaks[0]]:
            break
        # CASE: 이미 고른 봉우리와 가까움 (90° 둘레로 잰다)
        if any(abs((angles[index] - angles[other] + 45.0) % 90.0 - 45.0) < ANGLE_CANDIDATE_SEPARATION_DEG for other in chosen):
            continue
        chosen.append(index)
        # CASE: 충분히 모음
        if len(chosen) >= ANGLE_CANDIDATES:
            break
    return [refine_angle(lab, px_per_mm, float(angles[index])) for index in chosen]


def refine_angle(lab: np.ndarray, px_per_mm: float, angle: float) -> float:
    """첫 단계에서 고른 기울기를 중간·세밀 단계로 다듬는다."""
    for pixel_mm, half_range, step in ANGLE_SEARCH_STAGES[1:]:
        angles = angle + np.arange(-half_range, half_range + 1e-6, step)
        scores = sharpness_scores(lab, px_per_mm, pixel_mm, angles)
        angle = float(angles[int(np.argmax(scores))])
    return angle


def search_angle(lab: np.ndarray, px_per_mm: float) -> float:
    """가장 또렷한 기울기 하나."""
    return search_angles(lab, px_per_mm)[0]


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
    window = profile.step_z[max(0, position - 2):position + 3, extent]  # 위치 ±2행 중 가장 센 곳
    valid = profile.valid[max(0, position - 2):position + 3, extent].any(axis=0)
    direction = profile.total_z[position]
    size = float(np.linalg.norm(direction))
    # CASE: 잴 수 있는 토막이 없거나 세기가 없음
    if not valid.any() or size == 0:
        return 0.0, 0.0, 0
    projections = window @ (direction / size)
    best_rows = np.argmax(projections, axis=0)
    projected = projections[best_rows, np.arange(projections.shape[1])]
    absolute = np.linalg.norm(window[best_rows, np.arange(window.shape[1])] * profile.noise, axis=1)
    # 토막에서 경계가 보임: 잡음보다 충분히 크고, 계단 자체도 아주 작지 않음 (덮개 그러데이션이 끊겨 생긴 옅은 줄 등은 뺀다)
    seen = (projected >= SEGMENT_EDGE_Z) & (absolute >= SEGMENT_EDGE_MIN_STEP) & valid
    strength = float(projected[valid].sum() / np.sqrt(valid.sum()))
    return float(seen.sum() / valid.sum()), strength, int(valid.sum())


def paper_reference(lab_rows: np.ndarray, distance_rows: np.ndarray, usable: np.ndarray) -> tuple:
    """깊은 안쪽 띠의 종이 색과 덮개 거리. 글자 줄이 지나는 행은 어두우므로 밝은 쪽 절반의 행만 쓴다. 잴 수 없으면 (None, None)."""
    # CASE: 쓸 수 있는 행이 적음
    if usable.sum() * 2 <= len(usable) or usable.sum() < 2:
        return None, None
    lab = lab_rows[usable]
    distance = distance_rows[usable]
    bright = lab[:, 0] >= np.median(lab[:, 0])
    return np.median(lab[bright], axis=0), float(np.median(distance[bright]))


def paper_color_difference(color: np.ndarray, paper: np.ndarray) -> float:
    """종이 끝 가까운 색이 깊은 안쪽 종이 색과 얼마나 다른지 (ΔE). 종이 끝이 누렇게 바랜 것(b가 커짐)은 일정량까지 봐준다."""
    difference = np.asarray(color, dtype=np.float64) - np.asarray(paper, dtype=np.float64)
    difference[2] -= np.clip(difference[2], 0.0, AGED_YELLOWING_ALLOWANCE_B)
    return float(np.linalg.norm(difference))


def shadow_of(color: np.ndarray, base: np.ndarray) -> bool:
    """color가 base(덮개 또는 종이)에 그림자가 진 색인지: base보다 어둡고, 색깔(a·b)은 base 색깔을 그대로 옅게 한 쪽.

    그림자는 빛을 덜 받을 뿐이라 색의 방향은 그대로이고 채도만 조금 줄어든다. 다른 색의 종이(봉투 덮개)나
    누렇게 바랜 종이 끝은 색의 방향이 달라 그림자로 보지 않는다.
    """
    color = np.asarray(color, dtype=np.float64)
    base = np.asarray(base, dtype=np.float64)
    # CASE: 어둡지 않음
    if not color[0] < base[0] - SHADOW_DARKER_L:
        return False
    # (a, b)가 원점 ~ base(a, b) 선분에서 얼마나 떨어졌는지
    base_ab = base[1:] * SHADOW_MAX_CHROMA_GAIN
    length = float(base_ab @ base_ab)
    ratio = float(np.clip(color[1:] @ base_ab / length, 0.0, 1.0)) if length > 0 else 0.0
    return float(np.linalg.norm(color[1:] - ratio * base_ab)) <= SHADOW_MAX_CHROMA_SHIFT


def cover_like(distance: float, color: np.ndarray, cover_lab: np.ndarray, paper_lab: np.ndarray, paper_distance: float) -> bool:
    """띠 하나가 덮개 색인지.

    덮개 색 모형에 가깝거나 (마할라노비스 거리 3 이하), 조명·얼룩으로 모형에서 조금 벗어났어도 안쪽 종이보다 덮개 쪽에
    훨씬 가까우면 (모형 거리가 종이의 절반 이하, 또는 평균 색 차이가 종이까지의 절반 이하이면서 ΔE 12 이하) 덮개로 본다.
    """
    # CASE: 덮개 색 모형에 가깝거나, 모형 거리가 안쪽 종이의 절반 이하
    if distance <= max(COVER_MAX_DISTANCE, COVER_RELATIVE_DISTANCE * paper_distance):
        return True
    # CASE: 덮개 평균 색을 모름 (확인용 단면)
    if cover_lab is None:
        return False
    to_cover = float(np.linalg.norm(np.asarray(color) - cover_lab))
    to_paper = float(np.linalg.norm(np.asarray(color) - paper_lab))
    return to_cover <= COVER_RELATIVE_MAX_DELTA_E and to_cover <= COVER_RELATIVE_DISTANCE * to_paper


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
    deep, deep_distance = paper_reference(inside_lab[deep_start:], inside_distance[deep_start:], inside_usable[deep_start:])
    # CASE: 깊은 안쪽을 잴 수 없음
    if deep is None:
        return None
    first = int(round(INSIDE_PAPER_START_MM[0] * px_per_mm))
    last = min(int(round(INSIDE_PAPER_START_MM[1] * px_per_mm)), len(inside) - window)
    settle = max(2, int(round(SHADOW_SETTLE_MM * px_per_mm)))
    # 그림자: 종이를 어둡게 한 색의 띠 (빛바랜 종이 끝은 어둡지만 누렇게 변해 그림자로 보지 않는다)
    dark = np.array([bool(usable) and shadow_of(color, deep) for color, usable in zip(inside_lab, inside_usable)], dtype=bool)
    # 경계 행 자체(0.6mm 안)는 흐림 때문에 늘 어두우므로 빼고 본다
    band = slice(first, min(len(dark), last + 1))
    near_dark = dark[band]
    # CASE: 어두운 띠가 있지만 가장 어두운 곳도 종이보다 조금만 어두움 → 그림자가 아니라 종이·그림의 완만한 밝기 변화 (하늘 그러데이션 등)
    if near_dark.any() and float(np.min(inside_lab[band][near_dark, 0])) > deep[0] - SHADOW_MIN_DEPTH_L:
        dark[:] = False
    paper_start = None
    for offset in range(first, last + 1):
        # CASE: 여기부터 한동안 종이보다 어둡지 않고, 창의 색이 종이 색 → 여기서 종이가 시작된다
        if not dark[offset:offset + settle].any():
            median = window_median(inside_lab, inside_usable, offset, window)
            if median is not None and paper_color_difference(median, deep) <= INSIDE_NEAR_MAX_DELTA_E:
                paper_start = offset
                break
    # CASE: 안쪽 가까이에 종이 색이 없음 → 종이 끝이 아니다 (그림 테두리 등)
    if paper_start is None:
        return None
    # CASE: 종이 색이 늦게 시작하는데 그 사이가 대부분 어둡지 않음 → 그림자가 아니라 종이가 고르지 않은 것 (믿지 않는다)
    if paper_start > first and dark[first:paper_start].mean() < 0.5:
        return None
    inner_shadow_px = 0.0
    paper_edge_px = 0.0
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
                # CASE: 또렷한 계단 → 그 위치가 종이 끝 (정밀하게 다시 찾을 때 이 계단을 쓴다).
                # 계단 안쪽에도 어두운 띠가 이어지면 종이 위에 걸친 그림자이므로 자를 선은 그 띠가 끝나는 곳 (inner_shadow_px 그대로)
                if steps[best] >= CANDIDATE_MIN_Z:
                    paper_edge_px = float(abs(int(rows[best]) - position))
                    paper_edge_direction = direction
                    after_edge = dark[int(paper_edge_px) + settle:paper_start]
                    # CASE: 계단 안쪽에 어두운 띠가 없음 → 계단이 곧 자를 선
                    if not after_edge.any():
                        inner_shadow_px = paper_edge_px

    # 바깥: 변에서 1~8mm 안에 덮개 색이 시작되어야 한다 (그 사이는 덮개보다 어두운 그림자).
    outside = outward_rows(position, low_side, 0, OUTSIDE_COVER_START_MM[1] + COVER_WINDOW_MM, px_per_mm, length)
    outside_lab, outside_distance, outside_usable = row_medians(profile, outside, extent)
    first = int(round(OUTSIDE_COVER_START_MM[0] * px_per_mm))
    last = int(round(OUTSIDE_COVER_START_MM[1] * px_per_mm))
    cover_start = None
    for offset in range(first, min(last, len(outside)) + 1):
        median = window_median(outside_distance, outside_usable, offset, window)
        color = window_median(outside_lab, outside_usable, offset, window)
        # CASE: 이 창이 덮개 색 → 여기서 덮개가 시작된다
        if median is not None and color is not None and cover_like(median, color, profile.cover_lab, deep, deep_distance):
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
            gap = window_median(outside_lab, outside_usable, first, cover_start - first)
            cover = window_median(outside_lab, outside_usable, cover_start, window)
            darkest = float(np.min(outside_lab[:cover_start, 0][outside_usable[:cover_start]])) if outside_usable[:cover_start].any() else None
            # CASE: 틈이 덮개를 어둡게 한 색이 아니거나 충분히 어둡지 않음 → 그림자가 아니다 (종이 안의 선, 봉투 덮개 등 다른 색 종이)
            if gap is None or cover is None or not shadow_of(gap, cover) or darkest is None or darkest > cover[0] - SHADOW_MIN_DEPTH_L:
                return None

    # 바깥 종이: 종이가 덮개와 구별되는 문서에서, 덮개가 시작된 곳부터 20mm 안에 안쪽 종이와 같은 색이 다시 나타나면
    # 이 위치는 종이 끝이 아니다 (봉투 덮개 위 흰 띠지, 종이 위 그림·표 테두리처럼 바깥에 종이가 더 이어지는 곳)
    if outside_gap_mm is not None and deep_distance > COVER_MAX_DISTANCE:
        beyond = outward_rows(position, low_side, outside_gap_mm, outside_gap_mm + OUTSIDE_PAPER_REACH_MM, px_per_mm, length)
        beyond_lab, beyond_distance, beyond_usable = row_medians(profile, beyond, extent)
        paper_rows = [paper_color_difference(color, deep) <= INSIDE_NEAR_MAX_DELTA_E
                      and not cover_like(distance, color, profile.cover_lab, deep, deep_distance)
                      for color, distance, usable in zip(beyond_lab, beyond_distance, beyond_usable) if usable]
        # CASE: 바깥에 같은 종이 색 행이 많음 → 종이 끝이 아니다
        if paper_rows and np.mean(paper_rows) > OUTSIDE_PAPER_MAX_RATIO:
            return None

    # 바깥 글자: 덮개가 시작된 곳부터 20mm까지 잉크가 있는 토막이 많으면 이 위치는 문서 안쪽 경계다
    # CASE: 바깥에 글자·그림이 있음 → 종이 끝이 아니다
    if outside_inked(profile, low_side, position, extent, outside_gap_mm if outside_gap_mm is not None else 0.0, px_per_mm):
        return None

    paper_distance = window_median(inside_distance, inside_usable, int(round(inner_shadow_px)) + first, window)
    paper_visible = paper_distance is not None and paper_distance > COVER_MAX_DISTANCE
    # CASE: 종이 바로 안쪽이 덮개 색과 같음 (흰 종이 + 흰 덮개, 또는 덮개 위 엉뚱한 선) → 경계가 더 또렷해야 변으로 인정한다.
    # 바깥이 이미지 밖이라 덮개를 볼 수 없으면 이미지 끝의 밝기 변화와 구별할 수 없으므로 변으로 보지 않는다
    if not paper_visible and (support < INVISIBLE_PAPER_MIN_SUPPORT or outside_gap_mm is None):
        return None
    return SideCheck(support=support, strength=strength, outside_gap_mm=outside_gap_mm, inner_shadow_mm=inner_shadow_px / px_per_mm,
                     paper_visible=paper_visible, paper_edge_direction=paper_edge_direction, paper_edge_mm=paper_edge_px / px_per_mm,
                     paper_lab=deep)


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


class ProfileFamily:
    """한 방향 단면과, 그 단면을 변 기울기마다 기울여 놓은 단면들 (필요할 때 만든다).

    사다리꼴처럼 변마다 기울기가 조금씩 다른 문서는, 기울어진 변이 바로 세운 좌표의 한 행에 모이지 않는다.
    토막마다 행을 조금씩 밀어(전단) 기울어진 변이 한 행에 오도록 한 단면을 쓰면, 나머지 계산은 그대로 쓸 수 있다.
    """

    def __init__(self, base: AxisProfile) -> None:
        self.base = base
        self.slopes_deg = np.arange(-SIDE_SLOPE_RANGE_DEG, SIDE_SLOPE_RANGE_DEG + 1e-6, SIDE_SLOPE_STEP_DEG)
        self.zero = int(np.argmin(np.abs(self.slopes_deg)))
        self.slopes_deg[self.zero] = 0.0
        self.reference = base.step_z.shape[1] * base.segment_px / 2.0  # 기울기의 기준 위치 (길이 방향 가운데)
        self.cache = {self.zero: base}

    def slope(self, index: int) -> float:
        """기울기 번호 → 기울기 (길이 1픽셀당 위치 변화)."""
        return float(np.tan(np.radians(self.slopes_deg[index])))

    def get(self, index: int) -> AxisProfile:
        """기울기 번호의 단면 (처음이면 만든다)."""
        # CASE: 아직 만들지 않음
        if index not in self.cache:
            self.cache[index] = shear_profile(self.base, self.slope(index), self.reference)
        return self.cache[index]

    def position_at(self, candidate: tuple, along: float) -> float:
        """후보 변(기준 위치에서의 위치, 기울기 번호)이 길이 방향 along에서 지나는 위치."""
        position, index = candidate
        return position + self.slope(index) * (along - self.reference)


def shear_profile(base: AxisProfile, slope: float, reference: float) -> AxisProfile:
    """단면을 토막마다 밀어 기울기 slope인 선이 한 행에 오게 한다. 새 단면의 r행·j토막 = 원래 (r + 밀기_j)행·j토막."""
    length, segments = base.valid.shape
    centers = (np.arange(segments) + 0.5) * base.segment_px - 0.5
    shifts = np.round(slope * (centers - reference)).astype(np.int64)
    rows = np.arange(length)[:, None] + shifts[None, :]
    inside = (rows >= 0) & (rows < length)
    rows = np.clip(rows, 0, length - 1)
    columns = np.arange(segments)[None, :]
    step_z = np.where(inside[..., None], base.step_z[rows, columns], 0.0).astype(np.float32)
    valid = base.valid[rows, columns] & inside
    total_z = step_z.sum(axis=1) / np.sqrt(np.maximum(valid.sum(axis=1), 1))[:, None]
    sheared = AxisProfile(step_z=step_z, valid=valid, total_z=total_z, segment_px=base.segment_px, noise=base.noise, cover_lab=base.cover_lab)
    sheared.means = base.means[rows, columns]
    sheared.full = base.full[rows, columns] & inside
    sheared.distance = base.distance[rows, columns]
    sheared.ink = np.where(inside, base.ink[rows, columns], 0.0)
    sheared.first_valid, sheared.last_valid = base.first_valid, base.last_valid
    sheared.line_first, sheared.line_last, sheared.pixel_distance = base.line_first, base.line_last, base.pixel_distance
    sheared.shifts = shifts
    return sheared


def side_candidates(family: ProfileFamily, low_side: bool, px_per_mm: float) -> list:
    """한 방향의 변 후보 (기준 위치에서의 위치, 기울기 번호)들을 고른다 (변 전체 길이로 검사해 통과한 것 먼저, 센 순서).

    변 전체 길이로 검사하면 다른 변 후보와 만나는 범위를 몰라 조금 다를 수 있으므로, 통과하지 못한 것도 뒤에 조금 남긴다.
    가까운 위치의 후보는 기울기가 달라도 가장 센 것 하나만 남긴다.
    """
    peaks = []
    for index in range(len(family.slopes_deg)):
        profile = family.get(index) if index == family.zero else None
        # CASE: 기울인 단면 → 세기만 먼저 빠르게 잰다 (후보가 되면 그때 단면 전체를 만든다)
        if profile is None:
            strength = sheared_strength(family.base, family.slope(index), family.reference)
        else:
            strength = np.linalg.norm(profile.total_z, axis=1)
        peaks += [(float(strength[position]), position, index) for position in find_peaks(strength, px_per_mm)]
    peaks.sort(reverse=True)
    gap = max(1, int(round(CANDIDATE_GAP_MM * px_per_mm)))
    taken = []
    passed, others = [], []
    for _, position, index in peaks:
        # CASE: 이미 고른 후보 가까이 (기울기만 조금 다른 같은 변) → 건너뜀
        if any(abs(position - other) <= gap for other in taken):
            continue
        taken.append(position)
        profile = family.get(index)
        extent = seen_extent(profile, position)
        # CASE: 경계가 보이는 범위로 검사해 통과 (작은 종이는 이미지 전체 길이로 재면 지지율이 낮게 나오므로)
        if extent is not None and examine_side(profile, low_side, position, extent, px_per_mm) is not None:
            passed.append((position, index))
        # CASE: 통과하지 못함 → 예비 후보
        elif len(others) < CANDIDATES_PER_SIDE // 2:
            others.append((position, index))
        # CASE: 충분히 모음
        if len(passed) >= CANDIDATES_PER_SIDE:
            break
    return passed + others


def seen_extent(profile: AxisProfile, position: int) -> slice | None:
    """변 후보의 경계가 보이는 첫 토막부터 마지막 토막까지. 너무 짧으면 None."""
    direction = profile.total_z[position]
    size = float(np.linalg.norm(direction))
    # CASE: 세기가 없음
    if size == 0:
        return None
    window = profile.step_z[max(0, position - 2):position + 3]
    projections = window @ (direction / size)
    best_rows = np.argmax(projections, axis=0)
    columns = np.arange(projections.shape[1])
    absolute = np.linalg.norm(window[best_rows, columns] * profile.noise, axis=1)
    seen = ((projections[best_rows, columns] >= SEGMENT_EDGE_Z) & (absolute >= SEGMENT_EDGE_MIN_STEP)
            & profile.valid[max(0, position - 2):position + 3].any(axis=0))
    indices = np.flatnonzero(seen)
    # CASE: 보이는 토막이 적음
    if len(indices) < SIDE_MIN_SEGMENTS:
        return None
    return slice(int(indices[0]), int(indices[-1]) + 1)


def sheared_strength(base: AxisProfile, slope: float, reference: float) -> np.ndarray:
    """기울기 slope로 밀었을 때 행마다 토막 계단을 더한 세기 (단면 전체를 만들지 않고)."""
    length, segments = base.valid.shape
    centers = (np.arange(segments) + 0.5) * base.segment_px - 0.5
    shifts = np.round(slope * (centers - reference)).astype(np.int64)
    rows = np.arange(length)[:, None] + shifts[None, :]
    inside = (rows >= 0) & (rows < length)
    rows = np.clip(rows, 0, length - 1)
    columns = np.arange(segments)[None, :]
    step_z = np.where(inside[..., None], base.step_z[rows, columns], 0.0)
    counts = (base.valid[rows, columns] & inside).sum(axis=1)
    return np.linalg.norm(step_z.sum(axis=1), axis=1) / np.sqrt(np.maximum(counts, 1))


def line_intersection(horizontal: tuple, vertical: tuple) -> tuple:
    """가로 변 y = a + m·(x - rx) 와 세로 변 x = b + n·(y - ry)의 교점 (x, y). 인자는 (a, m, rx)와 (b, n, ry)."""
    a, m, rx = horizontal
    b, n, ry = vertical
    x = (b + n * (a - m * rx - ry)) / max(1.0 - n * m, 1e-6)
    return x, a + m * (x - rx)


def polygon_area(points: list) -> float:
    """다각형 넓이 (신발끈 공식)."""
    array = np.array(points)
    return 0.5 * float(abs(np.dot(array[:, 0], np.roll(array[:, 1], -1)) - np.dot(array[:, 1], np.roll(array[:, 0], -1))))


def fit_outline(work_bgr: np.ndarray, px_per_mm: float, angle_deg: float | None = None, hint_angles: tuple = ()) -> OutlineFit:
    """작업 이미지에서 문서 외곽 사각형을 맞춘다.

    angle_deg를 주면 그 기울기로만 맞춘다. 아니면 기울기 후보들(스스로 찾은 것 + hint_angles, 예: 지금 방식이 찾은 기울기)로
    각각 맞춰 보고, 확실한 것 중 가장 큰 사각형을 고른다. 가장 또렷한 기울기로 확실한 사각형이 나오고 다른 힌트가 없으면 거기서 멈춘다.
    """
    evidences = prepare_evidences(work_bgr, px_per_mm)
    # CASE: 기울기를 받음 → 그 기울기로만 (덮개 가설은 모두 본다)
    if angle_deg is not None:
        order = [float(angle_deg)]
        hints = []
    else:
        found = search_angles(evidences[0].lab, px_per_mm)
        hints = [float(angle) for angle in hint_angles
                 if all(abs((angle - other + 45.0) % 90.0 - 45.0) >= SAME_ANGLE_DEG for other in found[:1])]
        order = found[:1] + hints + found[1:]
    best = None
    for evidence in evidences:
        for number, angle in enumerate(order):
            fit, area = fit_at_angle(evidence, angle, px_per_mm)
            key = fit_rank(fit, area)
            # CASE: 지금까지 중 가장 나은 결과
            if best is None or key > best[0]:
                best = (key, fit)
            # CASE: 이 덮개 가설에서 첫 기울기로 확실한 사각형을 찾았고 확인할 힌트가 없음 → 이 가설의 다른 기울기는 보지 않는다
            if number == 0 and fit.confident and not hints:
                break
    return best[1]


def fit_rank(fit: OutlineFit, area: float) -> tuple:
    """덮개 가설·기울기 후보마다 맞춘 결과를 견주는 순위 (큰 것이 낫다).

    확실한 것 → 사각형 바깥이 덮개 색으로 설명되는 것 → 변 지지율 평균이 높은 것 (0.1 단위) → 큰 사각형 순.
    같은 덮개 가설 안에서는 큰 사각형을 고르지만, 가설끼리는 넓이만으로 견주면 덮개 일부를 종이로 본 가설이 이기므로
    바깥 설명과 지지율을 먼저 본다.
    """
    # CASE: 사각형을 못 찾음
    if fit.quad is None:
        return (False, False, -1.0, 0.0)
    mean_support = float(np.mean([side.support for side in fit.sides.values()]))
    return (fit.confident, fit.outside_cover_ratio >= CONFIDENT_OUTSIDE_COVER_RATIO, round(mean_support, 1), area)


def fit_at_angle(evidence: Evidence, angle: float, px_per_mm: float) -> tuple:
    """정한 기울기로 외곽 사각형을 맞춘다. 돌려주는 값: (OutlineFit, 자를 선 사각형 넓이 (못 찾으면 0))"""
    rotated_lab, valid, frame = rotate_to_frame(evidence.lab, angle)
    rotated_distance = cv2.warpAffine(evidence.cover_distance, frame.matrix, frame.size, flags=cv2.INTER_LINEAR)
    rotated_ink = cv2.warpAffine(evidence.ink, frame.matrix, frame.size, flags=cv2.INTER_NEAREST) > 0
    families = {}
    for horizontal in (True, False):
        profile = axis_profile(rotated_lab, valid, px_per_mm, horizontal, rotated_distance, rotated_ink)
        profile.cover_lab = evidence.cover_lab
        families[horizontal] = ProfileFamily(profile)
    candidates = {
        "top": side_candidates(families[True], True, px_per_mm),
        "bottom": side_candidates(families[True], False, px_per_mm),
        "left": side_candidates(families[False], True, px_per_mm),
        "right": side_candidates(families[False], False, px_per_mm),
    }
    # 이미지 끝 변 후보: 위치는 길이 범위에 따라 달라지므로, 크기 비교·다른 변 범위에는 이미지 전체의 가장 바깥 위치를 쓴다
    nominal_edge = {
        "top": int(families[True].base.line_first.min()), "bottom": int(families[True].base.line_last.max()),
        "left": int(families[False].base.line_first.min()), "right": int(families[False].base.line_last.max()),
    }
    for side in SIDE_NAMES:
        horizontal = side in ("top", "bottom")
        candidates[side] = [(IMAGE_EDGE, families[horizontal].zero)] + candidates[side]
    min_size = MIN_DOCUMENT_MM * px_per_mm
    checks = {}

    def nominal(side: str, candidate: tuple) -> tuple:
        """후보를 (기준 위치에서의 위치, 기울기 번호)로 (이미지 끝 변 후보는 이미지 전체의 가장 바깥)."""
        return (nominal_edge[side], candidate[1]) if candidate[0] == IMAGE_EDGE else candidate

    def line_of(side: str, candidate: tuple, inner_shadow_px: float = 0.0) -> tuple:
        """후보 변을 교점 계산용 (위치, 기울기, 기준 위치)로. 변 안쪽 그림자 폭만큼 안쪽으로 옮길 수 있다."""
        family = families[side in ("top", "bottom")]
        position, index = nominal(side, candidate)
        inward = 1 if side in ("top", "left") else -1
        return position + inward * inner_shadow_px, family.slope(index), family.reference

    def corners_of(lines: dict) -> dict:
        """네 변의 교점 (바로 세운 좌표)."""
        return {
            "top_left": line_intersection(lines["top"], lines["left"]), "top_right": line_intersection(lines["top"], lines["right"]),
            "bottom_right": line_intersection(lines["bottom"], lines["right"]), "bottom_left": line_intersection(lines["bottom"], lines["left"]),
        }

    def check(side: str, candidate: tuple, cross_start: int, cross_end: int) -> tuple | None:
        """변 후보 하나를 사각형 범위로 검사한다 (같은 범위는 한 번만). 돌려주는 값: (위치, SideCheck) 또는 None"""
        horizontal = side in ("top", "bottom")
        family = families[horizontal]
        low_side = side in ("top", "left")
        # CASE: 이미지 끝 변 후보 → 범위 안에서 이미지가 가장 바깥까지 나간 곳 (픽셀 단위 범위로 한 번만)
        if candidate[0] == IMAGE_EDGE:
            key = (side, candidate, cross_start, cross_end)
            if key not in checks:
                checks[key] = examine_image_edge(family.base, low_side, cross_start, cross_end, px_per_mm)
            return checks[key]
        profile = family.get(candidate[1])
        extent = segment_range(cross_start, cross_end, profile.segment_px, profile.step_z.shape[1])
        key = (side, candidate, extent.start, extent.stop)
        # CASE: 아직 검사하지 않음
        if key not in checks:
            result = examine_side(profile, low_side, candidate[0], extent, px_per_mm)
            checks[key] = None if result is None else (candidate[0], result)
        return checks[key]

    best = None
    passing = 0
    for top in candidates["top"]:
        for bottom in candidates["bottom"]:
            # CASE: 위아래가 뒤집혔거나 너무 가까움
            if nominal("bottom", bottom)[0] - nominal("top", top)[0] < min_size:
                continue
            for left in candidates["left"]:
                for right in candidates["right"]:
                    # CASE: 좌우가 뒤집혔거나 너무 가까움
                    if nominal("right", right)[0] - nominal("left", left)[0] < min_size:
                        continue
                    chosen_candidates = {"top": top, "bottom": bottom, "left": left, "right": right}
                    corners = corners_of({side: line_of(side, chosen_candidates[side]) for side in SIDE_NAMES})
                    # 변마다 길이 방향 범위 = 이웃한 두 변과 만나는 곳 사이
                    crosses = {
                        "top": (corners["top_left"][0], corners["top_right"][0]), "bottom": (corners["bottom_left"][0], corners["bottom_right"][0]),
                        "left": (corners["top_left"][1], corners["bottom_left"][1]), "right": (corners["top_right"][1], corners["bottom_right"][1]),
                    }
                    sides = {}
                    # 경계 변을 먼저 검사하고, 이미지 끝 변은 이웃한 경계 변의 자를 선 사이에서 검사한다 (이웃 변 그림자 띠를 빼려고)
                    order = sorted(SIDE_NAMES, key=lambda name: chosen_candidates[name][0] == IMAGE_EDGE)
                    for side in order:
                        candidate = chosen_candidates[side]
                        cross = [int(round(crosses[side][0])), int(round(crosses[side][1]))]
                        # CASE: 이미지 끝 변 → 이웃한 변 중 이미 찾은 경계 변의 자를 선으로 범위를 좁힌다
                        if candidate[0] == IMAGE_EDGE:
                            neighbors = ("left", "right") if side in ("top", "bottom") else ("top", "bottom")
                            for index, neighbor in enumerate(neighbors):
                                # CASE: 이웃 변을 경계로 찾음 → 그 자를 선 (기준 위치 기준)
                                if neighbor in sides and not sides[neighbor][1].image_edge:
                                    inward = 1 if neighbor in ("top", "left") else -1
                                    cross[index] = int(round(sides[neighbor][0] + inward * sides[neighbor][1].inner_shadow_mm * px_per_mm))
                        result = check(side, candidate, max(0, cross[0]), cross[1])
                        # CASE: 이 변이 종이 끝이 아님 → 이 사각형은 쓰지 않는다
                        if result is None:
                            break
                        sides[side] = result
                    # CASE: 네 변을 모두 통과하지 못함 / 네 변이 같은 종이를 둘러싸지 않음 (조명으로 어두워진 덮개, 덮개 안의 선 등)
                    if len(sides) < 4 or not sides_match_paper(sides):
                        continue
                    passing += 1
                    # 크기는 자를 선(변 안쪽 그림자를 뺀 선) 기준
                    crop_lines = {side: line_of(side, (sides[side][0], chosen_candidates[side][1]), sides[side][1].inner_shadow_mm * px_per_mm)
                                  for side in SIDE_NAMES}
                    crop_corners = corners_of(crop_lines)
                    area = polygon_area([crop_corners[name] for name in ("top_left", "top_right", "bottom_right", "bottom_left")])
                    mean_support = float(np.mean([value[1].support for value in sides.values()]))
                    well_supported = all(value[1].support >= CONFIDENT_SUPPORT for value in sides.values())
                    image_edges = sum(1 for value in sides.values() if value[1].image_edge)
                    key = (well_supported, round(area), -image_edges, mean_support)
                    # CASE: 지금까지 중 가장 나은 사각형: 네 변이 모두 또렷한 것 먼저, 그중 가장 큰 것 (같으면 이미지 끝 변이 적고 지지율이 높은 쪽).
                    # 또렷한 변 바로 바깥을 지나는 흐린 가짜 선(그림자 꼬리를 비스듬히 가로지르는 선 등)이 넓이만으로 이기지 않게 한다
                    if best is None or key > best[0]:
                        best = (key, sides, chosen_candidates, crosses)

    # CASE: 조건을 통과한 사각형이 없음 → 확실하지 않은 결과로 돌려준다
    if best is None:
        return OutlineFit(angle_deg=angle, quad=None, confident=False, reasons=["조건을 통과한 사각형 없음"], candidate_count=0), 0.0

    _, chosen, chosen_candidates, crosses = best
    inverse = invert_affine(frame.matrix)
    lines = {}
    side_fits = {}
    for side, (position, result) in chosen.items():
        horizontal = side in ("top", "bottom")
        family = families[horizontal]
        cross = crosses[side]
        # CASE: 이미지 끝 변 → 이미지가 가장 바깥까지 나간 곳을 지나는 곧은 선
        if result.image_edge:
            line = straight_line(position, cross, horizontal, inverse)
        # CASE: 경계를 찾은 변 → 토막마다 정밀하게 다시 찾는다
        else:
            line = refine_side_line(family.get(chosen_candidates[side][1]), side, position, cross, result, inverse, px_per_mm)
        lines[side] = line
        side_fits[side] = SideFit(side, "image_edge" if result.image_edge else "edge", line, result.support, result.outside_gap_mm,
                                  result.inner_shadow_mm, result.paper_visible)
    quad = corners_from_lines(lines)
    reasons = []
    outside_ratio = outside_cover_ratio(evidence, quad, chosen) if quad is not None else 0.0
    inside_ratio = inside_cover_ratio(evidence, quad) if quad is not None else 1.0
    paper_visible_somewhere = any(fit.paper_visible for fit in side_fits.values() if fit.kind == "edge")
    # CASE: 지지율이 낮은 변이 있음
    if any(fit.support < CONFIDENT_SUPPORT for fit in side_fits.values()):
        reasons.append("지지율 낮은 변 있음")
    # CASE: 꼭짓점을 만들 수 없음
    if quad is None:
        reasons.append("꼭짓점을 만들 수 없음")
    # CASE: 사각형 바깥에 덮개 색이 아닌 곳이 많음 (덮개 색을 잘못 골랐거나, 문서 안의 그림을 문서로 봄, 다른 종이가 있음)
    elif outside_ratio < CONFIDENT_OUTSIDE_COVER_RATIO:
        reasons.append(f"사각형 바깥이 덮개 색이 아님 ({outside_ratio:.2f})")
    # CASE: 종이가 덮개와 구별되는데 사각형 안에 덮개 색이 많음 (덮개를 품은 사각형)
    if quad is not None and paper_visible_somewhere and inside_ratio > CONFIDENT_INSIDE_COVER_MAX:
        reasons.append(f"사각형 안에 덮개 색이 많음 ({inside_ratio:.2f})")
    fit = OutlineFit(angle_deg=angle_from_sides(side_fits, angle), quad=quad, sides=side_fits, confident=not reasons, reasons=reasons,
                     candidate_count=passing, outside_cover_ratio=outside_ratio, inside_cover_ratio=inside_ratio,
                     side_candidates={side: (chosen[side][0], float(families[side in ("top", "bottom")].slopes_deg[chosen_candidates[side][1]]))
                                      for side in SIDE_NAMES})
    return fit, float(best[0][1])


def outside_cover_ratio(evidence: Evidence, quad: np.ndarray, sides: dict) -> float:
    """사각형 바깥(이미지 안)에서 덮개 색으로 설명되는 픽셀 비율.

    덮개 색 기준은 변 검사와 같게, 덮개 모형 거리 3 이하 또는 사각형 안 종이까지 거리의 절반 이하.
    변 바로 바깥의 그림자 띠(변 검사에서 잰 폭 + 1mm)는 세지 않는다.
    """
    shape = evidence.cover_distance.shape
    inside = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(quad).astype(np.int32)], 255)
    gaps = [value[1].outside_gap_mm for value in sides.values() if value[1].outside_gap_mm is not None]
    margin = int(round(((max(gaps) if gaps else 0.0) + 1.0) * evidence.px_per_mm))
    near = cv2.dilate(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1)))
    outside = near == 0
    # CASE: 사각형이 이미지 거의 전체 → 바깥이 없어 잴 수 없음 (설명할 것이 없음)
    if outside.sum() < OUTSIDE_RATIO_MIN_PIXELS:
        return 1.0
    papers = [value[1].paper_lab for value in sides.values() if value[1].paper_lab is not None]
    inside_distance = float(np.median(evidence.cover_distance[inside > 0]))
    limit = max(COVER_MAX_DISTANCE, COVER_RELATIVE_DISTANCE * inside_distance) if papers else COVER_MAX_DISTANCE
    explained = evidence.cover_distance[outside] <= limit
    # CASE: 종이 색을 앎 → 덮개 모형에서 벗어났어도 종이보다 덮개 평균 색에 훨씬 가까운 픽셀은 덮개로 본다 (변 검사와 같은 기준)
    if papers:
        colors = evidence.lab[outside]
        to_cover = np.linalg.norm(colors - evidence.cover_lab, axis=1)
        to_paper = np.linalg.norm(colors - np.median(np.array(papers), axis=0), axis=1)
        explained |= (to_cover <= COVER_RELATIVE_MAX_DELTA_E) & (to_cover <= COVER_RELATIVE_DISTANCE * to_paper)
    return float(explained.mean())


def inside_cover_ratio(evidence: Evidence, quad: np.ndarray) -> float:
    """사각형 안(이미지 안, 변에서 3mm 안쪽)에서 덮개 색(덮개 모형 거리 3 이하)인 픽셀 비율."""
    shape = evidence.cover_distance.shape
    inside = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(quad).astype(np.int32)], 255)
    inset = max(1, int(round(3.0 * evidence.px_per_mm)))
    inside = cv2.erode(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset + 1, 2 * inset + 1))) > 0
    # CASE: 안쪽이 거의 없음
    if inside.sum() < OUTSIDE_RATIO_MIN_PIXELS:
        return 1.0
    return float((evidence.cover_distance[inside] <= COVER_MAX_DISTANCE).mean())


def angle_from_sides(side_fits: dict, frame_angle: float) -> float:
    """맞춘 변들로 문서 기울기를 정한다: 위·아래 변과 왼쪽·오른쪽 변 중 더 나란한 쌍의 평균 (사다리꼴은 나란한 두 변 기준).

    쌍을 이루지 못하면 경계를 찾은 변들의 평균, 그것도 없으면 단면을 만든 기울기를 쓴다.
    """
    angles = {name: side_angle_deg(fit.line.direction, name) for name, fit in side_fits.items() if fit.kind == "edge" and fit.line is not None}
    pairs = [(abs(angles[first] - angles[second]), (angles[first] + angles[second]) / 2.0)
             for first, second in (("top", "bottom"), ("left", "right")) if first in angles and second in angles]
    # CASE: 나란한 쌍이 있음 → 더 나란한 쌍
    if pairs:
        return float(min(pairs)[1])
    # CASE: 경계 변만 몇 개 있음 → 그 평균
    if angles:
        return float(np.mean(list(angles.values())))
    # CASE: 경계 변이 없음
    return frame_angle


def refine_side_line(profile: AxisProfile, side: str, position: int, cross: tuple, check: SideCheck, inverse: np.ndarray,
                     px_per_mm: float) -> Line:
    """고른 변을 토막마다 정밀하게 다시 찾아 자를 선을 직선으로 맞춘다 (작업 이미지 좌표로 돌려준다).

    변 안쪽에 그림자가 걸쳐 있고 그림자와 종이 사이 계단이 또렷하면 그 계단을 찾는다.
    또렷하지 않으면(종이 위에서 서서히 옅어지는 그림자) 찾은 변에서 그림자 폭만큼 안쪽으로 옮긴 선을 쓴다.
    기울여 놓은 단면이면 토막마다 민 만큼 되돌려 원래 좌표의 점으로 맞춘다.
    """
    horizontal = side in ("top", "bottom")
    low_side = side in ("top", "left")
    inner_shadow_px = check.inner_shadow_mm * px_per_mm
    inward = 1 if low_side else -1
    shifts = profile.shifts if profile.shifts is not None else np.zeros(profile.step_z.shape[1], dtype=np.int64)
    # CASE: 그림자와 종이 사이 계단이 또렷함 → 그 계단 둘레에서 찾고, 종이 위 그림자 폭만큼만 더 옮긴다
    if check.paper_edge_direction is not None:
        paper_edge_px = check.paper_edge_mm * px_per_mm
        center = int(round(position + inward * paper_edge_px))
        direction = check.paper_edge_direction
        shift = inward * (inner_shadow_px - paper_edge_px)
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
        # CASE: 이 토막에서는 경계가 안 보임 (잡음 대비 작거나 계단 자체가 아주 작음)
        if peak < SEGMENT_EDGE_Z or np.linalg.norm(profile.step_z[low + index, segment] * profile.noise) < SEGMENT_EDGE_MIN_STEP:
            continue
        offset = 0.0
        # CASE: 양옆 값이 있으면 포물선으로 봉우리 위치를 세밀하게 잡는다
        if 0 < index < len(values) - 1 and np.isfinite(values[index - 1]) and np.isfinite(values[index + 1]):
            denominator = values[index - 1] - 2 * peak + values[index + 1]
            offset = 0.5 * (values[index - 1] - values[index + 1]) / denominator if denominator < 0 else 0.0
        along = (segment + 0.5) * profile.segment_px - 0.5
        points.append((along, low + index + offset + shifts[segment]))
    # CASE: 정밀하게 찾은 점이 2개 미만 → 후보 위치의 선 (기울인 단면이면 그 기울기로)
    if len(points) < 2:
        middle = extent.start + (extent.stop - extent.start) // 2
        segment_indices = [max(0, min(segments - 1, value)) for value in (extent.start, max(extent.start, extent.stop - 1), middle)]
        points = [((index + 0.5) * profile.segment_px - 0.5, center + shifts[index]) for index in segment_indices]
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
