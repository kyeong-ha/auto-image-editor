"""2차 탐색 모델: 문서 외곽 사각형 맞추기 (2026-11-01 시험용으로 만들고 2026-11-02부터 처리 흐름에서 1차 탐색 모델 다음에 씀:
pipeline.choose_search_model).

1차 탐색 모델(first_search_model)은 색으로 종이 영역을 먼저 가려낸 뒤 그 테두리에서 변을 찾는다. 색으로 가려내기가 틀리면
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

from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .crop_planner import make_rotated_frame
from .geometry import Line, invert_affine, side_angle_deg, transform_points
from .first_search_model import (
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
# 외곽 찾기는 이 해상도(1픽셀 = mm, 150dpi의 절반)로 줄인 이미지에서 하고, 고른 네 변만 작업 해상도에서 다시 잰다
SEARCH_PIXEL_MM = 0.34
# 작업 해상도에서 다시 잴 때 줄인 이미지에서 찾은 계단 위치 둘레에서 찾는 범위 (± mm), 변 둘레 띠의 바깥 폭 (mm)
REMEASURE_SEARCH_MM = 0.6
REMEASURE_OUTSIDE_MM = 3.0
# 확실한 사각형이 다른 결과의 이 배 넘게 큰 사각형 안(± mm)에 있으면 그 사이가 종이 색인지 본다 (종이 안의 그림·표)
CONTAINMENT_MIN_AREA_RATIO = 1.1
CONTAINMENT_TOLERANCE_MM = 1.0
# 기울기 찾기 단계: (축소 해상도 1픽셀 = mm, 앞 단계 각도 둘레 찾는 범위 ± 도 (None = 전체), 간격 도).
# 마지막 기울기는 맞춘 변으로 정하므로 여기서는 변 기울기 후보(±3.2°) 안에만 들면 된다
ANGLE_SEARCH_STAGES = ((2.0, None, 2.0), (1.0, 1.6, 0.4), (0.68, 0.2, 0.1))
# 또렷함을 잴 때 토막 하나의 계단 크기 상한 (잡음의 배수). 경계가 '얼마나 진한가'보다 '얼마나 길게 한 줄로 이어지는가'를 보려는 것
# (상한이 없으면 포스트잇·그림처럼 작아도 대비가 큰 사각형이, 덮개와 색이 비슷한 종이의 긴 변과 글자 줄을 이겨 기울기를 가져간다)
SHARPNESS_STEP_Z_CAP = 6.0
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
# 방향마다 남기는 변 후보 수: 검사를 통과한 것 중 센 순서, 가장 바깥쪽부터, 통과하지 못한 예비 후보
CANDIDATES_STRONGEST = 8
CANDIDATES_OUTERMOST = 6
CANDIDATES_FAILED = 4
# 가장 바깥쪽 후보는 경계가 보이는 길이(첫 토막 ~ 마지막 토막)가 이 이상인 것만 (mm).
# 바깥쪽 후보는 글자 줄보다 약한 긴 종이 끝(흰 덮개 위 흰 종이)을 잡으려는 것이라, 덮개 위의 짧고 약한 선이 자리를 차지하지 않게 한다
OUTERMOST_MIN_EXTENT_MM = 80.0
# 후보를 고를 때 센 순서·바깥쪽 순서마다 검사해 보는 봉우리 수의 상한
CANDIDATE_EXAMINE_LIMIT = 40
# 덮개 색을 재는 이미지 가장자리 띠 폭 (mm), 같은 덮개로 합치는 색 차이 (ΔE), 덮개 가설로 쓰는 최소 비율 (가장자리 띠 중)
COVER_BAND_MM = 1.5
COVER_MERGE_DELTA_E = 3.0
# 조명을 고친 뒤 덮개 색 분산을 다시 잴 때 덮개로 보는 색 차이 (ΔE)
COVER_NEAR_DELTA_E = 6.0
COVER_HYPOTHESIS_MIN_SHARE = 0.1
# 덮개 가설(가장 많이 보이는 것 말고)은 이미지 끝 두 곳 이상에서 각각 이 길이(mm) 넘게 보여야 한다.
# 한 끝에만 고르게 보이는 색은 스캐너 유리 바깥 띠 같은 것이라 덮개가 아니다 (진짜 덮개는 종이를 둘러싸 여러 끝에 보인다)
COVER_HYPOTHESIS_SIDE_MIN_MM = 20.0
# 그 길이를 셀 때 그 색으로 보는 범위 (가장 가까운 가설이면서 이 ΔE 안)
COVER_HYPOTHESIS_SIDE_DELTA_E = 4.0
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
# 바깥 덮개가 시작되는 곳의 색이 안쪽 종이 색과 이 ΔE 안이고, 덮개 평균 색까지는 그 이 배 넘게 멀면 바깥도 같은 종이다
# (종이와 덮개 색이 비슷한 미농지에서 종이 위에 인쇄된 가로줄을 변으로 잡던 문제. 흰 덮개 위 흰 종이는 덮개 평균 색도 종이와
#  가까워 해당하지 않는다)
OUTSIDE_SAME_PAPER_DELTA_E = 1.5
OUTSIDE_SAME_PAPER_RATIO = 3.0
# 바깥 검사: 변에서 이 범위(mm) 안에서 덮개 색이 시작되어야 한다 (그 사이는 그림자). 덮개 색 판정 창 폭 (mm)
OUTSIDE_COVER_START_MM = (1.0, 8.0)
COVER_WINDOW_MM = 2.0
# 덮개 색으로 보는 기준 (덮개 색에서의 마할라노비스 거리 중앙값)
COVER_MAX_DISTANCE = 3.0
# 덮개 색 모형에서 조금 벗어나도 (조명·얼룩), 안쪽 종이까지 거리의 이 비율 안이면 덮개로 본다 (덮개 평균 색과 이 ΔE 안에서)
COVER_RELATIVE_DISTANCE = 0.5
COVER_RELATIVE_MAX_DELTA_E = 12.0
# 상대 기준으로 덮개로 보는 덮개 모형 거리의 상한 (안쪽이 진한 그림이면 그 절반이 커져 종이도 덮개로 보게 되므로)
COVER_RELATIVE_DISTANCE_CAP = 6.0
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
# 변 위에 다른 물체(포스트잇·테이프 등)가 걸친 토막: 변에서 이 범위(mm) 바깥 띠와 안쪽 띠가 서로 같은 색(ΔE 6 이하)이고
# 둘 다 덮개 모형 거리가 이보다 큼. 이런 토막은 경계가 '없는' 것이 아니라 '가려진' 것이라 위 지지율을 셀 때 뺀다
OCCLUDER_BAND_MM = (1.0, 3.0)
OCCLUDER_MIN_DISTANCE = 6.0
# 지지율을 셀 때 변 후보 위치 둘레에서 보는 폭 (± mm, 최소 1픽셀)
SUPPORT_WINDOW_MM = 0.35
# 변 하나로 인정하는 최소 지지율 (경계가 보이는 토막 비율), 지지율을 낼 최소 토막 수
SIDE_MIN_SUPPORT = 0.5
SIDE_MIN_SEGMENTS = 3
# 이미지 끝에 걸린 변: 이미지 끝 바로 안쪽 띠(mm)가 종이 색인 토막이 이 비율 이상이면 종이가 이미지 밖으로 이어진다고 본다
IMAGE_EDGE_STRIP_MM = (0.5, 2.5)
IMAGE_EDGE_MIN_TOUCH = 0.6
# 한 줄씩 볼 때는 이미지 끝 바로 안쪽 이 폭(mm)만 본다 (종이 끝과 이미지 끝 사이에 좁은 덮개 틈이 있는 줄을 빼려고)
IMAGE_EDGE_PIXEL_STRIP_MM = 0.7
# 이미지 끝 변을 검사할 때 길이 범위를 이 단위(mm)로 묶어 같은 범위는 한 번만 검사한다
IMAGE_EDGE_RANGE_UNIT_MM = 2.0
# 이미지 끝 변 후보 표시 (위치 대신 씀)
IMAGE_EDGE = -1
# 변마다 따로 찾는 기울기 범위 (바로 세운 좌표에서 ± 도)와 간격. 사다리꼴 변·찢어지거나 휜 변
SIDE_SLOPE_RANGE_DEG = 3.2
SIDE_SLOPE_STEP_DEG = 0.2
# 기울인 봉우리는 같은 자리의 기울이지 않은 세기보다 이 배 이상 셀 때만 후보로 본다
SLOPE_GAIN = 1.1
# 후보마다 이 범위(± 도) 안에서 가장 잘 모이는 기울기로 다시 고른다
LOCAL_SLOPE_DEG = 0.6
# 봉우리는 (위치 ± 후보 간격, 기울기 ± 이 칸) 안에서 가장 세야 후보로 본다
# (다른 각도의 사각형(포스트잇 등)의 변은 기울기마다 다른 위치에서 비스듬히 지나며 봉우리를 만들어 후보 자리를 차지한다.
#  진짜 변은 제 기울기에서 가장 세고, 비스듬히 지난 봉우리는 이웃 기울기 쪽이 더 세다)
PEAK_SLOPE_NEIGHBORS = 1
# 가까운(후보 간격 안) 봉우리라도 계단 방향이 반대이고 세기가 더 센 쪽의 이 비율 이상이면 다른 경계로 보고 둘 다 남긴다
# (종이 끝이 가는 어두운 선으로 보이면 선의 바깥·안쪽 계단이 비슷한 세기로 붙는다. 센 경계 옆의 약한 반대 계단은 번짐이다)
OPPOSITE_STEP_MIN_RATIO = 0.3
# 확실하다고 보려면 사각형 바깥의 이 비율 이상이 덮개 색이어야 한다. 바깥이 이보다 적은 픽셀이면 재지 않는다
CONFIDENT_OUTSIDE_COVER_RATIO = 0.9
OUTSIDE_RATIO_MIN_MM2 = 60.0
# 종이가 덮개와 구별되는 문서에서 확실하다고 보려면 사각형 안 덮개 색 비율이 이보다 작아야 한다
CONFIDENT_INSIDE_COVER_MAX = 0.5
# 확실하다고 보는 지지율
CONFIDENT_SUPPORT = 0.6
# 네 변이 모두 경계인 사각형에서 세 변의 기울기가 이 범위(도) 안에서 서로 같은데 한 변만 그 평균과 이만큼(도) 넘게 다르면
# (종이는 거의 정확한 직사각형이라 한 변만 0.7° 넘게 기울 수 없다. 끝으로 갈수록 넓어지는 그림자의 바깥 끝을 변으로 잡은 경우 등)
# 확실하지 않다 (종이 끝을 넘어 붙은 포스트잇·테이프의 테두리를 한 변으로 잡은 경우. 사다리꼴은 두 변이 함께 기울어 해당하지 않는다)
LONE_SIDE_AGREE_DEG = 0.5
LONE_SIDE_OUTLIER_DEG = 0.7
# 이미지 끝에 있는 변(이미지 끝 변, 또는 바깥이 이미지 밖이라 덮개를 잴 수 없는 경계 변)이 이만큼 이상이면 확실하지 않다.
# 문서가 이미지 거의 전체를 덮었다는 뜻이라 덮개를 거의 볼 수 없어 증거가 약하다 (조명으로 갈린 덮개 가설이 이미지 전체를
# 종이로 보는 경우 등). 처리 흐름도 이런 문서는 '이미지 끝에 너무 많이 닿음'으로 검수 대상이다
MAX_BORDER_SIDES = 3
# 문서 최소 크기 (mm)
MIN_DOCUMENT_MM = 40.0
# 사각형 후보를 넓이 순으로 볼 때, 대략 넓이 × 이 값이 이미 찾은 사각형 넓이보다 작으면 그만 본다 (변 기울기로 넓이가 조금 늘 수 있어 여유를 둔다)
AREA_ORDER_SLACK = 1.05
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
    cover_lab: np.ndarray | None = None  # 변 바깥 덮개가 시작되는 곳의 색. 바깥을 잴 수 없으면 None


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
    # 정밀하게 다시 맞출 때 쓰는 값 (외곽을 찾은 이미지 좌표): 계단이 있는 선, 그 선에서 자를 선까지 안쪽으로 옮길 거리, 안쪽 방향
    edge_line: Line | None = None
    crop_shift_mm: float = 0.0
    inward: np.ndarray | None = None
    paper_lab: np.ndarray | None = None  # 변 안쪽 종이 색


@dataclass
class SecondSearchFit:
    """2차 탐색 모델(외곽 맞추기) 결과."""

    angle_deg: float  # 문서 기울기 (crop_planner와 같은 부호)
    quad: np.ndarray | None  # 작업 좌표 꼭짓점 (위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)
    sides: dict = field(default_factory=dict)  # 변 이름 → SideFit
    confident: bool = False  # 네 변을 모두 확실히 찾았는지
    reasons: list = field(default_factory=list)  # 확실하지 않은 이유
    candidate_count: int = 0  # 조건을 통과한 사각형 후보 수
    outside_cover_ratio: float = 0.0  # 사각형 바깥(이미지 안)에서 덮개 색으로 설명되는 비율. 낮으면 덮개 가설이나 사각형이 틀렸다
    inside_cover_ratio: float = 0.0  # 사각형 안에서 덮개 색인 비율. 높으면 사각형이 덮개를 많이 품었다 (흰 덮개 위 흰 종이는 원래 높다)
    side_candidates: dict = field(default_factory=dict)  # 확인용: 변 이름 → 고른 후보 (바로 세운 좌표 위치, 기울기 도)
    frame_angle_deg: float = 0.0  # 외곽을 찾을 때 이미지를 바로 세운 기울기
    evidence: Evidence | None = None  # 외곽을 찾은 덮개 가설의 증거 지도 (작업 해상도에서 다시 잴 때 조명 보정을 다시 씀)


@dataclass
class Evidence:
    """한 번만 계산하는 증거 지도 (작업 이미지 좌표)."""

    lab: np.ndarray  # 조명을 평평하게 고친 Lab (float32)
    cover_distance: np.ndarray  # 덮개 색에서의 마할라노비스 거리
    cover_lab: np.ndarray  # 덮개 평균 색 (Lab)
    cover_inverse_covariance: np.ndarray  # 덮개 색 공분산의 역행렬 (마할라노비스 거리용)
    correction: np.ndarray | None  # 고르지 않은 조명을 고친 양 (Lab에서 뺀 값, 이 이미지 크기). 고르면 None
    scanner_strips: bool  # 이미지 끝에 스캐너 띠가 있어 가렸는지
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
    px_per_mm: float = 1.0  # 단면을 만든 이미지의 mm당 픽셀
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
        correction = None if correction is None else correction.astype(np.float32)
        # CASE: 조명이 고르지 않음 → 덮개 색 변화를 빼서 평평하게 한 뒤 덮개 색 분산을 다시 잰다
        if correction is not None:
            corrected = (lab - correction).astype(np.float32)
            cover_lab, inverse_covariance = cover_statistics(corrected, cover_lab, px_per_mm)
        difference = corrected.reshape(-1, 3) - cover_lab
        squared = np.einsum("ij,jk,ik->i", difference, inverse_covariance, difference)
        distance = np.sqrt(np.maximum(squared, 0)).reshape(lab.shape[:2]).astype(np.float32)
        evidences.append(Evidence(lab=corrected, cover_distance=distance, cover_lab=np.asarray(cover_lab, dtype=np.float32),
                                  cover_inverse_covariance=np.asarray(inverse_covariance, dtype=np.float64), correction=correction,
                                  scanner_strips=cleaned is not work_bgr, ink=ink, px_per_mm=px_per_mm))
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
    # CASE: 가설이 여럿 → 이미지 끝 한 곳에만 보이는 가설(스캐너 띠 등)은 뺀다 (가장 많은 것은 항상 쓴다)
    if len(hypotheses) > 1:
        seen_sides = sides_showing_colors(lab, [center for center, _ in hypotheses], band, px_per_mm)
        hypotheses = [hypothesis for index, hypothesis in enumerate(hypotheses) if index == 0 or seen_sides[index] >= 2]
    return hypotheses


def sides_showing_colors(lab: np.ndarray, centers: list, band: int, px_per_mm: float) -> list:
    """색 묶음마다, 이미지 끝(위·아래·왼쪽·오른쪽) 띠에서 그 색인 자리가 COVER_HYPOTHESIS_SIDE_MIN_MM 넘게 있는 끝의 수.

    끝마다 띠 두께 방향 중앙값 색을 위치마다 구해, 가장 가까운 묶음이면서 그 묶음 색과 ΔE 4 안이면 그 묶음에 센다.
    """
    centers = np.asarray(centers, dtype=np.float32)
    strips = [np.median(lab[:band], axis=0), np.median(lab[-band:], axis=0),
              np.median(lab[:, :band], axis=1), np.median(lab[:, -band:], axis=1)]
    counts = [0] * len(centers)
    for strip in strips:
        distances = np.linalg.norm(strip[:, None, :] - centers[None, :, :], axis=2)
        nearest = np.argmin(distances, axis=1)
        close = distances.min(axis=1) <= COVER_HYPOTHESIS_SIDE_DELTA_E
        for index in range(len(centers)):
            # CASE: 이 끝에서 이 색이 충분히 길게 보임
            if ((nearest == index) & close).sum() > COVER_HYPOTHESIS_SIDE_MIN_MM * px_per_mm:
                counts[index] += 1
    return counts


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
    profile = AxisProfile(step_z=step_z, valid=step_valid, total_z=total_z, segment_px=segment_px, noise=noise.astype(np.float32),
                          px_per_mm=px_per_mm)
    # CASE: 변 검사용 값을 달라고 함
    profile.means = means
    profile.full = full
    any_full = full.any(axis=0)
    profile.first_valid = np.where(any_full, np.argmax(full, axis=0), height + 1)
    profile.last_valid = np.where(any_full, height - 1 - np.argmax(full[::-1], axis=0), -1)
    any_valid = mask.any(axis=0)
    profile.line_first = np.where(any_valid, np.argmax(mask, axis=0), height + 1)
    profile.line_last = np.where(any_valid, height - 1 - np.argmax(mask[::-1], axis=0), -1)
    # CASE: 덮개 거리·잉크를 받음 → 변 검사용 값도 남긴다 (받지 않으면 위치·그림자 폭만 재는 단면)
    if distance is not None:
        profile.distance = np.where(full, segment_means(oriented(distance), mask, segment_px)[0], 0.0).astype(np.float32)
        ink_sum = segment_means(oriented(ink.astype(np.float32)), mask, segment_px)
        profile.ink = (ink_sum[0] * ink_sum[1]).astype(np.float32)
        profile.pixel_distance = oriented(distance)
    return profile


def segment_sharpness(rotated_lab: np.ndarray, valid: np.ndarray, px_per_mm: float) -> float:
    """가로·세로 계단 단면이 얼마나 또렷한지 (기울기가 맞을수록 경계가 한 줄에 모여 커진다).

    변 찾기와 같은 토막 단면(토막마다 계단을 잡음으로 나눔)에서, 토막 계단 크기를 SHARPNESS_STEP_Z_CAP으로 자른 뒤
    행마다 더한 세기 중 큰 것 8개의 합 (가로·세로). 칸 전체가 이미지 안인 토막만 쓰고 단면마다 잡음을 다시 재므로
    덮개 그러데이션·돌린 캔버스 끝에 덜 흔들린다.
    """
    total = 0.0
    for along_rows in (True, False):
        profile = axis_profile(rotated_lab, valid, px_per_mm, along_rows)
        sizes = np.linalg.norm(profile.step_z, axis=2, keepdims=True)
        capped = profile.step_z * np.minimum(1.0, SHARPNESS_STEP_Z_CAP / np.maximum(sizes, 1e-6))
        row_sums = capped.sum(axis=1) / np.sqrt(np.maximum(profile.valid.sum(axis=1), 1))[:, None]
        total += float(np.sort(np.linalg.norm(row_sums, axis=1))[-8:].sum())
    return total


def sharpness_scores(lab: np.ndarray, px_per_mm: float, pixel_mm: float, angles: np.ndarray) -> np.ndarray:
    """이미지를 1픽셀 = pixel_mm로 줄여 각도마다 계단 단면의 또렷함을 잰다."""
    scale = min(1.0, 1.0 / (pixel_mm * px_per_mm))
    small = cv2.resize(lab, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else lab
    scores = []
    for angle in angles:
        rotated, valid, _ = rotate_to_frame(small, float(angle))
        scores.append(segment_sharpness(rotated, valid, px_per_mm * scale))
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


def find_peaks(strength: np.ndarray, brightening: np.ndarray, px_per_mm: float) -> list:
    """세기 단면에서 봉우리 위치들을 센 순서로 찾는다.

    가까운 봉우리는 계단 방향(밝아짐/어두워짐)이 같을 때만 하나로 본다. 종이 끝이 가는 어두운 선으로 보이면
    선의 바깥(어두워짐)과 안쪽(밝아짐) 계단이 1mm 안에 붙는데, 둘은 다른 경계라 둘 다 후보로 남긴다.
    """
    gap = max(1, int(round(CANDIDATE_GAP_MM * px_per_mm)))
    order = np.argsort(strength)[::-1]
    # 방향마다 이미 고른 봉우리의 세기 (고르지 않은 곳은 0)
    taken = {True: np.zeros(len(strength)), False: np.zeros(len(strength))}
    peaks = []
    for position in order:
        # CASE: 기준보다 약함 → 더 볼 필요 없음
        if strength[position] < CANDIDATE_MIN_Z:
            break
        direction = bool(brightening[position])
        nearby = slice(max(0, position - gap), position + gap + 1)
        # CASE: 같은 방향으로 이미 고른 봉우리 가까이, 또는 훨씬 센 반대 방향 봉우리 가까이 → 건너뜀
        if taken[direction][nearby].any() or OPPOSITE_STEP_MIN_RATIO * taken[not direction][nearby].max() > strength[position]:
            continue
        taken[direction][position] = strength[position]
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
    distances = profile.distance if profile.distance is not None else np.zeros(profile.full.shape, dtype=np.float32)
    # CASE: 모든 칸이 이미지 안 → 빠른 중앙값
    if full.all():
        lab_median = np.median(profile.means[rows, extent], axis=1)
        distance_median = np.median(distances[rows, extent], axis=1)
    # CASE: 이미지 밖 칸이 있음 → 그 칸을 빼고 중앙값
    else:
        lab_median = masked_median(profile.means[rows, extent], full)
        distance_median = masked_median(distances[rows, extent][..., None], full)[:, 0]
    usable = full.sum(axis=1) >= max(1, min(SIDE_MIN_SEGMENTS, full.shape[1]) // 2 + 1)
    return lab_median, distance_median, usable


def masked_median(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(행, 칸, 채널) 값에서 행마다 mask가 참인 칸들만의 채널별 중앙값. 쓸 칸이 없는 행은 nan."""
    filled = np.where(mask[..., None], values, np.inf).astype(np.float64)
    ordered = np.sort(filled, axis=1)
    counts = mask.sum(axis=1)
    low = np.clip((counts - 1) // 2, 0, values.shape[1] - 1)
    high = np.clip(counts // 2, 0, values.shape[1] - 1)
    rows = np.arange(values.shape[0])
    median = (ordered[rows, low] + ordered[rows, high]) / 2.0
    median[counts == 0] = np.nan
    return median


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


def support_reach(profile: AxisProfile) -> int:
    """지지율을 셀 때 변 후보 위치 위아래로 보는 행 수."""
    return max(1, int(round(SUPPORT_WINDOW_MM * profile.px_per_mm)))


def side_support(profile: AxisProfile, position: int, extent: slice) -> tuple:
    """변 후보의 지지율(경계가 보이는 토막 비율)과 세기를 잰다. 돌려주는 값: (지지율, 세기, 잴 수 있는 토막 수)"""
    reach = support_reach(profile)
    valid = profile.valid[max(0, position - reach):position + reach + 1, extent].any(axis=0)
    direction = profile.total_z[position]
    size = float(np.linalg.norm(direction))
    # CASE: 잴 수 있는 토막이 없거나 세기가 없음
    if not valid.any() or size == 0:
        return 0.0, 0.0, 0
    seen, projected = seen_segments(profile, position, extent, direction / size)
    seen &= valid
    strength = float(projected[valid].sum() / np.sqrt(valid.sum()))
    return float(seen.sum() / valid.sum()), strength, int(valid.sum())


def seen_segments(profile: AxisProfile, position: int, extent: slice, direction: np.ndarray) -> tuple:
    """토막마다 변 후보 위치 둘레에서 경계가 보이는지와, 변 방향으로 모은 계단 크기. 돌려주는 값: (보임 (토막,), 계단 (토막,))

    경계가 보이는지는 변 방향과 같은 쪽이든 반대쪽이든 계단이 또렷하면 본다. 그림이 종이 끝까지 나온 곳(덮개 → 그림, 어두워짐)과
    여백이 있는 곳(덮개 → 종이, 밝아짐)이 한 변에 섞이면 토막마다 계단 방향이 바뀌기 때문이다.
    계단 크기(세기에 씀)는 변 방향 쪽으로 가장 큰 값.
    """
    reach = support_reach(profile)
    window = profile.step_z[max(0, position - reach):position + reach + 1, extent]  # 위치 둘레 행 중 가장 센 곳
    projections = window @ direction
    columns = np.arange(projections.shape[1])
    projected = projections[np.argmax(projections, axis=0), columns]
    strongest_rows = np.argmax(np.abs(projections), axis=0)
    magnitude = np.abs(projections[strongest_rows, columns])
    absolute = np.linalg.norm(window[strongest_rows, columns] * profile.noise, axis=1)
    # 토막에서 경계가 보임: 잡음보다 충분히 크고, 계단 자체도 아주 작지 않음 (덮개 그러데이션이 끊겨 생긴 옅은 줄 등은 뺀다)
    return (magnitude >= SEGMENT_EDGE_Z) & (absolute >= SEGMENT_EDGE_MIN_STEP), projected


def unoccluded_support(profile: AxisProfile, low_side: bool, position: int, extent: slice, px_per_mm: float) -> float:
    """변 위에 걸친 물체(포스트잇·테이프 등)로 가려진 토막을 빼고 센 지지율.

    가려진 토막: 변 바로 바깥 띠와 바로 안쪽 띠가 같은 색이고, 그 색이 덮개 색과 뚜렷이 다른 토막
    (덮개 위로 튀어나온 포스트잇이 변을 덮은 곳). 덮개 색과 비슷한 종이는 이런 토막에서 경계가 보이지 않을 뿐이다.
    """
    reach = support_reach(profile)
    valid = profile.valid[max(0, position - reach):position + reach + 1, extent].any(axis=0)
    direction = profile.total_z[position]
    size = float(np.linalg.norm(direction))
    # CASE: 잴 수 있는 토막이 없거나 세기가 없음
    if not valid.any() or size == 0:
        return 0.0
    seen, _ = seen_segments(profile, position, extent, direction / size)
    seen &= valid
    length = profile.full.shape[0]
    outside = outward_rows(position, low_side, OCCLUDER_BAND_MM[0], OCCLUDER_BAND_MM[1], px_per_mm, length)
    inside = inward_rows(position, low_side, OCCLUDER_BAND_MM[0], OCCLUDER_BAND_MM[1], px_per_mm, length)
    occluded = np.zeros(len(valid), dtype=bool)
    # CASE: 안팎 띠를 모두 잴 수 있음 → 토막마다 띠의 중앙값 색·덮개 거리를 견준다
    if len(outside) and len(inside) and profile.distance is not None:
        bands = []
        for rows in (outside, inside):
            # (토막, 행) 순서로 바꿔 토막마다 행들의 중앙값을 낸다
            full = profile.full[rows, extent].T
            colors = masked_median(np.swapaxes(profile.means[rows, extent], 0, 1), full)
            distances = masked_median(profile.distance[rows, extent].T[..., None], full)[:, 0]
            bands.append((colors, distances))
        (outside_color, outside_distance), (inside_color, inside_distance) = bands
        with np.errstate(invalid="ignore"):
            occluded = ((outside_distance > OCCLUDER_MIN_DISTANCE) & (inside_distance > OCCLUDER_MIN_DISTANCE)
                        & (np.linalg.norm(outside_color - inside_color, axis=1) <= INSIDE_NEAR_MAX_DELTA_E))
        occluded &= ~seen
    counted = valid & ~occluded
    # CASE: 모두 가려짐
    if not counted.any():
        return 0.0
    return float(seen[counted].sum() / counted.sum())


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
    # CASE: 덮개 색 모형에 가깝거나, 모형 거리가 안쪽의 절반 이하 (안쪽이 진한 그림이면 절반도 커지므로 상한을 둔다)
    if distance <= max(COVER_MAX_DISTANCE, min(COVER_RELATIVE_DISTANCE * paper_distance, COVER_RELATIVE_DISTANCE_CAP)):
        return True
    # CASE: 덮개 평균 색을 모름 (확인용 단면)
    if cover_lab is None:
        return False
    to_cover = float(np.linalg.norm(np.asarray(color) - cover_lab))
    to_paper = float(np.linalg.norm(np.asarray(color) - paper_lab))
    return to_cover <= COVER_RELATIVE_MAX_DELTA_E and to_cover <= COVER_RELATIVE_DISTANCE * to_paper


def same_paper_outside(outside_lab: np.ndarray, paper_lab: np.ndarray, cover_lab: np.ndarray | None) -> bool:
    """변 바깥에서 덮개가 시작된다고 본 곳의 색이 사실은 안쪽 종이 색 그대로인지 (덮개 평균 색보다 종이 색에 훨씬 가까움)."""
    # CASE: 덮개 평균 색을 모름 (확인용 단면)
    if cover_lab is None:
        return False
    to_paper = float(np.linalg.norm(np.asarray(outside_lab) - paper_lab))
    to_cover = float(np.linalg.norm(np.asarray(outside_lab) - cover_lab))
    return to_paper <= OUTSIDE_SAME_PAPER_DELTA_E and to_cover > OUTSIDE_SAME_PAPER_RATIO * to_paper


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
    단면에 덮개 거리·잉크가 없으면(위치·그림자 폭만 재는 단면) 지지율과 안쪽 그림자만 재고 덮개·글자 검사는 하지 않는다.
    """
    length = profile.full.shape[0]
    geometry_only = profile.distance is None
    support, strength, segment_count = side_support(profile, position, extent)
    # CASE: 경계가 보이는 토막이 적음 → 곧은 변이 아니다
    if segment_count < SIDE_MIN_SEGMENTS or support < SIDE_MIN_SUPPORT:
        return None
    window = max(2, int(round(COVER_WINDOW_MM * px_per_mm)))
    # 빠른 거르기: 그림자가 끝날 만한 거리(8mm) 밖에 글자가 많으면 바로 버린다 (아래에서 그림자 폭을 안 뒤 다시 정확히 검사)
    # CASE: 변 검사용 단면이고 바깥 8mm 너머에 글자가 많음 → 종이 끝이 아니다
    if not geometry_only and outside_inked(profile, low_side, position, extent, OUTSIDE_COVER_START_MM[1], px_per_mm):
        return None

    # 안쪽: 변에서 0.6~8mm 안에 종이 색(깊은 안쪽 색)이 시작되어야 한다 (그 사이는 종이보다 어두운 그림자)
    inside = inward_rows(position, low_side, 0, INSIDE_DEEP_RING_MM[1], px_per_mm, length)
    inside_lab, inside_distance, inside_usable = row_medians(profile, inside, extent)
    deep_start = int(round(INSIDE_DEEP_RING_MM[0] * px_per_mm))
    deep, deep_distance = paper_reference(inside_lab[deep_start:], inside_distance[deep_start:], inside_usable[deep_start:])
    # CASE: 깊은 안쪽을 잴 수 없음
    if deep is None:
        return None
    # 경계 행 바로 옆은 흐림이 섞이므로 적어도 2픽셀 안쪽부터 본다 (줄인 이미지에서 1mm)
    first = max(2, int(round(INSIDE_PAPER_START_MM[0] * px_per_mm)))
    last = min(int(round(INSIDE_PAPER_START_MM[1] * px_per_mm)), len(inside) - window)
    settle = max(2, int(round(SHADOW_SETTLE_MM * px_per_mm)))
    # 그림자: 종이를 어둡게 한 색의 띠 (빛바랜 종이 끝은 어둡지만 누렇게 변해 그림자로 보지 않는다).
    # 변 후보가 종이 밖 그림자의 바깥 끝(그림자 → 덮개 계단)이면 안쪽 띠는 덮개를 어둡게 한 색이므로 그것도 그림자로 본다
    # (색이 있는 덮개 위 다른 색 종이: 덮개 그림자는 종이 색깔과 방향이 달라 종이 그림자로는 보이지 않는다)
    dark = np.array([bool(usable) and (shadow_of(color, deep) or (profile.cover_lab is not None and shadow_of(color, profile.cover_lab)))
                     for color, usable in zip(inside_lab, inside_usable)], dtype=bool)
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
            # CASE: 창의 색이 깊은 안쪽 종이 색과 같음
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

    # CASE: 위치·그림자 폭만 재는 단면 → 여기까지
    if geometry_only:
        return SideCheck(support=support, strength=strength, outside_gap_mm=None, inner_shadow_mm=inner_shadow_px / px_per_mm,
                         paper_visible=True, paper_edge_direction=paper_edge_direction, paper_edge_mm=paper_edge_px / px_per_mm,
                         paper_lab=deep)

    # 바깥: 변에서 1~8mm 안에 덮개 색이 시작되어야 한다 (그 사이는 덮개보다 어두운 그림자).
    outside = outward_rows(position, low_side, 0, OUTSIDE_COVER_START_MM[1] + COVER_WINDOW_MM, px_per_mm, length)
    outside_lab, outside_distance, outside_usable = row_medians(profile, outside, extent)
    first = int(round(OUTSIDE_COVER_START_MM[0] * px_per_mm))
    last = int(round(OUTSIDE_COVER_START_MM[1] * px_per_mm))
    cover_start = None
    outside_cover_lab = None
    for offset in range(first, min(last, len(outside)) + 1):
        median = window_median(outside_distance, outside_usable, offset, window)
        color = window_median(outside_lab, outside_usable, offset, window)
        # CASE: 이 창이 덮개 색 → 여기서 덮개가 시작된다
        if median is not None and color is not None and cover_like(median, color, profile.cover_lab, deep, deep_distance):
            cover_start = offset
            outside_cover_lab = color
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
        # CASE: 바깥에서 '덮개'로 본 색이 안쪽 종이 색 그대로이고 덮개 평균 색과는 확실히 다름 → 같은 종이가 바깥으로 이어진다
        # (덮개와 색이 비슷한 종이 위의 인쇄된 줄·접힌 자국은 덮개 모형 거리로는 바깥도 덮개처럼 보인다)
        if same_paper_outside(outside_cover_lab, deep, profile.cover_lab):
            return None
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
    # CASE: 바깥 덮개를 찾았고 종이가 덮개와 구별됨 → 바깥 20mm 안의 종이 색을 본다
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
    # CASE: 종이 바로 안쪽이 덮개 색과 같음 (흰 종이 + 흰 덮개, 또는 덮개 위 엉뚱한 선) → 경계가 더 또렷해야 변으로 인정한다
    # (변 위에 걸친 포스트잇 등으로 가려진 토막은 빼고 센다).
    # 바깥이 이미지 밖이라 덮개를 볼 수 없으면 이미지 끝의 밝기 변화와 구별할 수 없으므로 변으로 보지 않는다
    if not paper_visible and (outside_gap_mm is None or (support < INVISIBLE_PAPER_MIN_SUPPORT
                                                         and unoccluded_support(profile, low_side, position, extent, px_per_mm)
                                                         < INVISIBLE_PAPER_MIN_SUPPORT)):
        return None
    return SideCheck(support=support, strength=strength, outside_gap_mm=outside_gap_mm, inner_shadow_mm=inner_shadow_px / px_per_mm,
                     paper_visible=paper_visible, paper_edge_direction=paper_edge_direction, paper_edge_mm=paper_edge_px / px_per_mm,
                     paper_lab=deep, cover_lab=outside_cover_lab)


def image_edge_strips(profile: AxisProfile, low_side: bool, segments: range, px_per_mm: float) -> dict:
    """토막마다 이미지 끝 바로 안쪽 띠(0.5~2.5mm)와 안쪽 깊은 띠(5~15mm)의 중앙값 색·덮개 거리.

    돌려주는 값: {토막: (띠 색, 띠 거리, 깊은 색, 깊은 거리)}. 잴 수 없는 토막은 뺀다.
    """
    length = profile.full.shape[0]
    strip_offsets = np.arange(int(round(IMAGE_EDGE_STRIP_MM[0] * px_per_mm)), int(round(IMAGE_EDGE_STRIP_MM[1] * px_per_mm)) + 1)
    deep_offsets = np.arange(int(round(INSIDE_DEEP_RING_MM[0] * px_per_mm)), int(round(INSIDE_DEEP_RING_MM[1] * px_per_mm)) + 1)
    sign = 1 if low_side else -1
    strips = {}
    for segment in segments:
        border = profile.first_valid[segment] if low_side else profile.last_valid[segment]
        # CASE: 이 토막은 이미지 안에 다 들어오는 칸이 없음
        if border < 0 or border >= length:
            continue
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
        strips[segment] = (np.median(profile.means[strip_rows[strip_full], segment], axis=0),
                           float(np.median(profile.distance[strip_rows[strip_full], segment])),
                           np.median(profile.means[deep_rows[deep_full], segment], axis=0),
                           float(np.median(profile.distance[deep_rows[deep_full], segment])))
    return strips


def examine_image_edge(profile: AxisProfile, low_side: bool, cross_start: int, cross_end: int, px_per_mm: float) -> tuple | None:
    """변 전체가 이미지 밖으로 나간 경우를 검사한다: 이미지 끝 바로 안쪽 띠가 종이 색이고 안쪽으로 같은 색이 이어지는지.

    토막마다 띠가 안쪽 깊은 곳(5~15mm)과 같은 색이고, 다음 중 하나면 종이가 이미지 끝에 걸린 것으로 본다.
    - 띠가 덮개 색 모형에서 멂
    - 같은 이미지 끝 줄에서 길이 범위(이웃한 두 변 사이) 바깥의 띠(= 종이 옆에 보이는 덮개)와 색이 뚜렷이 다름.
      덮개에만 조명 그러데이션이 있으면 보정한 이미지에서 덮개와 색이 비슷한 종이가 덮개 모형 거리로는 덮개처럼 보인다.
      같은 이미지 끝 줄의 덮개는 같은 조명을 받으므로 그것과 견준다.
    돌려주는 값: (변 위치 = 길이 범위 안에서 이미지가 가장 바깥까지 나간 곳, SideCheck). 아니면 None.
    """
    segment_count = profile.step_z.shape[1]
    length = profile.full.shape[0]
    extent = segment_range(cross_start, cross_end, profile.segment_px, segment_count)
    strips = image_edge_strips(profile, low_side, range(extent.start, extent.stop), px_per_mm)
    # 범위 바깥(이웃한 변 너머, 그림자를 피해 한 토막 띄움)의 띠: 같은 이미지 끝 줄에 보이는 덮개
    outside_segments = [segment for segment in range(segment_count)
                        if segment < extent.start - 1 or segment > extent.stop]
    edge_cover = [strip for strip, _, deep, _ in image_edge_strips(profile, low_side, outside_segments, px_per_mm).values()
                  if np.linalg.norm(strip - deep) <= INSIDE_NEAR_MAX_DELTA_E]
    edge_cover_lab = np.median(np.array(edge_cover), axis=0) if edge_cover else None
    touching, measured = 0, len(strips)
    strip_colors = []
    touching_lines = []  # 덮개 모형 거리로 찾은 토막의 줄들 (아래에서 한 줄씩 다시 거른다)
    color_lines = []  # 이미지 끝 줄의 덮개와 견주어 찾은 토막의 줄들
    cover_limits = []
    for segment, (strip, strip_distance, deep, deep_distance) in strips.items():
        cover_limit = max(COVER_MAX_DISTANCE, COVER_RELATIVE_DISTANCE * deep_distance)
        segment_lines = np.arange(segment * profile.segment_px, (segment + 1) * profile.segment_px)
        # CASE: 안쪽 깊은 곳과 색이 다름 → 종이가 안쪽으로 이어지지 않는다
        if np.linalg.norm(strip - deep) > INSIDE_NEAR_MAX_DELTA_E:
            continue
        # CASE: 이미지 끝 바로 안쪽이 덮개 색이 아님 → 종이가 이미지 끝에 걸려 있다
        if strip_distance > cover_limit:
            touching += 1
            strip_colors.append(strip)
            touching_lines.append(segment_lines)
            cover_limits.append(cover_limit)
        # CASE: 같은 이미지 끝 줄의 덮개와 색이 뚜렷이 다름 → 종이가 이미지 끝에 걸려 있다
        elif edge_cover_lab is not None and np.linalg.norm(strip - edge_cover_lab) > COVER_MERGE_DELTA_E:
            touching += 1
            strip_colors.append(strip)
            color_lines.append(segment_lines)
    # CASE: 잴 수 있는 토막이 적거나, 종이가 걸린 토막이 적음 → 이미지 끝 변이 아니다
    if measured < SIDE_MIN_SEGMENTS or touching < IMAGE_EDGE_MIN_TOUCH * measured:
        return None
    # 변 위치: 종이가 이미지 끝에 걸린 토막들 안에서 이미지가 가장 바깥까지 나간 곳
    # (기울어진 문서는 이미지 끝 일부에서만 종이가 걸리고 나머지에서는 종이 끝이 보인다. 종이 끝이 보이는 곳은 경계 변 후보가 맡는다)
    sign = 1 if low_side else -1
    kept = []
    for group, limits in ((touching_lines, cover_limits), (color_lines, None)):
        # CASE: 이 방법으로 찾은 토막이 없음
        if not group:
            continue
        lines = np.concatenate(group)
        lines = lines[(lines >= max(0, cross_start)) & (lines < min(cross_end, len(profile.line_first)))]
        # CASE: 덮개 모형 거리로 찾은 토막 → 한 줄씩, 이미지 끝 바로 안쪽 픽셀이 덮개 색인 줄은 뺀다 (종이 끝이 이미지 끝과 엇갈리는 곳).
        # 이미지 끝 줄의 덮개와 견주어 찾은 토막은 픽셀 거리로 거를 수 없어 그대로 둔다 (작업 해상도에서 다시 잴 때 픽셀 색으로 거른다)
        if limits is not None and len(lines):
            borders = profile.line_first[lines] if low_side else profile.line_last[lines]
            edge_offsets = np.arange(1, max(2, int(round(IMAGE_EDGE_PIXEL_STRIP_MM * px_per_mm))) + 1)
            rows = np.clip(borders[None, :] + sign * edge_offsets[:, None], 0, length - 1)
            line_distance = np.median(profile.pixel_distance[rows, lines[None, :]], axis=0)
            lines = lines[line_distance > float(np.median(limits))]
        kept.append(lines)
    lines = np.concatenate(kept)
    # CASE: 범위 안에 남은 줄이 없음
    if len(lines) == 0:
        return None
    position = int(profile.line_first[lines].min()) if low_side else int(profile.line_last[lines].max())
    check = SideCheck(support=touching / measured, strength=0.0, outside_gap_mm=None, inner_shadow_mm=0.0, paper_visible=True, image_edge=True,
                      paper_lab=np.median(np.array(strip_colors), axis=0))
    return position, check


def sides_match_paper(sides: dict, cover_lab: np.ndarray | None = None) -> bool:
    """사각형의 네 변이 같은 종이를 둘러싸는지 본다 (cover_lab: 덮개 가설의 평균 색).

    종이가 덮개와 구별되는 변(경계 변)들의 안쪽 종이 색 중앙값을 종이 색으로 삼고,
    - 이미지 끝 변: 이미지 끝 바로 안쪽 띠가 그 종이 색이어야 한다 (조명으로 어두워진 덮개를 종이로 보지 않도록).
      덮개와 색이 비슷한 종이(미농지)는 띠가 덮개 평균 색보다 종이 색에 확실히(거리 절반 이하) 더 가까워야 한다
      (조명 차이로 덮개 색이 두 가설로 갈렸을 때, 밝은 쪽 덮개를 종이로 보고 이미지 끝까지 종이라고 한 사각형을 쓰지 않도록)
    - 안쪽이 덮개 색과 구별되지 않는 변: 그 안쪽 색도 그 종이 색이어야 한다 (흰 덮개 위 흰 종이는 모든 변이 그렇다.
      다른 변에서 종이가 덮개와 확실히 다른데 이 변만 덮개 색이면, 덮개 안의 엉뚱한 선을 변으로 잡은 것이다)
    - 바깥이 이미지 밖이라 덮개를 잴 수 없는 경계 변: 이미지 끝 변처럼 덮개 증거가 없으므로 그 안쪽 색도 그 종이 색이어야 한다
      (이미지 끝에 걸린 다른 색 종이(겹친 문서)의 접힌 자국·그림자 선을 변으로 잡아 두 종이를 한 사각형에 품었다)
    또, 어느 변의 안쪽 종이 색이 바깥 덮개 색을 잰 다른 변(둘 이상) 모두의 덮개 색이고 그 변들의 종이 색과는 다르면 쓰지 않는다
    (덮개가 두 가지 색으로 보일 때(스캐너 띠 등) 한쪽 덮개를 종이로 본 가설이, 진짜 덮개를 품고 띠 경계를 변으로 잡은 사각형).
    종이 끝 가까이에 그림이 있으면 그 변의 '종이 색'이 그림과 섞여 어느 한 변의 덮개 색과 비슷해질 수 있어 모든 변과 견준다.
    """
    checks = [value[1] for value in sides.values()]
    for inner in checks:
        # CASE: 이 변의 종이 색을 모름
        if inner.paper_lab is None:
            continue
        outers = [outer for outer in checks if outer is not inner and outer.paper_lab is not None and outer.cover_lab is not None]
        # CASE: 견줄 변이 둘 이상이고, 모든 변에서 이 변 안쪽이 그 변 바깥의 덮개 색(ΔE 6 이하, 그 변 종이 색까지의 절반 이하)이며
        # 그 변의 종이 색과는 다름 → 사각형이 덮개를 품었다
        if len(outers) >= 2 and all(
                np.linalg.norm(inner.paper_lab - outer.cover_lab) <= INSIDE_NEAR_MAX_DELTA_E
                and np.linalg.norm(inner.paper_lab - outer.cover_lab)
                <= COVER_RELATIVE_DISTANCE * paper_color_difference(inner.paper_lab, outer.paper_lab)
                and paper_color_difference(inner.paper_lab, outer.paper_lab) > INSIDE_NEAR_MAX_DELTA_E
                for outer in outers):
            return False
    visible = [value[1].paper_lab for value in sides.values()
               if not value[1].image_edge and value[1].paper_visible and value[1].outside_gap_mm is not None
               and value[1].paper_lab is not None]
    others = [value[1] for value in sides.values()
              if value[1].image_edge or not value[1].paper_visible or value[1].outside_gap_mm is None]
    # CASE: 확인할 변이 없음
    if not others:
        return True
    # CASE: 종이가 덮개와 구별되는 변이 없음 → 이미지 끝 변이 있으면 종이 색을 알 수 없어 믿지 않는다 (흰 덮개 위 흰 종이는 그대로 둔다)
    if not visible:
        return not any(check.image_edge for check in others)
    paper = np.median(np.array(visible), axis=0)
    for check in others:
        # CASE: 이 변 안쪽 색을 모르거나 종이 색과 다름
        if check.paper_lab is None or np.linalg.norm(check.paper_lab - paper) > INSIDE_NEAR_MAX_DELTA_E:
            return False
        # CASE: 이미지 끝 변의 띠가 덮개 평균 색보다 종이 색에 확실히 가깝지 않음 → 덮개일 수 있다
        if (check.image_edge and cover_lab is not None
                and np.linalg.norm(check.paper_lab - paper) > COVER_RELATIVE_DISTANCE * np.linalg.norm(check.paper_lab - cover_lab)):
            return False
    return True


class ProfileFamily:
    """한 방향 단면과, 그 단면을 변 기울기마다 기울여 놓은 단면들 (필요할 때 만든다).

    사다리꼴처럼 변마다 기울기가 조금씩 다른 문서는, 기울어진 변이 바로 세운 좌표의 한 행에 모이지 않는다.
    토막마다 행을 조금씩 밀어(전단) 기울어진 변이 한 행에 오도록 한 단면을 쓰면, 나머지 계산은 그대로 쓸 수 있다.
    """

    def __init__(self, base: AxisProfile) -> None:
        """기울이지 않은 단면 base로 만든다. 기울인 단면·세기·봉우리는 처음 쓸 때 계산해 둔다."""
        self.base = base
        self.slopes_deg = np.arange(-SIDE_SLOPE_RANGE_DEG, SIDE_SLOPE_RANGE_DEG + 1e-6, SIDE_SLOPE_STEP_DEG)
        self.zero = int(np.argmin(np.abs(self.slopes_deg)))
        self.slopes_deg[self.zero] = 0.0
        self.reference = base.step_z.shape[1] * base.segment_px / 2.0  # 기울기의 기준 위치 (길이 방향 가운데)
        self.cache = {self.zero: base}
        self.totals_cache = {}
        self.strengths = {}
        self.peak_lists = {}

    def peaks(self, index: int, px_per_mm: float) -> list:
        """기울기 번호의 세기 봉우리들 (위·아래 변 후보를 찾을 때 함께 쓰도록 한 번만 찾는다)."""
        # CASE: 아직 찾지 않음
        if index not in self.peak_lists:
            self.peak_lists[index] = find_peaks(self.strength(index), self.brightening(index), px_per_mm)
        return self.peak_lists[index]

    def totals(self, index: int) -> np.ndarray:
        """기울기 번호의 행별 토막 계단 합 (행, 3) (위·아래 변 후보를 찾을 때 함께 쓰도록 한 번만 계산한다)."""
        # CASE: 아직 계산하지 않음
        if index not in self.totals_cache:
            # CASE: 기울이지 않은 단면 → 그대로
            if index == self.zero:
                self.totals_cache[index] = self.base.total_z
            else:
                self.totals_cache[index] = sheared_totals(self.base, self.slope(index), self.reference)
        return self.totals_cache[index]

    def strength(self, index: int) -> np.ndarray:
        """기울기 번호의 행별 세기 (계단 합의 크기)."""
        # CASE: 아직 계산하지 않음
        if index not in self.strengths:
            self.strengths[index] = np.linalg.norm(self.totals(index), axis=1)
        return self.strengths[index]

    def brightening(self, index: int) -> np.ndarray:
        """기울기 번호의 행마다 계단이 밝아지는 쪽인지 (위치가 커지는 쪽이 더 밝음)."""
        return self.totals(index)[:, 0] >= 0

    def slope(self, index: int) -> float:
        """기울기 번호 → 기울기 (길이 1픽셀당 위치 변화)."""
        return float(np.tan(np.radians(self.slopes_deg[index])))

    def get(self, index: int) -> AxisProfile:
        """기울기 번호의 단면 (처음이면 만든다)."""
        # CASE: 아직 만들지 않음
        if index not in self.cache:
            self.cache[index] = shear_profile(self.base, self.slope(index), self.reference)
        return self.cache[index]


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
    sheared = AxisProfile(step_z=step_z, valid=valid, total_z=total_z, segment_px=base.segment_px, noise=base.noise, cover_lab=base.cover_lab,
                          px_per_mm=base.px_per_mm)
    sheared.means = base.means[rows, columns]
    sheared.full = base.full[rows, columns] & inside
    # CASE: 변 검사용 값이 있는 단면 → 함께 민다
    if base.distance is not None:
        sheared.distance = base.distance[rows, columns]
        sheared.ink = np.where(inside, base.ink[rows, columns], 0.0)
    sheared.first_valid, sheared.last_valid = base.first_valid, base.last_valid
    sheared.line_first, sheared.line_last, sheared.pixel_distance = base.line_first, base.line_last, base.pixel_distance
    sheared.shifts = shifts
    return sheared


def side_candidates(family: ProfileFamily, low_side: bool, px_per_mm: float) -> list:
    """한 방향의 변 후보 (기준 위치에서의 위치, 기울기 번호)들을 고른다.

    경계가 보이는 범위로 검사해 통과한 것 중 (1) 센 순서로 몇 개와 (2) 가장 바깥쪽부터 몇 개를 함께 남긴다.
    흰 종이 + 흰 덮개처럼 글자 줄·그림자 띠도 검사를 통과하는 문서에서, 센 후보만 남기면 진짜 종이 끝(바깥쪽, 약함)이 빠진다.
    통과하지 못한 것도 센 순서로 조금 남긴다 (다른 변 후보와 만나는 범위로 다시 검사하면 통과할 수 있으므로).
    가까운 위치의 후보는 기울기가 달라도 가장 센 것 하나만 남긴다.
    """
    gap = max(1, int(round(CANDIDATE_GAP_MM * px_per_mm)))
    slope_count = len(family.slopes_deg)
    # 기울인 단면은 계단 합만 먼저 잰다 (후보가 되면 그때 단면 전체를 만든다)
    strengths = np.stack([family.strength(index) for index in range(slope_count)]).astype(np.float32)
    brightening = np.stack([family.brightening(index) for index in range(slope_count)])
    # 봉우리끼리 견줄 때 쓰는 세기: 기울인 단면은 SLOPE_GAIN으로 나눈다 (기울인 봉우리는 그만큼 더 세야 이긴다는 아래 규칙과 맞춘다)
    compared = strengths / SLOPE_GAIN
    compared[family.zero] = strengths[family.zero]
    # 둘레 최댓값은 계단 방향(밝아짐/어두워짐)마다 따로 잰다 (가는 어두운 선의 두 계단은 서로 다른 경계)
    # - nearby_max: (위치, 기울기) 평면의 같은 방향 둘레 최댓값 (비스듬히 지난 봉우리를 거르는 데 씀)
    # - flat_nearby: 기울이지 않은 단면의 같은 방향 둘레 최댓값 (기울인 봉우리가 정말 더 잘 맞는지 견줄 때 씀)
    # - opposite_max: 반대 방향 둘레 최댓값 (센 경계 옆의 약한 반대 계단(번짐)을 거르는 데 씀)
    nearby_max = np.zeros_like(strengths)
    opposite_max = np.zeros_like(strengths)
    flat_nearby = {}
    neighborhood = np.ones((2 * PEAK_SLOPE_NEIGHBORS + 1, 2 * gap + 1), np.uint8)
    for direction in (True, False):
        same = brightening == direction
        directed = np.where(same, compared, 0.0).astype(np.float32)
        dilated = cv2.dilate(directed, neighborhood, borderType=cv2.BORDER_REPLICATE)
        nearby_max = np.where(same, dilated, nearby_max)
        opposite_max = np.where(same, opposite_max, dilated)
        flat_nearby[direction] = cv2.dilate(directed[family.zero].reshape(-1, 1), np.ones((2 * gap + 1, 1), np.uint8)).ravel()
    peaks = []
    for index in range(slope_count):
        strength = strengths[index]
        for position in family.peaks(index, px_per_mm):
            value = compared[index, position]
            # CASE: 기울인 봉우리가 같은 방향의 기울이지 않은 것보다 뚜렷이(SLOPE_GAIN배) 세지 않음 → 같은 경계를 비스듬히 지난 것이므로 뺀다
            # (글자 줄처럼 바로 세운 좌표에 나란한 경계가 기울기마다 후보가 되는 것을 막는다. 사다리꼴 변은 기울여야 세진다)
            if index != family.zero and value < flat_nearby[bool(brightening[index, position])][position]:
                continue
            # CASE: 이웃 기울기의 가까운 위치(같은 방향)가 더 셈 → 다른 기울기의 변을 비스듬히 지난 봉우리이므로 뺀다.
            # 가까이에 훨씬 센 반대 방향 계단이 있음 → 그 경계의 번짐이므로 뺀다
            if value < nearby_max[index, position] or value < OPPOSITE_STEP_MIN_RATIO * opposite_max[index, position]:
                continue
            peaks.append((float(strength[position]), position, index))
    peaks.sort(reverse=True)
    # 방향마다 이미 고른 후보 둘레의 그 후보 세기 (위치는 gap만큼 밀어 둠)
    taken = {direction: np.zeros(strengths.shape[1] + 2 * gap + 1) for direction in (True, False)}
    unique = []
    for strength, position, index in peaks:
        direction = bool(brightening[index, position])
        # CASE: 같은 방향으로 이미 고른 후보 가까이 (기울기만 조금 다른 같은 변), 또는 훨씬 센 반대 방향 후보 가까이 → 건너뜀
        if taken[direction][position + gap] > 0 or OPPOSITE_STEP_MIN_RATIO * taken[not direction][position + gap] > strength:
            continue
        nearby = slice(position, position + 2 * gap + 1)
        taken[direction][nearby] = np.maximum(taken[direction][nearby], strength)
        unique.append(best_local_slope(family, position, index))
    results = {}
    extents = {}

    def passes(candidate: tuple) -> bool:
        """후보를 경계가 보이는 범위로 검사한다 (한 번만). 경계가 보이는 토막 수도 남긴다."""
        # CASE: 아직 검사하지 않음
        if candidate not in results:
            profile = family.get(candidate[1])
            extent = seen_extent(profile, candidate[0])
            extents[candidate] = 0 if extent is None else extent.stop - extent.start
            results[candidate] = extent is not None and examine_side(profile, low_side, candidate[0], extent, px_per_mm) is not None
        return results[candidate]

    strongest, failed = [], []
    for candidate in unique[:CANDIDATE_EXAMINE_LIMIT]:
        # CASE: 통과 → 센 후보
        if passes(candidate):
            strongest.append(candidate)
        # CASE: 통과하지 못함 → 예비 후보
        elif len(failed) < CANDIDATES_FAILED:
            failed.append(candidate)
        # CASE: 센 후보를 충분히 모음
        if len(strongest) >= CANDIDATES_STRONGEST:
            break
    outermost = []
    min_segments = OUTERMOST_MIN_EXTENT_MM / SEGMENT_MM
    # 바깥쪽부터: 위·왼쪽 변은 위치가 작은 쪽, 아래·오른쪽 변은 큰 쪽
    for candidate in sorted(unique, key=lambda item: item[0], reverse=not low_side)[:CANDIDATE_EXAMINE_LIMIT]:
        # CASE: 통과했고 경계가 충분히 길게 보임 → 바깥쪽 후보
        if passes(candidate) and extents[candidate] >= min_segments:
            outermost.append(candidate)
        # CASE: 충분히 모음
        if len(outermost) >= CANDIDATES_OUTERMOST:
            break
    chosen = list(dict.fromkeys(strongest + outermost))
    return chosen + [candidate for candidate in failed if candidate not in chosen]


def best_local_slope(family: ProfileFamily, position: int, index: int) -> tuple:
    """후보 위치에서 가까운 기울기(±0.6°) 중 계단 방향이 같고 세기가 가장 큰 것으로 바꾼다
    (틀 기울기가 조금 틀어져도 긴 변이 한 행에 모이도록)."""
    reach = int(round(LOCAL_SLOPE_DEG / SIDE_SLOPE_STEP_DEG))
    direction = bool(family.brightening(index)[position])
    best = (family.strength(index)[position], index)
    for other in range(max(0, index - reach), min(len(family.slopes_deg), index + reach + 1)):
        value = family.strength(other)[position]
        # CASE: 같은 방향으로 더 세게 모임
        if value > best[0] and bool(family.brightening(other)[position]) == direction:
            best = (value, other)
    return position, best[1]


def seen_extent(profile: AxisProfile, position: int) -> slice | None:
    """변 후보의 경계가 보이는 첫 토막부터 마지막 토막까지. 너무 짧으면 None."""
    direction = profile.total_z[position]
    size = float(np.linalg.norm(direction))
    # CASE: 세기가 없음
    if size == 0:
        return None
    reach = support_reach(profile)
    seen, _ = seen_segments(profile, position, slice(None), direction / size)
    seen &= profile.valid[max(0, position - reach):position + reach + 1].any(axis=0)
    indices = np.flatnonzero(seen)
    # CASE: 보이는 토막이 적음
    if len(indices) < SIDE_MIN_SEGMENTS:
        return None
    return slice(int(indices[0]), int(indices[-1]) + 1)


def sheared_totals(base: AxisProfile, slope: float, reference: float) -> np.ndarray:
    """기울기 slope로 밀었을 때 행마다 토막 계단을 더한 값 (행, 3) (단면 전체를 만들지 않고)."""
    length, segments = base.valid.shape
    centers = (np.arange(segments) + 0.5) * base.segment_px - 0.5
    shifts = np.round(slope * (centers - reference)).astype(np.int64)
    rows = np.arange(length)[:, None] + shifts[None, :]
    inside = (rows >= 0) & (rows < length)
    rows = np.clip(rows, 0, length - 1)
    columns = np.arange(segments)[None, :]
    step_z = np.where(inside[..., None], base.step_z[rows, columns], 0.0)
    counts = (base.valid[rows, columns] & inside).sum(axis=1)
    return step_z.sum(axis=1) / np.sqrt(np.maximum(counts, 1))[:, None]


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


def run_second_search(work_bgr: np.ndarray, px_per_mm: float, angle_deg: float | None = None, hint_angles: tuple = ()) -> SecondSearchFit:
    """작업 이미지에서 문서 외곽 사각형을 맞춘다 (돌려주는 좌표는 작업 이미지 좌표).

    1. 0.34mm 해상도(150dpi의 절반)로 줄인 이미지에서 외곽을 찾는다 (픽셀 수가 약 1/4).
       angle_deg를 주면 그 기울기로만 맞춘다. 아니면 기울기 후보들(스스로 찾은 것 + hint_angles)로 각각 맞춰 보고,
       확실한 것 중 가장 큰 사각형을 고른다. 가장 또렷한 기울기로 확실한 사각형이 나오고 다른 힌트가 없으면 거기서 멈춘다.
    2. 확실하면 고른 네 변의 위치·기울기·그림자 폭만 작업 해상도(150dpi)에서 다시 잰다.
    3. 확실하지 않으면 같은 기울기 후보로 작업 해상도에서 처음부터 한 번 더 찾는다 (흰 덮개 위 흰 종이의 가는 테두리 선처럼
       줄이면 흐려져 보이지 않는 경계). 그래도 확실하지 않으면 1의 결과를 돌려준다.
    """
    small, search_px_per_mm = shrink_for_search(work_bgr, px_per_mm)
    evidences = prepare_evidences(small, search_px_per_mm)
    # CASE: 기울기를 받음 → 그 기울기로만 (덮개 가설은 모두 본다)
    if angle_deg is not None:
        order = [float(angle_deg)]
        hints = []
    else:
        found = search_angles(evidences[0].lab, search_px_per_mm)
        hints = [float(angle) for angle in hint_angles
                 if all(abs((angle - other + 45.0) % 90.0 - 45.0) >= SAME_ANGLE_DEG for other in found[:1])]
        order = found[:1] + hints + found[1:]
    fit = fit_hypotheses(evidences, order, bool(hints), search_px_per_mm)
    # CASE: 확실함 → 작업 해상도에서 네 변만 다시 잰다
    if fit.confident:
        return finalize_fit(fit, small.shape, work_bgr, px_per_mm)
    # CASE: 확실하지 않고 줄인 이미지에서 찾았음 → 작업 해상도에서 한 번 더 찾는다
    if small.shape != work_bgr.shape:
        full_fit = fit_hypotheses(prepare_evidences(work_bgr, px_per_mm), order, bool(hints), px_per_mm)
        # CASE: 작업 해상도에서 확실한 사각형을 찾음 → 그대로 (이미 작업 이미지 좌표)
        if full_fit.confident:
            return full_fit
    # CASE: 사각형을 못 찾음 → 그대로 (기울기는 도 단위라 좌표를 옮길 것이 없다)
    if fit.quad is None:
        return fit
    return finalize_fit(fit, small.shape, work_bgr, px_per_mm)


def fit_hypotheses(evidences: list, order: list, has_hints: bool, px_per_mm: float) -> SecondSearchFit:
    """덮개 가설마다 기울기 후보들로 맞춰 보고 가장 나은 결과를 고른다 (좌표는 evidences를 만든 이미지 좌표).

    가설마다 첫 기울기로 확실한 사각형이 나오고 확인할 힌트(has_hints)가 없으면 그 가설의 다른 기울기는 보지 않는다.
    """
    best = None
    results = []
    for evidence in evidences:
        for number, angle in enumerate(order):
            fit, area = fit_at_angle(evidence, angle, px_per_mm)
            results.append((fit, area))
            key = fit_rank(fit, area)
            # CASE: 지금까지 중 가장 나은 결과
            if best is None or key > best[0]:
                best = (key, fit)
            # CASE: 이 덮개 가설에서 첫 기울기로 확실한 사각형을 찾았고 확인할 힌트가 없음 → 이 가설의 다른 기울기는 보지 않는다
            if number == 0 and fit.confident and not has_hints:
                break
    fit = best[1]
    # CASE: 확실한 사각형이 다른 덮개 가설의 더 큰 종이 사각형 안에 있음 → 종이 안의 그림·표일 수 있어 확실하지 않음으로 돌린다
    if fit.confident and inside_larger_paper(fit, best[0][1], results, px_per_mm):
        fit = replace(fit, confident=False, reasons=fit.reasons + ["더 큰 종이 사각형 안쪽 (종이 안의 그림·표일 수 있음)"])
    return fit


def inside_larger_paper(fit: SecondSearchFit, area: float, results: list, px_per_mm: float) -> bool:
    """확실한 사각형이 다른 결과의 더 큰 사각형 안에 들어 있고, 그 사이 띠가 큰 사각형의 종이 색인지.

    종이와 덮개 색이 비슷한 문서에서 종이를 덮개로 본 가설은 종이 안의 그림을 '확실한 문서'로 낼 수 있다.
    진짜 덮개 가설에서 찾은 더 큰 사각형이 지지율이 모자라거나 바깥 일부가 덮개 색이 아니라서(이미지 끝에 걸린 종이의
    한 변을 그림 테두리로 잡은 경우 등) 확실하지 않을 때, 두 사각형 사이가 큰 사각형의 종이 색이면 안쪽 사각형은 그림·표다.
    사이가 덮개 색이면(덮개 일부를 품은 큰 사각형) 해당하지 않는다. 큰 사각형 안에 덮개 색이 많으면 종이 사각형으로 보지 않는다.
    """
    for other, other_area in results:
        # CASE: 같은 결과이거나 사각형이 없거나 충분히 크지 않음, 또는 지지율·바깥 색 말고 다른 이유로 확실하지 않음
        if (other is fit or other.quad is None or other_area < CONTAINMENT_MIN_AREA_RATIO * area or other.evidence is None
                or any(reason != "지지율 낮은 변 있음" and not reason.startswith("사각형 바깥이 덮개 색이 아님") for reason in other.reasons)):
            continue
        shape = other.evidence.lab.shape[:2]
        outer = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(outer, [np.round(other.quad).astype(np.int32)], 255)
        tolerance = max(1, int(round(CONTAINMENT_TOLERANCE_MM * px_per_mm)))
        grown = cv2.dilate(outer, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1)))
        corners = np.round(fit.quad).astype(int)
        inside = all(0 <= x < shape[1] and 0 <= y < shape[0] and grown[y, x] for x, y in corners)
        # CASE: 확실한 사각형이 더 큰 사각형 안에 있지 않음
        if not inside:
            continue
        inner = np.zeros(shape, dtype=np.uint8)
        cv2.fillPoly(inner, [corners.astype(np.int32)], 255)
        inner = cv2.dilate(inner, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1)))
        ring = (outer > 0) & (inner == 0)
        papers = [side.paper_lab for side in other.sides.values() if side.paper_lab is not None]
        # CASE: 사이 띠가 거의 없거나 종이 색을 모름
        if ring.sum() < OUTSIDE_RATIO_MIN_MM2 * px_per_mm ** 2 or not papers:
            continue
        ring_color = np.median(other.evidence.lab[ring], axis=0)
        # CASE: 사이 띠가 큰 사각형의 종이 색 → 안쪽은 종이 안의 그림·표
        if np.linalg.norm(ring_color - np.median(np.array(papers), axis=0)) <= INSIDE_NEAR_MAX_DELTA_E:
            return True
    return False


def shrink_for_search(work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """외곽 찾기용으로 0.34mm 해상도로 줄인다. 돌려주는 값: (줄인 이미지, 그 이미지의 mm당 픽셀)"""
    scale = 1.0 / (SEARCH_PIXEL_MM * px_per_mm)
    # CASE: 이미 그보다 거친 해상도 → 그대로
    if scale >= 1.0:
        return work_bgr, px_per_mm
    height, width = work_bgr.shape[:2]
    size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    small = cv2.resize(work_bgr, size, interpolation=cv2.INTER_AREA)
    return small, px_per_mm * (size[0] / width + size[1] / height) / 2.0


def scale_points(points, from_shape: tuple, to_shape: tuple) -> np.ndarray:
    """크기가 다른 같은 이미지 사이의 좌표 변환 (픽셀 중심 기준)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    factor = np.array([to_shape[1] / from_shape[1], to_shape[0] / from_shape[0]])
    return (points + 0.5) * factor - 0.5


def finalize_fit(fit: SecondSearchFit, small_shape: tuple, work_bgr: np.ndarray, px_per_mm: float) -> SecondSearchFit:
    """줄인 이미지에서 고른 사각형의 네 변을 작업 해상도(150dpi)에서 다시 재어 맞추고 작업 이미지 좌표로 돌려준다.

    어떤 사각형인지(어느 경계를 변으로 볼지, 확실한지)는 줄인 이미지에서 정했다. 여기서는 그 변 둘레에서
    계단 위치·변 기울기·안쪽 그림자 폭만 다시 잰다 (줄인 이미지 1픽셀 = 0.34mm로는 그림자 폭과 이미지 끝 위치가 거칠다).
    이미지 끝 변은 작업 해상도의 이미지 끝에서 범위 안 가장 바깥 위치를 쓴다.
    다시 재지 못한 변은 줄인 이미지에서 찾은 선을 그대로 옮겨 쓴다.
    """
    # 작업 이미지는 BGR 그대로 돌리고, 변 둘레 띠만 Lab으로 바꿔 잰다 (조명 보정은 띠 안의 계단·그림자 폭에 거의 영향이 없어 하지 않는다)
    image = hide_scanner_strips(work_bgr, px_per_mm) if fit.evidence is not None and fit.evidence.scanner_strips else work_bgr
    rotated, valid, frame = rotate_to_frame(image, fit.frame_angle_deg)
    inverse = invert_affine(frame.matrix)

    def to_frame(points_small) -> np.ndarray:
        """줄인 이미지 좌표 → 작업 해상도의 바로 세운 좌표."""
        return transform_points(frame.matrix, scale_points(points_small, small_shape, work_bgr.shape))

    corners = to_frame(fit.quad)
    crosses = {
        "top": (corners[0][0], corners[1][0]), "bottom": (corners[3][0], corners[2][0]),
        "left": (corners[0][1], corners[3][1]), "right": (corners[1][1], corners[2][1]),
    }
    inward_frame = {"top": (0.0, 1.0), "bottom": (0.0, -1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}
    papers = [side.paper_lab for side in fit.sides.values() if side.paper_lab is not None]
    paper_color = np.median(np.array(papers), axis=0) if papers else None
    cover_color = fit.evidence.cover_lab if fit.evidence is not None else None
    lines = {}
    sides = {}
    # 경계 변을 먼저 다시 재고, 이미지 끝 변은 다시 잰 이웃 경계 변 사이에서 잰다
    for name, side in sorted(fit.sides.items(), key=lambda item: item[1].kind == "image_edge"):
        cross = (int(round(min(crosses[name]))), int(round(max(crosses[name]))))
        inward = inverse[:, :2] @ np.array(inward_frame[name])
        inward = inward / np.linalg.norm(inward)
        line = None
        # CASE: 이미지 끝 변 → 범위 안에서 이미지가 가장 바깥까지 나간 곳 (작업 해상도의 이미지 끝)
        if side.kind == "image_edge":
            line = image_edge_line(valid, name, cross, lines, frame.matrix, inverse, rotated, paper_color, cover_color)
        # CASE: 경계 변 → 줄인 이미지의 계단 선 둘레 띠에서 가장 센 행을 찾아 다시 검사하고 토막마다 맞춘다
        elif side.edge_line is not None:
            line = remeasure_side(rotated, valid, name, side, to_frame, cross, inverse, inward, px_per_mm, cover_color)
        # CASE: 다시 재지 못함 → 줄인 이미지의 선을 옮긴다
        if line is None:
            points = scale_points([side.line.point, side.line.point + 100.0 * side.line.direction], small_shape, work_bgr.shape)
            line = Line(points[0], (points[1] - points[0]) / np.linalg.norm(points[1] - points[0]))
        lines[name] = line
        sides[name] = SideFit(name, side.kind, line, side.support, side.outside_gap_mm, side.inner_shadow_mm, side.paper_visible)
    quad = corners_from_lines(lines)
    # CASE: 다시 맞춘 변으로 꼭짓점을 만들 수 없음 → 줄인 이미지에서 찾은 사각형을 옮겨 쓴다
    if quad is None:
        quad = scale_points(fit.quad, small_shape, work_bgr.shape)
    reasons = list(fit.reasons)
    lone = lone_tilted_side(sides)
    # CASE: 작업 해상도에서 다시 재 보니 한 변만 기울기가 다름 (끝으로 갈수록 넓어지는 그림자의 바깥 끝 등) → 확실하지 않다
    if lone is not None:
        reasons.append(f"한 변만 기울기가 다름 ({lone})")
    return SecondSearchFit(angle_deg=angle_from_sides(sides, fit.angle_deg), quad=quad, sides=sides, confident=fit.confident and lone is None,
                      reasons=reasons, candidate_count=fit.candidate_count, outside_cover_ratio=fit.outside_cover_ratio,
                      inside_cover_ratio=fit.inside_cover_ratio, side_candidates=fit.side_candidates, frame_angle_deg=fit.frame_angle_deg,
                      evidence=fit.evidence)


def image_edge_line(valid: np.ndarray, name: str, cross: tuple, lines: dict, matrix: np.ndarray, inverse: np.ndarray,
                    rotated_bgr: np.ndarray, paper_color: np.ndarray | None, cover_color: np.ndarray | None) -> Line | None:
    """이미지 끝 변: 이웃한 두 변 사이에서, 종이가 이미지 끝에 닿은 곳 중 가장 바깥을 지나는 선 (작업 해상도).

    이웃 변을 이미 다시 쟀으면 그 선이 이미지 끝 높이에서 지나는 곳을 범위로 쓴다 (줄인 이미지의 범위는 거칠어
    종이 옆 덮개 쪽 이미지 끝까지 넣을 수 있다). 두 번 되풀이해 높이와 범위를 맞춘다.
    종이가 비스듬히 이미지 밖으로 나가면 이미지 끝 일부에서는 종이 끝과 이미지 끝 사이에 덮개가 보인다.
    그런 줄은 빼고, 이미지 끝 바로 안쪽 픽셀이 덮개보다 종이 색에 가까운 줄만 쓴다.
    """
    horizontal = name in ("top", "bottom")
    low_side = name in ("top", "left")
    neighbors = ("left", "right") if horizontal else ("top", "bottom")
    along, across = (0, 1) if horizontal else (1, 0)
    mask = valid if horizontal else valid.T
    oriented = rotated_bgr if horizontal else np.swapaxes(rotated_bgr, 0, 1)
    length = mask.shape[0]
    any_valid = mask.any(axis=0)
    edges_all = (np.where(any_valid, np.argmax(mask, axis=0), length + 1) if low_side
                 else np.where(any_valid, length - 1 - np.argmax(mask[::-1], axis=0), -1))
    limits = [float(cross[0]), float(cross[1])]
    position = None
    for _ in range(2):
        span = np.arange(max(0, int(round(limits[0]))), max(0, int(round(limits[1]))) + 1)
        span = span[span < len(edges_all)]
        edges = edges_all[span]
        # CASE: 범위 안에 이미지가 없음
        if len(edges) == 0 or not np.all((edges >= 0) & (edges < length)):
            return None
        # CASE: 종이·덮개 색을 앎 → 이미지 끝 바로 안쪽(1~2픽셀)이 종이 색에 가까운 줄만 남긴다
        if paper_color is not None and cover_color is not None:
            sign = 1 if low_side else -1
            rows = np.clip(edges[None, :] + sign * np.array([1, 2])[:, None], 0, length - 1)
            colors = to_lab(np.ascontiguousarray(oriented[rows, span[None, :]])).astype(np.float32).mean(axis=0)
            touching = np.linalg.norm(colors - paper_color, axis=1) < np.linalg.norm(colors - cover_color, axis=1)
            # CASE: 종이가 닿은 줄이 있음
            if touching.any():
                edges = edges[touching]
        position = float(edges.min() if low_side else edges.max())
        for index, neighbor in enumerate(neighbors):
            # CASE: 이웃 변을 이미 다시 쟀음 → 그 선이 이 높이에서 지나는 곳
            if neighbor in lines:
                start, end = transform_points(matrix, [lines[neighbor].point, lines[neighbor].point + 100.0 * lines[neighbor].direction])
                # CASE: 이웃 선이 이 변과 나란하지 않음
                if abs(end[across] - start[across]) > 1e-6:
                    limits[index] = start[along] + (position - start[across]) * (end[along] - start[along]) / (end[across] - start[across])
        limits = sorted(limits)
    return straight_line(position, (limits[0], limits[1]), horizontal, inverse)


def remeasure_side(rotated_bgr: np.ndarray, valid: np.ndarray, name: str, side: SideFit, to_frame, cross: tuple, inverse: np.ndarray,
                   inward: np.ndarray, px_per_mm: float, cover_color: np.ndarray | None = None) -> Line | None:
    """줄인 이미지에서 찾은 경계 변 하나를 작업 해상도에서 다시 잰다. 돌려주는 값: 자를 선 (작업 이미지 좌표) 또는 None

    변 둘레 띠(바깥 3mm, 안쪽 17mm: 안쪽 그림자와 깊은 안쪽 종이 색까지)만 Lab으로 바꿔 단면을 만든다.
    cover_color: 덮개 색 (안쪽 띠가 덮개에 진 그림자인지 볼 때 쓴다)
    """
    horizontal = name in ("top", "bottom")
    low_side = name in ("top", "left")
    start, end = to_frame([side.edge_line.point, side.edge_line.point + 50.0 * side.edge_line.direction])
    along, across = (0, 1) if horizontal else (1, 0)
    # CASE: 변 방향이 바로 세운 좌표의 축과 거의 수직 (잘못 맞춘 경우)
    if abs(end[along] - start[along]) < 1e-6:
        return None
    slope = (end[across] - start[across]) / (end[along] - start[along])
    # 띠: 변이 길이 범위에서 지나는 위치 ± (바깥 3mm, 안쪽 17mm)
    ends = [start[across] + slope * (value - start[along]) for value in cross]
    outer, inner = REMEASURE_OUTSIDE_MM * px_per_mm, (INSIDE_DEEP_RING_MM[1] + 2.0) * px_per_mm
    lower = min(ends) - (outer if low_side else inner)
    upper = max(ends) + (inner if low_side else outer)
    size = rotated_bgr.shape[0] if horizontal else rotated_bgr.shape[1]
    first, last = max(0, int(np.floor(lower))), min(size, int(np.ceil(upper)) + 1)
    # CASE: 띠가 너무 좁음 (이미지 끝)
    if last - first < 4 * max(1, int(round(STEP_HALF_WIDTH_MM * px_per_mm))) + 2:
        return None
    band = rotated_bgr[first:last] if horizontal else rotated_bgr[:, first:last]
    band_valid = valid[first:last] if horizontal else valid[:, first:last]
    band_lab = to_lab(cv2.GaussianBlur(band, (0, 0), 0.7)).astype(np.float32)
    profile = axis_profile(band_lab, band_valid, px_per_mm, horizontal)
    profile.cover_lab = cover_color
    family = ProfileFamily(profile)
    # 띠 좌표 → 바로 세운 좌표: 가로지른 방향으로 first만큼 밀린다
    offset = np.array([0.0, first]) if horizontal else np.array([first, 0.0])
    inverse = inverse.copy()
    inverse[:, 2] += inverse[:, :2] @ offset
    index = int(np.argmin(np.abs(family.slopes_deg - np.degrees(np.arctan(slope)))))
    expected = start[across] - first + slope * (family.reference - start[along])
    strength = family.strength(index)
    reach = max(2, int(round(REMEASURE_SEARCH_MM * px_per_mm)))
    low, high = max(0, int(round(expected)) - reach), min(len(strength), int(round(expected)) + reach + 1)
    # CASE: 찾을 범위가 단면 밖
    if low >= high:
        return None
    position = low + int(np.argmax(strength[low:high]))
    profile = family.get(index)
    extent = segment_range(cross[0], cross[1], profile.segment_px, profile.step_z.shape[1])
    check = examine_side(profile, low_side, position, extent, px_per_mm)
    # CASE: 작업 해상도에서 경계를 확인하지 못함
    if check is None:
        return None
    edge_line, shift_px = refine_side_line(profile, name, position, cross, check, inverse, px_per_mm)
    return Line(edge_line.point + inward * shift_px, edge_line.direction)


def fit_rank(fit: SecondSearchFit, area: float) -> tuple:
    """덮개 가설·기울기 후보마다 맞춘 결과를 견주는 순위 (큰 것이 낫다).

    확실한 결과끼리는 큰 사각형 (문서 안의 그림·표는 늘 종이 안쪽에 있으므로, 종이를 덮개로 본 가설에서 그림이 '확실'해져도
    진짜 종이 사각형이 더 크다).
    확실하지 않은 결과끼리는 사각형 바깥이 덮개 색으로 설명되는 것 → 변 지지율 평균이 높은 것 (0.1 단위) → 큰 사각형 순
    (넓이만으로 견주면 덮개 일부를 종이로 본 가설이 이기므로).
    """
    # CASE: 사각형을 못 찾음
    if fit.quad is None:
        return (False, 0.0, False, -1.0, 0.0)
    mean_support = float(np.mean([side.support for side in fit.sides.values()]))
    return (fit.confident, area if fit.confident else 0.0, fit.outside_cover_ratio >= CONFIDENT_OUTSIDE_COVER_RATIO, round(mean_support, 1), area)


def fit_at_angle(evidence: Evidence, angle: float, px_per_mm: float) -> tuple:
    """정한 기울기로 외곽 사각형을 맞춘다. 돌려주는 값: (SecondSearchFit, 자를 선 사각형 넓이 (못 찾으면 0))"""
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

    own_checks = {}
    quick_results = {}

    def quick_check(side: str, candidate: tuple, cross_start: int, cross_end: int) -> tuple | None:
        """빠른 검사: 변 후보를 자기 경계가 보이는 범위로 한 번만 검사해 두고, 사각형 범위로는 지지율만 다시 잰다.

        자기 범위 검사를 통과하지 못한 예비 후보와 이미지 끝 변은 사각형 범위로 그대로 검사한다.
        """
        # CASE: 이미지 끝 변 후보 → 정밀 검사 그대로
        if candidate[0] == IMAGE_EDGE:
            return check(side, candidate, cross_start, cross_end)
        family = families[side in ("top", "bottom")]
        profile = family.get(candidate[1])
        key = (side, candidate)
        # CASE: 아직 자기 범위로 검사하지 않음
        if key not in own_checks:
            extent = seen_extent(profile, candidate[0])
            own_checks[key] = None if extent is None else examine_side(profile, side in ("top", "left"), candidate[0], extent, px_per_mm)
        own = own_checks[key]
        # CASE: 자기 범위 검사를 통과하지 못한 예비 후보 → 사각형 범위로 정밀 검사
        if own is None:
            return check(side, candidate, cross_start, cross_end)
        extent = segment_range(cross_start, cross_end, profile.segment_px, profile.step_z.shape[1])
        quick_key = (side, candidate, extent.start, extent.stop)
        # CASE: 같은 범위로 이미 잼
        if quick_key in quick_results:
            return quick_results[quick_key]
        support, strength, segment_count = side_support(profile, candidate[0], extent)
        # CASE: 사각형 범위에서 경계가 보이는 토막이 적음
        if segment_count < SIDE_MIN_SEGMENTS or support < SIDE_MIN_SUPPORT:
            quick_results[quick_key] = None
        else:
            quick_results[quick_key] = (candidate[0], replace(own, support=support, strength=strength))
        return quick_results[quick_key]

    def check(side: str, candidate: tuple, cross_start: int, cross_end: int) -> tuple | None:
        """변 후보 하나를 사각형 범위로 정밀 검사한다 (같은 범위는 한 번만). 돌려주는 값: (위치, SideCheck) 또는 None"""
        horizontal = side in ("top", "bottom")
        family = families[horizontal]
        low_side = side in ("top", "left")
        # CASE: 이미지 끝 변 후보 → 범위 안에서 이미지가 가장 바깥까지 나간 곳 (범위는 2mm 단위로 묶어 한 번만)
        if candidate[0] == IMAGE_EDGE:
            unit = max(1, int(round(IMAGE_EDGE_RANGE_UNIT_MM * px_per_mm)))
            cross_start, cross_end = (cross_start // unit) * unit, -(-cross_end // unit) * unit
            key = (side, candidate, cross_start, cross_end)
            # CASE: 같은 범위로 아직 검사하지 않음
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

    def rectangle_key(sides: dict, chosen_candidates: dict) -> tuple:
        """사각형 순위: 네 변이 모두 또렷한 것 먼저, 그중 가장 큰 것 (같으면 이미지 끝 변이 적고 지지율이 높은 쪽).

        또렷한 변 바로 바깥을 지나는 흐린 가짜 선(그림자 꼬리를 비스듬히 가로지르는 선 등)이 넓이만으로 이기지 않게 한다.
        크기는 자를 선(변 안쪽 그림자를 뺀 선) 기준.
        """
        crop_lines = {side: line_of(side, (sides[side][0], chosen_candidates[side][1]), sides[side][1].inner_shadow_mm * px_per_mm)
                      for side in SIDE_NAMES}
        crop_corners = corners_of(crop_lines)
        area = polygon_area([crop_corners[name] for name in ("top_left", "top_right", "bottom_right", "bottom_left")])
        mean_support = float(np.mean([value[1].support for value in sides.values()]))
        well_supported = all(value[1].support >= CONFIDENT_SUPPORT for value in sides.values())
        image_edges = sum(1 for value in sides.values() if value[1].image_edge)
        return (well_supported, round(area), -image_edges, mean_support)

    # 사각형 후보를 대략 넓이(기준 위치에서 잰 변 위치로 계산)가 큰 순서로 본다. 네 변이 모두 또렷한 사각형을 찾은 뒤에는
    # 그보다 넓이가 확실히 작은 후보는 더 보지 않는다 (가장 나은 사각형은 '네 변이 또렷한 것 중 가장 큰 것'이므로)
    positions = {side: np.array([nominal(side, candidate)[0] for candidate in candidates[side]], dtype=np.float64) for side in SIDE_NAMES}
    heights = positions["bottom"][None, :] - positions["top"][:, None]
    widths = positions["right"][None, :] - positions["left"][:, None]
    vertical_pairs = np.argwhere(heights >= min_size)
    horizontal_pairs = np.argwhere(widths >= min_size)
    areas = (heights[vertical_pairs[:, 0], vertical_pairs[:, 1]][:, None]
             * widths[horizontal_pairs[:, 0], horizontal_pairs[:, 1]][None, :])
    best = None
    passing = 0
    for flat in np.argsort(areas, axis=None)[::-1]:
        # CASE: 네 변이 또렷한 사각형을 이미 찾았고 남은 후보는 그보다 확실히 작음 → 그만 본다
        if best is not None and best[0][0] and areas.flat[flat] * AREA_ORDER_SLACK < best[0][1]:
            break
        vertical, horizontal = divmod(int(flat), areas.shape[1])
        top = candidates["top"][vertical_pairs[vertical][0]]
        bottom = candidates["bottom"][vertical_pairs[vertical][1]]
        left = candidates["left"][horizontal_pairs[horizontal][0]]
        right = candidates["right"][horizontal_pairs[horizontal][1]]
        chosen_candidates = {"top": top, "bottom": bottom, "left": left, "right": right}
        corners = corners_of({side: line_of(side, chosen_candidates[side]) for side in SIDE_NAMES})
        # 변마다 길이 방향 범위 = 이웃한 두 변과 만나는 곳 사이
        crosses = {
            "top": (corners["top_left"][0], corners["top_right"][0]), "bottom": (corners["bottom_left"][0], corners["bottom_right"][0]),
            "left": (corners["top_left"][1], corners["bottom_left"][1]), "right": (corners["top_right"][1], corners["bottom_right"][1]),
        }
        sides = {}
        # 경계 변을 먼저 검사하고, 이미지 끝 변은 이웃한 경계 변의 자를 선 사이에서 검사한다 (이웃 변 그림자 띠를 빼려고)
        # 경계 변 중 자기 범위 검사에서 떨어진 후보를 먼저 보면 대부분 빨리 끝난다 (이미지 끝 변은 이웃 변을 안 뒤에 맨 끝)
        order = sorted(SIDE_NAMES, key=lambda name: (chosen_candidates[name][0] == IMAGE_EDGE,
                                                     own_checks.get((name, chosen_candidates[name]), True) is not None))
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
            result = quick_check(side, candidate, max(0, cross[0]), cross[1])
            # CASE: 이 변이 종이 끝이 아님 → 이 사각형은 쓰지 않는다
            if result is None:
                break
            sides[side] = result
        # CASE: 네 변을 모두 통과하지 못함 / 네 변이 같은 종이를 둘러싸지 않음 (조명으로 어두워진 덮개, 덮개 안의 선 등)
        if len(sides) < 4 or not sides_match_paper(sides, evidence.cover_lab):
            continue
        passing += 1
        key = rectangle_key(sides, chosen_candidates)
        # CASE: 지금까지 중 가장 나은 사각형 후보 → 네 변을 사각형 범위로 정밀 검사해 확인한다
        if best is None or key > best[0]:
            exact = {}
            for side in order:
                cross = [int(round(crosses[side][0])), int(round(crosses[side][1]))]
                # CASE: 이미지 끝 변 → 빠른 검사와 같음 (이웃 경계 변의 자를 선 범위)
                if chosen_candidates[side][0] == IMAGE_EDGE:
                    exact[side] = sides[side]
                    continue
                result = check(side, chosen_candidates[side], max(0, cross[0]), cross[1])
                # CASE: 정밀 검사를 통과하지 못함
                if result is None:
                    break
                exact[side] = result
            # CASE: 정밀 검사도 통과하고 여전히 가장 나음
            if len(exact) == 4 and sides_match_paper(exact, evidence.cover_lab):
                key = rectangle_key(exact, chosen_candidates)
                # CASE: 정밀 검사 뒤에도 지금까지 중 가장 나음
                if best is None or key > best[0]:
                    best = (key, exact, chosen_candidates, crosses)

    # CASE: 조건을 통과한 사각형이 없음 → 확실하지 않은 결과로 돌려준다
    if best is None:
        return SecondSearchFit(angle_deg=angle, quad=None, confident=False, reasons=["조건을 통과한 사각형 없음"], candidate_count=0), 0.0

    _, chosen, chosen_candidates, crosses = best
    inverse = invert_affine(frame.matrix)
    lines = {}
    side_fits = {}
    inward_frame = {"top": (0.0, 1.0), "bottom": (0.0, -1.0), "left": (1.0, 0.0), "right": (-1.0, 0.0)}
    for side, (position, result) in chosen.items():
        horizontal = side in ("top", "bottom")
        family = families[horizontal]
        cross = crosses[side]
        inward = inverse[:, :2] @ np.array(inward_frame[side])
        inward = inward / np.linalg.norm(inward)
        edge_line, shift_px = None, 0.0
        # CASE: 이미지 끝 변 → 이미지가 가장 바깥까지 나간 곳을 지나는 곧은 선
        if result.image_edge:
            line = straight_line(position, cross, horizontal, inverse)
        # CASE: 경계를 찾은 변 → 토막마다 다시 찾고, 자를 선은 계단에서 그림자 폭만큼 안쪽
        else:
            edge_line, shift_px = refine_side_line(family.get(chosen_candidates[side][1]), side, position, cross, result, inverse, px_per_mm)
            line = Line(edge_line.point + inward * shift_px, edge_line.direction)
        lines[side] = line
        side_fits[side] = SideFit(side, "image_edge" if result.image_edge else "edge", line, result.support, result.outside_gap_mm,
                                  result.inner_shadow_mm, result.paper_visible, edge_line=edge_line, crop_shift_mm=shift_px / px_per_mm,
                                  inward=inward, paper_lab=result.paper_lab)
    quad = corners_from_lines(lines)
    reasons = []
    outside_ratio = outside_cover_ratio(evidence, quad, chosen) if quad is not None else 0.0
    inside_ratio = inside_cover_ratio(evidence, quad, chosen) if quad is not None else 1.0
    paper_visible_somewhere = any(fit.paper_visible for fit in side_fits.values() if fit.kind == "edge")
    # CASE: 지지율이 낮은 변이 있음
    if any(fit.support < CONFIDENT_SUPPORT for fit in side_fits.values()):
        reasons.append("지지율 낮은 변 있음")
    border_sides = sum(1 for side, (_, result) in chosen.items() if result.image_edge or result.outside_gap_mm is None)
    # CASE: 세 변 이상이 이미지 끝 → 문서가 이미지 거의 전체를 덮었다고 본 사각형이라 덮개 증거가 약하다
    if border_sides >= MAX_BORDER_SIDES:
        reasons.append(f"이미지 끝에 있는 변이 {border_sides}개 (문서가 이미지 거의 전체를 덮음)")
    lone = lone_tilted_side(side_fits)
    # CASE: 한 변만 기울기가 다름 → 다른 물체의 테두리를 변으로 잡았을 수 있다
    if lone is not None:
        reasons.append(f"한 변만 기울기가 다름 ({lone})")
    # CASE: 꼭짓점을 만들 수 없음
    if quad is None:
        reasons.append("꼭짓점을 만들 수 없음")
    # CASE: 사각형 바깥에 덮개 색이 아닌 곳이 많음 (덮개 색을 잘못 골랐거나, 문서 안의 그림을 문서로 봄, 다른 종이가 있음)
    elif outside_ratio < CONFIDENT_OUTSIDE_COVER_RATIO:
        reasons.append(f"사각형 바깥이 덮개 색이 아님 ({outside_ratio:.2f})")
    # CASE: 종이가 덮개와 구별되는데 사각형 안에 덮개 색이 많음 (덮개를 품은 사각형)
    if quad is not None and paper_visible_somewhere and inside_ratio > CONFIDENT_INSIDE_COVER_MAX:
        reasons.append(f"사각형 안에 덮개 색이 많음 ({inside_ratio:.2f})")
    fit = SecondSearchFit(angle_deg=angle_from_sides(side_fits, angle), quad=quad, sides=side_fits, confident=not reasons, reasons=reasons,
                     candidate_count=passing, outside_cover_ratio=outside_ratio, inside_cover_ratio=inside_ratio,
                     side_candidates={side: (chosen[side][0], float(families[side in ("top", "bottom")].slopes_deg[chosen_candidates[side][1]]))
                                      for side in SIDE_NAMES}, frame_angle_deg=angle, evidence=evidence)
    return fit, float(best[0][1])


def lone_tilted_side(side_fits: dict) -> str | None:
    """네 변이 모두 경계인데 세 변은 기울기가 같고 한 변만 다르면 그 변 이름. 아니면 None (이미지 끝 변은 이미지 방향이라 보지 않는다)."""
    # CASE: 경계 변이 넷이 아님
    if len(side_fits) != 4 or any(fit.kind != "edge" or fit.line is None for fit in side_fits.values()):
        return None
    angles = {name: side_angle_deg(fit.line.direction, name) for name, fit in side_fits.items()}
    for name, angle in angles.items():
        others = [value for other, value in angles.items() if other != name]
        # CASE: 나머지 세 변이 같은 기울기이고 이 변만 크게 다름
        if max(others) - min(others) <= LONE_SIDE_AGREE_DEG and abs(angle - float(np.mean(others))) > LONE_SIDE_OUTLIER_DEG:
            return name
    return None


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
    if outside.sum() < OUTSIDE_RATIO_MIN_MM2 * evidence.px_per_mm ** 2:
        return 1.0
    papers = [value[1].paper_lab for value in sides.values() if value[1].paper_lab is not None]
    limit = COVER_MAX_DISTANCE
    # CASE: 변에서 잰 종이 색이 있음 → 덮개 모형 거리가 그 종이의 절반 이하면 덮개로 본다 (상한 있음)
    if papers:
        paper = np.median(np.array(papers), axis=0)
        difference = paper - evidence.cover_lab
        paper_distance = float(np.sqrt(max(difference @ evidence.cover_inverse_covariance @ difference, 0.0)))
        limit = max(COVER_MAX_DISTANCE, min(COVER_RELATIVE_DISTANCE * paper_distance, COVER_RELATIVE_DISTANCE_CAP))
    explained = evidence.cover_distance[outside] <= limit
    # CASE: 종이 색을 앎 → 덮개 모형에서 벗어났어도 종이보다 덮개 평균 색에 훨씬 가까운 픽셀은 덮개로 본다 (변 검사와 같은 기준)
    if papers:
        colors = evidence.lab[outside]
        to_cover = np.linalg.norm(colors - evidence.cover_lab, axis=1)
        to_paper = np.linalg.norm(colors - np.median(np.array(papers), axis=0), axis=1)
        explained |= (to_cover <= COVER_RELATIVE_MAX_DELTA_E) & (to_cover <= COVER_RELATIVE_DISTANCE * to_paper)
    return float(explained.mean())


def inside_cover_ratio(evidence: Evidence, quad: np.ndarray, sides: dict | None = None) -> float:
    """사각형 안(이미지 안, 변에서 3mm 안쪽)에서 덮개 색인 픽셀 비율.

    덮개 색: 덮개 모형 거리 3 이하이면서, 변에서 잰 종이 색을 알면 그 종이 색보다 덮개 평균 색에 더 가까운 픽셀
    (미농지처럼 덮개가 비쳐 덮개와 색이 가까운 종이는 거리로는 덮개 같아도 종이 색에 더 가깝다).
    """
    shape = evidence.cover_distance.shape
    inside = np.zeros(shape, dtype=np.uint8)
    cv2.fillPoly(inside, [np.round(quad).astype(np.int32)], 255)
    inset = max(1, int(round(3.0 * evidence.px_per_mm)))
    inside = cv2.erode(inside, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * inset + 1, 2 * inset + 1))) > 0
    # CASE: 안쪽이 거의 없음
    if inside.sum() < OUTSIDE_RATIO_MIN_MM2 * evidence.px_per_mm ** 2:
        return 1.0
    cover = evidence.cover_distance[inside] <= COVER_MAX_DISTANCE
    papers = [value[1].paper_lab for value in (sides or {}).values() if value[1].paper_lab is not None]
    # CASE: 변에서 잰 종이 색이 있음 → 종이 색보다 덮개 평균 색에 더 가까운 픽셀만 덮개로 센다
    if papers:
        colors = evidence.lab[inside]
        paper = np.median(np.array(papers), axis=0)
        cover &= np.linalg.norm(colors - evidence.cover_lab, axis=1) < np.linalg.norm(colors - paper, axis=1)
    return float(cover.mean())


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
                     px_per_mm: float) -> tuple:
    """고른 변의 계단을 토막마다 다시 찾아 직선으로 맞춘다 (단면을 만든 이미지 좌표).

    돌려주는 값: (계단이 있는 선, 그 선에서 자를 선까지 안쪽으로 옮길 픽셀 수)
    변 안쪽에 그림자가 걸쳐 있고 그림자와 종이 사이 계단이 또렷하면 그 계단을 찾고, 종이 위 그림자 폭만큼 더 옮긴다.
    또렷하지 않으면(종이 위에서 서서히 옅어지는 그림자) 찾은 변의 계단에서 그림자 폭만큼 옮긴다.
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
        shift = inner_shadow_px - paper_edge_px
    # CASE: 그 밖 → 찾은 변 둘레에서 찾고 그림자 폭만큼 안쪽으로 옮긴다
    else:
        center = position
        direction = profile.total_z[position]
        direction = direction / max(float(np.linalg.norm(direction)), 1e-6)
        shift = inner_shadow_px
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
    # 바로 세운 좌표의 두 점 → 이미지 좌표
    start = np.array([cross[0], slope * cross[0] + intercept])
    end = np.array([cross[1], slope * cross[1] + intercept])
    # CASE: 세로 변 → (가로, 세로)가 뒤바뀐 단면이었으므로 바꿔 놓는다
    if not horizontal:
        start, end = start[::-1], end[::-1]
    start_work, end_work = transform_points(inverse, [start, end])
    direction_work = end_work - start_work
    return Line(start_work, direction_work / np.linalg.norm(direction_work)), float(shift)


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
