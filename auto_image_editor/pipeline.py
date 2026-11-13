"""파일 1장 처리 흐름.

0. 불러오기 (DPI 확인, 문서 찾기용 축소 이미지 만들기)
1~3. 문서 찾기
   - 1차 탐색 모델 (first_search_model.run_first_search, 늘 먼저 돈다): 여백(덮개) 색을 알아내 그와 다른 색 영역을 종이로 가려낸 뒤,
     그 테두리를 네 변으로 나눠 직선을 맞추고 경계선(그림자)을 판정한다
   - 2차 탐색 모델 (second_search_model.run_second_search, 설정 use_second_search_model): 색으로 먼저 가려내지 않고 '곧은 변 네 개로 둘러싸인
     사각형'을 이미지 전체의 밝기·색 계단으로 직접 맞춘다. 확실하고 1차 결과보다 낫다고 확인되면(choose_search_model)
     그 외곽·기울기로 1차 결과를 바꾼다
4. 기울기 기준 정하기: 경계선 → 평행한 두 변 → 수직인 두 변 → 넘버링 → 가장 긴 변
5. 넘버링 찾고 읽기
6. 글자 영역 찾기
7. 자를 영역 계산 (글자·넘버링 보존, 필요하면 ±1° 안에서 기울기 재보정)
8. 원본에서 한 번만 회전·자르기
9. 결과 분류 (완료 / 검수필요)
"""

from __future__ import annotations

import math
import time
import traceback
from dataclasses import replace, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import angle_selector
from .angle_selector import AngleDecision
from .attachments import find_protruding_attachments, split_attachment_by_paper_edge
from .whole_image import (
    TEXT_ANGLE_MIN_PEAK_RATIO, apply_margin_frame, document_fills_image, estimate_text_angle, find_margin_frame, is_readable_text,
    outline_margin_mismatch, text_ink_mask, whole_image_detection,
)
from .content_detector import detect_content_points
from .crop_planner import CropPlan, RotatedFrame, make_rotated_frame, plan_crop
from .edge_bands import extend_over_printed_bands
from .rough_edges import follow_rough_edges
from .geometry import compose_affine, invert_affine, rotation_about, transform_points, translation
from .image_io import LoadedImage, read_image
from .numbering_reader import NumberingReader, NumberingResult, bottom_right_area, find_numbering
from .search_model_choice import (
    PRINTED_LINE_MIN_SIDES,
    choose_search_model,
    colored_line_boundary_sides,
    outlines_agree,
    printed_line_boundary_sides,
)
from .first_search_model import PaperDetection, run_first_search
from .settings import STATUS_DONE, STATUS_ERROR, STATUS_REVIEW, Settings


# 남은 여백을 잴 때, '여백 색이 끝나는 곳 ~ 종이 색이 시작되는 곳' 띠가 이 폭(mm) 이상인 변만 그 띠를 여백으로 세지 않는다
# (그림자·옅은 그림자는 1.7mm 이상, 보통 종이 끝의 흐린 경계는 0.2~0.6mm. 합성 이미지 측정)
TRANSITION_BAND_MIN_MM = 0.8

# 접히거나 찢어져 없어진 모서리로 보는 빈 곳의 조건 (요구사항 2026-11-01: 그 자리를 종이로 채워 계산해 빈 종이를 잘라 내지 않는다.
# 2026-11-08 확인: 모서리 세모 덮개는 남아도 된다. 변을 따라 남는 덮개 띠만 잘라 낸다 — crop_planner.edge_trim_zone)
# - 찾은 네 변 직사각형의 꼭짓점에서 이 거리(mm) 안까지 닿아 있다
MISSING_CORNER_REACH_MM = 3.0
# - 직사각형 변에서 이만큼(mm) 넘게 안쪽까지 비어 있다 (휜 변·종이 끝의 흐린 경계처럼 얇게 빈 곳은 채우지 않는다)
MISSING_CORNER_MIN_DEPTH_MM = 2.0
# - 이웃한 두 변 방향으로 각각 변 길이의 이 비율보다 짧다 (한 변 전체를 따라 빈 곳 = 종이 위 그림자·검은 띠는 채우지 않는다)
MISSING_CORNER_MAX_SIDE_RATIO = 0.45
# - 단, 이만큼(mm) 넘게 깊고 세모꼴(변에서 2mm 넘게 안쪽 빈 곳이 감싸는 상자의 이 비율 이하)이면 펼친 봉투의 뾰족한 덮개 옆 빈 곳이라 길어도 채운다
#   (요구사항 2026-11-01: 덮개를 펼친 봉투는 덮개 끝까지 다 남긴다. 2026-11-05 채점을 요구사항에 맞추자 돈봉투 덮개를 통째로 잘라
#    완료로 내던 것이 드러났다. 그림자·검은 띠는 얇거나 네모꼴이다)
FLAP_SIDE_MIN_DEPTH_MM = 12.0
FLAP_SIDE_MAX_FILL_RATIO = 0.7
# 세모꼴은 감싸는 상자의 이 비율 이상을 채운다 (봉투 합성 12장의 덮개 옆 빈 곳 0.46~0.51).
# 찢긴 변을 따라 가늘고 길게 빈 곳(2026-11-08 실제 찢긴 신문 0.09)은 덮개 옆이 아니다
FLAP_SIDE_MIN_FILL_RATIO = 0.3
# 뾰족한 덮개 끝을 변으로 쓴 꼭짓점은 이미지 끝에서 이만큼(mm) 넘게 안쪽이어야 채운다 (이미지 끝에 걸린 문서와 구별)
FLAP_CORNER_IMAGE_MARGIN_MM = 2.0

# 테두리(바깥 여백이 끝나는 곳) 바깥의 글자를 OCR로 확인할 때, 테두리보다 이만큼(mm) 더 깊이까지 읽는다 (테두리에 걸친 글자도 통째로 읽히게)
READ_ZONE_CONTEXT_MM = 10.0
# OCR은 짧은 변이 이 크기(px)보다 작은 이미지를 그만큼 늘려 읽는다 (가로 190px 구역 1장에 7초). 구역을 이 크기 이상으로 잘라 온다
READ_ZONE_MIN_PX = 736


@dataclass
class ProcessResult:
    """파일 1장 처리 결과."""

    source_path: Path
    status: str
    reasons: list = field(default_factory=list)  # 검수·오류 사유
    notes: list = field(default_factory=list)  # 참고 설명
    numbering: str | None = None
    numbering_score: float = 0.0
    paper_angle_deg: float | None = None  # 찾은 종이 기울기
    correction_deg: float | None = None  # 바로잡느라 돌린 각도 (= -종이 기울기)
    angle_basis: str = ""
    angle_detail: str = ""
    output_bgr: np.ndarray | None = None
    geometry: dict = field(default_factory=dict)  # 원본 해상도 좌표의 검출 결과
    elapsed_sec: float = 0.0
    error_detail: str = ""  # 오류가 났을 때 개발자용 상세 내용


class ScaleMapping:
    """원본 해상도 좌표와 작업(축소) 이미지 좌표 사이의 변환."""

    def __init__(self, full_shape: tuple, work_shape: tuple) -> None:
        full_h, full_w = full_shape[:2]
        work_h, work_w = work_shape[:2]
        scale_x, scale_y = work_w / full_w, work_h / full_h
        # 픽셀 중심 기준 변환: work = (full + 0.5) × scale - 0.5
        self.full_to_work = np.array([[scale_x, 0, 0.5 * scale_x - 0.5], [0, scale_y, 0.5 * scale_y - 0.5]], dtype=np.float64)
        self.work_to_full = invert_affine(self.full_to_work)
        self.factor = 2.0 / (scale_x + scale_y)  # 작업 좌표 1픽셀 = 원본 몇 픽셀
        self.work_center = np.array([work_w / 2.0, work_h / 2.0])

    def rotated_full_matrix(self, frame) -> np.ndarray:
        """원본 해상도 이미지 → (작업 좌표계 바로 세운 프레임을 factor배 키운) 좌표 변환."""
        full_center = transform_points(self.work_to_full, [self.work_center])[0]
        matrix = rotation_about(full_center, -frame.paper_angle_deg)
        matrix[:, 2] += self.factor * frame.offset + self.factor * self.work_center - full_center
        return matrix


def make_work_image(full_bgr: np.ndarray, dpi: float, work_dpi: float) -> np.ndarray:
    """문서 찾기용 축소 이미지를 만든다."""
    scale = work_dpi / dpi
    # CASE 1: 원본 해상도가 작업 해상도 이하 → 그대로 사용
    if scale >= 1.0:
        return full_bgr.copy()
    # CASE 2: 줄여서 사용 (평균을 내며 줄여 잡음도 줄어든다)
    height, width = full_bgr.shape[:2]
    return cv2.resize(full_bgr, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))), interpolation=cv2.INTER_AREA)


def paper_box_in_frame(paper_mask: np.ndarray, frame) -> tuple:
    """바로 세운 좌표계에서 종이가 차지하는 범위 (x0, y0, x1, y1)."""
    rotated = cv2.warpAffine(paper_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
    rows = np.where(rotated.any(axis=1))[0]
    columns = np.where(rotated.any(axis=0))[0]
    return float(columns[0]), float(rows[0]), float(columns[-1] + 1), float(rows[-1] + 1)


def read_numbering(
    reader: NumberingReader,
    full_bgr: np.ndarray,
    mapping: ScaleMapping,
    paper_mask: np.ndarray,
    paper_angle_deg: float,
    work_px_per_mm: float,
    settings: Settings,
) -> NumberingResult | None:
    """주어진 기울기로 바로 세운 문서에서 넘버링을 찾는다. 결과 좌표는 원본 작업 좌표."""
    frame = make_rotated_frame(paper_mask.shape, paper_angle_deg)
    full_matrix = mapping.rotated_full_matrix(frame)
    factor = mapping.factor
    to_original_work = invert_affine(frame.matrix)

    def extract_region(x0: float, y0: float, x1: float, y1: float) -> tuple:
        """바로 세운 작업 좌표의 영역을 원본 해상도로 잘라 오고, 영역 좌표 → 원본 작업 좌표 변환을 함께 준다."""
        size = (max(1, int(math.ceil((x1 - x0) * factor))), max(1, int(math.ceil((y1 - y0) * factor))))
        matrix = compose_affine(translation(-x0 * factor, -y0 * factor), full_matrix)
        region = cv2.warpAffine(full_bgr, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        def to_caller(points: np.ndarray) -> np.ndarray:
            rotated_work = np.asarray(points, dtype=np.float64) / factor + np.array([x0, y0])
            return transform_points(to_original_work, rotated_work)

        return region, to_caller

    paper_box = paper_box_in_frame(paper_mask, frame)
    result = find_numbering(
        reader,
        extract_region,
        paper_box,
        work_px_per_mm,  # paper_box가 작업 좌표이므로 작업 좌표 기준 1mm 픽셀 수
        settings.numbering_min_score,
        (settings.numbering_search_width_ratio, settings.numbering_search_height_ratio),
        (settings.numbering_zone_width_ratio, settings.numbering_zone_height_ratio),
    )
    return result


def readable_text_boxes(reader: NumberingReader, full_bgr: np.ndarray, mapping: ScaleMapping, side: str, depth_px: int,
                        work_px_per_mm: float) -> list:
    """이미지 한 변에서 depth_px(작업 좌표)까지의 구역에 OCR로 읽히는 글자가 있는지 본다.

    돌려주는 값: 읽힌 글자마다 (그 변에서 글자가 시작하는 깊이, 변 방향 위치) — 작업 좌표 px. 테두리에 걸친 글자도 통째로 읽히게
    구역보다 조금 더 깊이(READ_ZONE_CONTEXT_MM)까지 잘라 와 읽고, depth_px 안에서 시작하는 글자만 읽는다.
    원본 해상도로 읽는다 (작업 이미지 150dpi에서는 높이 2mm 바닥글이 12픽셀이라 잘 읽히지 않는다).
    """
    factor = mapping.factor
    full_height, full_width = full_bgr.shape[:2]
    across = full_height if side in ("top", "bottom") else full_width
    limit = depth_px * factor   # 이 깊이 안에서 시작하는 글자만 읽는다 (원본 px)
    # OCR은 짧은 변이 READ_ZONE_MIN_PX보다 작은 이미지를 크게 늘려 읽어 느려지므로, 구역이 좁으면 그만큼 더 깊이 잘라 온다
    zone_depth = int(min(across, max(math.ceil(limit + READ_ZONE_CONTEXT_MM * work_px_per_mm * factor), READ_ZONE_MIN_PX)))
    # CASE 1: 위 변
    if side == "top":
        zone = full_bgr[:zone_depth]
    # CASE 2: 아래 변
    elif side == "bottom":
        zone = full_bgr[full_height - zone_depth:]
    # CASE 3: 왼쪽 변
    elif side == "left":
        zone = full_bgr[:, :zone_depth]
    # CASE 4: 오른쪽 변
    else:
        zone = full_bgr[:, full_width - zone_depth:]

    def depth_and_position(box: np.ndarray) -> tuple:
        """글자 상자가 그 변에서 시작하는 깊이와 변 방향 위치(상자 가운데) — 원본 px."""
        center_x, center_y = float(box[:, 0].mean()), float(box[:, 1].mean())
        # CASE 1: 위 변 → 상자의 위 끝
        if side == "top":
            return float(box[:, 1].min()), center_x
        # CASE 2: 왼쪽 변 → 상자의 왼쪽 끝
        if side == "left":
            return float(box[:, 0].min()), center_y
        # CASE 3: 아래 변 → 구역의 아래 끝에서 상자의 아래 끝까지
        if side == "bottom":
            return zone_depth - float(box[:, 1].max()), center_x
        # CASE 4: 오른쪽 변 → 구역의 오른쪽 끝에서 상자의 오른쪽 끝까지
        return zone_depth - float(box[:, 0].max()), center_y

    items = reader.read_items(np.ascontiguousarray(zone), should_read=lambda box: depth_and_position(box)[0] < limit)
    readable = [depth_and_position(item.box) for item in items if is_readable_text(item.text, item.score)]
    return [(depth / factor, position / factor) for depth, position in readable]


def shadow_segments(detection: PaperDetection, mapping: ScaleMapping) -> list:
    """확인용 이미지에 그릴 그림자 선분들 (원본 해상도 좌표)."""
    segments = []
    quad = detection.quad
    corner_pairs = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
    for side, side_line in detection.sides.items():
        # CASE: 그림자가 있는 변만 그린다
        if side_line.has_shadow:
            first, second = corner_pairs[side]
            segments.append(transform_points(mapping.work_to_full, quad[[first, second]]))
    return segments


def numbering_surroundings_off_paper(
    work_bgr: np.ndarray,
    numbering_polygon: np.ndarray,
    detection: PaperDetection,
    px_per_mm: float,
) -> float:
    """넘버링 상자의 네 변 바로 바깥(1.5mm 띠)마다, 종이 위에 있으면서 종이 색이 아닌 부분의 비율을 재서 가장 큰 값을 돌려준다.

    포스트잇이 도장 한쪽 끝을 가렸거나 검정 영역에 일부가 묻혔으면, 그쪽 띠가 종이 색이 아니다.
    종이 바깥(여백)은 빼고 보므로 종이 끝 가까이 찍힌 정상 도장에는 영향이 없다.
    조명이 고르지 않았으면 문서 찾기 때와 같게 평평하게 고친 색으로 비교한다.
    """
    from .first_search_model import polygon_to_mask

    shape = work_bgr.shape[:2]
    paper_quad = detection.quad
    paper_lab = detection.paper_lab
    lab = detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    # 종이 경계의 흐린 부분(0.7mm)은 종이 색이 아니므로 빼고 본다 (종이 끝 가까이 찍힌 도장 오인 방지)
    edge_margin = max(3, int(round(2 * 0.7 * px_per_mm)) | 1)
    paper_area = cv2.erode(polygon_to_mask(paper_quad, shape), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (edge_margin, edge_margin))) > 0
    corners = cv2.boxPoints(cv2.minAreaRect(np.asarray(numbering_polygon, dtype=np.float32))).astype(np.float64)
    center = corners.mean(axis=0)
    gap = 0.3 * px_per_mm
    width = 1.5 * px_per_mm
    worst = 0.0
    for index in range(4):
        start, end = corners[index], corners[(index + 1) % 4]
        normal = np.array([-(end - start)[1], (end - start)[0]])
        normal /= max(np.linalg.norm(normal), 1e-6)
        # 바깥쪽을 향하게 맞춘다
        if np.dot((start + end) / 2 - center, normal) < 0:
            normal = -normal
        strip = np.array([start + normal * gap, end + normal * gap, end + normal * (gap + width), start + normal * (gap + width)])
        strip_pixels = (polygon_to_mask(strip, shape) > 0) & paper_area
        # CASE: 종이 위에 있는 띠가 거의 없음 (종이 끝 바깥) → 이 변은 판단하지 않음
        if strip_pixels.sum() < 10:
            continue
        # 가릴 수 있는 것(검정 영역·포스트잇)만 센다. 오래된 종이의 얼룩·잉크 번짐은 조금 어두울 뿐이라 가린 것이 아니다
        # (2026-11-10 실제 스캔 추가 세트 01번: 넘버링 옆 얼룩 때문에 바르게 읽은 넘버링이 검수로 갔다)
        occluder = occluder_like_pixels(lab[strip_pixels], paper_lab, picture_document_suspected(detection))
        worst = max(worst, float(occluder.mean()))
    return worst


def occluder_like_pixels(lab_pixels: np.ndarray, paper_lab: np.ndarray, picture_document: bool) -> np.ndarray:
    """넘버링을 가릴 수 있는 색인지: 종이보다 훨씬 어둡거나(검정 영역) 종이와 색(a·b)이 다르다(포스트잇).

    lab_pixels는 (..., 3) 모양의 Lab 값. 조금 어두운 얼룩·그늘·붓자국은 가릴 수 있는 것이 아니다.
    picture_document: 그림·사진 문서로 보이는 경우 (picture_document_suspected 참고)
    """
    # CASE: 그림·사진 문서 → 종이 색이 아닌 곳은 모두 센다 (예전 기준). 잰 '종이 색'이 사진 색일 수 있고, 사진 문서의 자르기는
    # 아직 믿을 만하지 않아 검수필요로 막아 두는 것이 맞다 (설계 8장 2026-11-05 시험: 사진 문서 100장에서 완료로 바뀐 18장 중 정답 2장)
    if picture_document:
        return np.linalg.norm(lab_pixels - paper_lab, axis=-1) > 15.0
    darkness = paper_lab[0] - lab_pixels[..., 0]
    chroma_difference = np.linalg.norm(lab_pixels[..., 1:] - paper_lab[1:], axis=-1)
    return (darkness > HIDDEN_BLOCK_MIN_DARKNESS_L) | (chroma_difference > HIDDEN_BLOCK_MIN_CHROMA)


def picture_document_suspected(detection: PaperDetection) -> bool:
    """넘버링 자리의 색 판단에서 '그림·사진 문서'로 보고 예전의 엄격한 기준을 쓸지 정한다.

    그림·사진이 종이 대부분을 차지해 종이 색을 종이 끝 띠에서 쟀거나(paper_color_from_edge), 잰 종이 색이 종이일 수 없게
    어두우면(어두운 사진을 종이 색으로 잼) 그림·사진 문서다. 2026-11-10 합성 사진 문서(broad_901 330·726번): 종이 색이 L 25~29로 잡혀
    새 기준으로는 아무것도 세지 않아 자르기가 틀린 사진 문서가 완료로 나갔다.
    """
    return bool(detection.paper_color_from_edge or detection.paper_lab[0] < PICTURE_PAPER_MAX_L)


def shadow_band_mask(detection: PaperDetection) -> np.ndarray | None:
    """그림자로 판정된 변들의 그림자 띠를 합친 마스크(원본 작업 좌표). 그림자가 없으면 None."""
    mask = None
    for side, band in detection.edge_band_masks.items():
        side_line = detection.sides.get(side)
        # CASE: 그림자로 판정된 변의 띠만 합친다
        if side_line is not None and side_line.has_shadow:
            mask = band.copy() if mask is None else cv2.bitwise_or(mask, band)
    return mask


def corner_inside_image(corner: np.ndarray, shape: tuple, margin_px: float) -> bool:
    """꼭짓점이 이미지 끝에서 margin_px 넘게 안쪽에 있는지."""
    height, width = shape[:2]
    return margin_px < corner[0] < width - margin_px and margin_px < corner[1] < height - margin_px


def is_triangle_like(upright_points: np.ndarray) -> bool:
    """빈 곳(바로 세운 좌표의 픽셀들)이 감싸는 상자의 FLAP_SIDE_MIN_FILL_RATIO 이상, FLAP_SIDE_MAX_FILL_RATIO 이하를 차지하는 세모꼴인지.

    변에서 얇게(2mm 안) 빈 픽셀은 빼고 받는다. 변을 따라 붙은 1~2픽셀 틈이 네모꼴 빈 곳(그림자 등)의 감싸는 상자를
    늘려 세모꼴처럼 보이게 하지 않도록.
    """
    # CASE: 깊게 빈 픽셀이 없음
    if len(upright_points) == 0:
        return False
    box_area = max((np.ptp(upright_points[:, 0]) + 1) * (np.ptp(upright_points[:, 1]) + 1), 1.0)
    return FLAP_SIDE_MIN_FILL_RATIO * box_area <= len(upright_points) <= FLAP_SIDE_MAX_FILL_RATIO * box_area


def find_missing_corners(detection: PaperDetection, paper_angle_deg: float, px_per_mm: float) -> tuple:
    """찾은 네 변 직사각형 안에서 모서리 쪽이 비어 있는 곳(접히거나 찢어져 없어진 모서리, 펼친 봉투 덮개 옆)을 찾는다.

    돌려주는 값: (빈 곳 마스크(bool), 펼친 봉투 덮개 옆 빈 곳인지) 목록 — 빈 곳이 없으면 []
    """
    from .first_search_model import polygon_to_mask

    paper = detection.paper_mask
    quad = np.asarray(detection.quad, dtype=np.float64)
    missing = cv2.bitwise_and(polygon_to_mask(quad, paper.shape), cv2.bitwise_not(paper))
    # CASE: 직사각형 안에 빈 곳이 없음
    if not missing.any():
        return []
    frame = make_rotated_frame(paper.shape, paper_angle_deg)
    upright_quad = transform_points(frame.matrix, quad)
    side_width = float(np.ptp(upright_quad[:, 0]))
    side_height = float(np.ptp(upright_quad[:, 1]))
    # 직사각형 변에서 얼마나 안쪽까지 비었는지 재려고, 직사각형 안쪽에서 바깥까지의 거리를 구한다
    inside_quad = polygon_to_mask(quad, paper.shape)
    depth_map = cv2.distanceTransform(inside_quad, cv2.DIST_L2, 5) / px_per_mm
    reach_px = MISSING_CORNER_REACH_MM * px_per_mm
    corners = []
    # 꼭짓점 순서(위왼쪽, 위오른쪽, 아래오른쪽, 아래왼쪽)마다 그 꼭짓점에서 만나는 두 변
    corner_sides = (("top", "left"), ("top", "right"), ("bottom", "right"), ("bottom", "left"))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((missing > 0).astype(np.uint8), connectivity=8)
    for label in range(1, count):
        part = labels == label
        ys, xs = np.nonzero(part)
        points = np.stack([xs, ys], axis=1).astype(np.float64)
        corner_distances = [float(np.min(np.linalg.norm(points - corner, axis=1))) for corner in quad]
        nearest_corner = int(np.argmin(corner_distances))
        # CASE: 꼭짓점 가까이에 닿지 않음 (변 가운데의 홈·구멍 등) → 모서리가 아니다
        if corner_distances[nearest_corner] > reach_px:
            continue
        # CASE: 얇게 빈 곳 (휜 변·흐린 경계) → 모서리가 아니다
        if float(depth_map[part].max()) < MISSING_CORNER_MIN_DEPTH_MM:
            continue
        upright = transform_points(frame.matrix, points)
        long_along_side = np.ptp(upright[:, 0]) > side_width * MISSING_CORNER_MAX_SIDE_RATIO or np.ptp(upright[:, 1]) > side_height * MISSING_CORNER_MAX_SIDE_RATIO
        triangle = is_triangle_like(upright[depth_map[ys, xs] >= MISSING_CORNER_MIN_DEPTH_MM])
        deep_triangle = float(depth_map[part].max()) >= FLAP_SIDE_MIN_DEPTH_MM and triangle
        corner_valid = all(detection.sides.get(side) is not None and detection.sides[side].valid for side in corner_sides[nearest_corner])
        # CASE: 그 꼭짓점에서 만나는 변이 울퉁불퉁한 변 → 빈 곳은 종이 끝이 들어간 곳이라 모서리로 보지 않는다 (요구사항 2026-11-07: 덮개를 줄인다)
        if any(side in detection.rough_sides for side in corner_sides[nearest_corner]):
            continue
        # CASE: 그 꼭짓점에서 만나는 두 변 중 하나라도 곧은 변으로 찾지 못함 (문서가 이미지 끝에 걸려 그 변을 이미지 끝으로 대신한 경우 등)
        #       → 꼭짓점 위치를 믿을 수 없고, 빈 곳이 이미지 끝과 종이 사이의 여백일 수 있어 모서리로 보지 않는다.
        #       단, 뾰족한 덮개 옆 빈 곳이고 그 꼭짓점이 이미지 안쪽(이미지 끝에서 2mm 넘게)이면 덮개 끝을 변으로 쓴 것이라 모서리로 본다
        if not corner_valid and not (deep_triangle and corner_inside_image(quad[nearest_corner], paper.shape, FLAP_CORNER_IMAGE_MARGIN_MM * px_per_mm)):
            continue
        # CASE: 한 변을 따라 길게 빈 곳인데 펼친 봉투 덮개 옆처럼 깊은 세모꼴이 아님 (종이 위 그림자·이미지 끝 검은 띠 등)
        # → 모서리가 없어진 것이 아니다
        if long_along_side and not deep_triangle:
            continue
        # CASE: 접히거나 찢어져 없어진 모서리, 또는 펼친 봉투 덮개 옆 빈 곳 (한 변을 따라 길고 깊은 세모꼴)
        corners.append((part, bool(long_along_side and deep_triangle)))
    return corners


def fill_missing_corners(detection: PaperDetection, paper_angle_deg: float, px_per_mm: float) -> tuple:
    """찾은 네 변 직사각형 안에서 모서리 쪽이 비어 있으면(접히거나 찢어져 없어진 모서리) 그 자리를 모두 종이로 채운 마스크를 만든다.

    돌려주는 값: (채운 종이 마스크, 채운 모서리 수, 펼친 봉투 덮개 옆 빈 곳을 채웠는지)
    """
    corners = find_missing_corners(detection, paper_angle_deg, px_per_mm)
    filled = detection.paper_mask.copy()
    for part, _ in corners:
        filled[part] = 255
    return filled, len(corners), any(flap_side for _, flap_side in corners)


def margin_depth_mm(
    allowed_mask: np.ndarray,
    frame: RotatedFrame,
    rect: tuple,
    px_per_mm: float,
    outside_image_only: bool = False,
    allowed_boxes: tuple = (),
) -> float:
    """바로 세운 좌표의 자르기 영역(rect) 안에서 allowed_mask(종이 등, 원본 작업 좌표)가 아닌 곳이
    allowed_mask에서 가장 멀리 떨어진 거리(mm)를 구한다. 그런 곳이 없으면 0.

    원본 이미지 밖(바로 세우면 생기는 빈 모서리, 계산 영역 밖)도 allowed가 아닌 곳으로 센다.
    outside_image_only=True면 원본 이미지 밖(여백 색으로 채우는 곳)만 잰다.
    allowed_boxes: 바로 세운 좌표의 상자들 (x0, y0, x1, y1). 이 안도 allowed로 본다.
    """
    allowed = cv2.warpAffine(allowed_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
    x0, y0, x1, y1 = (int(round(value)) for value in rect)
    height, width = allowed.shape
    pad = max(0, -x0, -y0, x1 - width, y1 - height)
    # CASE: 자르기 영역이 계산 영역 밖으로 나감(원본 밖) → 바깥을 0(종이 아님)으로 채워 넓힌다
    if pad > 0:
        allowed = cv2.copyMakeBorder(allowed, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    for box in allowed_boxes:
        # CASE: 상자가 있으면 그 안을 allowed로 채운다 (넓힌 판 좌표로 옮겨서)
        if box is not None:
            box_x0, box_y0, box_x1, box_y1 = (int(round(value)) + pad for value in box)
            allowed[max(0, box_y0):max(0, box_y1), max(0, box_x0):max(0, box_x1)] = 255
    distance_to_allowed = cv2.distanceTransform((allowed == 0).astype(np.uint8), cv2.DIST_L2, 5)
    inside_crop = distance_to_allowed[y0 + pad:y1 + pad, x0 + pad:x1 + pad]
    # CASE: 자르기 영역이 비어 있음
    if inside_crop.size == 0:
        return 0.0
    # CASE: 원본 이미지 밖만 잰다 → 원본 이미지 안은 0으로 둔다
    if outside_image_only:
        image_area = cv2.warpAffine(np.full(allowed_mask.shape, 255, dtype=np.uint8), frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
        image_area = cv2.copyMakeBorder(image_area, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        inside_crop = np.where(image_area[y0 + pad:y1 + pad, x0 + pad:x1 + pad] > 0, 0.0, inside_crop)
    return float(inside_crop.max()) / px_per_mm


def margin_outside_paper_mm(detection: PaperDetection, plan: CropPlan, px_per_mm: float, outline_trusted: bool = True) -> float:
    """자른 결과에 남은 여백 중 '찾은 문서 바깥까지 잘라 생긴 여백'이 가장 멀리 떨어진 거리(mm)를 구한다. 없으면 0.

    문서 모양 때문에 어쩔 수 없이 남는 여백(찢어진 모서리, 사다리꼴 날개, 덮개가 펼쳐진 봉투, 문서가 이미지 끝에 걸려
    생기는 빈 모서리)은 세지 않는다 (요구사항 2026-10-31). 그런 여백은 모두 찾은 종이가 차지하는 범위
    (바로 세운 좌표에서 종이를 감싸는 직사각형) 안에 있으므로, 그 범위 바깥의 여백만 잰다.
    그 바깥까지 자르게 되는 것은 문서 밖의 얼룩·글자를 내용으로 봤거나 문서 외곽을 잘못 찾은 경우다.
    넘버링이 종이 끝에 붙어 있어 넘버링 1mm 때문에 종이 밖이 들어간 곳, 그림자 띠(그 아래 글자 때문에 남긴 그림자)도 세지 않는다.
    outline_trusted=False(문서 변으로 기울기를 정하지 못해 찾은 외곽을 믿을 수 없음)이면 종이를 감싸는 직사각형을 빼지 않고
    결과의 모든 여백을 잰다 (겹친 문서가 한 덩어리로 잡혀 다른 종이까지 잘라 넣은 경우를 놓치지 않도록).
    """
    allowed = detection.paper_mask
    # 가장자리 띠는 0.8mm보다 넓은 부분(그림자)만 여백에서 뺀다. 종이 끝 바로 바깥의 흐린 가장자리(0.2~0.5mm)까지 빼면
    # 찢어진 모서리·날개·채운 쐐기의 여백을 그만큼 작게 잰다
    fringe_size = max(3, int(round(TRANSITION_BAND_MIN_MM * px_per_mm)) | 1)
    fringe_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fringe_size, fringe_size))
    for band in detection.edge_band_masks.values():
        allowed = cv2.bitwise_or(allowed, cv2.morphologyEx(band, cv2.MORPH_OPEN, fringe_kernel))
    for side, band in detection.transition_band_masks.items():
        side_line = detection.sides.get(side)
        # CASE: 그림자처럼 넓은 띠(0.8mm 이상)만 여백에서 뺀다
        # (보통 종이 끝의 흐린 경계는 0.2~0.6mm라, 이것까지 빼면 찢어진 모서리·날개 여백을 그만큼 작게 잰다)
        if side_line is not None and side_line.transition_width_mm >= TRANSITION_BAND_MIN_MM:
            allowed = cv2.bitwise_or(allowed, band)
    rotated_paper = cv2.warpAffine(detection.paper_mask, plan.frame.matrix, plan.frame.size, flags=cv2.INTER_NEAREST)
    rows = np.where(rotated_paper.any(axis=1))[0]
    columns = np.where(rotated_paper.any(axis=0))[0]
    paper_extent = None
    # CASE: 외곽을 믿을 수 있고 바로 세운 좌표에 종이가 있음 → 종이를 감싸는 직사각형 안은 문서 모양 때문에 남는 여백으로 보고 세지 않는다
    if outline_trusted and len(rows) and len(columns):
        paper_extent = (columns[0], rows[0], columns[-1] + 1, rows[-1] + 1)
    return margin_depth_mm(allowed, plan.frame, plan.rect, px_per_mm, allowed_boxes=(paper_extent, plan.numbering_box))


# 넘버링 둘레·우측 하단 모서리 구역에서 '넘버링을 가릴 수 있는 것'으로 볼 색 조건 (2026-11-10 실제 스캔 추가 세트 09·10번: 오래된 종이의 얼룩·
# 찢긴 끝의 때·그림 붓자국이 덩어리로 세어져 바르게 읽은 넘버링이 검수로 갔다. 가릴 수 있는 것은 검정 영역·포스트잇뿐이다)
HIDDEN_BLOCK_MIN_DARKNESS_L = 40.0  # 종이보다 이만큼(L) 어두워야 검정 영역으로 본다 (얼룩·때는 보통 L 15~35 차이)
HIDDEN_BLOCK_MIN_CHROMA = 20.0  # 종이와 색(a·b) 차이가 이만큼 나야 포스트잇으로 본다 (누런 얼룩은 10 안팎)
HIDDEN_BLOCK_COVER_TOLERANCE = 15.0  # 덮개 색과 이 거리(Lab) 안이면 덮개가 비친 것으로 본다
# 넘버링 자리가 '그림·사진 위'로 보이는 조건 → 예전 기준(종이 색이 아닌 곳 모두)으로 돌아간다 (occluder_like_pixels 참고)
PICTURE_PAPER_MAX_L = 45.0  # 잰 종이 색이 이보다 어두우면 종이가 아니라 어두운 사진 색을 종이 색으로 잰 것이다 (종이는 바래도 L 50 넘음)
HIDDEN_ZONE_PICTURE_RATIO = 0.5  # 모서리 구역의 절반 넘게 종이 색이 아니면 넘버링이 사진·그림 위에 찍힌 것이다


def hidden_area_in_main_corner(
    work_bgr: np.ndarray,
    detection: PaperDetection,
    paper_angle_deg: float,
    px_per_mm: float,
    settings: Settings,
) -> float:
    """우측 하단 모서리 구역(넘버링이 보통 찍히는 곳)에서 넘버링을 가릴 수 있는 큰 덩어리가 차지하는 비율을 구한다.

    검정 영역(종이보다 훨씬 어두움)·포스트잇(종이와 색이 다름)처럼 넓게 칠해진 곳만 센다. 글자 획은 가늘어서 2mm 크기로
    열기(opening)하면 사라지고, 오래된 종이의 얼룩·그늘·그림 붓자국은 종이보다 조금 어두울 뿐이라 세지 않는다.
    찢어지거나 울퉁불퉁한 종이 끝에서 종이 모양 안으로 들어온 덮개(덮개 색이면서 종이 끝과 이어짐)도 세지 않는다.
    그림·사진 문서로 보이거나 구역의 절반 넘게 종이 색이 아니면(넘버링이 사진 위) 예전처럼 종이 색이 아닌 곳을 모두 센다.
    조명이 고르지 않았으면 문서 찾기 때와 같게 평평하게 고친 색으로 비교한다.
    """
    paper_mask = detection.paper_mask
    paper_lab = detection.paper_lab
    frame = make_rotated_frame(paper_mask.shape, paper_angle_deg)
    paper_box = paper_box_in_frame(paper_mask, frame)
    zone_x0, zone_y0, x1, y1 = bottom_right_area(paper_box, settings.numbering_zone_width_ratio, settings.numbering_zone_height_ratio)
    lab = detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    rotated_lab = cv2.warpAffine(lab, frame.matrix, frame.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    rotated_paper = cv2.warpAffine(paper_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
    columns = slice(int(zone_x0), int(math.ceil(x1)))
    rows = slice(int(zone_y0), int(math.ceil(y1)))
    zone_lab = rotated_lab[rows, columns]
    zone_paper = rotated_paper[rows, columns] > 0
    # CASE: 모서리 구역에 종이가 거의 없음 (찢어졌거나 잘림) → 판단하지 않음
    if zone_paper.sum() < 100:
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(2.0 * px_per_mm)) | 1),) * 2)
    # 예전 기준: 종이 색이 아닌 곳 모두 (넓게 칠해진 곳만 남기려고 2mm 열기)
    off_paper = occluder_like_pixels(zone_lab, paper_lab, True).astype(np.uint8) * 255
    loose_ratio = float((cv2.morphologyEx(off_paper, cv2.MORPH_OPEN, kernel) > 0)[zone_paper].mean())
    # CASE: 그림·사진 문서이거나 모서리 구역의 절반 넘게 종이 색이 아님(넘버링이 사진·그림·큰 라벨 위에 있음) → 예전 기준 그대로
    # (사진 문서의 자르기는 아직 믿을 만하지 않아 검수필요로 막아 둔다. 2026-11-10 합성 사진 문서 broad_901 006·114번: 구역의 86~92%가 사진)
    if picture_document_suspected(detection) or loose_ratio > HIDDEN_ZONE_PICTURE_RATIO:
        return loose_ratio
    # 보통 문서: 종이보다 훨씬 어두움(검정 영역) 또는 색이 다름(포스트잇)인 곳만 가릴 수 있는 덩어리다. 조금 어두운 얼룩·그늘은 아니다
    occluder_like = occluder_like_pixels(zone_lab, paper_lab, False).astype(np.uint8) * 255
    large_blocks = cv2.morphologyEx(occluder_like, cv2.MORPH_OPEN, kernel) > 0
    leaked_cover = cover_leaking_into_paper(zone_lab, zone_paper, detection.background.mean_lab)
    return float((large_blocks & zone_paper & ~leaked_cover).sum() / zone_paper.sum())


def cover_leaking_into_paper(zone_lab: np.ndarray, zone_paper: np.ndarray, cover_lab: np.ndarray) -> np.ndarray:
    """모서리 구역 안에서 '덮개 색이면서 종이 끝(종이 밖 또는 구역의 아래·오른쪽 경계)과 이어진' 곳을 돌려준다.

    찢어지거나 울퉁불퉁한 종이 끝에서는 찾은 종이 모양이 실제 종이보다 1~3mm 바깥까지 나가, 그 틈으로 보이는 덮개가
    종이 위의 어두운 덩어리처럼 세어진다. 덮개 색 덩어리가 종이 끝과 이어져 있으면 종이 위의 것이 아니라 덮개다.
    구역 한가운데에 따로 있는 덮개 색 덩어리(검은 덮개 위 문서의 검정 영역 등)는 그대로 센다.
    """
    cover_like = (np.linalg.norm(zone_lab - cover_lab, axis=2) < HIDDEN_BLOCK_COVER_TOLERANCE).astype(np.uint8)
    # CASE: 덮개 색이 구역에 없음
    if not cover_like.any():
        return np.zeros(zone_paper.shape, dtype=bool)
    count, labels = cv2.connectedComponents(cover_like, connectivity=8)
    touches_edge = np.zeros(zone_paper.shape, dtype=bool)
    touches_edge[~zone_paper] = True
    touches_edge[-1, :] = True
    touches_edge[:, -1] = True
    leaked_labels = np.unique(labels[touches_edge & (cover_like > 0)])
    leaked_labels = leaked_labels[leaked_labels > 0]
    # CASE: 종이 끝과 이어진 덮개 색 덩어리가 없음
    if leaked_labels.size == 0:
        return np.zeros(zone_paper.shape, dtype=bool)
    return np.isin(labels, leaked_labels)


def decide_status(
    result: ProcessResult,
    detection: PaperDetection,
    decision: AngleDecision,
    numbering: NumberingResult | None,
    settings: Settings,
    paper_area_ratio: float,
    numbering_off_paper_ratio: float = 0.0,
    main_corner_hidden_ratio: float = 0.0,
    margin_mm: float = 0.0,
    printed_line_sides: list | None = None,
    colored_line_sides: list | None = None,
    faint_frame_sides: list | None = None,
    lone_frame_sides: list | None = None,
    outline_mismatch: dict | None = None,
) -> None:
    """검수가 필요한 사유를 모아 결과 분류를 정한다.

    margin_mm: 결과에 남은 여백 중 찾은 문서 바깥까지 잘라 생긴 여백의 깊이 (margin_outside_paper_mm).
        문서 변으로 기울기를 정하지 못했으면 결과의 모든 여백 깊이
    printed_line_sides: 종이와 여백 색이 거의 같은 문서에서, 찾은 변 바로 바깥 선이 인쇄된 선(글자만큼 진함)인 변 이름들
    colored_line_sides: 찾은 변 바로 바깥 선이 색을 띤 인쇄 선(붉은 괘선 테두리 등)이고 그 너머가 다시 종이 밝기인 변 이름들
    faint_frame_sides: '이미지 전체' 문서에서 바깥 여백이 끝나는 테두리가 옅은(여백과 조금만 다른) 변 이름들
    lone_frame_sides: '이미지 전체' 문서에서 테두리가 다른 변의 테두리와 모서리에서 이어지지 않는(한 변에만 따로 있는) 변 이름들
    outline_mismatch: 찾은 외곽의 변과 '바깥 여백이 끝나는 곳'이 크게 다른 변 → 차이(mm, +면 여백이 외곽 안쪽까지, -면 외곽 바깥에서 끝남)
    """
    reasons = []
    # CASE: 2장이 겹쳐 스캔된 것으로 보임
    if detection.overlap_suspected:
        reasons.append(f"겹친 문서 의심 - {detection.overlap_detail}")
    # CASE: 넘버링을 못 읽음 (우측 하단만 찾는다)
    if numbering is None:
        reasons.append("넘버링 미인식 - 우측 하단에서 찾지 못함")
    # CASE: 넘버링을 읽었지만 확신도가 낮음
    elif numbering.score < settings.numbering_min_score:
        reasons.append(f"넘버링 확신도 낮음 ({numbering.text}, {numbering.score:.2f})")
    # CASE: 넘버링 주변에 다른 글자가 있음 (본문 숫자를 잘못 읽었을 수 있음)
    elif not numbering.isolated:
        reasons.append(f"넘버링 주변에 다른 글자가 있어 본문 숫자일 수 있음 ({numbering.text})")
    # CASE: 넘버링이 모서리 구역(도장 자리) 밖에 있음 (쪽번호·날짜 같은 본문 숫자일 수 있음)
    elif not numbering.in_corner_zone:
        reasons.append(f"넘버링이 모서리 구역 밖에 있어 본문 숫자일 수 있음 ({numbering.text})")
    # CASE: 넘버링 둘레가 종이 색이 아님 (포스트잇에 가려졌거나 검정 영역에 묻혀 일부를 못 읽었을 수 있음)
    elif numbering_off_paper_ratio > settings.numbering_surroundings_limit:
        reasons.append(f"넘버링 주변이 종이 색이 아님 - 가려졌거나 어두운 영역이라 일부를 못 읽었을 수 있음 ({numbering.text})")
    # CASE: 우측 하단(넘버링이 보통 찍히는 곳)에 검정 영역·포스트잇 같은 큰 덩어리가 있음
    # (진짜 넘버링이 그 안에 가려져 못 읽었고, 근처의 다른 숫자를 넘버링으로 잘못 골랐을 수 있음)
    elif main_corner_hidden_ratio > settings.numbering_hidden_corner_limit:
        reasons.append(f"우측 하단에 검정 영역·포스트잇 같은 덩어리가 있어 진짜 넘버링이 가려졌을 수 있음 ({numbering.text})")
    # CASE: 또렷한 도장인데 한 글자 칸만 잉크가 흩어져 있음 → 뭉개진 자국을 숫자로 읽었을 수 있다 (다른 넘버링 사유와 따로 본다)
    if numbering is not None and numbering.smudged_character:
        reasons.append(f"넘버링의 한 글자가 뭉개진 자국임 - 숫자가 아닌 자국을 숫자로 읽었을 수 있음 ({numbering.text})")
    # CASE: 길고 곧은 변 중 기울기 기준과 각도가 크게 다른 변이 있음 → 겹친 종이의 테두리이거나 심한 사다리꼴
    deviating = [
        angle_selector.SIDE_NAMES_KO[side]
        for side, side_line in detection.sides.items()
        if side_line.valid and side_line.span_mm >= 100.0 and abs(side_line.angle_deg - decision.angle_deg) > settings.side_mismatch_deg
    ]
    if deviating and not detection.overlap_suspected:
        reasons.append(f"문서 변 각도가 서로 크게 다름 ({', '.join(deviating)} 변) - 겹친 문서 또는 심한 사다리꼴 의심")
    # CASE: 종이와 여백 색이 거의 같음 (미농지 등) → 문서 외곽을 믿기 어려움
    # (그림자 경계선을 기준으로, 또는 2차 탐색 모델로 네 변을 확실히 찾았으면 외곽을 믿을 수 있어 사유로 보지 않는다)
    if (detection.background.low_contrast and detection.background.paper_score < settings.low_contrast_review_score
            and not detection.shadow_anchored and not detection.found_by_second_search):
        reasons.append(f"종이와 여백 색이 거의 같아 문서 외곽이 불확실함 (색 차이 점수 {detection.background.paper_score:.1f})")
    # CASE: 종이 끝이 거의 안 보이는 문서에서 세 변 이상의 경계선이 인쇄된 테두리 선으로 보임 → 진짜 종이 끝은 더 바깥일 수 있다
    if printed_line_sides and len(printed_line_sides) >= PRINTED_LINE_MIN_SIDES:
        names = ", ".join(angle_selector.SIDE_NAMES_KO[side] for side in printed_line_sides)
        reasons.append(f"종이 끝으로 찾은 선이 인쇄된 테두리 선일 수 있음 ({names} 변) - 종이와 여백 색이 거의 같아 진짜 종이 끝은 더 바깥일 수 있음")
    # CASE: 한 변이라도 경계선이 색을 띤 인쇄 선이고 그 너머가 다시 종이 밝기 (그림자는 색을 띠지 않는다) → 진짜 종이 끝은 더 바깥일 수 있다
    elif colored_line_sides:
        names = ", ".join(angle_selector.SIDE_NAMES_KO[side] for side in colored_line_sides)
        reasons.append(f"종이 끝으로 찾은 선이 색 인쇄 선(괘선 테두리 등)일 수 있음 ({names} 변) - 그 너머도 종이와 같은 밝기라 진짜 종이 끝은 더 바깥일 수 있음")
    # CASE: 종이 끝이 보이지 않는 문서에서 옅은 테두리(옅은 그림자 선 등)에 맞춰 바깥 여백을 잘랐음 → 자른 자리를 사람이 확인한다
    if faint_frame_sides:
        names = ", ".join(angle_selector.SIDE_NAMES_KO[side] for side in faint_frame_sides)
        reasons.append(f"바깥 여백이 끝나는 테두리가 옅어 자른 자리가 불확실함 ({names} 변)")
    # CASE: 한 변에만 따로 있는 줄을 테두리로 보고 바깥 여백을 잘랐음 (글줄·괘선일 수도 있다) → 자른 자리를 사람이 확인한다
    if lone_frame_sides:
        names = ", ".join(angle_selector.SIDE_NAMES_KO[side] for side in lone_frame_sides)
        reasons.append(f"테두리가 다른 변의 테두리와 이어지지 않아 자른 자리가 불확실함 ({names} 변)")
    # CASE: 검산에서 찾은 외곽과 바깥 여백이 끝나는 곳이 크게 다름 → 외곽을 잘못 찾았거나 그림자·겹친 종이가 있을 수 있다
    if outline_mismatch:
        details = ", ".join(
            f"{angle_selector.SIDE_NAMES_KO[side]} {abs(difference):.1f}mm {'안쪽' if difference > 0 else '바깥'}" for side, difference in outline_mismatch.items())
        reasons.append(f"찾은 문서 외곽이 바깥 여백이 끝나는 곳과 다름 ({details}) - 문서 외곽을 잘못 찾았거나 그림자·겹친 종이가 있을 수 있음")
    # CASE: 네 변으로 만든 문서 모양이 비정상
    if not detection.shape_reliable:
        reasons.append("문서 모양 인식 불확실 (변을 제대로 찾지 못함)")
    # CASE: 기울기 기준으로 쓸 만한 것이 없었음
    if not decision.reliable:
        reasons.append(f"기울기 기준 부족 ({decision.basis}: {decision.detail})")
    # CASE: 너무 많이 기울어 있음
    if abs(decision.angle_deg) > settings.max_angle_deg:
        reasons.append(f"기울기가 너무 큼 ({decision.angle_deg:.1f}°)")
    # CASE: 찾은 문서가 너무 작음
    if paper_area_ratio < 0.15:
        reasons.append("문서 영역이 너무 작음 (문서 인식 실패 가능)")
    # CASE: 문서 외곽 대부분이 이미지 끝에 닿음 (여백은 항상 있으므로 인식 오류 가능)
    if detection.border_touch_ratio > 0.6:
        reasons.append("문서가 이미지 끝에 너무 많이 닿아 있음")
    # CASE: 찾은 문서 바깥까지 잘라 여백이 기준 이상 남음 (문서 모양 때문에 어쩔 수 없이 남는 찢어진 모서리·날개 등의 여백은 세지 않음)
    if margin_mm >= settings.margin_review_mm:
        reasons.append(
            f"결과에 문서 밖 여백이 {settings.margin_review_mm:g}mm 이상 남음 (최대 약 {margin_mm:.1f}mm)"
            " - 문서 밖 얼룩·글자를 내용으로 봤거나 문서 외곽·겹친 문서를 잘못 찾았을 수 있음"
        )
    result.reasons = reasons
    result.status = STATUS_REVIEW if reasons else STATUS_DONE


def process_loaded(loaded: LoadedImage, settings: Settings, reader: NumberingReader, source_path: Path) -> ProcessResult:
    """불러온 이미지 1장을 처리한다."""
    started = time.perf_counter()
    result = ProcessResult(source_path=source_path, status=STATUS_DONE)
    # CASE: DPI 정보가 없는 작은 이미지라 해상도를 어림함 → 결과 '참고'에 남긴다 (mm 기준 규칙이 이 해상도로 적용된다)
    if loaded.dpi_estimated:
        result.notes.append(f"DPI 정보가 없는 작은 이미지라 긴 변을 {settings.small_image_assumed_long_mm:.0f}mm로 가정해 {loaded.dpi:.0f}dpi로 처리")
    full_bgr = loaded.bgr
    work_bgr = make_work_image(full_bgr, loaded.dpi, settings.work_dpi)
    mapping = ScaleMapping(full_bgr.shape, work_bgr.shape)
    full_px_per_mm = loaded.dpi / 25.4
    work_px_per_mm = full_px_per_mm / mapping.factor

    # 1~3. 문서 찾기
    # 종이·여백 색 차이가 검수 기준보다 작으면(흰 덮개 위 흰 종이 등) 한 변 그림자(경계선)를 기준으로도 찾아 본다
    detection = run_first_search(work_bgr, work_px_per_mm, settings.shadow_min_width_mm, settings.low_contrast_review_score)
    second_decision = None
    first_detection = detection  # 1차 탐색 모델로 찾은 결과 (2차 탐색 모델 결과로 바꿔도 접히거나 찢어진 모서리 수를 알리는 데 쓴다)
    # CASE: 2차 탐색 모델도 쓰도록 설정함 → 쓸 수 있는 확실한 사각형이 나오면 그 외곽(종이 모양·네 변)과 기울기를 쓴다
    if settings.use_second_search_model:
        second_fit, second_detection = choose_search_model(detection, work_bgr, work_px_per_mm, settings)
        # CASE: 2차 탐색 모델로 문서 찾기 결과를 만들었음
        if second_detection is not None:
            detection = second_detection
            weakest = min(side.support for side in second_fit.sides.values())
            second_decision = AngleDecision(second_fit.angle_deg, angle_selector.BASIS_SECOND_SEARCH, f"네 변 지지율 최소 {weakest:.2f}", True)
    # 종이와 덮개 색이 같아 색으로 외곽을 못 찾았고(2차 탐색·그림자 기준도 실패) 찾은 종이 밖에 잉크가 넓고 멀리 남아 있으면
    # 흰 바탕을 가득 채운 복사본처럼 이미지 전체가 문서다 (2026-11-11 신규 세트 01번)
    whole_image, whole_image_detail = document_fills_image(detection, work_bgr, work_px_per_mm)
    moved_bands, rough_sides, overhang_sides = {}, {}, {}
    margin_frame = None
    # CASE 1: 이미지 전체가 문서 → 네 변은 이미지 끝. 변이 없으므로 종이 끝 다듬기는 하지 않는다.
    # 변마다 바깥 여백이 끝나는 곳(테두리: 여백과 뚜렷이 다른 것이 변을 따라 길게 처음 나타나는 곳. 검은 복사 테두리, 옅은 그림자 선,
    # 색 선, 다른 색 바탕)을 종이 끝으로 보아 바깥 여백만 잘라 내고 (테두리 바깥에 글자가 있으면 그 변은 자르지 않는다),
    # 테두리가 없는 변에서는 옅은 종이 끝(종이와 바탕 색이 조금 다른 계단)도 찾아 거기서 자르되 검수필요로 보낸다 (사용자 결정 2026-11-13),
    # 기울기는 글줄로 재서 바로 세운다 (사용자 결정 2026-11-12, 요구사항 R1-8)
    if whole_image:
        detection = whole_image_detection(detection, work_bgr, work_px_per_mm, whole_image_detail)
        margin_frame = find_margin_frame(
            detection, work_bgr, work_px_per_mm,
            lambda side, depth_px: readable_text_boxes(reader, full_bgr, mapping, side, depth_px, work_px_per_mm),
            find_faint_edges=True,
        )
        # 글줄 기울기는 테두리 안쪽의 글자로 잰다 (테두리 바깥과 테두리 자국은 뺀다. 테두리는 글줄과 다른 각도로 놓일 수 있다)
        not_text = cv2.bitwise_or(margin_frame.outside_mask, margin_frame.mark_mask)
        text_angle, angle_peak = estimate_text_angle(text_ink_mask(detection, work_bgr, work_px_per_mm, not_text), work_px_per_mm)
        angle_known = angle_peak >= TEXT_ANGLE_MIN_PEAK_RATIO
        # CASE 1-1: 글줄 기울기를 또렷하게 쟀음 → 그 기울기로 바로 세운다
        if angle_known:
            second_decision = AngleDecision(text_angle, angle_selector.BASIS_WHOLE_IMAGE, f"글줄 기울기 (또렷함 {angle_peak:.1f}배)", True)
        # CASE 1-2: 글줄 기울기를 재지 못함 → 돌리지 않고 검수로 보낸다
        else:
            second_decision = AngleDecision(0.0, angle_selector.BASIS_WHOLE_IMAGE, f"글줄 기울기를 재지 못함 (또렷함 {angle_peak:.1f}배)", False)
        # 테두리 바깥 여백을 종이에서 뺀다: 바로 세운 방향으로 곧게, 테두리가 가장 얕은 곳까지만 (테두리 안쪽은 자르지 않는다)
        detection = apply_margin_frame(detection, margin_frame, second_decision.angle_deg)
        first_detection = detection
        note = f"종이 끝이 보이지 않아 이미지 전체를 문서로 봄 ({whole_image_detail})"
        # CASE: 테두리에 맞춰 자른 변이 있음 → 이미지 끝에서 테두리까지의 깊이를 알린다
        if margin_frame.lines:
            note += ". 테두리에 맞춰 바깥 여백을 잘라냄: " + ", ".join(
                f"{angle_selector.SIDE_NAMES_KO[side]} {depth_mm:.1f}mm" for side, depth_mm in margin_frame.depths_mm.items())
        # CASE: 테두리가 있지만 자르지 않은 변이 있음 (바깥에 글자가 있거나, 테두리로 본 줄이 글줄임)
        if margin_frame.skipped:
            note += ". 자르지 않고 남김: " + ", ".join(
                f"{angle_selector.SIDE_NAMES_KO[side]}({why})" for side, why in margin_frame.skipped.items())
        result.notes.append(note)
    # CASE 2: 보통 → 종이 끝을 다듬는다
    else:
        # 종이 끝의 인쇄된 어두운 띠(복사본 띠 등)는 그림자가 아니라 종이로 보아, 변을 띠 바깥 끝으로 옮긴다
        detection, moved_bands = extend_over_printed_bands(detection, work_bgr, work_px_per_mm)
        # 심하게 울퉁불퉁한 변은 종이 모양이 실제 종이 끝을 따르게 해, 자르기가 덮개는 줄이고 내용은 남기게 한다 (요구사항 2026-11-07)
        # 찾은 변이 실제 종이 끝보다 바깥에 놓인 변(닳거나 찢긴 끝)도 같은 방법으로 종이 끝에 맞춘다 (2026-11-10 실제 스캔 추가 세트 01·09·10번)
        detection, rough_sides, overhang_sides = follow_rough_edges(detection, work_bgr, work_px_per_mm, tuple(moved_bands))
    # CASE: 옮긴 변이 있음 → 결과 '참고'에 남긴다
    if moved_bands:
        moved_text = ", ".join(f"{angle_selector.SIDE_NAMES_KO[side]} {distance:.1f}mm" for side, distance in moved_bands.items())
        result.notes.append(f"종이 끝의 어두운 띠(복사본 띠 등)를 종이로 보아 남김 ({moved_text})")
    # CASE: 울퉁불퉁한 변이 있음 → 결과 '참고'에 남긴다
    if rough_sides:
        rough_text = ", ".join(f"{angle_selector.SIDE_NAMES_KO[side]} {depth:.1f}mm" for side, depth in rough_sides.items())
        result.notes.append(f"울퉁불퉁한 종이 끝을 따라 덮개를 줄여 자름 ({rough_text})")
    # CASE: 종이 끝보다 바깥에 놓인 변이 있음 → 결과 '참고'에 남긴다
    if overhang_sides:
        overhang_text = ", ".join(f"{angle_selector.SIDE_NAMES_KO[side]} {depth:.1f}mm" for side, depth in overhang_sides.items())
        result.notes.append(f"찾은 변이 종이 끝보다 바깥에 놓여 종이 끝에 맞춤 ({overhang_text})")

    # 4. 기울기 기준 정하기
    # CASE: 2차 탐색 모델로 외곽을 찾음 → 그 기울기 (더 나란한 두 변의 평균)
    if second_decision is not None:
        decision = second_decision
    else:
        decision = angle_selector.choose_angle_from_sides(detection.sides, settings)
    numbering = None
    # CASE: 변으로 기울기를 정할 수 없음
    if decision is None:
        # 변으로 정할 수 없음 → 넘버링 글자줄 기준 (대략적인 기울기로 세운 뒤 넘버링을 찾는다)
        numbering = read_numbering(reader, full_bgr, mapping, detection.paper_mask, detection.coarse_angle_deg, work_px_per_mm, settings)
        # CASE 1: 넘버링을 믿을 만하게 읽음 → 넘버링 글자줄 기준
        if numbering is not None and numbering.score >= settings.numbering_min_score and numbering.trustworthy:
            angle = detection.coarse_angle_deg + numbering.angle_deg
            decision = AngleDecision(angle, angle_selector.BASIS_NUMBERING, f"넘버링 {numbering.text} 글자줄", True)
            result.notes.append("넘버링 기준으로 기울기 보정 (도장 자체가 기울어 찍혔을 수 있음)")
        # CASE 2: 넘버링도 없음 → 최후 수단
        else:
            decision = angle_selector.choose_longest_side(detection.sides, detection.coarse_angle_deg)

    # 5. 넘버링 찾고 읽기 (정한 기울기로 바로 세운 뒤 다시 찾는다)
    numbering = read_numbering(reader, full_bgr, mapping, detection.paper_mask, decision.angle_deg, work_px_per_mm, settings) or numbering

    # 6. 글자 영역
    # 종이 끝을 넘어 튀어나온 부착물(포스트잇 등)을 찾아, 그 위 손글씨는 글자로 보지 않는다 (요구사항 R1-4, 2026-11-08)
    corrected_lab = detection.corrected_lab(work_bgr)
    attachment_mask, attachment_count = find_protruding_attachments(
        corrected_lab, detection.paper_mask, detection.paper_lab, detection.background.mean_lab, work_px_per_mm, detection.component_mask
    )
    # CASE: 부착물을 찾음 → 결과 '참고'에 남긴다
    if attachment_count:
        result.notes.append(f"종이 밖으로 튀어나온 포스트잇 같은 부착물 {attachment_count}개: 그 위 글씨는 문서 내용으로 보지 않음")
    # 울퉁불퉁한 변의 종이 끝 띠에서는 덮개에 닿은 잉크(덮개 사이로 튀어나온 가는 종이 이빨)를 글자로 보지 않는다
    content_points = detect_content_points(
        work_bgr, detection.paper_mask, detection.edge_band_masks, decision.angle_deg, work_px_per_mm, detection.component_mask,
        detection.paper_lab, corrected_lab, detection.rough_zone_mask, attachment_mask, detection.background.mean_lab,
    )

    # 7. 자를 영역
    # 문서 변(그림자·평행한 두 변·수직인 두 변)으로 기울기를 정했을 때만 찾은 외곽을 믿고, 문서 모양 때문에 남는 여백을 따로 다룬다
    outline_trusted = detection.shape_reliable and decision.basis in (
        angle_selector.BASIS_SHADOW, angle_selector.BASIS_PARALLEL, angle_selector.BASIS_ADJACENT, angle_selector.BASIS_SECOND_SEARCH
    )
    crop_paper_mask = detection.paper_mask
    # 변을 따라 남는 덮개 띠를 잘라 낼 깊이 (요구사항 R3-16). 펼친 봉투는 덮개 끝까지 남겨야 해(R3-10) 아래에서 0으로 바꾼다
    trim_max_mm = settings.edge_trim_max_mm
    # CASE: 외곽을 믿을 수 있음 → 접히거나 찢어져 없어진 모서리는 종이로 채워 계산한다
    # (요구사항 R3-9: 빈 종이를 잘라 내지 않고 종이 전체를 남긴다. 2026-11-08 확인: 모서리 세모 덮개는 남아도 된다)
    if outline_trusted:
        crop_paper_mask, filled_corners, open_flap = fill_missing_corners(detection, decision.angle_deg, work_px_per_mm)
        # CASE: 펼친 봉투 덮개 옆 빈 곳을 채움 → 덮개 띠 잘라 내기를 하지 않는다. 채운 뒤에도 덮개 끝 쪽 변에 비스듬한 쐐기가 남아,
        # 그 쐐기를 덮개 띠로 보고 덮개 끝을 0.5~1.6mm 깎았다 (2026-11-09 전체 회귀·Windows 사전 테스트 59번: 요구사항 R3-10 위반)
        if open_flap:
            trim_max_mm = 0.0
        # CASE: 2차 탐색 모델로 찾았고 1차 탐색 모델도 같은 외곽을 찾음 → 2차 탐색 모델의 종이 모양은 이미 사각형 전체라 채울 곳이 없으므로,
        # 1차 탐색 모델이 찾은 빈 모서리 수로 알린다 (자르기에는 2차 탐색 모델의 사각형을 쓴다)
        if detection.found_by_second_search and outlines_agree(first_detection, detection):
            _, filled_corners, _ = fill_missing_corners(replace(first_detection, rough_sides=detection.rough_sides), decision.angle_deg, work_px_per_mm)
        # CASE: 채운 모서리가 있음 → 결과 '참고'에 남긴다
        if filled_corners:
            result.notes.append(f"접히거나 찢어진 모서리 {filled_corners}곳: 종이 전체를 남기고 그 자리 여백은 그대로 둠")
    # CASE: 종이 끝을 넘어 튀어나온 부착물이 있음 → 실제 종이 끝 바깥 부분은 종이가 아니고, 안쪽 부분은 포스트잇에 가려진 종이다
    # (찾은 종이 모양이 포스트잇 바깥 끝까지 넓어진 경우에도 튀어나온 부분은 잘라 낸다, 요구사항 R1-4.
    #  포스트잇 색이 종이에서 빠져 생긴 빈 자리를 덮개로 보고 종이를 잘라 들어가지 않도록 종이로 채운다)
    if attachment_mask is not None:
        attachment_outside, attachment_inside = split_attachment_by_paper_edge(attachment_mask, crop_paper_mask, decision.angle_deg, work_px_per_mm)
        # CASE: 종이 끝 바깥 부분이 있음 → 그 자리는 종이에서 뺀다
        if attachment_outside is not None:
            crop_paper_mask = cv2.bitwise_and(crop_paper_mask, cv2.bitwise_not(attachment_outside))
        # CASE: 종이 끝 안쪽 부분이 있음 → 그 자리는 종이로 채운다
        if attachment_inside is not None:
            crop_paper_mask = cv2.bitwise_or(crop_paper_mask, attachment_inside)
    # 글줄로 기울기를 잰 '이미지 전체' 문서는 자르기에서 기울기를 다시 맞추지 않는다: 글줄 기울기가 기준인데,
    # 재보정은 종이 모양에 맞추려고 그 보정을 되돌린다 (신규 세트 01번 첫 판: +0.65° → +0.05°)
    angle_search_range_deg = 0.0 if whole_image else settings.angle_search_range_deg
    plan = plan_crop(
        crop_paper_mask,
        content_points,
        None if numbering is None else numbering.polygon,
        decision.angle_deg,
        work_px_per_mm,
        settings.numbering_margin_mm,
        angle_search_range_deg,
        settings.angle_search_step_deg,
        shadow_band_mask(detection),
        trim_max_mm,
    )

    # 8. 원본에서 한 번만 회전·자르기
    output_bgr, output_matrix = render_output(full_bgr, mapping, plan, full_px_per_mm, settings, detection.background.color_bgr)

    # 결과 정리
    paper_angle = plan.frame.paper_angle_deg
    result.paper_angle_deg = paper_angle
    result.correction_deg = -paper_angle
    result.angle_basis = decision.basis
    result.angle_detail = decision.detail
    result.output_bgr = output_bgr
    # CASE: 넘버링을 읽었을 때만 결과에 적는다
    if numbering is not None:
        result.numbering = numbering.text
        result.numbering_score = numbering.score
    add_notes(result, detection, plan)

    output_h, output_w = output_bgr.shape[:2]
    crop_polygon = transform_points(invert_affine(output_matrix), [[0, 0], [output_w, 0], [output_w, output_h], [0, output_h]])
    result.geometry = {
        "output_matrix": output_matrix,
        "output_size": (output_w, output_h),
        "paper_quad": transform_points(mapping.work_to_full, detection.quad),
        "shadow_segments": shadow_segments(detection, mapping),
        "numbering_polygon": None if numbering is None else transform_points(mapping.work_to_full, numbering.polygon),
        "numbering_text": None if numbering is None else numbering.text,
        "crop_polygon": crop_polygon,
    }

    paper_area_ratio = float((detection.paper_mask > 0).mean())
    off_paper_ratio = 0.0
    main_corner_hidden_ratio = 0.0
    # CASE: 넘버링을 찾았을 때만 둘레가 종이 색인지, 우측 하단이 가려져 있지 않은지 확인한다
    if numbering is not None:
        off_paper_ratio = numbering_surroundings_off_paper(work_bgr, numbering.polygon, detection, work_px_per_mm)
        main_corner_hidden_ratio = hidden_area_in_main_corner(work_bgr, detection, plan.frame.paper_angle_deg, work_px_per_mm, settings)
    margin_mm = 0.0
    printed_sides, colored_sides = [], []
    outline_mismatch = {}
    # CASE: 보통 문서 → 문서 밖 여백이 남았는지, 종이 끝으로 찾은 선이 인쇄된 선은 아닌지 확인한다.
    # '이미지 전체' 문서는 확인하지 않는다: 테두리 바깥도 덮개가 아니라 빈 종이라서 테두리와 글줄의 각도가 달라 남는 쐐기는 문서 밖
    # 여백이 아니고, 테두리는 본래 인쇄된 선처럼 보인다 (진짜 종이 끝이 더 바깥인 것을 알고 테두리에서 자른다)
    if not whole_image:
        # 찾은 외곽을 믿을 수 있을 때만(위 7단계) 문서 모양 때문에 남는 여백을 빼고 잰다
        margin_mm = margin_outside_paper_mm(detection, plan, work_px_per_mm, outline_trusted)
        # CASE: 종이와 여백 색 차이 점수가 검수 기준보다 작음(흰 덮개 위 흰 종이 등) → 경계선으로 찾은 변이 인쇄된 테두리 선인지 본다
        if detection.background.paper_score < settings.low_contrast_review_score:
            printed_sides = printed_line_boundary_sides(detection, work_bgr, work_px_per_mm)
        # 경계선으로 찾은 변이 색을 띤 인쇄 선인지는 늘 본다 (2차 탐색 모델이 붉은 괘선 테두리까지를 확실한 사각형으로 잡기도 한다.
        # 종이와 덮개 색이 다르면 '선 너머가 다시 종이 밝기' 조건에서 걸러진다)
        colored_sides = colored_line_boundary_sides(detection, work_bgr, work_px_per_mm)
        # 검산: 찾은 외곽의 변과 '바깥 여백이 끝나는 곳'(다른 방법으로 잰 것)이 크게 다른 변이 있는지 본다
        # (자르기선이 여백 끝까지 닿아 있는 변은 빼도록 실제로 자를 사각형도 넘긴다)
        outline_mismatch = outline_margin_mismatch(detection, work_bgr, work_px_per_mm, transform_points(mapping.full_to_work, crop_polygon))
    decide_status(result, detection, decision, numbering, settings, paper_area_ratio, off_paper_ratio, main_corner_hidden_ratio, margin_mm,
                  printed_sides, colored_sides,
                  [] if margin_frame is None else margin_frame.faint_sides, [] if margin_frame is None else margin_frame.lone_sides,
                  outline_mismatch)
    result.elapsed_sec = time.perf_counter() - started
    return result


def render_output(
    full_bgr: np.ndarray,
    mapping: ScaleMapping,
    plan: CropPlan,
    full_px_per_mm: float,
    settings: Settings,
    background_bgr: tuple,
) -> tuple:
    """자르기 계획대로 원본에서 한 번에 회전·자른 결과와 그 변환 행렬을 돌려준다."""
    factor = mapping.factor
    x0, y0, x1, y1 = (value * factor for value in plan.rect)

    # 가장자리 잡티를 없애려고 글자·넘버링 제약이 없는 변은 조금 더 안쪽으로 자른다
    inset = settings.edge_inset_mm * full_px_per_mm
    required = None if plan.required_box is None else tuple(value * factor for value in plan.required_box)
    # CASE: 왼쪽 변에 글자·넘버링 제약이 없을 때만 깎는다
    if not plan.constrained.get("left"):
        x0 = x0 + inset if required is None else min(x0 + inset, max(x0, required[0]))
    # CASE: 위쪽 변에 제약이 없을 때만 깎는다
    if not plan.constrained.get("top"):
        y0 = y0 + inset if required is None else min(y0 + inset, max(y0, required[1]))
    # CASE: 오른쪽 변에 제약이 없을 때만 깎는다
    if not plan.constrained.get("right"):
        x1 = x1 - inset if required is None else max(x1 - inset, min(x1, required[2]))
    # CASE: 아래쪽 변에 제약이 없을 때만 깎는다
    if not plan.constrained.get("bottom"):
        y1 = y1 - inset if required is None else max(y1 - inset, min(y1, required[3]))

    width = max(1, int(round(x1 - x0)))
    height = max(1, int(round(y1 - y0)))
    matrix = compose_affine(translation(-x0, -y0), mapping.rotated_full_matrix(plan.frame))
    output = cv2.warpAffine(
        full_bgr,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(int(value) for value in background_bgr),
    )
    return output, matrix


def add_notes(result: ProcessResult, detection: PaperDetection, plan: CropPlan) -> None:
    """처리 중 있었던 일을 사람이 읽을 설명으로 남긴다."""
    shadow_sides = [angle_selector.SIDE_NAMES_KO[side] for side, side_line in detection.sides.items() if side_line.has_shadow]
    # CASE: 그림자를 찾은 경우
    if shadow_sides:
        result.notes.append(f"경계선(그림자) 발견: {', '.join(shadow_sides)} 변")
    # CASE: 종이·여백 색이 거의 같아 그림자 경계선을 기준으로 네 변을 찾은 경우
    if detection.shadow_anchored:
        result.notes.append("종이와 여백 색이 거의 같아 그림자(경계선)를 기준으로 문서 외곽을 찾음")
    # CASE: 그림자 경계선 기준으로 찾아 봤지만 찾지 못한 경우 → 그 이유를 남긴다
    elif detection.shadow_anchor_note:
        result.notes.append(f"그림자 기준 외곽 찾기 실패: {detection.shadow_anchor_note}")
    # CASE: 그림·표 등이 종이 대부분을 차지해 종이 색을 종이 끝 안쪽에서 잰 경우
    if detection.paper_color_from_edge:
        result.notes.append("종이 대부분을 그림·표 등이 차지해 종이 색을 종이 끝 안쪽에서 잼")
    kept_sides = [angle_selector.SIDE_NAMES_KO[side] for side, held in plan.constrained.items() if held]
    # CASE: 글자·넘버링 때문에 여백이 남은 경우
    if kept_sides and plan.background_mm2 > 1.0:
        result.notes.append(f"글자·넘버링 보존을 위해 여백 남김: {', '.join(kept_sides)} 변 (약 {plan.background_mm2:.0f}mm²)")
    # CASE: 기울기를 재보정한 경우
    if plan.angle_adjust_deg != 0:
        result.notes.append(f"글자가 잘리지 않도록 기울기 재보정 {plan.angle_adjust_deg:+.1f}°")
    # CASE: 넘버링 1mm 때문에 종이 밖이 들어간 경우
    if plan.numbering_outside_paper:
        result.notes.append("넘버링 1mm 여백 확보를 위해 종이 밖 여백 일부 포함")


def process_file(path: Path, settings: Settings, reader: NumberingReader) -> tuple:
    """파일 1장을 읽어 처리한다. 오류가 나도 예외를 밖으로 던지지 않고 결과에 담는다.

    돌려주는 값: (처리 결과, 원본 이미지 또는 None, 원본 정보 또는 None)
    """
    started = time.perf_counter()
    try:
        loaded = read_image(path, settings.default_dpi, settings.small_image_max_px, settings.small_image_assumed_long_mm)
    except Exception as error:  # 파일을 열 수 없음
        result = ProcessResult(source_path=path, status=STATUS_ERROR, reasons=[f"파일 읽기 실패: {error}"])
        result.error_detail = traceback.format_exc()
        result.elapsed_sec = time.perf_counter() - started
        return result, None, None
    try:
        result = process_loaded(loaded, settings, reader, path)
    except Exception as error:  # 처리 중 예상하지 못한 오류
        result = ProcessResult(source_path=path, status=STATUS_ERROR, reasons=[f"처리 중 오류: {error}"])
        result.error_detail = traceback.format_exc()
        result.elapsed_sec = time.perf_counter() - started
    return result, loaded.bgr, loaded.source
