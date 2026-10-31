"""자를 영역 계산.

바로 세운 좌표계에서 직사각형 자르기 영역을 정한다.
- 조건: 글자 전체와 "넘버링 + 1mm"는 반드시 들어가야 한다.
- 목표: 그 조건 안에서 여백(종이가 아닌 부분)이 가장 적게, 종이는 가능한 많이 남긴다.
  → 사다리꼴·찢어진 문서의 날개 부분에 글자가 없으면 잘라내고, 있으면 여백째 남긴다.
- 넘버링 1mm는 종이 끝에서 잘랐을 때 1mm가 안 될 때만 자르기 위치를 정한다. 여백을 줄이려고 종이를 잘라 들어가다
  넘버링 1mm에서 멈추게 되는 변은, 종이가 넘버링 바깥까지 있으면 그 변의 종이를 자르지 않는다 (요구사항 2026-10-31).
- 글자 때문에 여백이 남으면 허용 오차(±1°) 안에서 기울기를 조금씩 바꿔 더 딱 맞는 각도를 찾는다.
  이때 이미지를 다시 돌리지 않고 원본 좌표로만 계산하므로 문서가 더 잘려 나가지 않는다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .geometry import rotation_about, transform_points

# 여백을 줄이는 것과 종이를 남기는 것의 가중치 비율 (작을수록 여백을 더 적극적으로 잘라낸다)
PAPER_KEEP_WEIGHT = 0.1
SIDE_ORDER = ("top", "bottom", "left", "right")


@dataclass
class RotatedFrame:
    """원본 작업 이미지를 바로 세운 좌표계."""

    paper_angle_deg: float
    matrix: np.ndarray  # 원본 작업 좌표 → 바로 세운 좌표
    size: tuple  # (너비, 높이)
    offset: np.ndarray  # 캔버스를 넓히느라 더한 평행 이동


@dataclass
class CropPlan:
    """자르기 계획 (바로 세운 작업 좌표계 기준)."""

    frame: RotatedFrame
    rect: tuple  # (x0, y0, x1, y1), x1·y1은 포함하지 않음
    required_box: tuple | None  # 반드시 들어가야 하는 영역 (글자 + 넘버링 여백)
    numbering_box: tuple | None = None  # 그중 넘버링 + 1mm 상자 (바로 세운 좌표)
    constrained: dict = field(default_factory=dict)  # 변 이름 → 글자·넘버링 때문에 더 못 잘랐는지
    text_constrained: dict = field(default_factory=dict)  # 변 이름 → 글자 때문에 더 못 잘랐는지 (넘버링 제외)
    background_mm2: float = 0.0  # 결과에 남은 여백 넓이 (원본 이미지 밖을 채운 부분 포함)
    background_in_image_mm2: float = 0.0  # 그중 원본 이미지 안에 있는 여백 넓이 (스캐너가 찍은 실제 여백)
    numbering_outside_paper: bool = False  # 넘버링 1mm 때문에 종이 밖 여백이 들어갔는지
    angle_adjust_deg: float = 0.0  # 기울기 재보정량
    # 기울기 재보정을 시작할지 판단할 때 쓰는 여백 넓이: 원본 이미지 안 여백 중
    # 종이 바로 옆 1mm(종이 끝에 걸친 글자 때문에 생긴 얇은 줄)와 그림자 띠(그 아래 글자 때문에 남긴 그림자)는 뺀다
    background_far_mm2: float = 0.0
    paper_lost_mm2: float = 0.0  # 자르면서 잘려 나가는 종이 넓이


def make_rotated_frame(shape: tuple, paper_angle_deg: float) -> RotatedFrame:
    """작업 이미지를 -paper_angle만큼 돌려 바로 세우는 좌표계를 만든다 (잘림 없이 캔버스를 넓힘)."""
    height, width = shape[:2]
    matrix = rotation_about((width / 2.0, height / 2.0), -paper_angle_deg)
    corners = transform_points(matrix, [[0, 0], [width, 0], [width, height], [0, height]])
    minimum = corners.min(axis=0)
    maximum = corners.max(axis=0)
    offset = -minimum
    matrix = matrix.copy()
    matrix[:, 2] += offset
    size = (int(math.ceil(maximum[0] - minimum[0])), int(math.ceil(maximum[1] - minimum[1])))
    return RotatedFrame(paper_angle_deg=paper_angle_deg, matrix=matrix, size=size, offset=offset)


def bounding_box(points: np.ndarray) -> tuple | None:
    """점들을 감싸는 상자 (x0, y0, x1, y1)."""
    # CASE: 점이 없음 → 상자 없음
    if points is None or len(points) == 0:
        return None
    return (float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max()))


def union_box(first: tuple | None, second: tuple | None) -> tuple | None:
    """두 상자를 모두 감싸는 상자."""
    # CASE: 첫 상자가 없음 → 두 번째 상자 그대로
    if first is None:
        return second
    # CASE: 두 번째 상자가 없음 → 첫 상자 그대로
    if second is None:
        return first
    return (min(first[0], second[0]), min(first[1], second[1]), max(first[2], second[2]), max(first[3], second[3]))


class RectCostCalculator:
    """직사각형 안의 종이·여백 픽셀 수를 적분 영상으로 빠르게 센다."""

    def __init__(self, paper: np.ndarray) -> None:
        self.integral = cv2.integral((paper > 0).astype(np.uint8), sdepth=cv2.CV_64F)

    def paper_count(self, x0: int, y0: int, x1: int, y1: int) -> float:
        """[x0, x1) × [y0, y1) 안의 종이 픽셀 수."""
        table = self.integral
        return float(table[y1, x1] - table[y0, x1] - table[y1, x0] + table[y0, x0])

    def row_paper(self, x0: int, x1: int) -> np.ndarray:
        """각 행에서 [x0, x1) 구간의 종이 픽셀 수."""
        column_sum = self.integral[:, x1] - self.integral[:, x0]
        return np.diff(column_sum)

    def column_paper(self, y0: int, y1: int) -> np.ndarray:
        """각 열에서 [y0, y1) 구간의 종이 픽셀 수."""
        row_sum = self.integral[y1, :] - self.integral[y0, :]
        return np.diff(row_sum)


def best_start(costs: np.ndarray, low: int, high: int) -> int:
    """[start, high) 구간 비용 합이 가장 작은 start를 low~high 사이에서 고른다 (앞쪽 경계용)."""
    # CASE: 고를 범위가 없음 (조건 때문에 더 움직일 수 없음)
    if high <= low:
        return high
    segment = costs[low:high]
    suffix = np.concatenate([np.cumsum(segment[::-1])[::-1], [0.0]])
    return low + int(np.argmin(suffix))


def best_end(costs: np.ndarray, low: int, high: int) -> int:
    """[low, end) 구간 비용 합이 가장 작은 end를 low~high 사이에서 고른다 (뒤쪽 경계용)."""
    # CASE: 고를 범위가 없음 (조건 때문에 더 움직일 수 없음)
    if high <= low:
        return low
    segment = costs[low:high]
    prefix = np.concatenate([[0.0], np.cumsum(segment)])
    return low + int(np.argmin(prefix))


def to_pixel_box(box: tuple | None, width: int, height: int) -> tuple | None:
    """상자를 바깥쪽으로 반올림한 정수 픽셀 상자로 바꾸고 캔버스 안으로 제한한다. 상자가 없으면 None."""
    # CASE: 상자가 없음
    if box is None:
        return None
    return (
        max(0, int(math.floor(box[0]))),
        max(0, int(math.floor(box[1]))),
        min(width, int(math.ceil(box[2]))),
        min(height, int(math.ceil(box[3]))),
    )


def adjust_sides(calculator: RectCostCalculator, rect: tuple, outer: tuple, required_int: tuple | None, locked: dict) -> tuple:
    """변마다 번갈아 여백은 적게, 종이는 많이 남기는 위치로 옮긴다 (locked에 있는 변은 그 위치에 고정).

    rect: 시작 직사각형 (x0, y0, x1, y1), outer: 변이 움직일 수 있는 가장 바깥 범위
    """
    x0, y0, x1, y1 = rect
    for _ in range(4):
        previous = (x0, y0, x1, y1)
        paper_per_row = calculator.row_paper(x0, x1)
        row_costs = (x1 - x0 - paper_per_row) - PAPER_KEEP_WEIGHT * paper_per_row
        # 위쪽 경계 (CASE: 고정된 변이면 그대로)
        if "top" in locked:
            y0 = locked["top"]
        else:
            top_limit = min(required_int[1], y1 - 1) if required_int else y1 - 1
            y0 = best_start(row_costs, outer[1], top_limit)
        # 아래쪽 경계 (CASE: 고정된 변이면 그대로)
        if "bottom" in locked:
            y1 = locked["bottom"]
        else:
            bottom_limit = max(required_int[3], y0 + 1) if required_int else y0 + 1
            y1 = best_end(row_costs, bottom_limit, outer[3])
        paper_per_column = calculator.column_paper(y0, y1)
        column_costs = (y1 - y0 - paper_per_column) - PAPER_KEEP_WEIGHT * paper_per_column
        # 왼쪽 경계 (CASE: 고정된 변이면 그대로)
        if "left" in locked:
            x0 = locked["left"]
        else:
            left_limit = min(required_int[0], x1 - 1) if required_int else x1 - 1
            x0 = best_start(column_costs, outer[0], left_limit)
        # 오른쪽 경계 (CASE: 고정된 변이면 그대로)
        if "right" in locked:
            x1 = locked["right"]
        else:
            right_limit = max(required_int[2], x0 + 1) if required_int else x0 + 1
            x1 = best_end(column_costs, right_limit, outer[2])
        # CASE: 더 바뀌지 않음 → 끝
        if (x0, y0, x1, y1) == previous:
            break
    return x0, y0, x1, y1


def numbering_stopped_sides(rect: tuple, paper_extent: tuple, content_int: tuple | None, numbering_int: tuple | None) -> dict:
    """여백을 줄이려고 종이를 잘라 들어가다 넘버링 1mm에서 멈춘 변을 찾아, 그 변을 둘 종이 끝 위치를 돌려준다.

    조건: 변이 넘버링 상자(넘버링 + 1mm) 끝에 있고, 글자는 거기까지 오지 않으며, 종이가 그보다 바깥까지 있음.
    넘버링이 종이 끝에 붙어 있으면(종이 끝에서 잘라도 1mm가 안 되면) 종이가 넘버링 상자 바깥까지 없으므로 해당하지 않는다.
    돌려주는 값: 변 이름 → 종이 끝 위치 (해당하는 변만)
    """
    # CASE: 넘버링이 없음
    if numbering_int is None:
        return {}
    x0, y0, x1, y1 = rect
    sides = {}
    # CASE: 위쪽 변이 넘버링 상자에서 멈췄고 종이가 더 위까지 있음
    if y0 == numbering_int[1] and (content_int is None or content_int[1] > y0) and paper_extent[1] < y0:
        sides["top"] = paper_extent[1]
    # CASE: 아래쪽 변이 넘버링 상자에서 멈췄고 종이가 더 아래까지 있음
    if y1 == numbering_int[3] and (content_int is None or content_int[3] < y1) and paper_extent[3] > y1:
        sides["bottom"] = paper_extent[3]
    # CASE: 왼쪽 변이 넘버링 상자에서 멈췄고 종이가 더 왼쪽까지 있음
    if x0 == numbering_int[0] and (content_int is None or content_int[0] > x0) and paper_extent[0] < x0:
        sides["left"] = paper_extent[0]
    # CASE: 오른쪽 변이 넘버링 상자에서 멈췄고 종이가 더 오른쪽까지 있음
    if x1 == numbering_int[2] and (content_int is None or content_int[2] < x1) and paper_extent[2] > x1:
        sides["right"] = paper_extent[2]
    return sides


def optimize_rect(paper: np.ndarray, content: tuple | None, numbering: tuple | None = None) -> tuple:
    """여백은 적게, 종이는 많이 남기는 직사각형을 변마다 번갈아 조정하며 찾는다.

    content: 반드시 들어가야 하는 글자 상자, numbering: 반드시 들어가야 하는 넘버링 상자 (넘버링 + 1mm)
    여백을 줄이려고 종이를 잘라 들어가다 넘버링 상자에서 멈춘 변은, 종이가 그 바깥까지 있으면 종이를 자르지 않고 종이 끝에 둔다.
    돌려주는 값: (x0, y0, x1, y1, 변 이름 → 글자·넘버링 때문에 더 못 잘랐는지)
    """
    height, width = paper.shape
    calculator = RectCostCalculator(paper)
    rows = np.where(paper.any(axis=1))[0]
    columns = np.where(paper.any(axis=0))[0]
    paper_extent = (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)
    outer = paper_extent

    # 반드시 들어가야 하는 영역 (정수 픽셀, 캔버스 안으로 제한)
    content_int = to_pixel_box(content, width, height)
    numbering_int = to_pixel_box(numbering, width, height)
    required_int = to_pixel_box(union_box(content, numbering), width, height)
    # CASE: 반드시 들어가야 하는 영역이 있음 → 변이 움직일 수 있는 범위를 그만큼 넓힌다
    if required_int is not None:
        outer = (
            min(outer[0], required_int[0]),
            min(outer[1], required_int[1]),
            max(outer[2], required_int[2]),
            max(outer[3], required_int[3]),
        )

    x0, y0, x1, y1 = adjust_sides(calculator, outer, outer, required_int, {})
    stopped = numbering_stopped_sides((x0, y0, x1, y1), paper_extent, content_int, numbering_int)
    # CASE: 넘버링 1mm에서 멈춘 변이 있음 → 그 변은 종이 끝에 두고 나머지 변을 다시 맞춘다
    if stopped:
        x0, y0, x1, y1 = adjust_sides(calculator, (x0, y0, x1, y1), outer, required_int, stopped)

    # 변마다 글자·넘버링 때문에 더 못 잘랐는지 판정: 조건이 없을 때의 최적 위치가 더 안쪽이면 제약된 것
    # (넘버링 1mm에서 멈춰 종이 끝에 둔 변은 일부러 종이를 남긴 것이라 제약으로 보지 않는다)
    constrained = {side: False for side in SIDE_ORDER}
    # CASE: 글자·넘버링 조건이 있을 때만 판정
    if required_int is not None:
        paper_per_row = calculator.row_paper(x0, x1)
        row_costs = (x1 - x0 - paper_per_row) - PAPER_KEEP_WEIGHT * paper_per_row
        paper_per_column = calculator.column_paper(y0, y1)
        column_costs = (y1 - y0 - paper_per_column) - PAPER_KEEP_WEIGHT * paper_per_column
        constrained["top"] = y0 == required_int[1] and best_start(row_costs, outer[1], y1 - 1) > y0
        constrained["bottom"] = y1 == required_int[3] and best_end(row_costs, y0 + 1, outer[3]) < y1
        constrained["left"] = x0 == required_int[0] and best_start(column_costs, outer[0], x1 - 1) > x0
        constrained["right"] = x1 == required_int[2] and best_end(column_costs, x0 + 1, outer[2]) < x1
        for side in stopped:
            constrained[side] = False
    return x0, y0, x1, y1, constrained


def plan_crop_at_angle(
    paper_mask: np.ndarray,
    content_points: np.ndarray | None,
    numbering_polygon: np.ndarray | None,
    paper_angle_deg: float,
    px_per_mm: float,
    numbering_margin_mm: float,
    text_margin_mm: float = 0.5,
    shadow_mask: np.ndarray | None = None,
) -> CropPlan:
    """주어진 기울기로 바로 세웠을 때의 자르기 영역을 계산한다.

    text_margin_mm: 글자 가장자리의 흐린 픽셀까지 확실히 남기기 위한 안전 여유
        (작업 이미지(150dpi)에서는 글자 끝의 옅은 픽셀이 0.2mm 안팎 덜 잡히므로 0.5mm를 둔다)
    shadow_mask: 원본 작업 좌표의 그림자 띠 (재보정 판단용 여백 넓이에서 뺀다). 없으면 None
    """
    frame = make_rotated_frame(paper_mask.shape, paper_angle_deg)
    paper = cv2.warpAffine(paper_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
    inside_image = cv2.warpAffine(np.full(paper_mask.shape, 255, dtype=np.uint8), frame.matrix, frame.size, flags=cv2.INTER_NEAREST)

    content_box = None
    # CASE: 글자가 있음 → 글자를 감싸는 상자 + 안전 여유
    if content_points is not None and len(content_points) > 0:
        x0, y0, x1, y1 = bounding_box(transform_points(frame.matrix, content_points))
        margin = text_margin_mm * px_per_mm
        content_box = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    numbering_box = None
    # CASE: 넘버링이 있음 → 넘버링 상자 + 1mm
    if numbering_polygon is not None:
        x0, y0, x1, y1 = bounding_box(transform_points(frame.matrix, numbering_polygon))
        margin = numbering_margin_mm * px_per_mm
        numbering_box = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    required = union_box(content_box, numbering_box)

    x0, y0, x1, y1, constrained = optimize_rect(paper, content_box, numbering_box)
    area = (x1 - x0) * (y1 - y0)
    calculator = RectCostCalculator(paper)
    paper_px = calculator.paper_count(x0, y0, x1, y1)
    background_px = area - paper_px
    background_in_image_px = RectCostCalculator(inside_image).paper_count(x0, y0, x1, y1) - paper_px
    paper_lost_px = calculator.paper_count(0, 0, paper.shape[1], paper.shape[0]) - paper_px
    # 재보정 판단용 여백: 종이(와 그림자 띠)에서 1mm 넘게 떨어진 여백만 센다
    allowed = paper
    # CASE: 그림자 띠가 있음 → 그림자 띠도 종이처럼 본다 (그림자 아래 글자 때문에 남긴 그림자로 문서를 기울이지 않도록)
    if shadow_mask is not None:
        allowed = cv2.bitwise_or(paper, cv2.warpAffine(shadow_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST))
    near_size = max(3, int(round(1.0 * px_per_mm)) * 2 + 1)
    allowed_near = cv2.dilate(allowed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_size, near_size)))
    background_far_px = max(
        0.0,
        RectCostCalculator(inside_image).paper_count(x0, y0, x1, y1) - RectCostCalculator(allowed_near).paper_count(x0, y0, x1, y1),
    )

    # 넘버링 여백 때문에 종이 밖이 들어갔는지 확인
    # 글자 때문에 더 못 자른 변 (넘버링 때문인 경우는 기울기 재보정 대상이 아님)
    text_constrained = {side: False for side in SIDE_ORDER}
    # CASE: 글자가 있을 때만 판정
    if content_box is not None:
        content_int = (math.floor(content_box[0]), math.floor(content_box[1]), math.ceil(content_box[2]), math.ceil(content_box[3]))
        text_constrained = {
            "left": constrained["left"] and x0 == max(0, content_int[0]),
            "top": constrained["top"] and y0 == max(0, content_int[1]),
            "right": constrained["right"] and x1 == min(paper.shape[1], content_int[2]),
            "bottom": constrained["bottom"] and y1 == min(paper.shape[0], content_int[3]),
        }

    numbering_outside = False
    # CASE: 넘버링이 있을 때만 판정
    if numbering_box is not None:
        rows = np.where(paper.any(axis=1))[0]
        columns = np.where(paper.any(axis=0))[0]
        numbering_outside = (
            numbering_box[0] < columns[0] or numbering_box[1] < rows[0]
            or numbering_box[2] > columns[-1] + 1 or numbering_box[3] > rows[-1] + 1
        )
    return CropPlan(
        frame=frame,
        rect=(x0, y0, x1, y1),
        required_box=required,
        numbering_box=numbering_box,
        constrained=constrained,
        text_constrained=text_constrained,
        background_mm2=background_px / (px_per_mm * px_per_mm),
        background_in_image_mm2=background_in_image_px / (px_per_mm * px_per_mm),
        numbering_outside_paper=numbering_outside,
        background_far_mm2=background_far_px / (px_per_mm * px_per_mm),
        paper_lost_mm2=paper_lost_px / (px_per_mm * px_per_mm),
    )


def plan_crop(
    paper_mask: np.ndarray,
    content_points: np.ndarray | None,
    numbering_polygon: np.ndarray | None,
    paper_angle_deg: float,
    px_per_mm: float,
    numbering_margin_mm: float,
    search_range_deg: float,
    search_step_deg: float,
    shadow_mask: np.ndarray | None = None,
) -> CropPlan:
    """자르기 영역을 정한다. 글자 때문에 여백이 남으면 ±search_range 안에서 기울기를 다시 맞춰 본다.

    shadow_mask: 원본 작업 좌표의 그림자 띠. 그림자 아래 글자 때문에 남긴 그림자는 재보정 이유로 보지 않는다.
    """
    base_plan = plan_crop_at_angle(
        paper_mask, content_points, numbering_polygon, paper_angle_deg, px_per_mm, numbering_margin_mm, shadow_mask=shadow_mask
    )

    # 기울기 재보정은 스캐너가 찍은 실제 여백(원본 이미지 안)을 기준으로 판단한다.
    # 문서가 이미지 끝에 걸려 생기는 이미지 밖 빈 영역에 맞추려고 문서를 기울이지 않기 위함.
    # 종이 끝에 걸친 글자 때문에 생긴 1mm 이하의 얇은 줄과, 그림자 아래 글자 때문에 남긴 그림자도 재보정 이유로 보지 않는다.
    # CASE 1: 글자 때문에 남은 여백이 없거나 아주 적음 → 기울기 재보정 불필요
    if not any(base_plan.text_constrained.values()) or base_plan.background_far_mm2 <= 1.0:
        return base_plan

    # CASE 2: 글자 때문에 여백이 남음 → 허용 오차 안에서 더 딱 맞는 기울기를 찾는다
    # 기울기가 실제로 틀렸다면 맞는 기울기에서 여백과 잘려 나가는 종이가 함께 줄어든다.
    # 찢어진 모서리·종이 위 그림자 때문에 생긴 여백은 문서를 돌려도 반대쪽 종이를 더 많이 잘라 낼 뿐이므로,
    # 여백과 잘려 나가는 종이를 합친 넓이가 원래 기울기보다 커지는 각도는 쓰지 않는다.
    misfit_limit = base_plan.background_in_image_mm2 + base_plan.paper_lost_mm2
    best_plan = base_plan
    steps = int(round(search_range_deg / search_step_deg))
    for index in range(-steps, steps + 1):
        # CASE: 원래 기울기는 이미 계산함 → 건너뜀
        if index == 0:
            continue
        adjust = index * search_step_deg
        plan = plan_crop_at_angle(paper_mask, content_points, numbering_polygon, paper_angle_deg + adjust, px_per_mm, numbering_margin_mm)
        plan.angle_adjust_deg = adjust
        # CASE: 여백을 줄인 것보다 종이를 더 많이 잘라 냄 → 기울기가 맞아진 것이 아니므로 쓰지 않는다
        if plan.background_in_image_mm2 + plan.paper_lost_mm2 > misfit_limit:
            continue
        better = plan.background_in_image_mm2 < best_plan.background_in_image_mm2 - 0.5
        same_but_smaller_change = (
            abs(plan.background_in_image_mm2 - best_plan.background_in_image_mm2) <= 0.5
            and abs(adjust) < abs(best_plan.angle_adjust_deg)
        )
        # CASE: 여백이 더 줄었거나, 같으면 덜 돌린 쪽 → 이것으로 바꾼다
        if better or same_but_smaller_change:
            best_plan = plan

    # 줄어든 여백이 아주 적으면 원래 기울기를 유지한다
    reduction = base_plan.background_in_image_mm2 - best_plan.background_in_image_mm2
    # CASE: 줄어든 여백이 적음 → 원래 기울기 유지
    if reduction < max(1.0, 0.15 * base_plan.background_in_image_mm2):
        return base_plan
    return best_plan
