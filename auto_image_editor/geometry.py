"""좌표·직선·회전 계산 도우미.

각도 규칙: 양수 각도는 화면에서 반시계 방향 회전이다 (OpenCV getRotationMatrix2D와 같음).
종이 기울기 θ는 "똑바른 종이를 θ만큼 돌리면 스캔된 모습이 된다"는 뜻이고,
바로잡을 때는 -θ만큼 돌린다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def rotation_matrix(angle_deg: float) -> np.ndarray:
    """벡터를 angle_deg만큼 (화면 기준 반시계 방향) 돌리는 2x2 행렬."""
    radians = math.radians(angle_deg)
    cos_value, sin_value = math.cos(radians), math.sin(radians)
    return np.array([[cos_value, sin_value], [-sin_value, cos_value]], dtype=np.float64)


def rotation_about(center, angle_deg: float) -> np.ndarray:
    """center를 중심으로 angle_deg만큼 돌리는 2x3 아핀 행렬."""
    linear = rotation_matrix(angle_deg)
    center = np.asarray(center, dtype=np.float64)
    affine = np.zeros((2, 3), dtype=np.float64)
    affine[:, :2] = linear
    affine[:, 2] = center - linear @ center
    return affine


def transform_points(affine: np.ndarray, points) -> np.ndarray:
    """2x3 아핀 행렬로 점들을 옮긴다."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points @ affine[:, :2].T + affine[:, 2]


def compose_affine(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """두 아핀 변환을 합친다 (inner를 먼저, outer를 나중에 적용)."""
    combined = np.zeros((2, 3), dtype=np.float64)
    combined[:, :2] = outer[:, :2] @ inner[:, :2]
    combined[:, 2] = outer[:, :2] @ inner[:, 2] + outer[:, 2]
    return combined


def invert_affine(affine: np.ndarray) -> np.ndarray:
    """아핀 변환의 역변환을 구한다."""
    linear_inverse = np.linalg.inv(affine[:, :2])
    inverse = np.zeros((2, 3), dtype=np.float64)
    inverse[:, :2] = linear_inverse
    inverse[:, 2] = -linear_inverse @ affine[:, 2]
    return inverse


def translation(dx: float, dy: float) -> np.ndarray:
    """평행 이동 아핀 행렬."""
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64)


def scaling(sx: float, sy: float) -> np.ndarray:
    """확대·축소 아핀 행렬."""
    return np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0]], dtype=np.float64)


def wrap_angle_90(angle_deg: float) -> float:
    """각도를 (-45, 45] 범위로 접는다 (90도 주기)."""
    wrapped = (angle_deg + 45.0) % 90.0 - 45.0
    return 45.0 if wrapped == -45.0 else wrapped


@dataclass
class Line:
    """점 하나와 단위 방향으로 나타낸 직선."""

    point: np.ndarray
    direction: np.ndarray

    def normal(self) -> np.ndarray:
        """직선에 수직인 단위 벡터."""
        return np.array([-self.direction[1], self.direction[0]])

    def signed_distance(self, points: np.ndarray) -> np.ndarray:
        """점들이 직선에서 법선 방향으로 얼마나 떨어져 있는지."""
        return (np.asarray(points, dtype=np.float64) - self.point) @ self.normal()

    def intersect(self, other: "Line") -> np.ndarray | None:
        """두 직선의 교점. 거의 평행하면 None."""
        matrix = np.array([self.direction, -other.direction]).T
        # CASE: 두 직선이 거의 평행 → 교점 없음
        if abs(np.linalg.det(matrix)) < 1e-6:
            return None
        params = np.linalg.solve(matrix, other.point - self.point)
        return self.point + params[0] * self.direction

    def offset(self, distance: float, toward: np.ndarray) -> "Line":
        """toward 쪽으로 distance만큼 평행 이동한 직선 (distance가 음수면 반대쪽)."""
        normal = self.normal()
        # CASE: 법선이 toward 반대쪽을 향함 → 뒤집는다
        if np.dot(np.asarray(toward) - self.point, normal) < 0:
            normal = -normal
        return Line(self.point + normal * distance, self.direction.copy())


def side_angle_deg(direction: np.ndarray, side: str) -> float:
    """변의 방향으로부터 종이 기울기(도)를 구한다.

    위/아래 변은 수평에서, 왼쪽/오른쪽 변은 수직에서 얼마나 돌아갔는지로 계산한다.
    """
    dx, dy = float(direction[0]), float(direction[1])
    # CASE 1: 위/아래 변 → 오른쪽을 향하도록 맞춘 뒤 수평과의 각도
    if side in ("top", "bottom"):
        # 방향이 왼쪽을 향하면 뒤집는다
        if dx < 0:
            dx, dy = -dx, -dy
        return math.degrees(math.atan2(-dy, dx))
    # CASE 2: 왼쪽/오른쪽 변 → 아래를 향하도록 맞춘 뒤 수직과의 각도
    if dy < 0:
        dx, dy = -dx, -dy
    return math.degrees(math.atan2(dx, dy))


def fit_line_ransac(
    points: np.ndarray,
    horizontal: bool,
    tolerance: float,
    rng: np.random.Generator,
    iterations: int = 300,
) -> tuple | None:
    """잡음이 섞인 점들에 직선을 맞춘다 (RANSAC 후 최소제곱으로 다듬기).

    horizontal=True 이면 y = a·x + b, False 이면 x = a·y + b 꼴로 맞춘다.
    돌려주는 값: (a, b, 직선에 맞는 점 표시 배열) 또는 점이 부족하면 None
    """
    # CASE: 점이 너무 적음 → 직선을 맞출 수 없음
    if len(points) < 10:
        return None
    # CASE 1: 수평에 가까운 직선 → x로 y를 설명
    if horizontal:
        along, across = points[:, 0], points[:, 1]
    # CASE 2: 수직에 가까운 직선 → y로 x를 설명
    else:
        along, across = points[:, 1], points[:, 0]

    best_inliers = None
    best_count = 0
    count = len(points)
    for _ in range(iterations):
        first, second = rng.integers(0, count, size=2)
        # CASE: 고른 두 점이 너무 가까움 → 방향이 불안정하므로 건너뜀
        if abs(along[first] - along[second]) < 5:
            continue
        slope = (across[second] - across[first]) / (along[second] - along[first])
        intercept = across[first] - slope * along[first]
        residual = np.abs(across - (slope * along + intercept)) / math.sqrt(1 + slope * slope)
        inliers = residual < tolerance
        inlier_count = int(inliers.sum())
        # CASE: 지금까지보다 더 많은 점이 맞음 → 최선으로 기억
        if inlier_count > best_count:
            best_count = inlier_count
            best_inliers = inliers
    # CASE: 맞는 직선을 찾지 못함
    if best_inliers is None or best_count < 5:
        return None

    slope, intercept = np.polyfit(along[best_inliers], across[best_inliers], 1)
    residual = np.abs(across - (slope * along + intercept)) / math.sqrt(1 + slope * slope)
    inliers = residual < tolerance
    # CASE: 다듬은 직선에 맞는 점이 충분 → 한 번 더 다듬는다
    if inliers.sum() >= 5:
        slope, intercept = np.polyfit(along[inliers], across[inliers], 1)
    return float(slope), float(intercept), inliers
