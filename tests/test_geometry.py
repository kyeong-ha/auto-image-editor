"""좌표·각도 계산 도우미 테스트."""

import numpy as np
import pytest

from auto_image_editor.geometry import Line, compose_affine, invert_affine, rotation_about, side_angle_deg, transform_points, wrap_angle_90


def test_rotation_matches_opencv_convention():
    """양수 각도는 화면 기준 반시계 방향 회전이어야 한다 (오른쪽 방향 벡터가 위로 올라감)."""
    affine = rotation_about((0, 0), 10)
    moved = transform_points(affine, [[100, 0]])[0]
    assert moved[0] == pytest.approx(100 * np.cos(np.radians(10)))
    assert moved[1] == pytest.approx(-100 * np.sin(np.radians(10)))


def test_side_angle_of_rotated_rectangle_edges():
    """돌린 직사각형의 네 변이 모두 같은 기울기를 돌려줘야 한다."""
    affine = rotation_about((50, 50), 7.5)
    corners = transform_points(affine, [[0, 0], [100, 0], [100, 150], [0, 150]])
    top = corners[1] - corners[0]
    right = corners[2] - corners[1]
    assert side_angle_deg(top, "top") == pytest.approx(7.5)
    assert side_angle_deg(-top, "bottom") == pytest.approx(7.5)
    assert side_angle_deg(right, "right") == pytest.approx(7.5)
    assert side_angle_deg(-right, "left") == pytest.approx(7.5)


def test_invert_and_compose_affine():
    """역변환을 합치면 제자리로 돌아와야 한다."""
    affine = rotation_about((10, 20), 23)
    affine[:, 2] += [5, -7]
    identity = compose_affine(invert_affine(affine), affine)
    assert np.allclose(identity, [[1, 0, 0], [0, 1, 0]])


def test_line_intersection():
    """두 직선의 교점."""
    horizontal = Line(np.array([0.0, 5.0]), np.array([1.0, 0.0]))
    vertical = Line(np.array([3.0, 0.0]), np.array([0.0, 1.0]))
    assert np.allclose(horizontal.intersect(vertical), [3, 5])


def test_wrap_angle_90():
    """90도 주기로 (-45, 45] 범위에 접는다."""
    assert wrap_angle_90(100) == pytest.approx(10)
    assert wrap_angle_90(-50) == pytest.approx(40)
