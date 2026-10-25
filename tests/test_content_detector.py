"""글자(내용) 찾기 보조 함수 테스트: 외딴 점 지우기, 비스듬한 직선 커널."""

import cv2
import numpy as np

from auto_image_editor.content_detector import make_line_kernel, remove_isolated_specks

PX_PER_MM = 150 / 25.4
SPECK_AREA_PX = 0.3 * PX_PER_MM ** 2
GAP_PX = int(round(2.0 * PX_PER_MM))


def remove_specks(mask: np.ndarray) -> np.ndarray:
    """프로그램과 같은 기준(점 0.3mm², 이웃 2mm, 가늘고 짧은 줄 0.6mm²·0.35mm·2mm)으로 외딴 점을 지운다."""
    return remove_isolated_specks(
        mask, SPECK_AREA_PX, GAP_PX,
        sliver_area_px=0.6 * PX_PER_MM ** 2, sliver_thickness_px=0.35 * PX_PER_MM, sliver_length_px=2.0 * PX_PER_MM,
    )


def test_isolated_speck_is_removed():
    """주변에 글자가 없는 작은 점(종이 결·보풀)은 지운다."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[100:102, 100:102] = 255
    assert remove_specks(mask).sum() == 0


def test_dot_next_to_letter_is_kept():
    """글자 바로 옆의 점(i의 점, 마침표)은 지우지 않는다."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[100:102, 100:102] = 255  # 점
    mask[95:115, 105:108] = 255  # 2mm 안의 글자 획
    result = remove_specks(mask)
    assert result[100:102, 100:102].all()


def test_dotted_specks_are_removed_together():
    """점끼리만 모인 점선 모양 얼룩은 서로를 이웃으로 보지 않아 함께 지워진다."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    for x in range(40, 160, 6):
        mask[100:102, x:x + 2] = 255
    assert remove_specks(mask).sum() == 0


def test_thin_short_sliver_is_removed_but_long_line_is_kept():
    """가늘고 짧은 외딴 줄(얼룩)은 지우고, 같은 굵기라도 긴 선(가는 표 선)은 남긴다."""
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[50, 50:58] = 255  # 약 1.4mm 길이, 1px 두께
    mask[150, 20:180] = 255  # 약 27mm 길이 가는 선
    result = remove_specks(mask)
    assert result[50, 50:58].sum() == 0
    assert result[150, 20:180].all()


def test_line_kernel_follows_exact_slope():
    """비스듬한 직선 커널은 한 칸씩 가며 정확한 기울기대로 놓인다 (양 끝만 잇는 선보다 각도 오차가 작다)."""
    angle = np.deg2rad(3.0)
    length = 41
    kernel = make_line_kernel(np.array([np.cos(angle), np.sin(angle)]), length)
    half = length // 2
    rows, columns = np.nonzero(kernel)
    assert len(columns) == length
    assert np.array_equal(np.sort(columns), np.arange(length))
    expected_rows = half + np.round((columns - half) * np.tan(angle))
    assert np.array_equal(rows, expected_rows.astype(int))


def test_line_kernel_handles_vertical_direction():
    """세로에 가까운 변 방향이면 세로로 한 칸씩 간다."""
    kernel = make_line_kernel(np.array([0.02, 1.0]), 21)
    rows, _ = np.nonzero(kernel)
    assert np.array_equal(np.sort(rows), np.arange(21))
    # 커널을 열림 연산에 써도 같은 기울기의 직선은 그대로 남는다
    line = np.zeros((60, 60), dtype=np.uint8)
    cv2.line(line, (30, 0), (31, 59), 255, 1)
    assert cv2.countNonZero(cv2.morphologyEx(line, cv2.MORPH_OPEN, kernel)) > 0
