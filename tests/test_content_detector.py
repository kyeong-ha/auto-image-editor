"""글자(내용) 찾기 보조 함수 테스트: 외딴 점 지우기, 비스듬한 직선 커널, 종이 끝 테두리 띠 잉크 지우기, 밝은 가장자리 띠 제외."""

import cv2
import numpy as np

from auto_image_editor.content_detector import detect_content_points, make_line_kernel, remove_edge_rim_ink, remove_isolated_specks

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


def paper_with_cover(height: int = 400, width: int = 300, margin: int = 40) -> np.ndarray:
    """가운데 직사각형 종이(255)와 둘레 덮개(0)로 된 종이 마스크를 만든다."""
    paper = np.zeros((height, width), dtype=np.uint8)
    paper[margin:height - margin, margin:width - margin] = 255
    return paper


def test_ink_only_along_paper_edge_is_removed():
    """종이 끝을 따라 이어진 변색 띠(종이 끝에서 2.5mm 안에만 있음)는 글자로 보지 않는다."""
    paper = paper_with_cover()
    ink = np.zeros_like(paper)
    ink[43:47, 60:240] = 255  # 위 변을 따라 이어진 가는 띠 (종이 끝에서 0.5~1.2mm)
    ink[150:170, 120:180] = 255  # 가운데 글자
    result = remove_edge_rim_ink(ink, paper, PX_PER_MM)
    assert result[43:47, 60:240].sum() == 0
    assert result[150:170, 120:180].all()


def test_rim_ink_next_to_inner_content_is_kept():
    """종이 끝까지 닿은 괘선은 안쪽 부분 가까이(1mm 안)의 띠 부분이 남아 종이 끝까지의 내용으로 지켜진다."""
    paper = paper_with_cover()
    ink = np.zeros_like(paper)
    ink[100:300, 44:47] = 255  # 왼쪽 변을 따라 이어진 띠 (종이 끝에서 0.7~1.2mm)
    ink[200:203, 44:200] = 255  # 종이 끝에서 안쪽으로 들어가는 괘선
    result = remove_edge_rim_ink(ink, paper, PX_PER_MM)
    assert result[200:203, 44:200].all()  # 괘선은 종이 끝까지 그대로
    assert result[100:150, 44:47].sum() == 0  # 괘선에서 먼 띠는 지워짐


def test_image_border_is_not_treated_as_paper_edge():
    """이미지 끝에 걸린 종이에서 이미지 테두리 가까이의 글자는 종이 끝 띠로 보지 않는다."""
    paper = np.zeros((400, 300), dtype=np.uint8)
    paper[40:360, 0:260] = 255  # 왼쪽이 이미지 끝에 걸린 종이
    ink = np.zeros_like(paper)
    ink[150:170, 2:6] = 255  # 이미지 테두리 바로 옆 글자 조각
    result = remove_edge_rim_ink(ink, paper, PX_PER_MM)
    assert result[150:170, 2:6].all()


def test_lighter_band_than_paper_is_not_read_as_shadow():
    """종이보다 밝은 가장자리 띠(배접지·라벨) 안의 글자는 내용으로 보지 않고, 종이보다 어두운 띠(그림자) 안의 글자는 내용으로 본다."""
    height, width = 400, 300
    paper = paper_with_cover(height, width, margin=60)
    band = np.zeros_like(paper)
    band[60:340, 245:258] = 255  # 오른쪽 변 바로 바깥 2mm 띠
    for band_value, expect_band_text in ((235, False), (120, True)):
        image = np.full((height, width, 3), 90, dtype=np.uint8)  # 덮개
        image[paper > 0] = 190  # 종이
        image[band > 0] = band_value  # 띠: 배접지(밝음) 또는 그림자(어두움)
        image[100:300, 80:160] = 190
        image[150:160, 100:140] = 30  # 종이 가운데 글자
        image[200:212, 249:255] = 20  # 띠 안의 글자 조각
        component = cv2.bitwise_or(paper, band)
        points = detect_content_points(image, paper, {"right": band}, 0.0, PX_PER_MM, component)
        reaches_band = points[:, 0].max() > 246
        assert reaches_band == expect_band_text, f"띠 밝기 {band_value}"
