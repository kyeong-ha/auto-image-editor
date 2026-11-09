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
    """종이보다 밝은 가장자리 띠(배접지·라벨) 안의 얼룩·결은 내용으로 보지 않고, 종이보다 어두운 띠(그림자) 안의 글자는 내용으로 본다.
    밝은 띠라도 띠보다 아주 어두운 검은 인쇄 글자(사진이 종이 대부분을 덮어 흰 종이 테두리가 밝은 띠로 잡힌 경우)는 내용으로 본다."""
    height, width = 400, 300
    paper = paper_with_cover(height, width, margin=60)
    band = np.zeros_like(paper)
    band[60:340, 245:258] = 255  # 오른쪽 변 바로 바깥 2mm 띠
    # (띠 밝기, 띠 안 잉크 밝기, 띠 잉크를 내용으로 볼지)
    cases = (
        (235, 135, False),  # 배접지 위 얼룩 (띠보다 100 어두움)
        (235, 20, True),  # 흰 종이 테두리 위 검은 인쇄 글자 (띠보다 215 어두움)
        (120, 20, True),  # 그림자 아래 글자
    )
    for band_value, ink_value, expect_band_text in cases:
        image = np.full((height, width, 3), 90, dtype=np.uint8)  # 덮개
        image[paper > 0] = 190  # 종이
        image[band > 0] = band_value  # 띠: 배접지(밝음) 또는 그림자(어두움)
        image[100:300, 80:160] = 190
        image[150:160, 100:140] = 30  # 종이 가운데 글자
        image[200:212, 249:255] = ink_value  # 띠 안의 잉크 조각
        component = cv2.bitwise_or(paper, band)
        points = detect_content_points(image, paper, {"right": band}, 0.0, PX_PER_MM, component)
        reaches_band = points[:, 0].max() > 246
        assert reaches_band == expect_band_text, f"띠 밝기 {band_value}, 잉크 밝기 {ink_value}"


def test_printed_frame_line_near_edge_is_kept_but_faded_band_is_not():
    """종이 끝 띠 안에서 종이 끝과 나란히 곧게 달리는 선: 주변 종이보다 뚜렷이 어두운 인쇄 테두리는 남기고,
    곧고 길어도 옅은 바랜 띠는 지운다 (2026-11-08: 붉은 괘선 편지 테두리 L 41~56, 합성 바랜 띠 L 3~8)."""
    paper = paper_with_cover()
    lab = np.zeros(paper.shape + (3,), dtype=np.float32)
    lab[..., 0] = 92.0
    ink = np.zeros_like(paper)
    ink[100:300, 50:52] = 255  # 왼쪽 종이 끝에서 1.7~2mm 안쪽의 인쇄 테두리 (34mm)
    lab[100:300, 50:52, 0] = 45.0
    ink[49:51, 60:240] = 255  # 위 종이 끝에서 1.5~1.9mm 안쪽의 옅은 바랜 띠 (30mm)
    lab[49:51, 60:240, 0] = 86.0
    directions = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    result = remove_edge_rim_ink(ink, paper, PX_PER_MM, directions, lab)
    assert result[100:300, 50:52].all()
    assert result[49:51, 60:240].sum() == 0
    # Lab을 주지 않으면 진하기를 따지지 않고 곧은 선을 모두 남긴다 (예전 동작)
    assert remove_edge_rim_ink(ink, paper, PX_PER_MM, directions)[49:51, 60:240].all()


def test_small_edge_speck_inside_paper_is_removed_but_fragment_outside_paper_is_kept():
    """종이 끝 가까이의 작고 외딴 잡티는 내용이 아니지만, 잉크가 주로 찾은 종이 바깥에 있는 작은 조각은 지우지 않는다
    (2026-11-08: 종이 끝을 안쪽 인쇄 선으로 잘못 잡았을 때 그 바깥의 원래 잘린 글자 조각이 잡티로 지워졌다)."""
    from auto_image_editor.content_detector import remove_isolated_edge_specks

    paper = paper_with_cover()
    ink = np.zeros_like(paper)
    ink[150:250, 120:180] = 255  # 가운데 큰 내용
    ink[60:65, 60:65] = 255  # 종이 안, 종이 끝 3mm 안의 작은 잡티 (5px ≈ 0.85mm)
    ink[300:305, 30:35] = 255  # 종이 바깥(경계선 띠 쪽)의 작은 글자 조각
    result = remove_isolated_edge_specks(ink, paper, PX_PER_MM)
    assert result[60:65, 60:65].sum() == 0
    assert result[300:305, 30:35].all()
    assert result[150:250, 120:180].all()


def test_content_like_ink_keeps_dark_or_large_strokes_but_not_paper_teeth():
    """울퉁불퉁한 변에서 덮개에 닿은 잉크 중 종이 이빨(종이 색, 작음)만 지울 대상이고, 종이보다 뚜렷이 어둡거나 큰 덩어리(글자·괘선)는 남긴다
    (2026-11-08 실제 스캔 14번: 종이 끝 가까이 세로로 쓴 손글씨 줄이 괘선과 이어진 큰 덩어리로 덮개에 닿아 통째로 지워졌다)."""
    from auto_image_editor.content_detector import content_like_ink

    lab = np.zeros((300, 300, 3), dtype=np.float32)
    lab[..., 0] = 90.0
    ink = np.zeros((300, 300), dtype=np.uint8)
    ink[20:30, 20:24] = 255  # 종이 이빨: 종이 색 (L 88), 작음
    lab[20:30, 20:24, 0] = 88.0
    ink[50:60, 50:54] = 255  # 작은 손글씨 획: 어두움 (L 40)
    lab[50:60, 50:54, 0] = 40.0
    ink[100:200, 100:103] = 255  # 옅지만 긴 괘선 (100px ≈ 17mm)
    lab[100:200, 100:103, 0] = 80.0
    kept = content_like_ink(ink, lab, np.array([90.0, 0.0, 0.0]), PX_PER_MM)
    assert not kept[20:30, 20:24].any()
    assert kept[50:60, 50:54].all()
    assert kept[100:200, 100:103].all()


def test_dark_stroke_parallel_to_edge_is_kept_but_faint_band_is_not():
    """종이 끝 띠 안에서 종이 끝과 나란한 글자 획(기운 문서의 'd' 세로획)은 안쪽 글자에서 이어지고 뚜렷이 어두우면 남기고,
    같은 모양이라도 옅은 변색 띠는 지운다 (2026-11-08 전체 회귀: 종이 끝에 붙은 낱말 "ad"의 d 세로획 윗부분을 지워 0.4mm 잘랐다)."""
    paper = paper_with_cover()
    directions = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    for stroke_lightness, expect_kept in ((30.0, True), (85.0, False)):
        lab = np.zeros((*paper.shape, 3), dtype=np.float32)
        lab[..., 0] = 90.0
        ink = np.zeros_like(paper)
        ink[200:206, 230:252] = 255  # 'd'의 둥근 부분: 안쪽(종이 끝 2.5mm 밖)에서 종이 끝 쪽으로 들어온 가로 획
        lab[200:206, 230:252, 0] = 30.0
        ink[180:206, 250:254] = 255  # 'd' 세로획: 종이 끝(260)에서 1~1.7mm, 종이 끝과 나란함
        lab[180:206, 250:254, 0] = stroke_lightness
        result = remove_edge_rim_ink(ink, paper, PX_PER_MM, directions, lab)
        assert bool(result[180:190, 250:254].all()) == expect_kept, f"획 밝기 {stroke_lightness}"


def test_word_outside_paper_on_lighter_border_is_not_a_faint_mark():
    """찾은 종이(어두운 사진) 바깥의 흰 종이 테두리 위 검은 낱말은, 어두운 사진보다 밝아도 옅은 자국으로 지우지 않는다
    (2026-11-08 전체 회귀: 종이로 잡힌 사진과 견주어 테두리 위 낱말 "incididunt"를 옅은 자국으로 지워 4.6mm 잘랐다)."""
    from auto_image_editor.content_detector import remove_isolated_edge_specks

    paper = paper_with_cover()
    lab = np.zeros((*paper.shape, 3), dtype=np.float32)
    lab[..., 0] = 95.0  # 흰 종이 테두리
    lab[paper > 0, 0] = 45.0  # 종이로 잡힌 어두운 사진
    ink = np.zeros_like(paper)
    ink[150:250, 120:180] = 255  # 사진 안 내용
    lab[150:250, 120:180, 0] = 20.0
    ink[30:36, 100:112] = 255  # 위 변 바로 바깥(종이 끝에 닿음) 흰 테두리 위 낱말 조각
    lab[30:36, 100:112, 0] = 60.0
    ink[36:40, 100:112] = 255
    lab[36:40, 100:112, 0] = 60.0
    result = remove_isolated_edge_specks(ink, paper, PX_PER_MM, lab)
    assert result[30:40, 100:112].all()


def test_picture_bleeding_to_paper_edge_reaches_the_edge():
    """종이 끝까지 번진 그림은 종이 끝을 깎은 폭만큼 내용에서 빠지지 않고 종이 끝까지 내용으로 잡힌다
    (2026-11-08 전체 회귀: 위 끝까지 번진 그림이 0.4mm 빠져, 변을 따라 덮개 띠를 잘라 내다 그림을 잘랐다)."""
    from auto_image_editor.content_detector import find_filled_blocks
    from auto_image_editor.crop_planner import make_rotated_frame

    paper = paper_with_cover()
    paper_inner = cv2.erode(paper, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    lab = np.zeros((*paper.shape, 3), dtype=np.float32)
    lab[..., 0] = 90.0
    lab[40:200, 80:220, 0] = 40.0  # 위 변(40)까지 번진 그림
    frame = make_rotated_frame(paper.shape, 0.0)
    paper_color = np.array([90.0, 0.0, 0.0])
    without_edge = find_filled_blocks(lab, paper_color, paper_inner, frame, PX_PER_MM)
    with_edge = find_filled_blocks(lab, paper_color, paper_inner, frame, PX_PER_MM, paper)
    top = lambda mask: int(np.where(mask.any(axis=1))[0][0])
    assert top(without_edge) > 40  # 각도 0이라 바로 세운 좌표 = 원래 좌표
    assert top(with_edge) == 40


def test_word_outside_paper_in_darker_shadow_is_not_a_faint_mark():
    """찾은 종이 바깥의 그림자 띠(종이보다 어두움) 안 낱말은 그림자가 아니라 종이와 견주어, 그림자보다 조금만 어두워도 옅은 자국으로 지우지 않는다
    (2026-11-08 전체 회귀: 종이 바깥 잉크를 그림자와 견주자 위 그림자 아래 낱말 "officia"가 옅은 자국으로 지워져 1.7mm 잘렸다)."""
    from auto_image_editor.content_detector import remove_isolated_edge_specks

    paper = paper_with_cover()
    lab = np.zeros((*paper.shape, 3), dtype=np.float32)
    lab[..., 0] = 45.0  # 종이 바깥 그림자 띠
    lab[paper > 0, 0] = 60.0  # 종이
    ink = np.zeros_like(paper)
    ink[150:250, 120:180] = 255  # 가운데 내용
    lab[150:250, 120:180, 0] = 20.0
    ink[30:40, 100:112] = 255  # 위 변 바로 바깥(종이 끝에 닿음) 그림자 아래 낱말 조각: 그림자보다 7, 종이보다 22 어두움
    lab[30:40, 100:112, 0] = 38.0
    result = remove_isolated_edge_specks(ink, paper, PX_PER_MM, lab)
    assert result[30:40, 100:112].all()


def test_faint_word_near_edge_is_not_a_faint_mark_but_faint_stain_is():
    """종이 끝 가까이의 대비가 낮은 낱말(가운데 진하기 L 10 넘음, 잉크가 상자를 꽤 채움)은 옅은 자국으로 지우지 않고,
    같은 진하기 범위라도 듬성듬성한 얼룩(가는 결)은 지운다 (2026-11-08 전체 회귀: 물결진 아래 변 가까이의 회색 낱말 "magna"를 지워 잘랐다)."""
    from auto_image_editor.content_detector import remove_isolated_edge_specks

    paper = paper_with_cover()
    lab = np.zeros((*paper.shape, 3), dtype=np.float32)
    lab[..., 0] = 80.0
    ink = np.zeros_like(paper)
    ink[150:250, 120:180] = 255  # 가운데 진한 내용
    lab[150:250, 120:180, 0] = 20.0
    # 아래 변(340) 1.2mm 안쪽의 회색 낱말: 높이 2mm, 글자 4개 (L 68, 종이보다 12 어두움)
    for left in range(100, 140, 10):
        ink[325:337, left:left + 7] = 255
        lab[325:337, left:left + 7, 0] = 68.0
    # 위 변(60) 1.2mm 안쪽의 가는 얼룩 결: 크기 6mm, 듬성듬성 (L 70)
    for left in range(100, 135, 7):
        ink[64:66, left:left + 3] = 255
        lab[64:66, left:left + 3, 0] = 70.0
    ink[66:76, 100:102] = 255
    lab[66:76, 100:102, 0] = 70.0
    result = remove_isolated_edge_specks(ink, paper, PX_PER_MM, lab)
    assert result[325:337, 100:137].any()
    assert not result[64:76, 100:135].any()


def test_ruled_line_end_across_edge_is_not_a_faint_mark_but_line_along_edge_is():
    """종이 끝 가까이의 옅은 가는 선 중, 끝과 직각으로 뻗은 것(괘선 끝)은 지우지 않고 끝과 나란한 것(그늘·주름)은 지운다
    (2026-11-09 전체 회귀: 사다리꼴 문서의 가로 괘선 끝을 옅은 자국으로 지워 최대 4mm 잘랐다)."""
    from auto_image_editor.content_detector import remove_isolated_edge_specks

    paper = paper_with_cover()
    lab = np.zeros((*paper.shape, 3), dtype=np.float32)
    lab[..., 0] = 80.0
    ink = np.zeros_like(paper)
    ink[150:250, 120:180] = 255  # 가운데 진한 내용
    lab[150:250, 120:180, 0] = 20.0
    ink[300:302, 50:80] = 255  # 왼쪽 끝 1.7mm 안쪽에서 가로로 뻗은 괘선 끝 (5mm, 끝과 직각, L 75)
    lab[300:302, 50:80, 0] = 75.0
    ink[100:130, 50:52] = 255  # 왼쪽 끝을 따라 세로로 뻗은 그늘 (5mm, 끝과 나란함, L 75)
    lab[100:130, 50:52, 0] = 75.0
    result = remove_isolated_edge_specks(ink, paper, PX_PER_MM, lab)
    assert result[300:302, 50:80].all()
    assert not result[100:130, 50:52].any()


def test_word_at_edge_in_cover_color_is_not_a_nick():
    """종이 끝에 닿은 덮개 색 덩어리라도 글자 여러 조각이면(그림자 아래 진한 낱말) 종이 끝 홈으로 지우지 않고,
    한 조각이면 홈으로 지운다 (2026-11-09 전체 회귀: 위 그림자 아래 낱말 "ad"를 홈으로 지워 1.7mm 잘랐다)."""
    from auto_image_editor.content_detector import remove_isolated_edge_specks

    paper = paper_with_cover()
    cover = np.array([30.0, 0.0, 0.0], dtype=np.float32)
    lab = np.zeros((*paper.shape, 3), dtype=np.float32)
    lab[..., 0] = 85.0
    ink = np.zeros_like(paper)
    ink[150:250, 120:180] = 255  # 가운데 진한 내용
    lab[150:250, 120:180, 0] = 20.0
    for left in (100, 108):  # 위 끝(40)에 닿은 글자 두 조각 (덮개 색)
        ink[40:52, left:left + 5] = 255
        lab[40:52, left:left + 5] = cover
    ink[40:50, 200:208] = 255  # 위 끝에 닿은 한 조각 (홈으로 들여다보이는 덮개)
    lab[40:50, 200:208] = cover
    result = remove_isolated_edge_specks(ink, paper, PX_PER_MM, lab, cover)
    assert result[40:52, 100:113].any()
    assert not result[40:50, 200:208].any()
