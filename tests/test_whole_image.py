"""이미지 전체가 문서인 경우(흰 종이가 흰 바탕을 가득 채운 복사본) 판정과, 그런 복사본을 복사 테두리에 맞춰 자르기 테스트.

(2026-11-11 ~ 12 신규 세트 01번. 사용자 정답: 테두리 바깥의 흰 여백만 잘라 내고 테두리 안쪽의 검은 얼룩·띠·바닥글은 남긴다)
"""

import cv2
import numpy as np
import pytest

from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.pipeline import ScaleMapping, make_work_image, process_loaded, run_first_search
from auto_image_editor.settings import STATUS_REVIEW, Settings
from auto_image_editor.whole_image import apply_margin_frame, document_fills_image, find_margin_frame, whole_image_detection
from tools.make_synthetic import SampleOptions, generate_sample, save_sample

WIDTH, HEIGHT = 1792, 2400  # 300dpi 기준 약 152×203mm (실제 복사본과 같은 크기)


def make_copy_like_image() -> np.ndarray:
    """흰 바탕을 가득 채운 복사본처럼 생긴 이미지: 위·왼쪽·아래의 검은 복사 띠, 본문 글줄, 아래쪽 표."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    cv2.rectangle(image, (80, 60), (1700, 150), (0, 0, 0), -1)        # 위 검은 띠
    cv2.rectangle(image, (60, 60), (110, 2340), (0, 0, 0), -1)        # 왼쪽 검은 띠
    cv2.rectangle(image, (200, 2250), (1700, 2340), (0, 0, 0), -1)    # 아래 검은 띠
    # 본문 글줄 (짧은 낱말 상자들)
    rng = np.random.default_rng(3)
    for row in range(400, 1300, 60):
        x = 300
        while x < 1500:
            width = int(rng.integers(60, 160))
            cv2.rectangle(image, (x, row), (x + width, row + 28), (20, 20, 20), -1)
            x += width + 30
    # 아래쪽 표 (두꺼운 윗선 + 격자)
    cv2.rectangle(image, (300, 1500), (1600, 1540), (0, 0, 0), -1)
    for y in range(1540, 1900, 70):
        cv2.line(image, (300, y), (1600, y), (0, 0, 0), 3)
    for x in (300, 500, 1200, 1400, 1600):
        cv2.line(image, (x, 1500), (x, 1890), (0, 0, 0), 3)
    return image


def first_search_of(image: np.ndarray):
    """작업 이미지에서 1차 탐색 모델을 돌린다. 돌려주는 값: (문서 찾기 결과, 작업 이미지, 작업 이미지의 mm당 픽셀)."""
    settings = Settings()
    work = make_work_image(image, 300.0, settings.work_dpi)
    px_per_mm = 300.0 / 25.4 / ScaleMapping(image.shape, work.shape).factor
    detection = run_first_search(work, px_per_mm, settings.shadow_min_width_mm, settings.low_contrast_review_score)
    return detection, work, px_per_mm


def test_copy_filling_white_background_is_whole_image():
    """흰 바탕을 가득 채운 복사본은 찾은 종이(검은 띠·표) 밖에 글줄이 넓게 남아 이미지 전체를 문서로 본다."""
    detection, work, px_per_mm = first_search_of(make_copy_like_image())
    fills, detail = document_fills_image(detection, work, px_per_mm)
    assert fills, detail
    assert "밖 잉크" in detail and "밖까지 퍼짐" in detail
    whole = whole_image_detection(detection, work, px_per_mm, detail)
    assert whole.paper_mask.min() == 255 and whole.whole_image_reason == detail
    assert all(not side.valid for side in whole.sides.values()) and whole.coarse_angle_deg == 0.0


def test_normal_document_is_not_whole_image(tmp_path):
    """덮개와 색이 다른 보통 문서는 찾은 외곽을 그대로 쓴다 (이미지 전체로 보지 않는다)."""
    image, truth = generate_sample(SampleOptions(), seed=11)
    detection, work, px_per_mm = first_search_of(image)
    fills, detail = document_fills_image(detection, work, px_per_mm)
    assert not fills and detail == ""


def test_whole_image_result_is_cut_at_copy_frame(tmp_path):
    """끝까지 처리하면 복사 테두리(위·왼쪽·아래의 검은 띠) 바깥의 흰 여백만 잘려 나가고 띠와 글줄은 모두 남는다.

    테두리가 없는 오른쪽은 이미지 끝 그대로다. 참고에 '이미지 전체'와 테두리에 맞춰 자른 변이 적힌다.
    """
    path = tmp_path / "복사본.jpg"
    cv2.imwrite(str(path), make_copy_like_image(), [cv2.IMWRITE_JPEG_QUALITY, 92])
    result = process_loaded(read_image(path, 300), Settings(), NumberingReader(), path)
    assert not any("이미지 전체" in reason or "여백" in reason or "테두리 선" in reason for reason in result.reasons), result.reasons
    note = next(n for n in result.notes if "이미지 전체를 문서로 봄" in n)
    assert "테두리에 맞춰 바깥 여백을 잘라냄" in note and "위" in note and "왼쪽" in note and "아래" in note and "오른쪽" not in note, note
    assert abs(result.paper_angle_deg) < 0.3  # 합성 복사본은 기울지 않았다
    width, height = result.geometry["output_size"]
    # 위·아래·왼쪽 테두리는 이미지 끝에서 60px(5mm)에서 시작한다 → 그 바깥 여백만 잘려 나간다 (테두리 바깥으로 변마다 1mm 안에서)
    assert 0 <= width - (WIDTH - 60) <= 12 and 0 <= height - (HEIGHT - 120) <= 24, (width, height)
    # 띠(위 60~150, 아래 2250~2340, 왼쪽 60~110)가 통째로 결과에 남아 있고(바깥 끝이 결과 가장자리에서 0~1mm 안쪽), 글줄·표도 모두 안에 있다
    from auto_image_editor.geometry import transform_points
    one_mm = 12
    band_corners = transform_points(result.geometry["output_matrix"], [[60, 60], [1700, 60], [1700, 2340], [60, 2340]])
    assert 0 <= band_corners[:, 0].min() <= one_mm and 0 <= band_corners[:, 1].min() <= one_mm, band_corners
    assert 0 <= height - band_corners[:, 1].max() <= one_mm, (band_corners, height)
    content = transform_points(result.geometry["output_matrix"], [[300, 400], [1600, 400], [1600, 1900], [300, 1900]])
    assert content[:, 0].min() >= 0 and content[:, 1].min() >= 0 and content[:, 0].max() <= width and content[:, 1].max() <= height


def copy_frame_of(image: np.ndarray, reader_function=None):
    """이미지를 '이미지 전체' 문서로 놓고 복사 테두리를 찾는다. 돌려주는 값: (테두리, 테두리를 적용한 문서 찾기 결과, mm당 픽셀)."""
    detection, work, px_per_mm = first_search_of(image)
    whole = whole_image_detection(detection, work, px_per_mm, "시험")
    frame = find_margin_frame(whole, work, px_per_mm, reader_function)
    return frame, apply_margin_frame(whole, frame, 0.0), px_per_mm


def test_text_outside_frame_keeps_that_side():
    """테두리 바깥에 글자(복사기 바닥글)가 있으면 그 변은 자르지 않는다."""
    image = make_copy_like_image()
    cv2.rectangle(image, (300, 2360), (900, 2385), (20, 20, 20), -1)  # 아래 띠(테두리) 밑의 바닥글
    frame, framed, _ = copy_frame_of(image)
    assert "top" in frame.lines and "left" in frame.lines and "bottom" not in frame.lines, (frame.lines, frame.skipped)
    assert "bottom" in frame.skipped
    assert framed.paper_mask[-1, framed.paper_mask.shape[1] // 2] == 255  # 아래는 이미지 끝까지 종이


def test_small_footer_outside_frame_is_found_by_reading(tmp_path):
    """테두리 바깥의 작고 가는 바닥글은 한 자 한 자가 1mm²에 못 미쳐 잉크 덩어리로는 토너 점과 가를 수 없다 → OCR로 읽어 확인해 그 변을 남긴다."""
    image = make_copy_like_image()
    # 아래 띠(테두리, y 2250~2340) 밑에 가는 획으로 찍힌 바닥글 (글자 높이 약 1.5mm)
    cv2.putText(image, "NOTICE-1111-22222-33333-44444", (300, 2372), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    assert "bottom" in copy_frame_of(image)[0].lines  # 읽지 않으면 바닥글을 놓쳐 아래를 자른다
    path = tmp_path / "바닥글.jpg"
    cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92])
    result = process_loaded(read_image(path, 300), Settings(), NumberingReader(), path)
    note = next(n for n in result.notes if "이미지 전체를 문서로 봄" in n)
    cut_text, _, kept_text = note.partition("자르지 않고 남김")
    assert "아래" in kept_text and "아래" not in cut_text.split("바깥 여백을 잘라냄")[-1], note
    assert "위" in cut_text and "왼쪽" in cut_text, note
    # 바닥글(y 2350~2378)이 결과 안에 남아 있다
    from auto_image_editor.geometry import transform_points
    width, height = result.geometry["output_size"]
    footer = transform_points(result.geometry["output_matrix"], [[300, 2350], [900, 2378]])
    assert footer[:, 1].max() <= height - 1 and footer[:, 0].min() >= 0, (footer, width, height)


def test_readable_text_rule():
    """OCR이 읽은 것을 글자로 볼지: 또렷한 글자는 한 글자도, 세 글자 이상은 조금 낮은 확신도도 글자다. 기호·토너 얼룩은 아니다."""
    from auto_image_editor.whole_image import is_readable_text

    assert is_readable_text("NOTICE-1111-22222-33333-44444", 1.0)
    assert is_readable_text("1", 0.95)             # 쪽 번호 같은 한 글자
    assert is_readable_text("수신: 총무과장", 0.65)   # 세 글자 이상이면 조금 낮아도 글자
    assert not is_readable_text("21", 0.54)        # 토너 줄이 숫자처럼 읽힌 것 (신규 세트 01번 왼쪽)
    assert not is_readable_text("FI", 0.79)
    assert not is_readable_text("....--", 0.99)    # 기호뿐
    assert not is_readable_text(None, 0.0)


# 신규 세트 01번을 본뜬 복사본의 테두리 자리 (원본 px. 사용자 정답: 왼쪽 106, 위 124, 오른쪽 1664, 아래 2320)
FRAME_LEFT, FRAME_TOP, FRAME_RIGHT, FRAME_BOTTOM = 106, 124, 1664, 2320


def draw_text_lines(image: np.ndarray, left: int, rows: range) -> None:
    """글자가 한 자씩 떨어진 글줄을 그린다 (왼쪽 맞춤)."""
    for row in rows:
        cv2.putText(image, "Report on the copied paper 2015-12-16 page", (left, row), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)


def make_framed_copy(top_line_start: float = 0.0, top_line_end: float = 1.0, top_line_y: int = FRAME_TOP,
                     frame_bgr: tuple = (0, 0, 0), paper_bgr: tuple = (255, 255, 255)) -> np.ndarray:
    """신규 세트 01번을 본뜬 복사본: 네 변의 복사 테두리(가는 선·왼쪽 띠), 그 안쪽의 검은 얼룩(위)·굵은 띠(아래)·띠 밑 바닥글, 본문 글줄.

    top_line_start, top_line_end: 위 선이 이어진 구간 (테두리 폭에 대한 비율). 실제 복사본은 위 선이 절반쯤만 이어져 있다.
    top_line_y: 위 선의 높이 (기본은 왼쪽·오른쪽 테두리의 위 끝과 같은 높이).
    frame_bgr: 테두리의 색 (검정이 아닐 수 있다). paper_bgr: 종이와 여백의 색 (흰색이 아닐 수 있다. 종이 끝이 안 보이므로 둘은 같은 색이다).
    """
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    frame_width = FRAME_RIGHT - FRAME_LEFT
    # 테두리 안쪽: 위의 비스듬한 검은 얼룩, 아래의 굵은 띠와 띠 밑 바닥글, 본문 글줄
    smear = np.array([[FRAME_LEFT + 40, 210], [FRAME_RIGHT - 20, 330], [FRAME_RIGHT - 20, 480], [900, 400], [FRAME_LEFT + 40, 290]])
    cv2.fillPoly(image, [smear], (0, 0, 0))
    cv2.rectangle(image, (245, 2080), (1640, 2200), (0, 0, 0), -1)
    cv2.putText(image, "NOTICE-1111-22222-33333-44444", (250, 2232), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2, cv2.LINE_AA)
    draw_text_lines(image, 330, range(620, 1900, 75))
    # 종이·여백 색을 입힌다 (흰색 → paper_bgr, 검정은 그대로)
    image = (image.astype(np.float32) * (np.array(paper_bgr, np.float32) / 255.0)).astype(np.uint8)
    # 테두리 (frame_bgr)
    cv2.rectangle(image, (FRAME_LEFT + int(top_line_start * frame_width), top_line_y),
                  (FRAME_LEFT + int(top_line_end * frame_width), top_line_y + 5), frame_bgr, -1)                       # 위: 가는 선
    cv2.rectangle(image, (FRAME_LEFT, FRAME_TOP), (FRAME_LEFT + 30, FRAME_BOTTOM), frame_bgr, -1)                      # 왼쪽: 띠 (2.5mm)
    cv2.rectangle(image, (FRAME_RIGHT - 13, FRAME_TOP), (FRAME_RIGHT, FRAME_BOTTOM), frame_bgr, -1)                    # 오른쪽: 선 (1.1mm)
    cv2.rectangle(image, (FRAME_LEFT, FRAME_BOTTOM - 9), (FRAME_RIGHT, FRAME_BOTTOM), frame_bgr, -1)                   # 아래: 선 (0.8mm)
    return image


def assert_cut_at_frame(frame) -> None:
    """네 변 모두 테두리(FRAME_LEFT 등)에서 0.5mm 안에 잘리는지 확인한다."""
    assert set(frame.lines) == {"top", "bottom", "left", "right"}, (frame.lines, frame.skipped)
    full_px_per_mm = 300 / 25.4
    expected_px = {"top": FRAME_TOP, "left": FRAME_LEFT, "bottom": HEIGHT - FRAME_BOTTOM, "right": WIDTH - FRAME_RIGHT}
    for side, depth_px in expected_px.items():
        assert abs(frame.depths_mm[side] - depth_px / full_px_per_mm) < 0.5, (side, frame.depths_mm[side], depth_px / full_px_per_mm)


def test_frame_is_the_first_dark_line_and_inner_bands_stay():
    """복사 테두리는 이미지 끝에서 처음 만나는 검은 선·띠다. 그 바깥의 흰 여백만 잘라 내고, 안쪽의 얼룩·굵은 띠·바닥글은 문서로 남긴다.

    (신규 세트 01번 사용자 정답. 굵은 띠의 안쪽 끝에서 자르면 띠 밑의 바닥글과 얼룩에 가린 제목을 잘라 내거나 아예 자르지 못한다)
    """
    frame, framed, px_per_mm = copy_frame_of(make_framed_copy())
    assert_cut_at_frame(frame)
    assert frame.faint_sides == [] and frame.lone_sides == []
    scale = framed.paper_mask.shape[1] / WIDTH
    # 테두리 안쪽(얼룩·굵은 띠·바닥글 자리)은 종이, 테두리 바깥 여백은 종이가 아니다
    for x, y in ((900, 350), (900, 2140), (600, 2225), (FRAME_LEFT + 15, 1200)):
        assert framed.paper_mask[int(y * scale), int(x * scale)] == 255, (x, y)
    for x, y in ((40, 1200), (900, 50), (WIDTH - 40, 1200), (900, HEIGHT - 30)):
        assert framed.paper_mask[int(y * scale), int(x * scale)] == 0, (x, y)


@pytest.mark.parametrize("top_line_start, top_line_end, top_line_y, top_is_frame", [
    (0.0, 0.45, FRAME_TOP, True),         # 위 선이 폭의 45%만 이어졌지만 왼쪽 테두리와 모서리에서 만난다 → 테두리 (신규 세트 01번 위 변)
    (0.3, 0.75, FRAME_TOP + 70, False),   # 같은 길이지만 테두리 모서리보다 6mm 아래에 따로 놓인 선 → 테두리가 아니다 (위는 이미지 끝 그대로)
    (0.0, 0.2, FRAME_TOP, False),         # 모서리에서 만나도 너무 짧다 (30% 미만)
])
def test_short_frame_line_counts_only_when_it_meets_a_corner(top_line_start, top_line_end, top_line_y, top_is_frame):
    """변 길이의 절반에 못 미치는 테두리 선은 이웃 변의 테두리와 모서리에서 이어질 때만 테두리로 본다."""
    frame, _, _ = copy_frame_of(make_framed_copy(top_line_start, top_line_end, top_line_y))
    assert ("top" in frame.lines) == top_is_frame, (frame.lines, frame.skipped)
    assert {"bottom", "left", "right"} <= set(frame.lines)


def test_aligned_text_is_not_a_frame():
    """테두리가 없는 문서: 왼쪽 맞춤 글줄의 첫 글자들과 첫 글줄은 곧게 놓여 있어도 이어진 선이 아니므로 테두리가 아니다 (여백을 자르지 않는다)."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    draw_text_lines(image, 150, range(180, 2300, 60))  # 왼쪽 끝 12.7mm, 위 끝 13mm에서 시작하는 빽빽한 글줄
    frame, framed, _ = copy_frame_of(image)
    assert frame.lines == {} and frame.skipped == {}, (frame.lines, frame.skipped)
    assert framed.paper_mask.min() == 255


@pytest.mark.parametrize("frame_bgr, paper_bgr, is_faint", [
    ((120, 120, 120), (255, 255, 255), False),   # 진한 회색 테두리 (그림자 선)
    ((205, 205, 205), (255, 255, 255), True),    # 옅은 회색 테두리 → 자르되 '옅음'으로 알린다
    ((150, 150, 235), (255, 255, 255), False),   # 붉은 테두리
    ((0, 0, 0), (190, 222, 240), False),         # 베이지색 종이·여백 + 검은 테두리
    ((60, 60, 60), (170, 170, 170), False),      # 회색 종이·여백 + 짙은 테두리
    ((255, 255, 255), (150, 150, 150), False),   # 회색 종이·여백 + 흰 테두리 (여백보다 밝은 테두리)
])
def test_frame_of_any_color_on_margin_of_any_color(frame_bgr, paper_bgr, is_faint):
    """테두리는 검지 않아도 되고 여백은 흰색이 아니어도 된다: 변마다 여백 색을 재고, 그 여백과 뚜렷이 다른 줄이 시작되는 곳에서 자른다."""
    frame, _, _ = copy_frame_of(make_framed_copy(frame_bgr=frame_bgr, paper_bgr=paper_bgr))
    assert_cut_at_frame(frame)
    assert (len(frame.faint_sides) == 4) == is_faint and len(frame.faint_sides) in (0, 4), frame.faint_sides


def test_dark_margin_ends_where_the_page_begins():
    """여백이 검정인 변(이미지 끝부터 검은 띠)은 그 띠가 끝나고 종이가 시작되는 곳이 여백의 끝이다. 선이 아니라 계단이라 테두리 자국은 없다."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    cv2.rectangle(image, (0, 0), (140, HEIGHT), (0, 0, 0), -1)   # 왼쪽 여백: 이미지 끝부터 11.9mm까지 검정
    draw_text_lines(image, 330, range(400, 2100, 75))
    frame, framed, px_per_mm = copy_frame_of(image)
    assert set(frame.lines) == {"left"}, (frame.lines, frame.skipped)
    assert abs(frame.depths_mm["left"] - 141 / (300 / 25.4)) < 0.5, frame.depths_mm
    assert frame.mark_mask.max() == 0
    assert frame.lone_sides == ["left"]  # 한 변에만 있는 테두리 → 자르되 검수로 보낸다
    scale = framed.paper_mask.shape[1] / WIDTH
    assert framed.paper_mask[600, int(70 * scale)] == 0 and framed.paper_mask[600, int(200 * scale)] == 255


def test_gradual_shade_is_not_a_frame():
    """이미지 끝에서 서서히 어두워지는 그늘(비네팅)은 어디서 끝나는지 알 수 없으므로 여백의 끝으로 쓰지 않는다."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    ramp = np.clip((np.arange(WIDTH) - 60) / 400.0, 0, 1)        # 왼쪽 5mm부터 39mm까지 서서히 어두워짐 (흰색 → 밝은 회색)
    image = (image.astype(np.float32) - (ramp * 70)[None, :, None]).astype(np.uint8)
    draw_text_lines(image, 700, range(400, 2100, 75))
    frame, framed, _ = copy_frame_of(image)
    assert "left" not in frame.lines, (frame.lines, frame.depths_mm)


def test_blurred_text_rows_never_lose_text_and_are_flagged():
    """심하게 번져 글자끼리 이어 붙은 글줄은 '긴 줄'처럼 보여 테두리로 잡힐 수 있다. 그래도 잘리는 것은 글줄 바깥의 여백뿐이고
    (테두리 안쪽은 자르지 않는다), 다른 변의 테두리와 이어지지 않는 줄이므로 검수로 보낸다 (조용히 완료로 내지 않는다)."""
    image = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    for row in range(170, 2300, 60):
        cv2.putText(image, "MMMMMHHHHHMMMMMHHHHHMMMMMHHHHHMMMMMHHHHHMMMMMHHHHHMMMMMHHHHHMMMMM", (150, row), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3, cv2.LINE_AA)
    image = cv2.GaussianBlur(image, (0, 0), 3.0)
    frame, framed, _ = copy_frame_of(image)
    assert set(frame.lines) <= set(frame.lone_sides), (frame.lines, frame.lone_sides)
    # 글자(어두운 픽셀)는 한 점도 종이 밖으로 나가지 않는다
    work_ink = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), framed.paper_mask.shape[::-1], interpolation=cv2.INTER_AREA) < 128
    assert not (work_ink & (framed.paper_mask == 0)).any()


def test_side_without_plain_margin_is_left_alone():
    """이미지 끝에 내용이 닿아 있어 고른 여백이 없는 변은 재지 않는다 (그 변은 이미지 끝 그대로)."""
    image = make_framed_copy()
    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, (40, 1200, 3), dtype=np.uint8)   # 위 이미지 끝 3.4mm가 폭의 2/3에 걸쳐 얼룩덜룩함
    image[:40, 300:1500] = cv2.GaussianBlur(noise, (0, 0), 4.0)
    frame, _, _ = copy_frame_of(image)
    assert "top" not in frame.lines and {"bottom", "left", "right"} <= set(frame.lines), (frame.lines, frame.skipped)


def test_faint_frame_is_cut_but_sent_to_review(tmp_path, monkeypatch):
    """옅은 테두리에 맞춰 자른 파일은 완료가 아니라 검수필요로 보낸다 (자른 자리를 사람이 확인)."""
    from auto_image_editor import pipeline

    monkeypatch.setattr(pipeline, "document_fills_image", lambda *arguments: (True, "시험"))
    path = tmp_path / "옅은테두리.jpg"
    cv2.imwrite(str(path), make_framed_copy(frame_bgr=(205, 205, 205)), [cv2.IMWRITE_JPEG_QUALITY, 92])
    result = process_loaded(read_image(path, 300), Settings(), NumberingReader(), path)
    assert result.status == STATUS_REVIEW
    assert any("테두리가 옅어" in reason for reason in result.reasons), result.reasons
    assert any("테두리에 맞춰 바깥 여백을 잘라냄" in note for note in result.notes), result.notes


def test_tilted_copy_keeps_text_angle_and_is_cut_at_frame(tmp_path):
    """기울어진 복사본도 테두리(비스듬한 직선)를 찾아 자르고, 글줄로 잰 기울기 보정이 자르기에서 되돌려지지 않는다."""
    image = make_copy_like_image()
    matrix = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), -1.5, 1.0)  # 시계 방향 1.5° (종이 기울기 +1.5°)
    tilted = cv2.warpAffine(image, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    path = tmp_path / "기운복사본.jpg"
    cv2.imwrite(str(path), tilted, [cv2.IMWRITE_JPEG_QUALITY, 92])
    result = process_loaded(read_image(path, 300), Settings(), NumberingReader(), path)
    note = next(n for n in result.notes if "이미지 전체를 문서로 봄" in n)
    assert "테두리에 맞춰 바깥 여백을 잘라냄" in note and "위" in note and "왼쪽" in note and "아래" in note, note
    assert abs(abs(result.paper_angle_deg) - 1.5) < 0.3, result.paper_angle_deg
    assert not any("기울기 재보정" in n for n in result.notes), result.notes
    # 바로 세운 결과의 위·왼쪽·아래 가장자리 1mm 안에서 테두리(검은 띠)가 시작한다 (바깥 흰 여백이 남지 않았다)
    output = cv2.cvtColor(result.output_bgr, cv2.COLOR_BGR2GRAY)
    edge = 12
    assert (output[:edge].min(axis=0) < 80).mean() > 0.8
    assert (output[-edge:].min(axis=0) < 80).mean() > 0.8
    assert (output[:, :edge].min(axis=1) < 80).mean() > 0.8


def test_text_angle_matches_known_tilt():
    """합성 문서의 글줄로 잰 기울기는 실제 기울기와 0.3° 안에서 맞고, 부호도 같다 (가로쓰기·세로 투영 모두 포함)."""
    from auto_image_editor.whole_image import estimate_text_angle

    for truth_angle in (2.0, -3.0):
        image, truth = generate_sample(SampleOptions(angle_deg=truth_angle, paper_color_name="white", background_color_name="black"), seed=5)
        work = make_work_image(image, 300.0, 150.0)
        lightness = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * 100 / 255
        paper = cv2.dilate((lightness > 80).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        ink = ((lightness < 60) & paper).astype(np.uint8) * 255
        angle, peak = estimate_text_angle(ink, 150.0 / 25.4)
        assert abs(angle - truth["paper_angle_deg"]) < 0.3, (angle, truth["paper_angle_deg"])
        assert peak > 1.5


def test_outline_and_margin_end_agree_on_plain_document():
    """검산: 종이 끝을 바르게 찾은 보통 문서는 '바깥 여백이 끝나는 곳'도 같은 자리라 다르다고 나오는 변이 없다.
    찾은 종이가 한 변에서 3mm 모자라면(종이를 3mm 덜 잡음) 그 변이 걸린다."""
    from dataclasses import replace

    from auto_image_editor.whole_image import outline_margin_mismatch, paper_start_depths

    image, truth = generate_sample(SampleOptions(angle_deg=1.0, paper_color_name="white", background_color_name="black"), seed=5)
    detection, work, px_per_mm = first_search_of(image)
    assert outline_margin_mismatch(detection, work, px_per_mm) == {}
    # 왼쪽 변에서 종이 마스크를 3mm 깎는다 (위치마다 종이가 시작되는 곳부터 3mm)
    narrowed = detection.paper_mask.copy()
    starts = paper_start_depths(narrowed, "left")
    for row in np.where(starts >= 0)[0]:
        narrowed[row, starts[row]:starts[row] + int(round(3.0 * px_per_mm))] = 0
    narrowed_detection = replace(detection, paper_mask=narrowed)
    mismatch = outline_margin_mismatch(narrowed_detection, work, px_per_mm)
    assert set(mismatch) == {"left"} and abs(mismatch["left"] + 3.0) < 0.7, mismatch
    # 자르기선이 덜 잡은 종이를 따라가면(3mm 잘림) 그대로 걸리고, 자르기선이 진짜 종이 끝까지 닿아 있으면 걸리지 않는다
    def box_of(mask: np.ndarray) -> list:
        """마스크를 둘러싼 사각형의 네 꼭짓점 (기울어진 사각형)"""
        return cv2.boxPoints(cv2.minAreaRect(cv2.findNonZero(mask))).tolist()
    assert set(outline_margin_mismatch(narrowed_detection, work, px_per_mm, box_of(narrowed))) == {"left"}
    assert outline_margin_mismatch(narrowed_detection, work, px_per_mm, box_of(detection.paper_mask)) == {}


def make_tilted_off_center_paper(angle_deg: float = 4.0) -> np.ndarray:
    """검은 덮개 위에 왼쪽으로 치우쳐 기울어진 베이지색 종이 한 장 (300dpi, 240×220mm 이미지에 140×200mm 종이)."""
    px_per_mm = 300.0 / 25.4
    image = np.full((int(220 * px_per_mm), int(240 * px_per_mm), 3), (12, 12, 12), np.uint8)
    box = cv2.boxPoints(((82 * px_per_mm, 110 * px_per_mm), (140 * px_per_mm, 200 * px_per_mm), angle_deg))
    cv2.fillPoly(image, [np.round(box).astype(np.int32)], (170, 205, 225))
    return image


def test_outline_check_compares_tilted_paper_at_the_same_positions():
    """검산: 기울고 한쪽으로 치우친 종이도 변을 따라 같은 위치끼리 견주므로 다르다고 나오지 않는다
    (여백 끝 직선의 이미지 전체 평균과 외곽 꼭짓점의 평균을 견주면 기울기 × 치우침만큼, 여기서는 2.7mm 다르게 나온다)."""
    from auto_image_editor.whole_image import outline_margin_mismatch

    detection, work, px_per_mm = first_search_of(make_tilted_off_center_paper())
    frame = find_margin_frame(detection, work, px_per_mm)
    assert {"top", "bottom"} <= set(frame.lines), frame.lines   # 위·아래 변에서 여백 끝을 찾아 견준 것이어야 한다
    assert outline_margin_mismatch(detection, work, px_per_mm) == {}


def test_outline_check_ignores_margin_ended_by_faint_shadow():
    """검산: 종이 바깥 3mm에서 옅은 그늘이 시작돼 여백이 거기서 끝나도, 그 그늘이 종이보다 훨씬 옅으면 종이 끝과 견주지 않는다."""
    from auto_image_editor.whole_image import outline_margin_mismatch, paper_start_depths

    image, truth = generate_sample(SampleOptions(angle_deg=0.0, paper_color_name="white", background_color_name="dark_gray"), seed=5)
    detection, work, px_per_mm = first_search_of(image)
    shaded = work.copy()
    starts = paper_start_depths(detection.paper_mask, "left")
    band = int(round(3.0 * px_per_mm))
    for row in np.where(starts >= band + 3 * int(px_per_mm))[0]:
        shaded[row, starts[row] - band:starts[row]] = (shaded[row, starts[row] - band:starts[row]].astype(np.float64) * 0.55).astype(np.uint8)
    assert "left" not in outline_margin_mismatch(detection, shaded, px_per_mm)


def test_outline_check_ignores_side_whose_image_edge_is_not_cover():
    """검산: 이미지 끝이 덮개 색이 아닌 변(스캐너의 검은 띠)은 견주지 않는다. 그 띠가 끝나는 곳은 종이 끝이 아니다."""
    from auto_image_editor.whole_image import outline_margin_mismatch

    image, truth = generate_sample(SampleOptions(angle_deg=1.0, scanner_strip="right", paper_color_name="beige", background_color_name="dark_gray"), seed=5)
    detection, work, px_per_mm = first_search_of(image)
    assert "right" not in outline_margin_mismatch(detection, work, px_per_mm)


# ---- 옅은 종이 끝 (2026-11-13: 종이와 바탕 색이 거의 같아 종이 끝이 픽셀 하나로는 보이지 않는 문서) ----
FAINT_COVER_BGR = (205, 214, 219)   # 바탕
FAINT_PAPER_BGR = (211, 221, 227)   # 바탕과 색이 거의 같은 종이 (ΔE 약 3)
FAINT_PAPER_LEFT, FAINT_PAPER_TOP = 260, 300   # 종이 왼쪽 끝 22.0mm, 위 끝 25.4mm (300dpi). 오른쪽·아래는 이미지 밖까지 이어진다


def add_scan_noise(image: np.ndarray, seed: int = 5) -> np.ndarray:
    """스캔 잡음(픽셀마다 조금씩 다른 밝기)을 더한다. 픽셀 하나로는 ΔE 3의 종이 끝이 잡음에 묻힌다."""
    noise = np.random.default_rng(seed).normal(0.0, 4.0, image.shape)
    return np.clip(image.astype(np.float64) + noise, 0, 255).astype(np.uint8)


def make_faint_paper(angle_deg: float = 0.0) -> np.ndarray:
    """바탕과 색이 거의 같은 종이: 위·왼쪽 종이 끝만 보이고 오른쪽·아래는 이미지 끝에 잘려 있다. 본문 글줄이 있다."""
    image = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    image[:] = FAINT_COVER_BGR
    image[FAINT_PAPER_TOP:, FAINT_PAPER_LEFT:] = FAINT_PAPER_BGR
    draw_text_lines(image, 520, range(700, 2000, 90))
    # CASE: 기울기를 줌 → 이미지 가운데를 중심으로 돌린다 (빈 곳은 바탕 색)
    if angle_deg:
        matrix = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), angle_deg, 1.0)
        image = cv2.warpAffine(image, matrix, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR, borderValue=FAINT_COVER_BGR)
    return add_scan_noise(image)


def faint_frame_of(image: np.ndarray, find_faint_edges: bool = True):
    """이미지를 '이미지 전체' 문서로 놓고 옅은 종이 끝까지 찾는다. 돌려주는 값: (테두리, 문서 찾기 결과, 작업 이미지, mm당 픽셀)."""
    detection, work, px_per_mm = first_search_of(image)
    whole = whole_image_detection(detection, work, px_per_mm, "시험")
    return find_margin_frame(whole, work, px_per_mm, find_faint_edges=find_faint_edges), whole, work, px_per_mm


def test_faint_paper_edge_is_found_and_sent_to_review():
    """종이와 바탕 색이 ΔE 3쯤만 달라도 변을 따라 색을 모으면 종이 끝이 보인다 → 그 변에서 자르되 검수필요(faint_sides)로 보낸다.

    2026-11-13 합성 미농지 33번: 위 24mm·오른쪽 18mm의 바탕이 남은 채 완료로 나갔다 (사용자: "이것을 다룰 방법은 없을까").
    종이 끝이 없는 변(이미지 끝에 잘린 오른쪽·아래)은 자르지 않는다. 옅은 종이 끝 찾기를 끄면(보통 문서의 검산) 아무것도 찾지 않는다.
    """
    image = make_faint_paper()
    frame, _, _, _ = faint_frame_of(image)
    assert set(frame.lines) == {"top", "left"}, (frame.lines, frame.skipped)
    assert abs(frame.depths_mm["top"] - 25.4) < 1.0 and abs(frame.depths_mm["left"] - 22.0) < 1.0, frame.depths_mm
    assert set(frame.faint_sides) == {"top", "left"} and frame.lone_sides == []
    assert faint_frame_of(image, find_faint_edges=False)[0].lines == {}


def test_tilted_faint_paper_edge_follows_the_paper_and_keeps_all_paper():
    """기울어진 종이의 옅은 종이 끝도 그 기울기대로 찾고, 바깥 여백을 뺄 때 종이는 조금도 깎지 않는다."""
    angle_deg = 1.5
    frame, whole, work, px_per_mm = faint_frame_of(make_faint_paper(angle_deg))
    assert set(frame.lines) == {"top", "left"}, (frame.lines, frame.skipped)
    # 이미지를 반시계로 돌렸으므로 위 종이 끝은 오른쪽으로 갈수록 얕아지고, 왼쪽 종이 끝은 아래로 갈수록 깊어진다
    assert abs(frame.lines["top"][1] + np.tan(np.radians(angle_deg))) < 0.005, frame.lines
    assert abs(frame.lines["left"][1] - np.tan(np.radians(angle_deg))) < 0.005, frame.lines
    framed = apply_margin_frame(whole, frame, angle_deg)
    # 실제 종이(돌린 사각형)에서 1mm 들어간 안쪽은 모두 종이로 남아 있다
    scale = work.shape[0] / HEIGHT
    matrix = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), angle_deg, 1.0)
    inset = 12
    paper = np.array([[FAINT_PAPER_LEFT + inset, FAINT_PAPER_TOP + inset], [3 * WIDTH, FAINT_PAPER_TOP + inset],
                      [3 * WIDTH, 3 * HEIGHT], [FAINT_PAPER_LEFT + inset, 3 * HEIGHT]], dtype=np.float64)
    rotated = (np.hstack([paper, np.ones((4, 1))]) @ matrix.T) * scale
    true_paper = np.zeros(work.shape[:2], np.uint8)
    cv2.fillPoly(true_paper, [np.round(rotated).astype(np.int32).reshape(-1, 1, 2)], 255)
    assert not ((true_paper > 0) & (framed.paper_mask == 0)).any()
    # 바탕은 대부분 빠졌다 (위·왼쪽 바탕의 가운데 자리)
    assert framed.paper_mask[int(10 * px_per_mm), work.shape[1] // 2] == 0 and framed.paper_mask[work.shape[0] // 2, int(8 * px_per_mm)] == 0


def make_paper_only_image() -> np.ndarray:
    """종이만 있는 이미지: 빽빽한 본문(낱말 상자), 종이 끝 7mm 안쪽의 폭 4.2mm 옅은 색 띠(두 줄 장식 테두리를 본뜸), 접힌 자국."""
    image = np.empty((HEIGHT, WIDTH, 3), np.uint8)
    image[:] = FAINT_PAPER_BGR
    faint_bgr = tuple(int(value) - 8 for value in FAINT_PAPER_BGR)  # 종이보다 조금 어두운 옅은 색 (ΔE 약 3)
    for start_px, end_px in ((84, 134),):
        ring = np.zeros((HEIGHT, WIDTH), bool)
        ring[start_px:HEIGHT - start_px, start_px:WIDTH - start_px] = True
        ring[end_px:HEIGHT - end_px, end_px:WIDTH - end_px] = False
        image[ring] = faint_bgr
    cv2.line(image, (0, 200), (WIDTH, 215), faint_bgr, 4)  # 위쪽을 가로지르는 접힌 자국
    # 빽빽한 본문: 낱말 상자가 줄의 4분의 3을 채우고, 줄 높이 28px에 줄 간격 50px
    rng = np.random.default_rng(3)
    for row in range(420, 2000, 50):
        x = 260
        while x < 1540:
            word = int(rng.integers(90, 200))
            cv2.rectangle(image, (x, row), (x + word, row + 28), (30, 30, 30), -1)
            x += word + 30
    return add_scan_noise(image)


def test_text_block_and_faint_bands_inside_paper_are_not_paper_edges(monkeypatch):
    """종이만 있는 이미지에서는 옅은 종이 끝을 찾지 않는다: 글줄 덩어리가 시작되는 곳, 옅은 색 띠, 접힌 자국은 종이 끝이 아니다.

    2026-11-13 실제 1차 01번 결과: 종이 끝 6.6mm 안쪽의 옅은 두 줄 장식 테두리(폭 4mm)가 색 계단으로 잡혔다 (그 바깥은 다시 종이 색이다).
    글줄 덩어리의 경계는 잉크를 빼지 않고 색을 모으면 계단으로 보인다 (잡히면 본문 바깥의 빈 종이를 깎는다).
    지키는 장치 셋(잉크 빼기, 이미지 끝부터 바탕이 이어지는지, 안쪽으로 종이가 이어지는지)을 하나씩 끄면 가짜 종이 끝이 잡히는 것도 확인한다.
    """
    from auto_image_editor import whole_image
    image = make_paper_only_image()
    assert faint_frame_of(image)[0].lines == {}
    # (1) 잉크를 빼지 않으면 본문이 시작되는 곳이 계단으로 잡힌다
    profile_function = whole_image.segment_color_profile
    monkeypatch.setattr(whole_image, "segment_color_profile", lambda lab, ink: profile_function(lab, np.zeros_like(ink)))
    assert faint_frame_of(image)[0].lines != {}
    monkeypatch.setattr(whole_image, "segment_color_profile", profile_function)
    # (2) 바깥을 바로 바깥 띠로만 보면(이미지 끝부터 전체를 보지 않으면) 옅은 색 띠가 끝나는 곳이 계단으로 잡힌다
    band_function = whole_image.band_color
    level_px = whole_image.FAINT_EDGE_LEVEL_MM * 150 / 25.4

    def without_whole_outside(profile, start, end, use_median=False):
        """이미지 끝부터 재는 호출(start 0, 중앙값)을 바로 바깥 띠 길이로 줄인다."""
        return band_function(profile, int(end - level_px) if start == 0 and use_median else start, end, use_median)

    monkeypatch.setattr(whole_image, "band_color", without_whole_outside)
    assert faint_frame_of(image)[0].lines != {}
    monkeypatch.setattr(whole_image, "band_color", band_function)
    # (3) 안쪽을 더 깊이 보지 않으면 옅은 색 띠가 시작되는 곳이 계단으로 잡힌다
    monkeypatch.setattr(whole_image, "FAINT_EDGE_DEEP_LEVEL_FACTOR", 1.0)
    assert faint_frame_of(image)[0].lines != {}
