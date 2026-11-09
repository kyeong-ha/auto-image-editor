"""종이 끝을 넘어 튀어나온 부착물(포스트잇 등) 찾기 테스트 (요구사항 R1-4, 2026-11-08 실제 스캔 시험)."""

import cv2
import numpy as np

from auto_image_editor.attachments import attachment_like_color, find_protruding_attachments
from auto_image_editor.content_detector import detect_content_points
from auto_image_editor.first_search_model import to_lab

PX_PER_MM = 150 / 25.4


def lab_of(rgb: tuple) -> np.ndarray:
    """RGB 색 하나의 Lab 값 (L 0~100)."""
    return to_lab(np.array([[rgb[::-1]]], dtype=np.uint8))[0, 0]


def is_attachment_color(rgb: tuple, paper_rgb: tuple) -> bool:
    """rgb 색이 paper_rgb 종이 위에서 부착물 색으로 보이는지."""
    return bool(attachment_like_color(lab_of(rgb)[None, None, :], lab_of(paper_rgb))[0, 0])


def test_post_it_colors_are_attachment_like_on_neutral_paper():
    """흰·회색 종이 위의 노랑·분홍·연두·파랑·주황 포스트잇은 부착물 색이다."""
    for post_it in [(250, 236, 110), (250, 170, 200), (170, 235, 160), (150, 200, 245), (250, 190, 120)]:
        assert is_attachment_color(post_it, (240, 240, 236)), post_it


def test_shadow_of_paper_is_not_attachment_like():
    """그림자(종이가 어두워진 것)는 흰 종이·누런 종이·주황 종이 모두 부착물 색이 아니다."""
    for paper in [(240, 240, 236), (226, 214, 186), (238, 170, 96)]:
        shadow = tuple(int(value * 0.6) for value in paper)
        assert not is_attachment_color(shadow, paper), paper


def test_pink_post_it_on_yellowish_newsprint_is_attachment_like():
    """누런 신문지(색 종이) 위 분홍 포스트잇은 채도가 비슷해도 색상이 달라 부착물 색이다."""
    assert is_attachment_color((246, 160, 200), (232, 206, 142))
    # 같은 신문지 색에서 조금 더 누런 얼룩은 색상이 같아 부착물이 아니다
    assert not is_attachment_color((222, 190, 120), (232, 206, 142))


def scene_with_rectangle(rect_box: tuple, rect_rgb: tuple, ink_box: tuple | None = None) -> tuple:
    """회색 덮개 위 흰 종이와 색 사각형(부착물 후보)이 있는 작업 이미지(BGR)와 종이 마스크를 만든다."""
    image = np.full((600, 500, 3), (160, 160, 158), dtype=np.uint8)
    paper_mask = np.zeros((600, 500), dtype=np.uint8)
    paper_mask[60:540, 60:440] = 255
    image[paper_mask > 0] = (236, 240, 240)
    x0, y0, x1, y1 = rect_box
    image[y0:y1, x0:x1] = rect_rgb[::-1]
    # CASE: 사각형 위에 손글씨(어두운 획)를 넣음
    if ink_box is not None:
        ix0, iy0, ix1, iy1 = ink_box
        image[iy0:iy1, ix0:ix1] = (40, 40, 40)
    return image, paper_mask


def find_in_scene(image: np.ndarray, paper_mask: np.ndarray) -> tuple:
    """장면에서 튀어나온 부착물을 찾는다 (종이 색은 흰색, 덮개 색은 회색)."""
    lab = to_lab(image)
    return find_protruding_attachments(lab, paper_mask, lab_of((240, 240, 236)), lab_of((158, 160, 160)), PX_PER_MM)


def test_post_it_sticking_out_of_paper_is_found():
    """종이 왼쪽 끝을 넘어 튀어나온 노란 포스트잇(20×35mm)은 부착물로 찾는다."""
    image, paper_mask = scene_with_rectangle((20, 200, 140, 320), (250, 236, 110))
    mask, count = find_in_scene(image, paper_mask)
    assert count == 1
    assert mask[260, 30] > 0 and mask[260, 120] > 0


def test_post_it_inside_paper_is_kept():
    """종이 안에만 붙은 포스트잇은 문서 위의 것이라 부착물로 빼지 않는다."""
    image, paper_mask = scene_with_rectangle((150, 200, 270, 320), (250, 236, 110))
    _, count = find_in_scene(image, paper_mask)
    assert count == 0


def test_thin_red_lines_are_not_attachments():
    """종이 끝을 넘는 붉은 괘선(가는 선)은 직사각형으로 칠해지지 않아 부착물이 아니다."""
    image, paper_mask = scene_with_rectangle((0, 0, 1, 1), (160, 160, 158))
    for x in range(30, 300, 30):
        image[100:500, x:x + 2] = (84, 92, 222)
    _, count = find_in_scene(image, paper_mask)
    assert count == 0


def test_handwriting_on_protruding_post_it_is_not_content():
    """종이 밖으로 튀어나온 포스트잇 위 손글씨는 부착물 영역을 주면 글자로 보지 않아, 자르기가 종이 밖으로 넓어지지 않는다."""
    image, paper_mask = scene_with_rectangle((20, 200, 140, 320), (250, 236, 110), ink_box=(40, 240, 52, 290))
    image[300:330, 200:300] = (40, 40, 40)  # 종이 가운데 글자
    mask, _ = find_in_scene(image, paper_mask)
    component = cv2.bitwise_or(paper_mask, (np.abs(image.astype(int) - (158, 160, 160)).sum(axis=2) > 30).astype(np.uint8) * 255)
    band = np.zeros_like(paper_mask)
    band[60:540, 42:60] = 255
    band = cv2.bitwise_and(band, component)
    lab = to_lab(image)
    paper_lab = lab_of((240, 240, 236))
    with_mask = detect_content_points(image, paper_mask, {"left": band}, 0.0, PX_PER_MM, component, paper_lab, lab, None, mask)
    assert with_mask[:, 0].min() > 100


def test_post_it_is_split_at_estimated_paper_edge():
    """자를 때 포스트잇은 종이 끝 바깥 부분만 종이에서 빼고, 안쪽 부분은 가려진 종이로 채운다 (2026-11-08).
    종이 위 부분까지 빼면 그 자리를 덮개로 보고 종이를 잘라 냈다. 찾은 종이 모양이 포스트잇 바깥 끝까지 넓어진 경우에도,
    포스트잇 위아래 줄의 종이 끝으로 어림해 튀어나온 부분만 뺀다."""
    from auto_image_editor.attachments import split_attachment_by_paper_edge

    attachment = np.zeros((600, 500), dtype=np.uint8)
    attachment[200:320, 20:140] = 255  # 왼쪽 종이 끝(x=60)을 넘어 튀어나온 포스트잇
    paper = np.zeros((600, 500), dtype=np.uint8)
    paper[60:540, 60:440] = 255
    paper[200:320, 60:140] = 0  # 포스트잇 색이 종이에서 빠진 자리
    outside, inside = split_attachment_by_paper_edge(attachment, paper, 0.0, PX_PER_MM)
    assert outside[260, 30] > 0 and outside[260, 55] > 0
    assert outside[260, 65] == 0 and outside[260, 130] == 0
    assert inside[260, 65] > 0 and inside[260, 130] > 0 and inside[260, 30] == 0
    # 찾은 종이 모양이 포스트잇 바깥 끝까지 넓어짐 (포스트잇 줄에서만 종이가 x=20부터)
    paper[200:320, 20:140] = 255
    outside, _ = split_attachment_by_paper_edge(attachment, paper, 0.0, PX_PER_MM)
    assert outside[260, 30] > 0 and outside[260, 65] == 0
    # 종이 안에만 있는 부착물 → 뺄 곳이 없고 모두 종이
    on_paper = np.zeros_like(attachment)
    on_paper[200:320, 150:270] = 255
    outside, inside = split_attachment_by_paper_edge(on_paper, paper, 0.0, PX_PER_MM)
    assert outside is None and inside[260, 200] > 0
