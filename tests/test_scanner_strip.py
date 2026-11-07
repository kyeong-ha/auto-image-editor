"""이미지 끝의 스캐너 띠(유리 바깥이 찍힌 검은 띠) 찾기 테스트."""

import numpy as np

from auto_image_editor.first_search_model import find_scanner_strips, hide_scanner_strips

PX_PER_MM = 150 / 25.4


def make_scan(cover_value: int, paper_box: tuple, size: tuple = (900, 700)) -> np.ndarray:
    """회색조 덮개 위에 흰 종이(paper_box = x0, y0, x1, y1)가 놓인 작업 이미지 (BGR)."""
    height, width = size
    image = np.full((height, width, 3), cover_value, dtype=np.uint8)
    x0, y0, x1, y1 = paper_box
    image[y0:y1, x0:x1] = 240
    return image


def test_dark_strip_on_gray_cover_is_found_and_hidden():
    """회색 덮개 + 오른쪽 끝 검은 띠 → 띠를 찾고 덮개 색으로 덮는다."""
    image = make_scan(150, (100, 100, 500, 800))
    image[:, -30:] = 20
    strips = find_scanner_strips(image, PX_PER_MM)
    assert set(strips) == {"right"}
    width, cover = strips["right"]
    assert 30 <= width <= 34 and abs(cover[0] - 150) <= 2
    cleaned = hide_scanner_strips(image, PX_PER_MM)
    assert abs(int(cleaned[:, -5:].mean()) - 150) <= 2
    assert (cleaned[100:800, 100:500] == 240).all()


def test_black_cover_is_not_a_strip():
    """덮개 자체가 검정이면 이미지 끝이 모두 어두워도 띠가 아니다."""
    image = make_scan(20, (100, 100, 500, 800))
    assert find_scanner_strips(image, PX_PER_MM) == {}


def test_black_cover_with_paper_near_edge_is_not_a_strip():
    """검정 덮개 위 종이가 위쪽 끝에 가까워도(4mm) 덮개를 띠로 오인해 종이 색으로 덮지 않는다."""
    image = make_scan(20, (40, 24, 660, 880))
    assert find_scanner_strips(image, PX_PER_MM) == {}
    assert hide_scanner_strips(image, PX_PER_MM) is image


def test_paper_cut_at_edge_is_not_a_strip():
    """종이가 이미지 끝에 걸려 잘린 변은 끝 줄이 고르지 않아 띠가 아니다 (어두운 종이라도)."""
    image = make_scan(150, (100, 0, 500, 800))
    image[0:800, 100:500] = 30
    image[10:800:20, 100:500] = 200  # 흰 글줄 (맨 끝 줄은 어두운 종이)
    assert "top" not in find_scanner_strips(image, PX_PER_MM)
