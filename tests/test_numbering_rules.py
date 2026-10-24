"""넘버링을 본문 숫자와 구별하는 규칙 테스트 (OCR 없이 가짜 결과로)."""

import numpy as np

from auto_image_editor.numbering_reader import OcrItem, SEARCH_REGIONS, corner_zone, find_numbering, is_isolated

PX_PER_MM = 10.0


def box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """사각형 상자의 네 꼭짓점."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def test_isolated_when_no_neighbors():
    """주변에 글자가 없으면 외따로 찍힌 것이다."""
    stamp = OcrItem(box(100, 100, 160, 120), "0012", 0.99)
    far_text = OcrItem(box(100, 300, 400, 320), "lorem ipsum", 0.99)
    assert is_isolated(stamp, [stamp, far_text])


def test_not_isolated_with_line_above():
    """바로 윗줄에 글자가 있으면 문단 안의 숫자일 수 있다."""
    number = OcrItem(box(100, 100, 160, 120), "2019", 0.99)
    line_above = OcrItem(box(80, 82, 300, 96), "dolor sit amet", 0.99)
    assert not is_isolated(number, [number, line_above])


def test_not_isolated_with_word_beside():
    """같은 줄 바로 옆에 글자가 있으면 본문 일부일 수 있다."""
    number = OcrItem(box(100, 100, 160, 120), "345", 0.99)
    word = OcrItem(box(170, 100, 240, 120), "amet", 0.99)
    assert not is_isolated(number, [number, word])


def test_corner_zone_bottom_right():
    """우측 하단 구역은 오른쪽 끝 50mm, 아래 끝 35mm 이내다."""
    x0, y0, x1, y1 = corner_zone((0, 0, 2100, 2970), (1, 1), PX_PER_MM, 50, 35)
    assert x0 == 2100 - 500 and y0 == 2970 - 350
    assert x1 == float("inf") and y1 == float("inf")


def test_corner_zone_none_is_empty():
    """믿을 구역이 없는 영역(하단 가운데 등)은 어떤 점도 구역 안에 들지 않는다."""
    x0, y0, x1, y1 = corner_zone((0, 0, 2100, 2970), None, PX_PER_MM, 50, 35)
    assert x0 > x1 and y0 > y1


class FakeReader:
    """정해진 영역에서만 글자를 돌려주는 가짜 OCR."""

    def __init__(self, items_by_call: dict) -> None:
        self.items_by_call = items_by_call
        self.calls = 0

    def read_items(self, image):
        """호출 순서에 따라 정해 둔 결과를 돌려준다."""
        items = self.items_by_call.get(self.calls, [])
        self.calls += 1
        return items


def run_find(items_by_call: dict):
    """가짜 OCR로 넘버링 찾기를 실행한다 (영역 좌표 = 문서 좌표, 1px = 0.1mm)."""
    def extract_region(x0, y0, x1, y1):
        width, height = int(x1 - x0), int(y1 - y0)
        image = np.full((max(height, 20), max(width, 20), 3), 255, dtype=np.uint8)
        return image, lambda points: np.asarray(points) + [x0, y0]

    return find_numbering(FakeReader(items_by_call), extract_region, (0, 0, 2100, 2970), PX_PER_MM, 0.8)


def region_call(region_name: str) -> int:
    """해당 영역의 첫 번째(원본 이미지) OCR 호출 순번."""
    names = [region[0] for region in SEARCH_REGIONS]
    return names.index(region_name) * 3


def test_stamp_in_bottom_right_corner_is_trusted():
    """우측 하단 모서리 구역에 외따로 찍힌 번호는 믿는다."""
    # 우측 하단 영역 이미지는 문서 좌표 (x≥1155-120, y≥2316-120)에서 시작하므로 그만큼 빼서 준다
    region_x0 = 0.55 * 2100 - 120
    region_y0 = 0.78 * 2970 - 120
    stamp = OcrItem(box(1900 - region_x0, 2850 - region_y0, 2000 - region_x0, 2890 - region_y0), "0012", 0.99)
    result = run_find({region_call("우측 하단"): [stamp]})
    assert result is not None and result.text == "0012"
    assert result.trustworthy


def test_number_at_bottom_center_is_not_trusted():
    """하단 가운데(쪽번호 자리)에서만 찾은 숫자는 믿지 않는다."""
    region_x0 = 0.25 * 2100 - 120
    region_y0 = 0.78 * 2970 - 120
    page_number = OcrItem(box(1000 - region_x0, 2900 - region_y0, 1080 - region_x0, 2930 - region_y0), "2019", 0.99)
    result = run_find({region_call("하단 가운데"): [page_number]})
    assert result is not None and result.text == "2019"
    assert not result.trustworthy
