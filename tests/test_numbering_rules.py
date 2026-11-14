"""넘버링을 본문 숫자와 구별하는 규칙 테스트 (OCR 없이 가짜 결과로)."""

import cv2
import numpy as np

from auto_image_editor.numbering_reader import SEARCH_CONTEXT_MM, OcrItem, bottom_right_area, find_numbering, is_isolated

PX_PER_MM = 10.0
PORTRAIT = (0, 0, 2100, 2970)  # A4 세로 (1px = 0.1mm)
LANDSCAPE = (0, 0, 2970, 2100)  # A4 가로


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


def test_bottom_right_area_is_ratio_of_document():
    """우측 하단 영역은 문서 폭·높이에 대한 비율로 정해져 세로·가로 문서에 같은 비율로 적용된다."""
    assert bottom_right_area(PORTRAIT, 0.25, 0.15) == (2100 - 525, 2970 - 445.5, 2100, 2970)
    assert bottom_right_area(LANDSCAPE, 0.25, 0.15) == (2970 - 742.5, 2100 - 315, 2970, 2100)


class FakeReader:
    """호출 순서에 따라 정해 둔 글자를 돌려주는 가짜 OCR."""

    def __init__(self, items_by_call: dict) -> None:
        self.items_by_call = items_by_call
        self.calls = 0

    def read_items(self, image):
        """호출 순서에 따라 정해 둔 결과를 돌려준다."""
        items = self.items_by_call.get(self.calls, [])
        self.calls += 1
        return items


def region_origin(paper_box: tuple) -> tuple:
    """읽는 영역 이미지의 왼쪽 위가 문서 좌표로 어디인지 (찾는 영역에서 주변 글자 확인 폭만큼 더 넓게 읽는다)."""
    search_x0, search_y0, _, _ = bottom_right_area(paper_box, 0.40, 0.25)
    context = SEARCH_CONTEXT_MM * PX_PER_MM
    return search_x0 - context, search_y0 - context


def run_find(paper_box: tuple, document_items: list) -> tuple:
    """가짜 OCR로 넘버링 찾기를 실행한다. document_items는 문서 좌표의 글자 (원본 이미지 OCR에서만 나온다).

    돌려주는 값: (찾기 결과, OCR 호출 수)
    """
    origin_x, origin_y = region_origin(paper_box)
    items = [OcrItem(item.box - [origin_x, origin_y], item.text, item.score) for item in document_items]
    reader = FakeReader({0: items})

    def extract_region(x0, y0, x1, y1):
        width, height = int(x1 - x0), int(y1 - y0)
        image = np.full((max(height, 20), max(width, 20), 3), 255, dtype=np.uint8)
        return image, lambda points: np.asarray(points) + [x0, y0]

    result = find_numbering(reader, extract_region, paper_box, PX_PER_MM, 0.8, (0.40, 0.25), (0.25, 0.15))
    return result, reader.calls


def test_stamp_in_bottom_right_corner_is_trusted():
    """우측 하단 모서리 구역에 외따로 찍힌 번호는 믿고, 첫 이미지에서 바로 끝낸다."""
    stamp = OcrItem(box(1900, 2850, 2000, 2890), "0012", 0.99)
    result, calls = run_find(PORTRAIT, [stamp])
    assert result is not None and result.text == "0012"
    assert result.trustworthy
    assert calls == 1


def test_stamp_on_landscape_document_is_trusted():
    """가로 문서에서도 우측 하단 모서리 구역의 번호를 믿는다."""
    stamp = OcrItem(box(2780, 1990, 2880, 2030), "0345", 0.99)
    result, _ = run_find(LANDSCAPE, [stamp])
    assert result is not None and result.text == "0345"
    assert result.trustworthy


def test_number_outside_corner_zone_is_not_trusted():
    """찾는 영역 안이지만 모서리 구역(오른쪽 25%·아래 15%) 밖에 있는 숫자는 믿지 않는다."""
    number = OcrItem(box(1300, 2300, 1400, 2340), "2019", 0.99)
    result, _ = run_find(PORTRAIT, [number])
    assert result is not None and result.text == "2019"
    assert not result.in_corner_zone
    assert not result.trustworthy


def test_nothing_in_bottom_right_means_not_found():
    """우측 하단에 넘버링이 없으면 다른 곳은 찾지 않고 '못 찾음'이다 (보정 이미지 3장만 읽는다)."""
    result, calls = run_find(PORTRAIT, [])
    assert result is None
    assert calls == 3


def test_isolated_below_vertical_text_column():
    """세로쓰기 문서: 본문 글 기둥(넘버링보다 훨씬 높은 덩어리) 바로 아래 여백에 찍힌 넘버링은 외따로 찍힌 것이다.

    2026-11-10 실제 스캔 추가 세트 01번: 글 기둥이 넘버링 2.5mm 위에서 끝나 '윗줄에 겹친 글자'로 봤다.
    """
    stamp = OcrItem(box(100, 100, 160, 120), "5192", 0.99)
    column = OcrItem(box(110, 0, 126, 92), "一二三四五", 0.6)
    assert is_isolated(stamp, [stamp, column])


def test_not_isolated_with_tall_but_not_column_line_above():
    """윗줄 글자가 넘버링의 3배 높이 안이면 여전히 문단 안의 숫자로 본다 (큰 제목 바로 아래 숫자)."""
    number = OcrItem(box(100, 100, 160, 120), "2019", 0.99)
    title_above = OcrItem(box(80, 40, 300, 95), "dolor sit amet", 0.99)
    assert not is_isolated(number, [number, title_above])


def draw_stamp(digits: str, smudge_at: int | None = None, faint: bool = False) -> np.ndarray:
    """간격이 일정한 도장 숫자를 그린다. smudge_at 자리의 글자는 숫자 대신 흩어진 잉크 조각(뭉개진 자국)으로 그린다."""
    cell_width, height = 44, 64
    image = np.full((height, cell_width * len(digits), 3), 235, np.uint8)
    rng = np.random.default_rng(4)
    for index, digit in enumerate(digits):
        x0 = index * cell_width
        # CASE: 뭉개진 자국 → 작은 조각 여럿
        if index == smudge_at:
            for _ in range(14):
                x, y = int(rng.integers(x0 + 6, x0 + cell_width - 10)), int(rng.integers(8, height - 12))
                cv2.rectangle(image, (x, y), (x + int(rng.integers(2, 5)), y + int(rng.integers(2, 6))), (40, 40, 40), -1)
            continue
        cv2.putText(image, digit, (x0 + 6, height - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (40, 40, 40), 4, cv2.LINE_AA)
    # CASE: 연한 도장 → 모든 글자가 군데군데 끊긴다
    if faint:
        image[rng.random(image.shape[:2]) < 0.45] = 235
    return image


def test_smudge_read_as_digit_is_detected():
    """또렷한 도장에서 한 글자 칸만 잉크가 흩어져 있으면 뭉개진 자국을 숫자로 읽은 것일 수 있다 (네 자리 넘버링 앞의 자국이 '1'로 읽혀 다섯 자리가 되는 경우. 숫자는 지어낸 값)."""
    from auto_image_editor.numbering_reader import has_smudged_character

    def whole_box(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        return np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float64)

    smudged = draw_stamp("13579", smudge_at=0)
    assert has_smudged_character(smudged, whole_box(smudged), "13579")
    clear = draw_stamp("13579")
    assert not has_smudged_character(clear, whole_box(clear), "13579")
    faint = draw_stamp("13579", faint=True)        # 모든 글자가 끊긴 연한 도장은 이 판정에 걸리지 않는다 (확신도로 따로 본다)
    assert not has_smudged_character(faint, whole_box(faint), "13579")
    assert not has_smudged_character(smudged, whole_box(smudged), "1472-1")   # 줄표가 있으면 보지 않는다
