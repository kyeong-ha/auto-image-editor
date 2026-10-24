"""넘버링 문자열 처리 테스트."""

import pytest

from auto_image_editor.numbering_reader import normalize_text
from auto_image_editor.settings import NUMBERING_PATTERN


@pytest.mark.parametrize("text", ["001", "002-1", "0001", "0003-1", "12345", "12345-9"])
def test_valid_numbering(text):
    """요구사항의 넘버링 형식은 모두 통과해야 한다."""
    assert NUMBERING_PATTERN.match(text)


@pytest.mark.parametrize("text", ["01", "123456", "002-12", "A001", "002-", "1-1"])
def test_invalid_numbering(text):
    """형식이 다르면 넘버링이 아니다 (하이픈 뒤 두 자리 없음)."""
    assert not NUMBERING_PATTERN.match(text)


def test_normalize_common_ocr_mistakes():
    """OCR이 자주 헷갈리는 글자와 공백을 바로잡는다."""
    assert normalize_text("OO1 2") == "0012"
    assert normalize_text("0003–1") == "0003-1"
    assert normalize_text("l23.") == "123"
