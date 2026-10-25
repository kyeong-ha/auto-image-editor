"""이미지 읽기 오류 안내 테스트: 사용자에게 보이는 사유가 알기 쉬운 문장인지 확인한다."""

import pytest

from auto_image_editor.image_io import read_image


def test_empty_file_has_plain_message(tmp_path):
    """0바이트 파일은 OpenCV 영어 오류 대신 '파일이 비어 있습니다'로 알린다."""
    path = tmp_path / "빈파일.jpg"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="파일이 비어 있습니다"):
        read_image(path, 300)


def test_not_an_image_has_plain_message(tmp_path):
    """이미지가 아닌 파일은 '이미지를 열 수 없습니다'로 알린다."""
    path = tmp_path / "글파일.jpg"
    path.write_text("이미지가 아닌 글", encoding="utf-8")
    with pytest.raises(ValueError, match="이미지를 열 수 없습니다"):
        read_image(path, 300)


def test_review_image_of_tiny_file_is_readable():
    """아주 작은 이미지의 확인용 이미지도 사유 글이 잘리지 않을 만큼 넓고, 그림은 키워서 보여 준다."""
    import numpy as np

    from auto_image_editor.review_image import MIN_HEADER_WIDTH, MIN_PREVIEW_SIZE, make_review_image

    review = make_review_image(np.full((20, 20, 3), 230, np.uint8), {}, "[오류] 아주작은이미지.jpg", ["· 처리 중 오류"], 1600)
    assert review.shape[1] >= MIN_HEADER_WIDTH
    assert review.shape[0] > MIN_PREVIEW_SIZE
