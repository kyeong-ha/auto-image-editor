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


def test_choose_dpi_keeps_valid_metadata():
    """파일에 믿을 만한 DPI가 있으면 그대로 쓴다 (어림 아님)."""
    from auto_image_editor.image_io import choose_dpi
    assert choose_dpi((300, 300), 300.0, (1000, 800), 1500, 297.0) == (300.0, False)
    assert choose_dpi((200, 200), 300.0, (1000, 800), 1500, 297.0) == (200.0, False)


def test_choose_dpi_estimates_small_image_without_metadata():
    """DPI 정보가 없는 작은 이미지는 긴 변을 297mm로 가정해 어림한다 (970픽셀 → 약 83dpi, 512픽셀 → 약 44dpi)."""
    from auto_image_editor.image_io import choose_dpi
    dpi, estimated = choose_dpi(None, 300.0, (970, 686), 1500, 297.0)
    assert estimated and abs(dpi - 83.0) < 1.0
    dpi, estimated = choose_dpi((72, 72), 300.0, (382, 512), 1500, 297.0)  # 72dpi 기본값도 정보 없음으로 본다
    assert estimated and abs(dpi - 43.8) < 1.0


def test_choose_dpi_defaults_for_large_or_disabled():
    """큰 이미지(긴 변 1,500픽셀 이상)나 어림을 끈 경우(0)는 기본값을 쓴다."""
    from auto_image_editor.image_io import choose_dpi
    assert choose_dpi(None, 300.0, (1792, 2400), 1500, 297.0) == (300.0, False)
    assert choose_dpi(None, 300.0, (970, 686), 0, 297.0) == (300.0, False)
    assert choose_dpi(None, 300.0) == (300.0, False)


def test_estimated_dpi_is_noted_in_result(tmp_path):
    """해상도를 어림한 이미지는 결과 '참고'에 가정한 길이와 어림한 dpi를 남긴다 (사용자가 mm 기준이 어떻게 적용됐는지 알 수 있게)."""
    from auto_image_editor.image_io import read_image
    from auto_image_editor.numbering_reader import NumberingReader
    from auto_image_editor.pipeline import process_loaded
    from auto_image_editor.settings import Settings
    from tools.make_synthetic import SampleOptions, generate_sample, save_sample

    image, truth = generate_sample(SampleOptions(), seed=7)
    path = tmp_path / "보통.jpg"
    save_sample(image, truth, path, 92)
    loaded = read_image(path, 300)
    loaded.dpi_estimated = True  # 합성 이미지는 크기 때문에 어림하지 않으므로 표시만 켜서 참고 문장을 확인한다
    result = process_loaded(loaded, Settings(), NumberingReader(), path)
    assert any("DPI 정보가 없는 작은 이미지라 긴 변을 297mm로 가정해 300dpi로 처리" == note for note in result.notes), result.notes
