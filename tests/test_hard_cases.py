"""어려운 상황의 합성 스캔으로 전체 처리 흐름을 검사한다 (tools.make_synthetic --hard 세트에서 고른 상황들).

이미지는 실행할 때 만들고 저장소에 올리지 않는다.
가장 중요한 조건: 완료로 분류했다면 넘버링·기울기·글자·넘버링 1mm 여백이 모두 맞아야 한다 (틀린 결과를 완료로 내보내지 않음).
"""

import pytest

from auto_image_editor.geometry import transform_points
from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.pipeline import process_loaded
from auto_image_editor.settings import STATUS_DONE, STATUS_REVIEW, Settings
from tools.make_synthetic import SampleOptions, generate_sample, save_sample

# 완료로 분류되어야 하는 어려운 상황
DONE_CASES = {
    "검은띠_200dpi": SampleOptions(angle_deg=6.0, scan_dpi=200, scanner_strip="right", paper_color_name="beige", background_color_name="dark_gray"),
    "검은띠_색비슷": SampleOptions(angle_deg=-2.0, scanner_strip="left", paper_color_name="gray", background_color_name="light_gray", low_contrast=True),
    "조명_색틀어짐_먼지": SampleOptions(angle_deg=-4.0, lighting=0.25, color_cast=True, lid_dust=True, paper_color_name="white", background_color_name="mid_gray"),
    "두변그림자": SampleOptions(angle_deg=3.0, shadow_side="bottom", shadow_side2="right", paper_color_name="white", background_color_name="white"),
    "가로줄_손글씨": SampleOptions(angle_deg=1.5, ruled_lines=True, handwriting=True, paper_color_name="white", background_color_name="dark_gray"),
    "사진_헷갈리는숫자": SampleOptions(angle_deg=-7.0, photo_block=True, distractor_number=True, paper_color_name="orange", background_color_name="black"),
    "400dpi_흐림_압축": SampleOptions(angle_deg=12.0, scan_dpi=400, extra_blur=1.5, paper_color_name="brown", background_color_name="white"),
    "해상도정보없음_휜변": SampleOptions(angle_deg=-1.0, dpi_metadata="missing", wavy_edges=True, paper_color_name="white", background_color_name="blue_gray"),
}
# 완료든 검수필요든 괜찮지만, 완료라면 결과가 맞아야 하는 상황 (모서리·테이프·도장 상태에 따라 갈림)
EITHER_CASES = {
    "접힌모서리": SampleOptions(angle_deg=2.0, dog_ear=True, paper_color_name="white", background_color_name="mid_gray"),
    "테이프": SampleOptions(angle_deg=-3.0, tape=True, paper_color_name="beige", background_color_name="dark_gray"),
    "작은도장_기울어짐_번짐": SampleOptions(angle_deg=4.0, stamp_scale="small", stamp_extra_tilt=5.0, stamp_smudge=True, paper_color_name="white", background_color_name="mid_gray"),
}


@pytest.fixture(scope="module")
def reader():
    """OCR 엔진은 한 번만 준비한다."""
    return NumberingReader()


def process_case(name: str, options: SampleOptions, seed: int, tmp_path, reader) -> tuple:
    """합성 이미지를 만들어 저장하고 처리한다. 돌려주는 값: (처리 결과, 정답, 프로그램이 쓴 DPI)"""
    image, truth = generate_sample(options, seed=seed)
    path = tmp_path / f"{name}.jpg"
    save_sample(image, truth, path, 90)
    loaded = read_image(path, 300)
    return process_loaded(loaded, Settings(), reader, path), truth, loaded.dpi


def assert_result_correct(result, truth, dpi: float) -> None:
    """완료 결과가 맞는지: 기울기 1° 이내, 넘버링 정확, 글자 잘림 없음, 넘버링 상하좌우 1mm."""
    assert abs(result.paper_angle_deg - truth["paper_angle_deg"]) <= 1.0
    assert result.numbering == truth["numbering"]["text"]
    width, height = result.geometry["output_size"]
    matrix = result.geometry["output_matrix"]
    for box in truth["words"]:
        corners = transform_points(matrix, box)
        assert corners[:, 0].min() >= -1 and corners[:, 1].min() >= -1
        assert corners[:, 0].max() <= width + 1 and corners[:, 1].max() <= height + 1
    margin = dpi / 25.4
    numbering = transform_points(matrix, truth["numbering"]["hull"])
    assert numbering[:, 0].min() >= margin - 1.5 and numbering[:, 1].min() >= margin - 1.5
    assert width - numbering[:, 0].max() >= margin - 1.5 and height - numbering[:, 1].max() >= margin - 1.5


@pytest.mark.parametrize("name", list(DONE_CASES))
def test_hard_case_is_done_correctly(name, tmp_path, reader):
    """어려운 상황에서도 완료로 분류되고 결과가 맞는다."""
    result, truth, dpi = process_case(name, DONE_CASES[name], 7000 + list(DONE_CASES).index(name), tmp_path, reader)
    assert result.status == STATUS_DONE, result.reasons
    assert_result_correct(result, truth, dpi)


@pytest.mark.parametrize("name", list(EITHER_CASES))
def test_hard_case_never_done_wrong(name, tmp_path, reader):
    """완료로 분류했다면 결과가 맞는다 (아니면 검수필요)."""
    result, truth, dpi = process_case(name, EITHER_CASES[name], 7100 + list(EITHER_CASES).index(name), tmp_path, reader)
    assert result.status in (STATUS_DONE, STATUS_REVIEW), result.reasons
    # CASE: 완료로 분류됨 → 결과가 맞아야 한다
    if result.status == STATUS_DONE:
        assert_result_correct(result, truth, dpi)
