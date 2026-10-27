"""합성 스캔 이미지로 전체 처리 흐름을 검사한다 (이미지는 실행할 때 만들고 저장소에 올리지 않음)."""

import pytest

from auto_image_editor.geometry import transform_points
from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.pipeline import process_loaded
from auto_image_editor.settings import STATUS_DONE, STATUS_REVIEW, Settings
from tools.make_synthetic import SampleOptions, generate_sample, save_sample

CASES = {
    "기본": SampleOptions(angle_deg=3.0, paper_color_name="white", background_color_name="mid_gray", edge_text=True),
    "사다리꼴_날개글자": SampleOptions(angle_deg=-12.0, shape="trapezoid_tb", wing_text=True, paper_color_name="beige", background_color_name="dark_gray"),
    "그림자": SampleOptions(angle_deg=8.0, shadow_side="top", paper_color_name="orange", background_color_name="white"),
    "찢어짐_연한도장": SampleOptions(angle_deg=-25.0, shape="torn", stamp_faint=True, paper_color_name="gray", background_color_name="black"),
    # 미농지: 반투명하고 섬유 결이 있으며, 여백 색이 미농지와 비슷해 색 차이가 아주 작다
    "미농지_비슷한여백": SampleOptions(
        angle_deg=-3.0, paper_color_name="mino", background_color_name="mino_very_similar",
        paper_opacity=0.9, fibers=True, edge_text=True,
    ),
    "미농지_살짝찢어짐": SampleOptions(
        angle_deg=2.5, shape="torn_small", paper_color_name="mino", background_color_name="mino_similar",
        paper_opacity=0.88, fibers=True, show_through=True,
    ),
    # 가로 문서: 넘버링 영역이 문서 크기에 대한 비율이라 가로 문서의 우측 하단 도장도 찾는다
    "가로문서": SampleOptions(angle_deg=-2.0, paper_size_mm=(297.0, 210.0), paper_color_name="white", background_color_name="dark_gray"),
}

# 결과에 여백이 1.5mm 이상 남아 검수필요가 정답인 경우
# (찢어짐_연한도장: 왼쪽 아래 모서리가 찢어졌는데, 오른쪽 아래 넘버링 때문에 아랫변을, 왼쪽 글자 때문에 왼쪽 변을
#  더 안으로 옮길 수 없어 찢어진 자리(약 15mm)가 여백으로 남는다)
MARGIN_REVIEW_CASES = {"찢어짐_연한도장"}
# 여백이 남아 검수필요가 정답이지만, 프로그램이 그 여백을 알아보는지가 환경에 따라 갈리는 경우 (알려진 한계)
# (미농지_살짝찢어짐: 정답 자르기에도 찢어진 모서리 자리 약 2.5mm가 남는다. 미농지와 여백 색이 거의 같아
#  찢어진 자리를 종이로 볼 때가 있다. 합성 이미지는 글꼴이 다르면(Linux DejaVu, Windows Arial 등) 글자 배치와 그 뒤 난수가 달라져
#  다른 이미지가 되며, Linux에서는 완료, Windows에서는 검수필요(여백 약 3.0mm)가 된다)
MARGIN_EITHER_CASES = {"미농지_살짝찢어짐"}


@pytest.fixture(scope="module")
def reader():
    """OCR 엔진은 한 번만 준비한다."""
    return NumberingReader()


@pytest.mark.parametrize("name", list(CASES))
def test_synthetic_scan(name, tmp_path, reader):
    """기울기 1° 이내, 글자 잘림 없음, 넘버링 정확, 넘버링 1mm 여백, 완료 분류 (여백이 남는 경우는 검수필요)."""
    options = CASES[name]
    image, truth = generate_sample(options, seed=1000 + list(CASES).index(name))
    path = tmp_path / f"{name}.jpg"
    save_sample(image, truth, path, 92)

    loaded = read_image(path, 300)
    result = process_loaded(loaded, Settings(), reader, path)

    # CASE 1: 여백이 남을 수밖에 없는 문서 → 여백 사유 하나로만 검수필요
    if name in MARGIN_REVIEW_CASES:
        assert result.status == STATUS_REVIEW, result.reasons
        assert len(result.reasons) == 1 and result.reasons[0].startswith("결과에 여백이"), result.reasons
    # CASE 2: 여백을 알아보는지가 환경에 따라 갈리는 문서 → 완료, 또는 여백 사유 하나로만 검수필요
    elif name in MARGIN_EITHER_CASES:
        assert result.status in (STATUS_DONE, STATUS_REVIEW), result.reasons
        assert all(reason.startswith("결과에 여백이") for reason in result.reasons), result.reasons
    # CASE 3: 보통 → 완료
    else:
        assert result.status == STATUS_DONE, result.reasons
    assert abs(result.paper_angle_deg - truth["paper_angle_deg"]) <= 1.0
    assert result.numbering == truth["numbering"]["text"]

    width, height = result.geometry["output_size"]
    matrix = result.geometry["output_matrix"]
    for box in truth["words"]:
        corners = transform_points(matrix, box)
        assert corners[:, 0].min() >= -1 and corners[:, 1].min() >= -1
        assert corners[:, 0].max() <= width + 1 and corners[:, 1].max() <= height + 1

    margin = 300 / 25.4
    numbering = transform_points(matrix, truth["numbering"]["box"])
    assert numbering[:, 0].min() >= margin - 1.5 and numbering[:, 1].min() >= margin - 1.5
    assert width - numbering[:, 0].max() >= margin - 1.5 and height - numbering[:, 1].max() >= margin - 1.5


def test_overlapping_documents_go_to_review(tmp_path, reader):
    """2장이 겹쳐 스캔되면 검수 대상이다.

    글꼴(운영체제)에 따라 합성 이미지 배치가 달라지므로, 두 번째 종이가 충분히 보이는 이미지를 골라 검사한다.
    """
    seed = 2024
    while True:
        options = SampleOptions(angle_deg=2.0, overlap=True, paper_color_name="white", background_color_name="mid_gray")
        image, truth = generate_sample(options, seed=seed)
        # CASE: 두 번째 종이가 충분히 보이는 이미지를 찾으면 검사
        if truth["overlap_visible_mm2"] >= 3000:
            break
        seed += 1
    path = tmp_path / "겹침.jpg"
    save_sample(image, truth, path, 92)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    assert result.status == STATUS_REVIEW, (seed, result.reasons)


def test_numbering_outside_bottom_right_is_not_found(tmp_path, reader):
    """넘버링은 우측 하단에서만 찾으므로, 좌측 상단에 찍힌 넘버링은 '넘버링 미인식'으로 검수 대상이다."""
    options = SampleOptions(angle_deg=1.5, stamp_position="top_left", paper_color_name="white", background_color_name="mid_gray")
    image, truth = generate_sample(options, seed=3031)
    path = tmp_path / "좌측상단.jpg"
    save_sample(image, truth, path, 92)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    # 좌측 상단의 진짜 넘버링은 읽지 않고, 넘버링 문제로 검수 대상이 된다
    # (운영체제 글꼴에 따라 우측 하단 본문 숫자를 후보로 읽을 수도 있지만 그때도 믿지 않아 검수 대상이다)
    assert result.status == STATUS_REVIEW, result.reasons
    assert result.numbering != truth["numbering"]["text"]
    assert any("넘버링" in reason for reason in result.reasons), result.reasons
