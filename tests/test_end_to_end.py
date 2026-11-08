"""합성 스캔 이미지로 전체 처리 흐름을 검사한다 (이미지는 실행할 때 만들고 저장소에 올리지 않음)."""

import random

import pytest

from auto_image_editor.angle_selector import BASIS_SECOND_SEARCH
from auto_image_editor.geometry import transform_points
from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.pipeline import process_loaded
from auto_image_editor.settings import STATUS_DONE, STATUS_REVIEW, Settings
from tools.make_synthetic import (
    SampleOptions,
    generate_sample,
    make_mino,
    random_hard_options,
    random_real_like_options,
    random_varied_options,
    save_sample,
)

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

# 찢어진 모서리처럼 문서 모양 때문에 어쩔 수 없이 여백이 남는 문서도 여백을 남긴 채 완료가 정답이다 (요구사항 2026-10-31)
# (찢어짐_연한도장: 왼쪽 아래 모서리가 찢어졌는데, 왼쪽 글자 때문에 왼쪽 변을 더 안으로 옮길 수 없어 찢어진 자리가 여백으로 남는다.
#  미농지_살짝찢어짐: 찢어진 모서리 자리 약 2.5mm가 남는다)


@pytest.fixture(scope="module")
def reader():
    """OCR 엔진은 한 번만 준비한다."""
    return NumberingReader()


@pytest.mark.parametrize("name", list(CASES))
def test_synthetic_scan(name, tmp_path, reader):
    """기울기 1° 이내, 글자 잘림 없음, 넘버링 정확, 넘버링 1mm 여백, 완료 분류 (문서 모양 때문에 남는 여백이 있어도 완료)."""
    options = CASES[name]
    image, truth = generate_sample(options, seed=1000 + list(CASES).index(name))
    path = tmp_path / f"{name}.jpg"
    save_sample(image, truth, path, 92)

    loaded = read_image(path, 300)
    result = process_loaded(loaded, Settings(), reader, path)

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


def test_overlap_reaching_image_edge_goes_to_review(tmp_path, reader):
    """같은 색 두 번째 종이가 이미지 끝(스캐너 띠)까지 이어진 겹친 문서는 검수 대상이다 (2026-11-02 전체 세트 평가, hard 61번 세트 267번).

    2차 탐색 모델은 두 종이를 이미지 끝 변 하나로 둘러싼 사각형을 낼 수 있다. 색 차이가 충분한데 1차 탐색 모델이 확실하지 않으면
    (이미지 끝에 많이 닿음) 2차 탐색 모델의 이미지 끝 변은 덮개로 확인할 수 없어 1차 탐색 모델을 쓴다.
    """
    seed = 61 * 100000 + 267
    options = random_hard_options(267, random.Random(seed))
    image, truth = generate_sample(options, seed=seed)
    # CASE: 운영체제 글꼴에 따라 겹친 종이가 거의 안 보이게 만들어짐 → 이 검사는 건너뛴다
    if not truth["overlap"] or truth["overlap_visible_mm2"] < 3000:
        pytest.skip("겹친 종이가 충분히 보이지 않음")
    path = tmp_path / "겹침_이미지끝.jpg"
    save_sample(image, truth, path, options.jpeg_quality)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    assert result.status == STATUS_REVIEW, (result.reasons, result.notes)


def words_inside_output(result, truth) -> bool:
    """정답 글자 상자가 모두 결과 이미지 안에 있는지 (1픽셀 여유)."""
    width, height = result.geometry["output_size"]
    matrix = result.geometry["output_matrix"]
    for box in truth["words"]:
        corners = transform_points(matrix, box)
        # CASE: 글자 상자가 결과 밖으로 나감
        if corners[:, 0].min() < -1 or corners[:, 1].min() < -1 or corners[:, 0].max() > width + 1 or corners[:, 1].max() > height + 1:
            return False
    return True


def test_large_picture_document_is_cropped_to_paper(tmp_path, reader):
    """그림이 종이 대부분을 차지하고 위·왼쪽이 이미지 끝에 걸린 문서(새 세트 varied 107번 세트 274번): 1차 탐색 모델은 그림 테두리를
    문서로 찾지만, 2차 탐색 모델이 종이 외곽을 찾고 '1차 탐색 모델의 변 너머로 같은 종이가 이어짐'을 확인해 종이 전체로 자른다 (2026-11-02)."""
    seed = 107 * 100000 + 274
    options = random_varied_options(274, random.Random(seed))
    image, truth = generate_sample(options, seed=seed)
    path = tmp_path / "큰그림.jpg"
    save_sample(image, truth, path, options.jpeg_quality)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    assert result.status == STATUS_DONE, (result.reasons, result.notes)
    assert result.numbering == truth["numbering"]["text"]
    assert words_inside_output(result, truth)


def test_picture_with_sky_like_cover_is_cropped_to_paper(tmp_path, reader):
    """그림 위쪽 하늘이 덮개와 같은 회색인 그림 문서(varied 107번 세트 114번, 2026-11-03 진단 세트 A): 1차 탐색 모델은 하늘 아래 산 부분만
    문서로 찾지만, 하늘이 종이 여백에 둘러싸여 덮개일 수 없음을 확인해 2차 탐색 모델의 종이 전체로 자른다."""
    seed = 107 * 100000 + 114
    options = random_varied_options(114, random.Random(seed))
    image, truth = generate_sample(options, seed=seed)
    path = tmp_path / "하늘그림.jpg"
    save_sample(image, truth, path, options.jpeg_quality)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    assert result.status == STATUS_DONE, (result.reasons, result.notes)
    assert result.numbering == truth["numbering"]["text"]
    assert words_inside_output(result, truth)


def test_similar_mino_with_text_beyond_side_is_not_cut(tmp_path, reader):
    """덮개와 색이 거의 같은 미농지가 위·왼쪽 이미지 끝에 걸리고 맨 위 글자 줄 아래가 비어 있는 문서(hard_mino 72번 세트 144번):
    완료로 낸다면 글자가 잘리지 않아야 한다 (덮개와 구별되지 않는 변 너머에 글자가 있으면 2차 탐색 모델을 쓰지 않는다)."""
    seed = 72 * 100000 + 144
    rng = random.Random(seed)
    options = make_mino(random_hard_options(144, rng), rng)
    image, truth = generate_sample(options, seed=seed)
    path = tmp_path / "미농지_빈곳.jpg"
    save_sample(image, truth, path, options.jpeg_quality)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    # CASE: 검수 대상 → 정답
    if result.status == STATUS_REVIEW:
        return
    assert words_inside_output(result, truth), result.notes


def white_on_white_sample(shadow_side: str | None, seed: int) -> tuple:
    """흰 덮개와 거의 같은 흰 종이(ΔE 0.8~2.0) 합성 스캔을 만든다 (시드를 넘겨 가며 고른다).

    글꼴(운영체제)에 따라 난수 흐름이 달라져 덮개 색이 바뀌므로, 원하는 색 차이가 나오는 시드를 고른다.
    돌려주는 값: (이미지, 정답, 고른 시드)
    """
    while True:
        options = SampleOptions(
            angle_deg=2.5, paper_color_name="white_plain", background_color_name="white_same",
            cover_gradient=0.25, shadow_side=shadow_side, low_contrast=True,
        )
        image, truth = generate_sample(options, seed=seed)
        # CASE: 원하는 색 차이 → 이 이미지로 검사
        if 0.8 <= truth["paper_background_delta_e"] <= 2.0:
            return image, truth, seed
        seed += 1


def test_white_paper_on_white_cover_found_by_one_side_shadow(tmp_path, reader):
    """흰 덮개 위 흰 종이(그림자 없는 세 변은 눈으로 안 보임)도 2차 탐색 모델 또는 한 변 그림자(경계선)를 기준으로 찾아 완료로 처리한다."""
    image, truth, seed = white_on_white_sample("left", 4100)
    path = tmp_path / "흰종이_흰덮개.jpg"
    save_sample(image, truth, path, 92)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    assert result.status == STATUS_DONE, (seed, result.reasons, result.notes)
    # 2차 탐색 모델로 찾았거나(기울기 기준 '2차 탐색 모델'), 한 변 그림자(경계선)를 기준으로 찾았다
    assert result.angle_basis == BASIS_SECOND_SEARCH or any("그림자(경계선)를 기준으로" in note for note in result.notes), (result.angle_basis, result.notes)
    assert abs(result.paper_angle_deg - truth["paper_angle_deg"]) <= 1.0
    assert result.numbering == truth["numbering"]["text"]
    width, height = result.geometry["output_size"]
    matrix = result.geometry["output_matrix"]
    for box in truth["words"]:
        corners = transform_points(matrix, box)
        assert corners[:, 0].min() >= -1 and corners[:, 1].min() >= -1
        assert corners[:, 0].max() <= width + 1 and corners[:, 1].max() <= height + 1
    # 결과 크기가 실제 종이 크기(210 × 297mm)와 1.5mm 안으로 같다 (덮개를 넓게 남기지 않음)
    px_per_mm = 300 / 25.4
    assert abs(width / px_per_mm - 210) <= 1.5 and abs(height / px_per_mm - 297) <= 1.5, (width / px_per_mm, height / px_per_mm)


def test_white_paper_on_white_cover_without_shadow_never_done_wrong(tmp_path, reader):
    """그림자도 없고 색도 거의 같으면 사람 눈으로는 문서 외곽을 알 수 없다: 검수 대상이거나,
    2차 탐색 모델이 외곽을 찾아 완료로 냈다면 결과가 실제 종이 크기와 1.5mm 안으로 같고 넘버링이 맞아야 한다."""
    image, truth, seed = white_on_white_sample(None, 4200)
    path = tmp_path / "흰종이_흰덮개_그림자없음.jpg"
    save_sample(image, truth, path, 92)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    # CASE: 검수 대상으로 보냄 → 정답
    if result.status == STATUS_REVIEW:
        return
    assert result.status == STATUS_DONE, (seed, result.reasons)
    assert result.numbering == truth["numbering"]["text"]
    width, height = result.geometry["output_size"]
    px_per_mm = 300 / 25.4
    assert abs(width / px_per_mm - 210) <= 1.5 and abs(height / px_per_mm - 297) <= 1.5, (width / px_per_mm, height / px_per_mm)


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


def test_red_ruled_frame_taken_as_paper_edge_goes_to_review(tmp_path, reader):
    """흰 덮개 위 흰 종이의 붉은 괘선 테두리(종이 끝 1.5~3mm 안)를 종이 끝으로 잡으면, 색 인쇄 선이라 검수필요로 보낸다 (2026-11-08).

    그림자는 색을 띠지 않으므로, 찾은 변 바로 바깥 선이 뚜렷이 붉고 그 너머가 다시 종이 밝기면 진짜 종이 끝은 더 바깥이다.
    (실제 스캔 같은 세트 시드 931의 3번째 장면: 고치기 전에는 왼쪽 종이 끝의 잘린 붉은 글자를 자른 채 완료였다)
    """
    seed = 931 * 100000 + 2
    options = random_real_like_options(2, random.Random(seed))
    image, truth = generate_sample(options, seed)
    path = tmp_path / "붉은괘선.jpg"
    save_sample(image, truth, path, options.jpeg_quality)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    assert result.status == STATUS_REVIEW, (result.reasons, result.notes)
    assert any("색 인쇄 선" in reason for reason in result.reasons), result.reasons


def test_handwriting_on_post_it_tab_does_not_widen_crop(tmp_path, reader):
    """종이 끝을 넘어 붙은 작은 포스트잇의 분류 표시 손글씨(Ab-7 등)는 문서 내용이 아니라, 자르기를 종이 밖으로 넓히지 않는다 (요구사항 R1-4)."""
    seed = 932 * 100000 + 30
    options = random_real_like_options(30, random.Random(seed))
    image, truth = generate_sample(options, seed)
    path = tmp_path / "포스트잇.jpg"
    save_sample(image, truth, path, options.jpeg_quality)
    result = process_loaded(read_image(path, 300), Settings(), reader, path)
    assert any("부착물" in note for note in result.notes), result.notes
    # 결과 크기가 실제 종이 크기와 1.5mm 안으로 같다 (포스트잇 쪽 덮개를 남기지 않음)
    width, height = result.geometry["output_size"]
    px_per_mm = 300 / 25.4
    paper_w, paper_h = options.paper_size_mm
    assert abs(width / px_per_mm - paper_w) <= 1.5 and abs(height / px_per_mm - paper_h) <= 1.5, (width / px_per_mm, height / px_per_mm, options.paper_size_mm)
