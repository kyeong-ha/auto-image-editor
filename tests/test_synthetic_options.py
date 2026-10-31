"""합성 이미지 생성기의 추가 상황 설정 테스트 (사전 테스트용·어려운 상황이 제대로 만들어지는지)."""

import random

import numpy as np
import pytest

from auto_image_editor.image_io import read_image
from tools.make_synthetic import HARD_FEATURES, SampleOptions, generate_sample, random_hard_options, random_options, save_sample

# 사전 테스트 21~35번에 쓰는 설정들과 어려운 상황 세트(--hard)의 설정들 (작은 종이로 빨리 만든다)
OPTION_CASES = {
    "표만": dict(content_style="table"),
    "빛바램": dict(paper_color_name="mino_faded", aged=True),
    "연필": dict(ink="pencil"),
    "내용 끝 잘림": dict(content_bleed=True),
    "네 변 경계선": dict(paper_color_name="white", background_color_name="white", outline_shadow=True),
    "접힌 자국": dict(fold_line=True),
    "펀치 구멍": dict(punch_holes=True),
    "커피 얼룩": dict(stain=True),
    "스테이플러": dict(staple=True),
    "빨간 도장": dict(stamp_ink="red"),
    "200dpi": dict(scan_dpi=200),
    "고르지 않은 조명": dict(lighting=0.25, color_cast=True),
    "흐린 스캔": dict(extra_blur=2.0),
    "덮개 먼지": dict(lid_dust=True),
    "검은 띠": dict(scanner_strip="left"),
    "접힌 모서리": dict(dog_ear=True),
    "휜 변": dict(wavy_edges=True),
    "두 변 그림자": dict(shadow_side="top", shadow_side2="left"),
    "가로줄": dict(ruled_lines=True),
    "손글씨": dict(handwriting=True),
    "사진": dict(photo_block=True),
    "헷갈리는 숫자": dict(distractor_number=True),
    "도장 크기·기울기·번짐": dict(stamp_scale="large", stamp_extra_tilt=5.0, stamp_smudge=True),
    "테이프": dict(tape=True),
    "서류봉투": dict(envelope="document", paper_color_name="kraft"),
    "돈봉투 덮개 펼침": dict(envelope="money", envelope_flap_open=True),
}


@pytest.mark.parametrize("name", list(OPTION_CASES))
def test_option_makes_valid_sample(name):
    """설정마다 이미지와 정답이 만들어지고, 정답의 글자 상자는 모두 이미지 안에 있다."""
    options = SampleOptions(paper_size_mm=(120.0, 170.0), **OPTION_CASES[name])
    image, truth = generate_sample(options, seed=5)
    height, width = image.shape[:2]
    assert truth["words"]
    assert truth["numbering"]["text"]
    for box in truth["words"]:
        points = np.asarray(box)
        assert points.min() >= 0 and points[:, 0].max() < width and points[:, 1].max() < height


def test_content_bleed_words_reach_paper_edge():
    """내용 끝 잘림: 종이 끝에서 잘린 글자·선 상자가 종이 왼쪽·오른쪽 끝까지 닿는다."""
    _, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), content_bleed=True), seed=5)
    paper = np.asarray(truth["paper_polygon"])
    words = [np.asarray(box) for box in truth["words"]]
    assert any(abs(word[:, 0].min() - paper[:, 0].min()) < 2 for word in words)
    assert any(abs(word[:, 0].max() - paper[:, 0].max()) < 2 for word in words)


def test_table_only_has_long_table_lines():
    """표만 있는 문서: 정답에 문서 폭의 절반이 넘는 표 가로선이 들어 있다."""
    image, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), content_style="table"), seed=5)
    widths = [np.ptp(np.asarray(box)[:, 0]) for box in truth["words"]]
    assert max(widths) > image.shape[1] * 0.4


def test_scan_dpi_scales_image_and_truth():
    """300dpi가 아닌 스캔: 이미지 크기와 정답 좌표가 해상도 비율대로 바뀐다."""
    base_image, base_truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0)), seed=5)
    small_image, small_truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), scan_dpi=200), seed=5)
    assert small_truth["dpi"] == 200
    assert abs(small_image.shape[1] / base_image.shape[1] - 2 / 3) < 0.01
    base_center = np.asarray(base_truth["numbering"]["box"]).mean(axis=0)
    small_center = np.asarray(small_truth["numbering"]["box"]).mean(axis=0)
    assert np.allclose(small_center, (base_center + 0.5) * 2 / 3 - 0.5, atol=1.0)


@pytest.mark.parametrize("metadata, scan_dpi, expected_dpi", [("normal", 200, 200), ("missing", 300, 300), ("wrong72", 300, 300)])
def test_dpi_metadata_is_written(tmp_path, metadata, scan_dpi, expected_dpi):
    """파일에 적는 해상도: 실제 해상도 / 정보 없음 / 72dpi로 잘못 적힘 (프로그램은 정보가 없거나 이상하면 300dpi로 본다)."""
    options = SampleOptions(paper_size_mm=(120.0, 170.0), scan_dpi=scan_dpi, dpi_metadata=metadata)
    image, truth = generate_sample(options, seed=5)
    path = tmp_path / "dpi.jpg"
    save_sample(image, truth, path, 90)
    assert read_image(path, 300).dpi == expected_dpi


def test_dog_ear_cuts_one_corner():
    """접힌 모서리: 종이 외곽이 꼭짓점 5개가 되고 넘버링 모서리(우측 하단)는 그대로다."""
    _, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), dog_ear=True), seed=5)
    paper = np.asarray(truth["paper_polygon"])
    assert len(paper) == 5
    numbering = np.asarray(truth["numbering"]["box"])
    assert paper[:, 0].max() > numbering[:, 0].max() and paper[:, 1].max() > numbering[:, 1].max()


def test_second_shadow_is_recorded():
    """두 변 그림자: 두 번째 그림자 다각형이 정답에 따로 들어간다."""
    _, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), shadow_side="top", shadow_side2="left"), seed=5)
    assert truth["shadow"] is not None
    assert len(truth["extra_shadows"]) == 1 and len(truth["extra_shadows"][0]) == 4


def test_hard_options_add_features_reproducibly():
    """어려운 상황 세트: 같은 번호·시드면 같은 설정이 나오고, 기본 무작위 설정에 어려운 상황이 더해진다."""
    for index in range(len(HARD_FEATURES)):
        seed = 61 * 100000 + index
        options = random_hard_options(index, random.Random(seed))
        assert options == random_hard_options(index, random.Random(seed))
        assert options != random_options(index, random.Random(seed))


def test_open_envelope_flap_sticks_out_above_body():
    """덮개가 펼쳐진 봉투: 종이 모양이 몸통보다 위로 튀어나오고, 인쇄된 글은 몸통(덮개 아래)에만 있다."""
    _, truth = generate_sample(SampleOptions(paper_size_mm=(100.0, 190.0), envelope="money", envelope_flap_open=True), seed=5)
    paper = np.asarray(truth["paper_polygon"])
    body_top = paper[:, 1].max() - 190.0 * 300 / 25.4
    assert body_top - paper[:, 1].min() > 25 * 300 / 25.4
    assert all(np.asarray(box)[:, 1].min() > body_top for box in truth["words"])
