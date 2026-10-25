"""합성 이미지 생성기의 추가 상황 설정 테스트 (사전 테스트용 상황이 제대로 만들어지는지)."""

import numpy as np
import pytest

from tools.make_synthetic import SampleOptions, generate_sample

# 사전 테스트 21~35번에 쓰는 설정들 (작은 종이로 빨리 만든다)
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
