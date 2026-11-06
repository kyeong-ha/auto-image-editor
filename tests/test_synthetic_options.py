"""합성 이미지 생성기의 추가 상황 설정 테스트 (사전 테스트용·어려운 상황이 제대로 만들어지는지)."""

import random

import cv2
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
    # 사전 테스트 64~83번 (2026-11-01)
    "접힌 모서리 위치·크기": dict(dog_ear=True, dog_ear_corner="top_left", dog_ear_size_mm=15, top_rule_line=True),
    "흑백 풍경 그림": dict(content_style="scenery"),
    "막대그래프": dict(content_style="chart"),
    "거의 빈 문서": dict(content_style="sparse"),
    "한글 본문": dict(language="korean"),
    "한글 표": dict(language="korean", content_style="table"),
    "한글 서식": dict(language="korean", content_style="form"),
    "한글 막대그래프": dict(language="korean", content_style="chart"),
    # 그림·사진 진단 세트 (2026-11-03)
    "종이 전체 사진": dict(content_style="photo"),
    "흰 테두리 어두운 사진 + 라벨": dict(content_style="photo", photo_tone="dark", photo_border_mm=5.0, stamp_label=True),
    "인쇄된 테두리 선": dict(printed_frame=True),
    "머리글 띠": dict(header_bar=True),
    # 넓은 세트 (2026-11-05)
    "옅은 색 종이": dict(paper_color_name="pale_blue"),
    "복사본 어두운 띠": dict(copy_edges=("top", "left")),
    "좁은 여백": dict(tight_margins=True),
    "두 단 본문": dict(content_style="columns"),
    "덮개를 연 스캔": dict(lid_open=True),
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


@pytest.mark.parametrize("corner, corner_index", [("top_left", 0), ("top_right", 1), ("bottom_left", 3)])
def test_dog_ear_corner_and_size_can_be_chosen(corner, corner_index):
    """접힌 모서리 위치·크기를 정하면 그 모서리가 정한 크기(±15%)만큼 접히고, 접히기 전 직사각형도 정답에 남는다."""
    options = SampleOptions(paper_size_mm=(120.0, 170.0), dog_ear=True, dog_ear_corner=corner, dog_ear_size_mm=20)
    _, truth = generate_sample(options, seed=5)
    unfolded = np.asarray(truth["paper_polygon_intact"])
    paper = [tuple(point) for point in np.asarray(truth["paper_polygon"]).round(2)]
    assert len(unfolded) == 4
    # 접힌 모서리 꼭짓점만 종이 외곽에서 빠진다
    for index, point in enumerate(unfolded.round(2)):
        assert (tuple(point) in paper) == (index != corner_index)
    # 빠진 꼭짓점과 가장 가까운 종이 꼭짓점까지 = 접힌 삼각형 변 길이 (20mm ± 15%, 300dpi)
    distance_mm = min(np.linalg.norm(np.asarray(point) - unfolded[corner_index]) for point in paper) / (300 / 25.4)
    assert 20 * 0.85 - 0.1 <= distance_mm <= 20 * 1.15 + 0.1


def test_flat_paper_has_no_intact_outline():
    """모서리가 접히거나 찢어지지 않은 종이는 원래 직사각형 외곽을 정답에 넣지 않는다 (채점기가 보통 외곽을 쓰도록)."""
    _, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0)), seed=5)
    assert "paper_polygon_intact" not in truth


def test_scenery_picture_is_one_large_dark_block():
    """흑백 풍경 그림: 정답 내용 중 가장 큰 상자가 그림이고, 종이 폭의 절반이 넘으며, 그림 안이 회색조다.

    (40% 확률로 넣는 위쪽 가로줄 상자가 하나 더 있을 수 있다)
    """
    image, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), content_style="scenery"), seed=5)
    boxes = [np.asarray(box) for box in truth["words"]]
    box = max(boxes, key=lambda points: np.ptp(points[:, 0]) * np.ptp(points[:, 1]))
    assert len(boxes) <= 2
    assert np.ptp(box[:, 0]) > image.shape[1] * 0.4
    x0, y0 = box.min(axis=0).astype(int) + 20
    x1, y1 = box.max(axis=0).astype(int) - 20
    picture = image[y0:y1, x0:x1].astype(int)
    # 색이 없는 흑백: 채널 평균이 거의 같다 (픽셀마다는 스캔 잡음·압축 때문에 조금씩 다르다)
    channel_means = picture.reshape(-1, 3).mean(axis=0)
    assert np.ptp(channel_means) < 4
    assert picture.mean() < 170


def test_korean_document_uses_korean_words():
    """한글 문서: 같은 시드의 영문 문서와 글자 배치가 달라지고(한글 글꼴), 정답 글자 상자가 충분히 많다."""
    _, latin = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0)), seed=5)
    _, korean = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), language="korean"), seed=5)
    assert korean["options"]["language"] == "korean"
    assert len(korean["words"]) > 50
    assert korean["words"] != latin["words"]


@pytest.mark.parametrize("shape", ["torn", "torn_small"])
def test_torn_corner_records_intact_rectangle(shape):
    """찢어진 모서리: 원래 직사각형(꼭짓점 4개)이 정답에 남고, 찢어진 종이 외곽은 모두 그 안에 있다."""
    _, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), shape=shape), seed=5)
    intact = np.asarray(truth["paper_polygon_intact"], dtype=np.float32)
    assert len(intact) == 4
    for point in truth["paper_polygon"]:
        assert cv2.pointPolygonTest(intact, (float(point[0]), float(point[1])), True) >= -1.0


def test_varied_options_cover_new_situations_reproducibly():
    """--varied 세트: 같은 시드면 같은 설정이고, 8장마다 새 상황(한글·표·그림·그래프·거의 빈 문서·서식·접히거나 찢어진 모서리)이 돌아가며 들어간다."""
    from tools.make_synthetic import random_varied_options

    def options_for(index: int):
        """번호에 맞는 시드로 --varied 설정을 만든다 (make_synthetic main과 같은 방식)."""
        return random_varied_options(index, random.Random(107 * 100000 + index))

    assert options_for(3).__dict__ == options_for(3).__dict__
    found = set()
    for index in range(64):
        options = options_for(index)
        found.add(options.language)
        found.add(options.content_style)
        found.add("dog_ear" if options.dog_ear else options.shape)
        # 표·그림·그래프·서식은 곧은 직사각형 종이에만 들어간다
        if options.content_style in ("table", "scenery", "chart", "form"):
            assert options.shape == "rect" and not options.dog_ear and not options.wavy_edges
    assert {"korean", "table", "scenery", "chart", "sparse", "form", "dog_ear"} <= found
    assert found & {"torn", "torn_small"}


def test_full_page_photo_covers_paper_to_edges():
    """종이 전체가 사진: 정답 내용 상자 하나가 종이 전체를 덮고, 종이 끝 안쪽까지 사진(회색조, 흰 종이보다 어두움)이다."""
    image, truth = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), content_style="photo"), seed=5)
    paper = np.asarray(truth["paper_polygon"])
    box = max((np.asarray(box) for box in truth["words"]), key=lambda points: np.ptp(points[:, 0]) * np.ptp(points[:, 1]))
    assert np.ptp(box[:, 0]) > np.ptp(paper[:, 0]) - 3 and np.ptp(box[:, 1]) > np.ptp(paper[:, 1]) - 3
    # 종이 위쪽 끝 2mm 안쪽 띠(하늘)는 흰 종이(244)보다 어둡다
    x0, y0 = paper.min(axis=0).astype(int)
    x1 = int(paper[:, 0].max())
    assert image[y0 + 10:y0 + 24, x0 + 40:x1 - 40].mean() < 230
    assert "edge_hidden_sides" in truth


def test_photo_stamp_on_dark_picture_is_marked_hard():
    """사진 위에 바로 찍은 넘버링: 어두운 사진이면 넘버링이 거의 안 보이는 것으로(hard) 기록되고, 흰 라벨 위에 찍으면 그렇지 않다."""
    _, dark = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), content_style="photo", photo_tone="dark"), seed=5)
    _, label = generate_sample(SampleOptions(paper_size_mm=(120.0, 170.0), content_style="photo", photo_tone="dark", stamp_label=True), seed=5)
    assert dark["numbering"]["hard"]
    assert not label["numbering"]["hard"]


def test_hidden_side_is_recorded_when_picture_matches_cover():
    """종이 끝 안쪽 사진 색과 덮개 색이 같은 변은 '안 보이는 변'으로 기록된다 (그림자가 있는 변은 보인다)."""
    from tools.make_synthetic import hidden_paper_sides

    scan = np.full((400, 400, 3), 120, dtype=np.uint8)
    scan[100:300, 100:300] = 200
    scan[100:200, 100:300] = 120  # 위쪽 절반이 덮개와 같은 색 → 위 변은 안 보이고, 왼쪽·오른쪽 변은 아래 절반만 보인다
    corners = np.array([[100.0, 100.0], [300.0, 100.0], [300.0, 300.0], [100.0, 300.0]])
    assert hidden_paper_sides(scan, corners) == ["top"]
    scan[85:100, 100:300] = 60  # 위 변 바깥 그림자 → 보인다
    assert hidden_paper_sides(scan, corners) == []


def test_partial_content_at_image_edge_is_recorded():
    """이미지 끝에 걸려 일부만 보이는 글자는 보이는 부분만 words_partial에 남고, 모두 이미지 안에 있다.

    잘린 깊이(0~8mm)는 무작위라 시드 몇 개를 본다 (글꼴에 따라 난수 흐름이 달라져 운영체제마다 이미지가 다르다).
    """
    found = 0
    for seed in range(5, 11):
        options = SampleOptions(paper_size_mm=(120.0, 170.0), cut_sides=["left", "top"], content_bleed=True, angle_deg=4.0)
        image, truth = generate_sample(options, seed=seed)
        height, width = image.shape[:2]
        found += len(truth["words_partial"])
        for box in truth["words_partial"]:
            points = np.asarray(box)
            assert points.min() >= -0.5 and points[:, 0].max() <= width - 0.5 and points[:, 1].max() <= height - 0.5
    assert found > 0


def test_broad_options_cover_new_situations_reproducibly():
    """--broad 세트: 같은 시드면 같은 설정이고, 12장마다 새 상황이 돌아가며 들어간다."""
    from tools.make_synthetic import random_broad_options

    def options_for(index: int):
        """번호에 맞는 시드로 --broad 설정을 만든다 (make_synthetic main과 같은 방식)."""
        return random_broad_options(index, random.Random(901 * 100000 + index))

    assert options_for(5).__dict__ == options_for(5).__dict__
    found = set()
    for index in range(96):
        options = options_for(index)
        found.add(options.content_style)
        found.update(name for name in ("tight_margins", "lid_open", "printed_frame", "header_bar") if getattr(options, name))
        found.add("copy_edges" if options.copy_edges else "")
        found.add("pale" if options.paper_color_name.startswith("pale_") else "")
        found.add("dpi150" if options.scan_dpi == 150 else "")
    assert {"columns", "photo", "scenery", "tight_margins", "lid_open", "printed_frame", "header_bar", "copy_edges", "pale", "dpi150"} <= found


def test_grader_content_includes_partial_boxes():
    """채점기 정답 내용: 이미지 안에 다 있는 상자 + 이미지 끝에 걸린 내용의 보이는 부분 (예전 정답은 앞의 것만)."""
    from tools.evaluate import truth_content_boxes

    whole, partial = [[0, 0], [1, 0], [1, 1], [0, 1]], [[5, 5], [6, 5], [6, 6]]
    assert truth_content_boxes({"words": [whole], "words_partial": [partial]}) == [whole, partial]
    assert truth_content_boxes({"words": [whole]}) == [whole]


def test_open_envelope_reference_keeps_whole_flap():
    """채점기: 덮개를 펼친 봉투는 바로 세웠을 때 덮개까지 감싸는 직사각형을 정답 자르기 기준으로 쓴다 (덮개 끝까지 남김)."""
    import cv2

    from tools.evaluate import upright_bounding_rectangle

    _, truth = generate_sample(SampleOptions(envelope="money", envelope_flap_open=True, paper_color_name="kraft", angle_deg=3.0), seed=5)
    polygon = np.asarray(truth["paper_polygon"], dtype=np.float64)
    rectangle = upright_bounding_rectangle(polygon, truth["paper_angle_deg"]).astype(np.float32)
    assert len(rectangle) == 4
    assert min(cv2.pointPolygonTest(rectangle, (float(x), float(y)), True) for x, y in polygon) >= -1.0


def test_rough_edges_and_cover_gradient_options():
    """새 케이스 설정 (2026-11-06): 울퉁불퉁한 변은 고른 변만 안쪽으로 1.5~5mm 남짓 들쭉날쭉하고, 고르지 않은 변은 곧다.
    덮개 그라데이션은 덮개 밝기를 크게 바꾼다 (기본값은 그대로)."""
    from tools.make_synthetic import add_cover_gradient, add_rough_edges, make_background, make_paper_polygon, mm_to_px

    options = SampleOptions(cut_sides=["top"])
    add_rough_edges(options, random.Random(3))
    assert 2 <= len(options.rough_sides) <= 3 and "top" not in options.rough_sides
    assert 1.5 <= options.rough_amplitude_mm <= 5.0
    width, height = mm_to_px(150), mm_to_px(200)
    polygon = make_paper_polygon(width, height, options, random.Random(4))
    assert polygon[:, 0].min() >= -1e-6 and polygon[:, 0].max() <= width + 1e-6
    assert polygon[:, 1].min() >= -1e-6 and polygon[:, 1].max() <= height + 1e-6
    # 변마다 (변까지 깊이, 변을 따라간 위치 비율)
    sides = {
        "top": (polygon[:, 1], polygon[:, 0] / width), "bottom": (height - polygon[:, 1], polygon[:, 0] / width),
        "left": (polygon[:, 0], polygon[:, 1] / height), "right": (width - polygon[:, 0], polygon[:, 1] / height),
    }
    for side, (depth, along) in sides.items():
        middle = (depth < mm_to_px(8)) & (along > 0.1) & (along < 0.9)  # 그 변 가운데 80%의 점들
        # CASE: 울퉁불퉁한 변 → 가장 들어간 곳이 물결 깊이만큼 (잔 들쭉날쭉 최대 1.5mm 더함), 가장 튀어나온 곳은 변에 닿음
        if side in options.rough_sides:
            deepest_mm = float(depth[middle].max()) / mm_to_px(1.0)
            assert options.rough_amplitude_mm * 0.6 <= deepest_mm <= options.rough_amplitude_mm + 1.6
            assert float(depth[middle].min()) / mm_to_px(1.0) < 0.8
        # CASE: 곧은 변 (이미지 끝에 걸린 위 변 포함) → 꼭짓점 사이에 점이 없다
        else:
            assert not middle.any()

    plain, _ = make_background(400, 300, SampleOptions(), random.Random(5))
    graded_options = SampleOptions()
    add_cover_gradient(0, graded_options, random.Random(6))
    assert graded_options.cover_gradient_style == "linear"
    graded, _ = make_background(400, 300, graded_options, random.Random(5))
    spread = lambda image: float(np.ptp(image.reshape(-1, 3).mean(axis=1)))
    assert spread(graded) > spread(plain) + 20
