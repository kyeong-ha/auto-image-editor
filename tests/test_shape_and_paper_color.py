"""2026-11-01 변경 검사: 접히거나 찢어진 모서리는 종이 전체를 남기고 자르기, 그림이 많은 문서의 종이 색 재기,
넓게 칠해진 그림 영역을 내용으로 보기.

이미지는 실행할 때 만들고 저장소에 올리지 않는다.
"""

import numpy as np
import pytest

from auto_image_editor.geometry import transform_points
from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.first_search_model import estimate_paper_lab
from auto_image_editor.pipeline import process_loaded
from auto_image_editor.settings import STATUS_DONE, Settings
from tools.make_synthetic import SampleOptions, generate_sample, save_sample

PX_PER_MM = 150 / 25.4  # 작업 이미지(150dpi) 기준
PAPER_LAB = np.array([95.0, -1.0, 3.0], dtype=np.float32)
PICTURE_LAB = np.array([50.0, 0.0, 0.0], dtype=np.float32)


@pytest.fixture(scope="module")
def reader():
    """OCR 엔진은 한 번만 준비한다."""
    return NumberingReader()


def make_page(picture_box: tuple, textured_picture: bool = True) -> tuple:
    """종이(600×800px, 둘레 50px 여백) 위에 그림 사각형을 칠한 Lab 이미지와 종이 마스크·안쪽 마스크를 만든다.

    picture_box: 종이 좌표 (x0, y0, x1, y1). 종이 밖으로 나가면 종이 끝에서 잘린 그림이 된다.
    """
    rng = np.random.default_rng(3)
    lab = np.empty((900, 700, 3), dtype=np.float32)
    lab[:] = [60.0, 0.0, 0.0]  # 덮개
    region = np.zeros((900, 700), dtype=np.uint8)
    region[50:850, 50:650] = 255
    lab[region > 0] = PAPER_LAB + rng.normal(0, 0.8, size=(int((region > 0).sum()), 3)).astype(np.float32)
    x0, y0, x1, y1 = picture_box
    x0, y0, x1, y1 = max(x0, 0) + 50, max(y0, 0) + 50, min(x1, 600) + 50, min(y1, 800) + 50
    noise = rng.normal(0, 12.0 if textured_picture else 0.5, size=(y1 - y0, x1 - x0, 1)).astype(np.float32)
    lab[y0:y1, x0:x1] = PICTURE_LAB + noise * np.array([1.0, 0.1, 0.1], dtype=np.float32)
    inner = np.zeros_like(region)
    inner[80:820, 80:620] = 255
    return lab, inner, region


def test_ordinary_page_keeps_interior_paper_color():
    """보통 문서(작은 그림): 이전과 똑같이 종이 안쪽 전체의 중앙값을 쓴다."""
    lab, inner, region = make_page((150, 150, 350, 350))
    paper_lab, from_edge = estimate_paper_lab(lab, inner, region, PX_PER_MM)
    assert not from_edge
    assert np.linalg.norm(paper_lab - PAPER_LAB) < 3


def test_large_picture_uses_edge_band_color():
    """그림이 종이 대부분을 차지함 (네 변 안쪽 띠는 모두 빈 종이): 종이 끝 안쪽 띠의 색을 쓴다."""
    lab, inner, region = make_page((80, 80, 520, 700))
    paper_lab, from_edge = estimate_paper_lab(lab, inner, region, PX_PER_MM)
    assert from_edge
    assert np.linalg.norm(paper_lab - PAPER_LAB) < 3


def test_picture_reaching_one_side_still_finds_paper_color():
    """그림이 위 변 종이 끝까지 닿음 (위 변 띠만 그림 색): 나머지 세 변이 같은 색이라 종이 색을 고른다."""
    lab, inner, region = make_page((80, -10, 520, 700))
    paper_lab, from_edge = estimate_paper_lab(lab, inner, region, PX_PER_MM)
    assert from_edge
    assert np.linalg.norm(paper_lab - PAPER_LAB) < 3


def test_two_dark_sides_tie_is_broken_by_uniform_color():
    """그림이 위·왼쪽 두 변 끝까지 닿고 종이 대부분을 차지 (띠 색이 두 변씩 갈림): 색이 고른 쪽(빈 종이)을 고른다."""
    lab, inner, region = make_page((-10, -10, 520, 720))
    paper_lab, from_edge = estimate_paper_lab(lab, inner, region, PX_PER_MM)
    assert from_edge
    assert np.linalg.norm(paper_lab - PAPER_LAB) < 3


def test_picture_in_three_side_bands_falls_back_to_interior_color():
    """한계 기록: 그림이 세 변 이상의 띠까지 차지하면 띠에서도 그림 색이 많아, 이전처럼 안쪽 중앙값(그림 색)을 쓴다.

    이때 종이 색이 틀려 '넘버링 주변이 종이 색이 아님' 등으로 검수필요가 될 수 있다 (틀린 결과를 완료로 내보내지는 않는 쪽).
    """
    lab, inner, region = make_page((-10, -10, 560, 760))
    paper_lab, from_edge = estimate_paper_lab(lab, inner, region, PX_PER_MM)
    assert not from_edge
    assert np.linalg.norm(paper_lab - PICTURE_LAB) < 15


def process_sample(options: SampleOptions, seed: int, tmp_path, reader) -> tuple:
    """합성 이미지를 만들어 저장하고 처리한다. 돌려주는 값: (처리 결과, 정답, 작업 DPI 기준 mm당 픽셀)"""
    image, truth = generate_sample(options, seed=seed)
    path = tmp_path / "sample.jpg"
    save_sample(image, truth, path, 90)
    loaded = read_image(path, 300)
    return process_loaded(loaded, Settings(), reader, path), truth, loaded.dpi / 25.4


def intact_rectangle_kept(result, truth, px_per_mm: float) -> float:
    """원래 직사각형 종이 중 결과 밖으로 잘려 나간 가장 깊은 곳(mm, 꼭짓점 기준)을 잰다."""
    matrix = result.geometry["output_matrix"]
    width, height = result.geometry["output_size"]
    corners = transform_points(matrix, truth["paper_polygon_intact"])
    outside = np.concatenate([-corners[:, 0], -corners[:, 1], corners[:, 0] - width, corners[:, 1] - height])
    return float(max(0.0, outside.max())) / px_per_mm


@pytest.mark.parametrize("options", [
    SampleOptions(angle_deg=1.6, dog_ear=True, dog_ear_corner="bottom_left", dog_ear_size_mm=25, paper_color_name="beige", background_color_name="mid_gray"),
    SampleOptions(angle_deg=2.8, dog_ear=True, dog_ear_corner="top_left", dog_ear_size_mm=22, paper_color_name="white", background_color_name="mid_gray"),
], ids=["왼쪽아래_25mm", "왼쪽위_22mm"])
def test_large_dog_ear_is_trimmed_only_up_to_limit(options, tmp_path, reader):
    """크게 접힌 모서리(22~25mm): 귀퉁이 덮개를 줄이려고 내용 없는 종이를 잘라 내되, 정한 거리(edge_trim_max_mm 10mm)까지만 자른다
    (요구사항 2026-11-08, R3-9 바꿈. 원래 직사각형이 11mm 넘게 잘리지 않음)."""
    result, truth, px_per_mm = process_sample(options, 1065, tmp_path, reader)
    assert result.status == STATUS_DONE
    assert intact_rectangle_kept(result, truth, px_per_mm) < Settings().edge_trim_max_mm + 1.0
    assert any("모서리" in note for note in result.notes)


def test_scenery_reaching_paper_edge_is_not_cut(tmp_path, reader):
    """흑백 풍경 그림이 위 변 종이 끝까지 닿음: 그림(정답 내용)이 결과에서 잘리지 않는다.

    덮개는 그림 하늘(회색)과 확실히 다른 검정으로 둔다. 덮개가 하늘과 같은 회색이면 그 변의 종이 끝이 보이지 않아
    검수필요로 가는 것이 맞다 (운영체제 글꼴에 따라 난수 흐름이 바뀌어 하늘 색이 달라지므로 그런 이미지가 나올 수 있다).
    """
    options = SampleOptions(angle_deg=1.0, content_style="scenery", picture_bleed_sides=("top",), paper_color_name="white", background_color_name="black")
    result, truth, _ = process_sample(options, 1087, tmp_path, reader)
    assert result.status == STATUS_DONE
    width, height = result.geometry["output_size"]
    for box in truth["words"]:
        corners = transform_points(result.geometry["output_matrix"], box)
        assert corners[:, 0].min() >= -1 and corners[:, 1].min() >= -1
        assert corners[:, 0].max() <= width + 1 and corners[:, 1].max() <= height + 1


def test_paper_cut_off_by_image_edge_is_not_filled_as_missing_corner(tmp_path, reader):
    """문서가 이미지 아래 끝에 걸리고 기울어짐 (어려운 세트 시드 91의 284번 설정): 종이 끝과 이미지 끝 사이 쐐기 여백을
    없어진 모서리로 보고 채우지 않는다 (채우면 결과에 여백이 2mm 남아 검수필요가 되었다)."""
    options = SampleOptions(
        paper_size_mm=(182.0, 257.0), paper_color_name="gray", background_color_name="blue_gray", angle_deg=2.963927753329224,
        shadow_side="right", cut_sides=["bottom"], low_contrast=True, jpeg_quality=81, staple=True, handwriting=True,
        stamp_scale="large", stamp_extra_tilt=4.983620517683956, stamp_smudge=True,
    )
    result, _, _ = process_sample(options, 91 * 100000 + 284, tmp_path, reader)
    assert result.status == STATUS_DONE
    assert not any("모서리" in note for note in result.notes)


def test_open_envelope_flap_sides_are_filled():
    """펼친 봉투의 뾰족한 덮개 양옆 빈 곳 (2026-11-05): 덮개 끝을 위 변으로 써서 그 변이 곧은 변이 아니고 빈 곳이 변 길이의
    45%보다 길어도, 깊은 세모꼴이고 꼭짓점이 이미지 안쪽이면 채운다. 같은 모양이 이미지 끝에 걸렸거나,
    한 변을 따라 긴 네모꼴 빈 곳(그림자·검은 띠)이면 채우지 않는다 (직접 만든 마스크)."""
    from types import SimpleNamespace

    import cv2

    from auto_image_editor.pipeline import fill_missing_corners

    def detection_for(flap_tip_y: int, body_top_y: int):
        """봉투 몸통(150~750, body_top_y~900)과 가운데가 flap_tip_y까지 올라간 세모 덮개의 문서 찾기 결과."""
        mask = np.zeros((1000, 900), dtype=np.uint8)
        envelope = np.array([[150, body_top_y], [450, flap_tip_y], [750, body_top_y], [750, 900], [150, 900]], dtype=np.int32)
        cv2.fillPoly(mask, [envelope], 255)
        quad = np.array([[150, flap_tip_y], [750, flap_tip_y], [750, 900], [150, 900]], dtype=np.float64)
        sides = {name: SimpleNamespace(valid=name != "top") for name in ("top", "right", "bottom", "left")}
        return SimpleNamespace(paper_mask=mask, quad=quad, sides=sides, rough_sides=())

    # 덮개 끝이 이미지 안쪽 (위 끝에서 50px ≈ 8.5mm) → 양옆 두 빈 곳을 채운다
    filled, count = fill_missing_corners(detection_for(50, 350), 0.0, PX_PER_MM)
    assert count == 2
    assert filled[120, 200] == 255 and filled[120, 700] == 255
    # 덮개 끝이 이미지 위 끝에 닿음 (꼭짓점을 믿을 수 없다) → 채우지 않는다
    _, count = fill_missing_corners(detection_for(0, 300), 0.0, PX_PER_MM)
    assert count == 0

    # 오른쪽 변을 따라 길게 빈 네모꼴 (종이 위 그림자 등) → 채우지 않는다.
    # 종이 마스크가 사각형 오른쪽·아래 변보다 1픽셀 짧아 변을 따라 틈이 붙어 있다 (틈이 감싸는 상자를 늘려 세모꼴로 보면 안 된다)
    mask = np.zeros((1000, 900), dtype=np.uint8)
    mask[100:900, 150:750] = 255
    mask[100:700, 650:750] = 0
    quad = np.array([[150, 100], [750, 100], [750, 900], [150, 900]], dtype=np.float64)
    sides = {name: SimpleNamespace(valid=True) for name in ("top", "right", "bottom", "left")}
    _, count = fill_missing_corners(SimpleNamespace(paper_mask=mask, quad=quad, sides=sides, rough_sides=()), 0.0, PX_PER_MM)
    assert count == 0


def test_envelope_chamfer_pair_is_kept_but_single_torn_corner_is_trimmable():
    """없어진 모서리를 얕은 자리(잘라 낼 수 있음)와 채울 자리로 나눌 때 (2026-11-08):
    같은 변 양 끝이 비슷한 세모꼴로 빈 곳(서류봉투의 비스듬히 깎인 덮개, 깊이 약 6mm)은 덮개 옆 빈 곳이라 모두 채워 덮개 끝까지 남기고,
    짝이 없는 큰 세모꼴(찢긴 모서리, 직사각형 변에서 가장 깊은 곳 약 17mm)은 두 변에서 10mm 안쪽 자리를 잘라 낼 수 있게 남긴다 (직접 만든 마스크)."""
    from types import SimpleNamespace

    import cv2

    from auto_image_editor.pipeline import split_missing_corners

    quad = np.array([[150, 100], [750, 100], [750, 900], [150, 900]], dtype=np.float64)
    sides = {name: SimpleNamespace(valid=True) for name in ("top", "right", "bottom", "left")}

    # 위 변 양 끝이 50px × 180px 세모꼴로 깎인 덮개
    mask = np.zeros((1000, 900), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[200, 100], [700, 100], [750, 280], [750, 900], [150, 900], [150, 280]], dtype=np.int32)], 255)
    filled, shallow, count = split_missing_corners(SimpleNamespace(paper_mask=mask, quad=quad, sides=sides, rough_sides=()), 0.0, PX_PER_MM, 10.0)
    assert count == 2
    assert shallow is None
    assert filled[110, 155] == 255 and filled[110, 745] == 255

    # 왼쪽 위 한 곳만 두 변 200px(약 34mm)로 찢긴 모서리
    mask = np.zeros((1000, 900), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[350, 100], [750, 100], [750, 900], [150, 900], [150, 300]], dtype=np.int32)], 255)
    filled, shallow, count = split_missing_corners(SimpleNamespace(paper_mask=mask, quad=quad, sides=sides, rough_sides=()), 0.0, PX_PER_MM, 10.0)
    assert count == 1
    assert shallow is not None and shallow[105, 160] > 0  # 꼭짓점 가까이(두 변에서 10mm 안)는 잘라 낼 수 있는 덮개
    assert filled[190, 240] == 255  # 두 변에서 10mm보다 깊은 자리는 종이로 채운다
    # 같은 모서리가 짝 없이 아주 깊으면(두 변 300px, 약 25mm) 돈봉투의 뾰족한 덮개 옆으로 보고 모두 채운다
    mask = np.zeros((1000, 900), dtype=np.uint8)
    cv2.fillPoly(mask, [np.array([[450, 100], [750, 100], [750, 900], [150, 900], [150, 400]], dtype=np.int32)], 255)
    filled, shallow, count = split_missing_corners(SimpleNamespace(paper_mask=mask, quad=quad, sides=sides, rough_sides=()), 0.0, PX_PER_MM, 10.0)
    assert count == 1 and shallow is None and filled[105, 160] == 255
