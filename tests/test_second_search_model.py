"""2차 탐색 모델(second_search_model, 문서 외곽 맞추기) 검사 (2026-11-01 1단계, 11-02 빠른 판·전체 세트 그림자 평가에서 찾은 문제).

1차 탐색 모델(first_search_model)이 외곽을 잘못 찾던 경우를 2차 탐색 모델이 찾는지, 평범한 문서도 그대로 맞히는지 본다.
이미지는 실행할 때 만들고 저장소에 올리지 않는다.
"""

import json
import random

import cv2
import numpy as np
import pytest

from auto_image_editor.crop_planner import make_rotated_frame
from auto_image_editor.geometry import Line
from auto_image_editor.image_io import read_image
from auto_image_editor.search_model_choice import band_verdict
from auto_image_editor.second_search_model import SideFit, run_second_search, lone_tilted_side, same_paper_outside, shadow_of
from auto_image_editor.first_search_model import polygon_to_mask
from auto_image_editor.pipeline import ScaleMapping, make_work_image
from tools.evaluate_search_models import side_extremes, signed_errors, truth_outline
from tools.make_synthetic import SampleOptions, generate_sample, make_mino, random_hard_options, random_options, save_sample


def outline_errors(options: SampleOptions, seed: int, tmp_path) -> tuple:
    """합성 이미지를 만들어 2차 탐색 모델로 외곽을 맞추고, 정답과 변마다의 오차(mm)와 맞춘 결과를 돌려준다."""
    image, truth = generate_sample(options, seed=seed)
    path = tmp_path / "sample.jpg"
    save_sample(image, truth, path, 92)
    truth = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    loaded = read_image(path, 300)
    work = make_work_image(loaded.bgr, loaded.dpi, 150)
    mapping = ScaleMapping(loaded.bgr.shape, work.shape)
    px_per_mm = loaded.dpi / 25.4 / mapping.factor
    fit = run_second_search(work, px_per_mm)
    # CASE: 사각형을 못 찾음 → 오차를 잴 수 없음
    if fit.quad is None:
        return None, fit
    frame = make_rotated_frame(work.shape, float(truth["paper_angle_deg"]))
    truth_mask, _ = truth_outline(truth, mapping, work.shape[:2])
    found = side_extremes(polygon_to_mask(fit.quad, work.shape[:2]), frame)
    return signed_errors(found, side_extremes(truth_mask, frame), px_per_mm), fit


@pytest.mark.parametrize("options, seed", [
    (SampleOptions(angle_deg=2.5, paper_color_name="white", background_color_name="mid_gray"), 3001),
    (SampleOptions(angle_deg=-11.0, paper_color_name="white_plain", background_color_name="white_same", low_contrast=True,
                   shadow_side="top"), 3002),
    (SampleOptions(angle_deg=1.0, shape="trapezoid_lr", paper_color_name="beige", background_color_name="dark_gray"), 3003),
    (SampleOptions(angle_deg=0.8, content_style="scenery", cut_sides=["bottom"], paper_color_name="gray",
                   background_color_name="light_gray", low_contrast=True, cover_gradient=1.0), 3004),
    (SampleOptions(angle_deg=-2.2, paper_color_name="mino", background_color_name="mino_similar", postit=True,
                   low_contrast=True, fibers=True, cover_gradient=1.0), 3008),
], ids=["보통", "흰종이_흰덮개_그림자", "사다리꼴", "그림_이미지끝_비슷한색", "미농지_포스트잇"])
def test_outline_is_found_within_one_millimeter(options, seed, tmp_path):
    """평범한 문서, 흰 덮개 위 흰 종이(한 변 그림자), 사다리꼴, 그림이 크고 종이가 이미지 끝에 걸린 비슷한 색 문서,
    덮개와 색이 비슷한 미농지에 다른 각도의 포스트잇(기울기를 포스트잇에 빼앗기지 않아야 함):
    네 변 모두 정답과 1mm 안이고 '확실'로 낸다."""
    errors, fit = outline_errors(options, seed, tmp_path)
    assert errors is not None, fit.reasons
    assert max(abs(value) for value in errors.values()) <= 1.0, errors
    assert fit.confident, fit.reasons


def test_shadow_color_rule():
    """그림자는 바탕 색을 어둡게만 한다: 회색 덮개의 그림자, 베이지 종이의 그림자는 그림자이고,
    누렇게 바랜 종이 끝(더 누래짐)과 다른 색 종이(갈색 봉투 덮개)는 그림자가 아니다."""
    gray_cover = np.array([80.0, 0.0, 1.0])
    beige_paper = np.array([90.0, 1.0, 14.0])
    assert shadow_of(np.array([60.0, 0.0, 0.8]), gray_cover)
    assert shadow_of(np.array([75.0, 0.8, 11.0]), beige_paper)
    assert not shadow_of(np.array([86.0, 1.0, 22.0]), beige_paper)
    assert not shadow_of(np.array([60.0, 8.0, 25.0]), gray_cover)
    assert not shadow_of(np.array([89.5, 1.0, 14.0]), beige_paper)


def options_from_set(set_seed: int, index: int, hard: bool = False, mino: bool = False) -> tuple:
    """합성 세트(tools.make_synthetic --seed set_seed)의 index번째 이미지와 같은 옵션·시드. 돌려주는 값: (옵션, 시드)"""
    seed = set_seed * 100000 + index
    rng = random.Random(seed)
    options = random_hard_options(index, rng) if hard else random_options(index, rng)
    # CASE: 미농지 세트
    if mino:
        options = make_mino(options, rng)
    return options, seed


@pytest.mark.parametrize("set_seed, index, hard, mino", [
    (101, 163, False, False),
    (61, 148, True, False),
    (72, 74, True, True),
    (93, 149, True, True),
], ids=["색있는덮개_바깥그림자", "검은덮개_스캐너띠", "미농지_조명으로갈린덮개", "미농지_작은종이_조명"])
def test_outline_regressions_from_full_sets(set_seed, index, hard, mino, tmp_path):
    """전체 세트 그림자 평가(2026-11-02)에서 1차 탐색 모델은 맞히고 2차 탐색 모델이 틀렸던 문서: 확실하다고 낸다면 네 변 모두 정답과 1mm 안.
    - 색이 있는 덮개 위 다른 색 종이의 바깥 그림자: 그림자를 종이로 넣지 않는다 (덮개에 진 그림자도 그림자로 본다)
    - 검은 덮개 + 조금 밝은 스캐너 띠: 띠 색을 덮개로 보고 검은 덮개를 종이로 본 사각형을 쓰지 않는다
    - 미농지 + 조명으로 두 가지로 갈린 덮개 색: 밝은 쪽 덮개를 종이로 보고 이미지 끝까지 종이라고 한 사각형을 쓰지 않는다
    - 이미지 전체를 종이로 본 사각형(세 변 이상이 이미지 끝)은 확실하지 않다
    """
    options, seed = options_from_set(set_seed, index, hard, mino)
    errors, fit = outline_errors(options, seed, tmp_path)
    # CASE: 확실하지 않음 → 처리 흐름은 1차 탐색 모델을 쓰므로 괜찮다
    if not fit.confident:
        return
    assert max(abs(value) for value in errors.values()) <= 1.0, errors


def test_printed_line_on_similar_paper_is_not_an_edge(tmp_path):
    """덮개와 색이 비슷한 미농지가 이미지 위쪽 끝에 걸리고 종이 위에 인쇄된 가로줄이 있으면, 그 줄을 위 변으로 잡지 않는다
    (줄 바깥도 같은 종이 색). 세트 hard_mino 73번의 104번 이미지와 같은 옵션."""
    options, seed = options_from_set(73, 104, hard=True, mino=True)
    errors, fit = outline_errors(options, seed, tmp_path)
    # CASE: 확실하다고 냄 → 위 변이 줄(종이 끝에서 약 13mm 안)이 아니라 이미지 끝이어야 한다
    if fit.confident:
        assert errors["top"] >= -1.0, errors


def test_same_paper_outside_rule():
    """바깥에서 덮개로 본 색이 종이 색 그대로이고 덮개 평균과 멀면 같은 종이다. 흰 덮개 위 흰 종이처럼 덮개 평균도 가까우면 아니다."""
    paper = np.array([91.9, -0.5, 5.8])
    cover = np.array([87.9, 1.3, 5.5])
    assert same_paper_outside(np.array([92.1, -0.5, 5.8]), paper, cover)
    assert not same_paper_outside(np.array([88.2, 1.2, 5.4]), paper, cover)
    assert not same_paper_outside(np.array([94.5, 0.0, 1.0]), np.array([95.0, 0.0, 1.2]), np.array([94.0, 0.0, 1.0]))
    assert not same_paper_outside(np.array([92.1, -0.5, 5.8]), paper, None)


def make_side(name: str, angle_deg: float, kind: str = "edge") -> SideFit:
    """기울기(종이 기울기와 같은 부호, 도)만 정한 변 하나 (확인용)."""
    radians = np.radians(angle_deg)
    # CASE 1: 위·아래 변 → 오른쪽을 향하는 방향
    if name in ("top", "bottom"):
        direction = np.array([np.cos(radians), -np.sin(radians)])
    # CASE 2: 왼쪽·오른쪽 변 → 아래를 향하는 방향
    else:
        direction = np.array([np.sin(radians), np.cos(radians)])
    return SideFit(name, kind, Line(np.zeros(2), direction))


def test_lone_tilted_side():
    """세 변이 같은 기울기이고 한 변만 크게 다르면 그 변을 알린다. 사다리꼴(두 변이 함께 기움)과 이미지 끝 변이 있는 사각형은 아니다."""
    sides = {name: make_side(name, 2.0) for name in ("top", "bottom", "left", "right")}
    assert lone_tilted_side(sides) is None
    sides["top"] = make_side("top", 5.2)
    assert lone_tilted_side(sides) == "top"
    trapezoid = {"top": make_side("top", 2.0), "bottom": make_side("bottom", 2.0), "left": make_side("left", 5.0), "right": make_side("right", -1.0)}
    assert lone_tilted_side(trapezoid) is None
    cut = dict(sides)
    cut["bottom"] = make_side("bottom", 0.0, "image_edge")
    assert lone_tilted_side(cut) is None


def test_band_between_two_outlines():
    """두 외곽 사이 띠: 종이에 진 그림자·덮개에 진 그림자는 그림자, 종이 색은 종이, 덮개 색은 덮개, 둘 다 아니면 알 수 없음."""
    paper = np.array([92.0, 0.0, 3.0])
    cover = np.array([60.0, -1.0, -9.0])
    assert band_verdict(np.array([75.0, 0.0, 2.4]), paper, cover) == "shadow"
    assert band_verdict(np.array([45.0, -0.8, -7.0]), paper, cover) == "shadow"
    assert band_verdict(np.array([91.0, 0.2, 3.2]), paper, cover) == "paper"
    assert band_verdict(np.array([61.0, -1.0, -8.5]), paper, cover) == "cover"
    assert band_verdict(np.array([80.0, 20.0, 30.0]), paper, cover) == "unknown"
    # 흰 덮개 위 회색 종이: 덮개 그림자가 종이와 같은 색이면 종이인지 그림자인지 알 수 없다
    gray_paper = np.array([77.8, -1.2, 2.4])
    white_cover = np.array([97.4, -2.2, 3.0])
    assert band_verdict(np.array([77.7, -1.6, 2.3]), gray_paper, white_cover) == "unknown"


def test_enclosed_by_paper_rule():
    """종이 여백에 둘러싸인 '종이 색이 아닌 영역'(그림)은 둘러싸였다고 보고, 외곽 끝까지 이어진 영역(덮개·틈)은 아니라고 본다."""
    from auto_image_editor.search_model_choice import enclosed_by_paper

    px_per_mm = 6.0
    lab = np.zeros((300, 300, 3), dtype=np.float32)
    lab[..., 0] = 90.0  # 종이
    lab[100:200, 100:200, 0] = 60.0  # 종이 안의 그림 (덮개와 같은 밝기)
    outline_quad = np.array([[20.0, 20.0], [280.0, 20.0], [280.0, 280.0], [20.0, 280.0]])
    paper_color = np.array([90.0, 0.0, 0.0])
    seed = np.zeros((300, 300), dtype=bool)
    seed[100:110, 120:180] = True
    assert enclosed_by_paper(seed, outline_quad, lab, paper_color, px_per_mm)
    lab[100:110, 20:100, 0] = 60.0  # 그림이 왼쪽 외곽 끝까지 이어짐 (덮개와 이어진 틈)
    assert not enclosed_by_paper(seed, outline_quad, lab, paper_color, px_per_mm)


def test_printed_line_boundary_rule():
    """흰 종이 위 인쇄된 테두리 선(글자만큼 진함)을 종이 끝으로 잡은 사각형은 네 변 모두 인쇄된 선으로 보고,
    진짜 종이 끝(바깥이 흰 덮개)이나 옅은 그림자 선을 종이 끝으로 잡은 사각형은 그렇게 보지 않는다.
    (생성기 이미지는 운영체제 글꼴에 따라 달라져, 그리지 않고 직접 만든 이미지로 본다)"""
    from types import SimpleNamespace

    from auto_image_editor.search_model_choice import printed_line_boundary_sides
    from auto_image_editor.first_search_model import to_lab

    px_per_mm = 150 / 25.4
    image = np.full((1300, 1000, 3), 244, dtype=np.uint8)  # 흰 덮개와 흰 종이 (거의 같은 색)
    # 종이 끝에서 5mm 안쪽(종이 끝은 100px)의 1mm 굵기 테두리 선
    frame = (130, 130, 870, 1170)
    cv2.rectangle(image, frame[:2], frame[2:], (30, 30, 30), 6)
    # 안쪽 글자 (글자만큼 진한 잉크)
    for row in range(220, 1050, 40):
        for column in range(200, 780, 30):
            cv2.rectangle(image, (column, row), (column + 18, row + 14), (35, 35, 35), -1)
    image = cv2.GaussianBlur(image, (0, 0), 0.8)

    def detection_with(quad):
        """사각형과 조명 보정 없는 Lab 변환만 가진 문서 찾기 결과."""
        return SimpleNamespace(quad=np.asarray(quad, dtype=np.float64), corrected_lab=lambda bgr: to_lab(bgr))

    inner = frame[0] + 3
    at_frame = [[inner, inner], [frame[2] - 3, inner], [frame[2] - 3, frame[3] - 3], [inner, frame[3] - 3]]
    assert sorted(printed_line_boundary_sides(detection_with(at_frame), image, px_per_mm)) == ["bottom", "left", "right", "top"]
    at_paper_edge = [[100, 100], [900, 100], [900, 1200], [100, 1200]]
    assert printed_line_boundary_sides(detection_with(at_paper_edge), image, px_per_mm) == []
    # 같은 자리의 선이 옅은 그림자(종이보다 조금 어두움)이면 인쇄된 선이 아니다
    light = np.full_like(image, 244)
    cv2.rectangle(light, frame[:2], frame[2:], (175, 175, 175), 6)
    light[220:1050, 200:780] = image[220:1050, 200:780]
    assert printed_line_boundary_sides(detection_with(at_frame), light, px_per_mm) == []


def test_printed_band_at_paper_edge_is_kept():
    """복사본처럼 종이 끝 안쪽이 고르게 진한 띠는 종이로 보아 띠 바깥 끝까지의 거리를 돌려주고,
    종이 끝에서 멀어질수록 옅어지는 그림자 띠는 그렇게 보지 않는다 (직접 만든 이미지)."""
    from auto_image_editor.edge_bands import printed_band_width_mm
    from auto_image_editor.first_search_model import to_lab

    px_per_mm = 150 / 25.4
    cover = (160, 160, 158)
    image = np.full((900, 900, 3), cover, dtype=np.uint8)
    paper = (100, 100, 800, 800)  # 종이 끝
    cv2.rectangle(image, paper[:2], (paper[2] - 1, paper[3] - 1), (244, 243, 238), -1)
    band_px = int(round(4.0 * px_per_mm))
    image[paper[1]:paper[3], paper[0]:paper[0] + band_px] = (45, 45, 45)  # 왼쪽 4mm 복사본 띠
    image = cv2.GaussianBlur(image, (0, 0), 0.8)
    lab = to_lab(image)
    cover_lab = to_lab(np.array([[cover]], dtype=np.uint8))[0, 0].astype(np.float64)
    inner_left = paper[0] + band_px
    quad = np.array([[inner_left, paper[1]], [paper[2], paper[1]], [paper[2], paper[3]], [inner_left, paper[3]]], dtype=np.float64)
    width = printed_band_width_mm(lab, quad, "left", cover_lab, px_per_mm)
    assert width is not None and abs(width - 4.0) < 0.6

    # 같은 자리가 종이 끝으로 갈수록 진해지는 그림자 (종이 밝기의 60% 안팎)이면 띠가 아니다
    shadow = np.full((900, 900, 3), cover, dtype=np.float32)
    shadow[paper[1]:paper[3], paper[0]:paper[2]] = (244, 243, 238)
    ramp = np.linspace(0.55, 1.0, band_px, dtype=np.float32)
    shadow[paper[1]:paper[3], paper[0]:paper[0] + band_px] *= ramp[None, :, None]
    shadow = cv2.GaussianBlur(np.clip(shadow, 0, 255).astype(np.uint8), (0, 0), 0.8)
    assert printed_band_width_mm(to_lab(shadow), quad, "left", cover_lab, px_per_mm) is None


def test_neighbor_band_reaches_moved_corner():
    """왼쪽 변을 복사본 띠 바깥 끝으로 옮기면, 아래 변 바깥 띠(그림자)도 새 왼쪽 아래 꼭짓점까지 늘어난다
    (늘리지 않으면 그 모서리가 여백으로 잡혀 검수필요가 되었다)."""
    from auto_image_editor.edge_bands import slide_band_to_moved_corners

    shape = (400, 400)
    old_quad = np.array([[100, 50], [350, 50], [350, 300], [100, 300]], dtype=np.float64)
    new_quad = np.array([[80, 50], [350, 50], [350, 300], [80, 300]], dtype=np.float64)  # 왼쪽 변을 20px 옮김
    bottom_band = np.zeros(shape, dtype=np.uint8)
    bottom_band[301:320, 100:351] = 255  # 옛 아래 변 바로 바깥 띠 (옛 왼쪽 꼭짓점에서 끝남)
    extended = slide_band_to_moved_corners(bottom_band, old_quad, "bottom", {"left": 20.0}, polygon_to_mask(new_quad, shape))
    assert extended[310, 85] == 255 and extended[310, 99] == 255  # 옛·새 꼭짓점 사이
    assert extended[310, 70] == 0  # 새 꼭짓점 바깥으로는 늘리지 않는다
    assert extended[200, 90] == 0  # 새 종이(옮긴 띠) 안은 띠가 아니다
    # 마주 보는 변(아래)만 옮기면 위 변 띠는 늘리지 않는다
    top_band = np.zeros(shape, dtype=np.uint8)
    top_band[30:49, 100:351] = 255
    unchanged = slide_band_to_moved_corners(top_band, old_quad, "top", {"bottom": 20.0}, polygon_to_mask(new_quad, shape))
    assert np.array_equal(unchanged, cv2.bitwise_and(top_band, cv2.bitwise_not(polygon_to_mask(new_quad, shape))))


def test_rough_edge_is_measured_and_told_apart():
    """심하게 울퉁불퉁한 변은 실제 종이 끝을 따라 재어 울퉁불퉁하다고 보고, 곧은 변·홈 하나·종이 끝 가까이의 무늬는
    울퉁불퉁하다고 보지 않는다 (2026-11-07, 직접 만든 이미지)."""
    from auto_image_editor.first_search_model import to_lab
    from auto_image_editor.rough_edges import measure_paper_edge, outward_normal, rough_profile

    px_per_mm = 150 / 25.4
    width, height = 1100, 1300
    left, right, top, bottom = 150, 950, 150, 1150
    columns = np.arange(left, right)
    wave = (np.sin(columns / (40 * px_per_mm) * 2 * np.pi) + 0.6 * np.sin(columns / (23 * px_per_mm) * 2 * np.pi + 1.0))
    depth_px = ((wave - wave.min()) / np.ptp(wave) * 4.0 * px_per_mm).astype(int)  # 위 변이 0~4mm 들어감
    image = np.full((height, width, 3), (120, 125, 130), dtype=np.uint8)
    image[top:bottom, left:right] = (240, 240, 236)
    for offset, column in enumerate(columns):
        image[top:top + depth_px[offset], column] = (120, 125, 130)
    image[bottom - 60:bottom - 40, left + 300:left + 360] = (120, 125, 130)  # 아래 변 가까이 덮개 색 얼룩 하나 (홈처럼)
    for x in range(left + 20, right - 20, 30):  # 왼쪽 변 안쪽 8.5mm에 빨간 점 줄 (돈봉투 마름모 무늬처럼)
        cv2.circle(image, (left + int(8.5 * px_per_mm), top + 40 + (x - left)), 6, (40, 40, 200), -1)
    image = cv2.GaussianBlur(image, (0, 0), 0.8)
    lab = to_lab(image)
    middle = top + 2.0 * px_per_mm  # 찾은 위 변: 울퉁불퉁한 끝의 가운데쯤 곧은 선
    quad = np.array([[left, middle], [right, middle], [right, bottom], [left, bottom]], dtype=np.float64)
    center = quad.mean(axis=0)
    results = {}
    for name, (first, second) in {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}.items():
        normal = outward_normal(quad[first], quad[second], center)
        _, edges, _, _ = measure_paper_edge(lab, quad[first], quad[second], normal, px_per_mm)
        results[name] = rough_profile(edges)
    assert results["top"] is not None
    assert 3.0 <= float(np.ptp(np.percentile(results["top"], [5, 95]))) <= 4.5
    assert results["right"] is None and results["bottom"] is None and results["left"] is None


def test_gradient_cover_band_is_seen_as_cover_at_corners():
    """덮개가 위로 갈수록 밝아져 종이 색에 가까워짐: 찾은 종이 위 변 바깥 띠는 모서리에서 이웃 변 바깥 덮개와 이어지므로 덮개다.
    같은 자리가 종이(위 변이 종이 안의 선)이면 이웃 변 바깥 덮개와 이어지지 않는다 (2026-11-07, 직접 만든 이미지)."""
    from auto_image_editor.search_model_choice import band_continues_cover_at_corners
    from auto_image_editor.first_search_model import to_lab

    px_per_mm = 150 / 25.4
    height, width = 1200, 1000
    ramp = np.linspace(232, 120, height, dtype=np.float32)[:, None, None]  # 위쪽 덮개는 거의 흰색
    image = np.repeat(np.repeat(ramp, width, axis=1), 3, axis=2)
    image[300:1100, 150:850] = (244, 242, 236)  # 종이
    lab = to_lab(np.clip(image, 0, 255).astype(np.uint8))
    paper = np.median(lab[500:900, 300:700].reshape(-1, 3), axis=0)
    quad = np.array([[150, 300], [850, 300], [850, 1100], [150, 1100]], dtype=np.float64)
    assert band_continues_cover_at_corners(lab, quad, "top", paper, px_per_mm)
    inner = np.array([[150, 500], [850, 500], [850, 1100], [150, 1100]], dtype=np.float64)  # 위 변이 종이 안쪽 선
    assert not band_continues_cover_at_corners(lab, inner, "top", paper, px_per_mm)


def test_paper_teeth_on_light_cover_are_not_content():
    """밝은 덮개 사이로 튀어나온 갈색 종이 이빨은 울퉁불퉁한 종이 끝 띠 안에서 덮개에 닿아 글자로 보지 않고,
    종이 끝 가까이(덮개에 닿지 않음)의 글자는 글자로 본다 (2026-11-07, 직접 만든 이미지)."""
    from auto_image_editor.content_detector import detect_content_points

    px_per_mm = 150 / 25.4
    image = np.full((600, 600, 3), (225, 228, 230), dtype=np.uint8)  # 밝은 회색 덮개
    paper = np.zeros((600, 600), dtype=np.uint8)
    paper[100:500, 100:450] = 255
    for y in range(110, 490, 12):  # 오른쪽 변에 폭 1mm 남짓 이빨이 2~3mm 튀어나옴
        paper[y:y + 6, 450:450 + 12 + (y % 5)] = 255
    image[paper > 0] = (70, 110, 150)  # 갈색 종이 (BGR)
    cv2.rectangle(image, (380, 300), (436, 312), (20, 20, 20), -1)  # 종이 끝 2mm 안쪽 글자
    cv2.rectangle(image, (150, 150), (300, 162), (20, 20, 20), -1)  # 본문 글자
    zone = np.zeros_like(paper)
    zone[90:510, 430:480] = 255  # 오른쪽 변의 종이 끝 띠
    points = detect_content_points(image, paper, {}, 0.0, px_per_mm, rough_zone=zone)
    assert len(points) and 430 <= points[:, 0].max() < 445
