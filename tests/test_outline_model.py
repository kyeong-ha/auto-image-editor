"""문서 외곽 모형 맞추기(outline_model) 검사 (2026-11-01 1단계, 11-02 빠른 판). 아직 처리 흐름에는 쓰지 않으므로 이 모듈만 따로 본다.

지금 방식(paper_detector)이 외곽을 잘못 찾던 경우를 새 모형이 찾는지, 평범한 문서도 그대로 맞히는지 본다.
이미지는 실행할 때 만들고 저장소에 올리지 않는다.
"""

import json

import numpy as np
import pytest

from auto_image_editor.crop_planner import make_rotated_frame
from auto_image_editor.image_io import read_image
from auto_image_editor.outline_model import fit_outline, shadow_of
from auto_image_editor.paper_detector import polygon_to_mask
from auto_image_editor.pipeline import ScaleMapping, make_work_image
from tools.evaluate_outline import side_extremes, signed_errors, truth_outline
from tools.make_synthetic import SampleOptions, generate_sample, save_sample


def outline_errors(options: SampleOptions, seed: int, tmp_path) -> tuple:
    """합성 이미지를 만들어 새 모형으로 외곽을 맞추고, 정답과 변마다의 오차(mm)와 맞춘 결과를 돌려준다."""
    image, truth = generate_sample(options, seed=seed)
    path = tmp_path / "sample.jpg"
    save_sample(image, truth, path, 92)
    truth = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    loaded = read_image(path, 300)
    work = make_work_image(loaded.bgr, loaded.dpi, 150)
    mapping = ScaleMapping(loaded.bgr.shape, work.shape)
    px_per_mm = loaded.dpi / 25.4 / mapping.factor
    fit = fit_outline(work, px_per_mm)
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
