"""고르지 않은 조명 고치기(lighting_correction) 테스트."""

import numpy as np

from auto_image_editor.first_search_model import run_first_search, lighting_correction, to_lab

PX_PER_MM = 150 / 25.4


def make_scan(
    cover_value: float,
    paper_value: float,
    paper_box: tuple,
    falloff: float = 0.0,
    size: tuple = (900, 700),
    paper_shaded: bool = True,
) -> np.ndarray:
    """회색조 덮개 위에 종이(paper_box = x0, y0, x1, y1)가 놓인 작업 이미지 (BGR).

    falloff: 오른쪽으로 갈수록 이만큼 어두워짐 (0.25 = 오른쪽 끝에서 25% 어두움)
    paper_shaded: True면 종이도 함께 어두워지고(조명), False면 덮개만 어두워진다(덮개가 들뜬 경우)
    """
    height, width = size
    shade = 1 - falloff * np.linspace(0, 1, width, dtype=np.float32)[None, :]
    image = np.full((height, width), cover_value, dtype=np.float32) * shade
    paper = np.full((height, width), paper_value, dtype=np.float32)
    # CASE: 조명 → 종이도 같은 비율로 어두워진다
    if paper_shaded:
        paper = paper * shade
    x0, y0, x1, y1 = paper_box
    image[y0:y1, x0:x1] = paper[y0:y1, x0:x1]
    return np.repeat(np.clip(image, 0, 255).astype(np.uint8)[..., None], 3, axis=2)


def cover_lab(image: np.ndarray) -> np.ndarray:
    """왼쪽 위 덮개 색 (Lab)."""
    return to_lab(image)[:10, :10].reshape(-1, 3).mean(axis=0)


def test_uneven_lighting_is_flattened():
    """오른쪽이 25% 어두운 조명 → 고친 뒤 덮개 밝기가 좌우로 거의 같아진다."""
    image = make_scan(214, 190, (100, 100, 600, 800), falloff=0.25)
    lab = to_lab(image)
    correction = lighting_correction(lab, cover_lab(image), PX_PER_MM)
    assert correction is not None
    flat = lab - correction
    assert abs(float(flat[450, 5, 0] - flat[450, -5, 0])) < 2.0


def test_even_lighting_is_left_alone():
    """조명이 고르면 고치지 않는다."""
    image = make_scan(214, 190, (100, 100, 600, 800))
    assert lighting_correction(to_lab(image), cover_lab(image), PX_PER_MM) is None


def test_paper_cut_at_two_edges_is_not_lighting():
    """종이가 이미지 위·왼쪽 끝에 걸려 가장자리 절반이 종이여도, 종이를 조명 변화로 오인하지 않는다."""
    image = make_scan(150, 240, (0, 0, 600, 800))
    lab = to_lab(image)
    cover = to_lab(image)[-10:, -10:].reshape(-1, 3).mean(axis=0)
    assert lighting_correction(lab, cover, PX_PER_MM) is None


def test_lighting_on_paper_too_is_kept_in_detection():
    """조명 때문에 덮개와 종이가 함께 어두워지면 문서 찾기에서 고친 채로 찾는다."""
    image = make_scan(214, 200, (100, 100, 600, 800), falloff=0.25)
    assert run_first_search(image, PX_PER_MM, 0.5).lab_correction is not None


def test_cover_only_shading_is_not_corrected():
    """덮개만 어두워지고 종이는 고르면 조명으로 고치지 않는다 (고치면 종이에 없던 밝기 변화가 생긴다)."""
    image = make_scan(214, 200, (100, 100, 600, 800), falloff=0.25, paper_shaded=False)
    assert run_first_search(image, PX_PER_MM, 0.5).lab_correction is None
