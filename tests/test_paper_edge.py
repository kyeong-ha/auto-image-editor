"""종이 끝 찾기 보조 함수 테스트: 그림자 속에서 종이가 시작되는 위치 찾기."""

import numpy as np

from auto_image_editor.first_search_model import first_run, paper_start_from_inside, tapers_from_side


def flags(text: str) -> np.ndarray:
    """'P'는 종이 색, '.'는 종이 색이 아님 (왼쪽이 바깥, 오른쪽이 안쪽)."""
    return np.array([character == "P" for character in text])


def test_same_as_first_run_without_shadow():
    """그림자가 없는 보통 문서는 바깥부터 찾던 결과와 같다."""
    line = flags("......PPPPPPPPPP")
    assert paper_start_from_inside(line, 0, 3) == first_run(line, 0, 3) == 6


def test_ignores_paper_coloured_shadow_outside():
    """여백 위 그림자가 종이 색과 비슷해져 바깥에 종이 색이 잠깐 나와도, 안쪽에서 끊긴 곳 뒤를 종이 시작으로 본다."""
    line = flags("..PPPP....PPPPPPPPPP")
    assert first_run(line, 0, 3) == 2  # 예전 방식: 그림자를 종이로 착각
    assert paper_start_from_inside(line, 0, 3) == 10


def test_short_break_inside_paper_is_not_a_gap():
    """종이 안의 짧은 끊김(글자)은 종이 끝으로 보지 않는다."""
    line = flags("....PPPP..PPPPPPPP")
    assert paper_start_from_inside(line, 0, 3) == 4


def test_no_paper_returns_minus_one():
    """종이 색이 없으면 -1."""
    assert paper_start_from_inside(flags("........"), 0, 3) == -1


def test_line_inside_paper_is_not_a_shadow_gap():
    """끊긴 곳 바깥에 확실한 종이가 길게 있으면, 그 끊김은 종이 안의 가는 선·글자 줄이라 종이 끝을 옮기지 않는다."""
    line = flags("....PPPPPPPPPPPP....PPPPPPPP")
    real = line.copy()
    assert paper_start_from_inside(line, 0, 3) == 20  # 확실한 종이 표시가 없으면 선 안쪽으로 옮겨진다
    assert paper_start_from_inside(line, 0, 3, real, 6) == 4


def test_short_fake_paper_in_shadow_is_still_skipped():
    """그림자가 종이 색을 지나며 생긴 가짜 종이 구간은 확실한 종이로 길게 이어지지 않아 계속 건너뛴다."""
    line = flags("..PPPP....PPPPPPPPPP")
    real = flags("...PP.....PPPPPPPPPP")
    assert paper_start_from_inside(line, 0, 3, real, 6) == 10


def test_open_envelope_flap_tapers_from_the_side_end():
    """펼친 돈봉투 덮개처럼 변 끝(모서리)에서 시작해 크게 벌어지는 외곽선은 같은 종이가 좁아지는 모양이다."""
    px_per_mm = 150 / 25.4
    offsets = np.linspace(0, 30 * px_per_mm, 50)
    assert tapers_from_side(offsets, offsets * 1.2, px_per_mm)


def test_attached_second_sheet_does_not_taper():
    """붙어 있는 다른 종이의 변은 거의 나란히(기울기 차이 작게) 이어진다 → 좁아지는 모양이 아니다."""
    px_per_mm = 150 / 25.4
    offsets = np.linspace(0, 30 * px_per_mm, 50)
    assert not tapers_from_side(offsets, 8 * px_per_mm + offsets * 0.1, px_per_mm)
    assert not tapers_from_side(offsets, offsets * 0.15, px_per_mm)
