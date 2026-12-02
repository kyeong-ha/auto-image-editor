"""settings.txt(사용자가 기준값을 바꾸는 파일) 읽기를 검사한다."""

import re
from dataclasses import fields
from pathlib import Path

from auto_image_editor.settings import Settings, load_settings

TEMPLATE = Path(__file__).resolve().parents[1] / "settings.txt"


def test_template_matches_defaults():
    """배포용 settings.txt에 적힌 이름과 기본값이 프로그램의 기본값과 같아야 한다."""
    defaults = {item.name: getattr(Settings(), item.name) for item in fields(Settings)}
    listed = re.findall(r"^# (\w+) = (\S+)$", TEMPLATE.read_text(encoding="utf-8"), flags=re.MULTILINE)
    assert listed, "settings.txt에 설정 줄이 없음"
    for name, value in listed:
        assert name in defaults, name
        default = defaults[name]
        # CASE: 참/거짓 값은 글자로 비교
        if isinstance(default, bool):
            assert value == str(default).lower(), name
        # CASE: 숫자 값은 숫자로 비교
        else:
            assert float(value) == float(default), name


def test_default_processes_one_file_at_a_time():
    """기본은 한 번에 한 장씩 처리한다 (메모리 4GB PC 대비, 2026-12-02)."""
    assert Settings().worker_count == 1


def test_template_keeps_defaults():
    """배포용 settings.txt는 모든 줄이 막혀 있어 기본값 그대로 동작한다."""
    settings, messages = load_settings(TEMPLATE)
    assert settings == Settings()
    assert messages == []


def test_changed_values_and_bad_lines(tmp_path):
    """바꾼 값은 적용하고, 잘못 적은 줄은 무시하며 안내한다."""
    path = tmp_path / "settings.txt"
    path.write_text(
        "numbering_min_score = 0.9   # 더 엄격하게\n"
        "worker_count = 2\n"
        "use_adjacent_sides = false\n"
        "max_angle_deg = 크게\n"
        "unknown_name = 3\n"
        "이상한 줄\n",
        encoding="utf-8",
    )
    settings, messages = load_settings(path)
    assert settings.numbering_min_score == 0.9
    assert settings.worker_count == 2
    assert settings.use_adjacent_sides is False
    assert settings.max_angle_deg == Settings().max_angle_deg
    assert len(messages) == 6


def test_missing_file_uses_defaults(tmp_path):
    """설정 파일이 없으면 기본값을 쓴다."""
    settings, messages = load_settings(tmp_path / "없음.txt")
    assert settings == Settings()
    assert messages == []


def test_ansi_encoded_file(tmp_path):
    """메모장에서 ANSI(cp949)로 저장한 설정 파일도 읽는다."""
    path = tmp_path / "settings.txt"
    path.write_bytes("# 넘버링 확신도\nnumbering_min_score = 0.85\n".encode("cp949"))
    settings, _ = load_settings(path)
    assert settings.numbering_min_score == 0.85


def test_renamed_setting_is_read_with_old_name(tmp_path):
    """이름이 바뀐 설정(use_outline_model → use_second_search_model)은 옛 이름으로 적어도 새 이름으로 읽고 알린다."""
    path = tmp_path / "settings.txt"
    path.write_text("use_outline_model = false\n", encoding="utf-8")
    settings, messages = load_settings(path)
    assert settings.use_second_search_model is False
    assert any("use_second_search_model" in message for message in messages)
