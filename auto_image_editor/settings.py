"""처리 기준값 모음.

알고리즘의 기준값을 한곳에 모아 두어 결과를 보며 조정하기 쉽게 한다.
프로그램 폴더의 settings.txt에 "이름 = 값"을 적으면 다시 빌드하지 않고도 기준값을 바꿀 수 있다.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, fields
from pathlib import Path

# 결과 분류 이름 (폴더 이름으로도 쓰인다)
STATUS_DONE = "완료"
STATUS_REVIEW = "검수필요"
STATUS_ERROR = "오류"

# 넘버링 형식: 숫자 3~5자리 + (선택) -숫자 1자리
NUMBERING_PATTERN = re.compile(r"^\d{3,5}(-\d)?$")

# 처리할 수 있는 이미지 확장자
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")

# 기준값을 바꿀 때 쓰는 설정 파일 (ScanCropper.exe와 같은 폴더)
SETTINGS_FILE_NAME = "settings.txt"

# 이름이 바뀐 설정: 예전 settings.txt에 적힌 옛 이름도 새 이름으로 읽는다 (옛 이름 → 새 이름)
RENAMED_SETTINGS = {
    "use_outline_model": "use_second_search_model",  # 2026-11-07: 외곽 모형 → 2차 탐색 모델
}


@dataclass
class Settings:
    """처리 기준값."""

    # 파일에 DPI 정보가 없거나 이상할 때 쓰는 해상도
    default_dpi: float = 300.0
    # DPI 정보가 없거나 이상한데 이미지가 작으면(긴 변이 이 픽셀 수 미만) 스캐너 출력이 아니라 줄인 사본으로 보고,
    # 긴 변을 아래 길이(mm)로 가정해 해상도를 어림한다 (0이면 어림하지 않고 default_dpi를 쓴다).
    # 2026-11-10 실제 스캔: 970×686·382×512픽셀 사본을 300dpi로 보아 mm 기준(덮개 띠 10mm, 포스트잇 크기 8mm 등)이 실제의 3~7배가 됐다
    small_image_max_px: int = 1500
    small_image_assumed_long_mm: float = 297.0
    # 문서를 찾을 때 쓰는 축소 이미지의 해상도
    work_dpi: float = 150.0

    # 넘버링 주변에 남길 여백 (mm)
    numbering_margin_mm: float = 1.0
    # 넘버링 인식 결과를 믿을 최소 확신도 (0~1)
    numbering_min_score: float = 0.80
    # 넘버링을 찾는 영역: 문서 우측 하단에서 문서 폭의 이 비율, 문서 높이의 이 비율 안 (0~1)
    # (우측 하단만 찾는다. 문서 크기에 대한 비율이라 가로 문서·다른 종이 크기에도 같은 자리를 본다)
    numbering_search_width_ratio: float = 0.40
    numbering_search_height_ratio: float = 0.25
    # 넘버링 도장이라고 믿을 모서리 구역: 문서 우측 하단에서 문서 폭의 이 비율, 문서 높이의 이 비율 안 (0~1)
    # (찾는 영역 안이어도 이 구역 밖에서 찾은 숫자는 쪽번호·날짜 같은 본문 숫자일 수 있어 검수 대상으로 보낸다)
    numbering_zone_width_ratio: float = 0.25
    numbering_zone_height_ratio: float = 0.15
    # 넘버링 상자 한 변 바로 바깥(종이 위 1.5mm 띠)에서 종이 색이 아닌 부분이 이 비율을 넘으면
    # 포스트잇·검정 영역에 일부가 가려졌을 수 있어 검수 대상으로 보낸다
    numbering_surroundings_limit: float = 0.5
    # 우측 하단 모서리 구역(넘버링이 보통 찍히는 곳)에서 종이 색이 아닌 큰 덩어리(검정 영역·포스트잇 등)가
    # 이 비율을 넘으면 진짜 넘버링이 그 안에 가려졌을 수 있어 검수 대상으로 보낸다
    numbering_hidden_corner_limit: float = 0.1

    # 두 변을 평행(또는 수직)으로 볼 각도 차이 한계 (도)
    parallel_tolerance_deg: float = 2.0
    # 평행한 두 변이 없을 때, 서로 수직인 이웃한 두 변도 기울기 기준으로 쓸지
    use_adjacent_sides: bool = True
    # 이 각도보다 많이 기울었으면 검수 대상으로 보낸다 (도)
    max_angle_deg: float = 32.0
    # 곧은 변의 각도가 기울기 기준과 이만큼 넘게 다르면 검수 대상으로 보낸다 (겹친 문서·심한 사다리꼴, 도)
    side_mismatch_deg: float = 3.0

    # 글자 때문에 여백이 남을 때 기울기를 다시 맞춰 볼 범위와 간격 (도)
    # (기울기 측정 오차를 더해도 허용 오차 1° 안에 들도록 0.8°로 둔다)
    angle_search_range_deg: float = 0.8
    angle_search_step_deg: float = 0.1

    # 자를 때 종이 끝에서 안쪽으로 더 깎는 폭 (가장자리 잡티 제거용, mm)
    edge_inset_mm: float = 0.1
    # 찾은 문서 바깥까지 잘라 결과에 여백(종이가 아닌 곳)이 이 거리(mm) 이상 남으면 검수 대상으로 보낸다
    # (문서 밖 얼룩·글자를 내용으로 봤거나 문서 외곽을 잘못 찾은 경우. 찢어진 모서리·사다리꼴 날개·펼쳐진 봉투 덮개처럼
    #  문서 모양 때문에 어쩔 수 없이 남는 여백은 세지 않고 완료로 처리한다)
    margin_review_mm: float = 1.5
    # 변을 따라 남는 덮개 띠 줄이기: 종이 끝이 휘거나 기울거나 찢겨 변을 따라 남는 덮개(종이 바깥과 이어진 덮개) 중 종이 끝에서
    # 이 거리(mm) 안쪽 자리는, 내용(글자·표)이 없으면 종이를 그만큼까지 잘라 문서에 맞춘다. 내용 때문에 자를 수 없는 자리는 여백으로 둔다.
    # 접히거나 찢어진 모서리는 종이로 채워 계산해 모서리 세모 덮개는 남는다 (2026-11-08 요구사항 R3-16. 0이면 예전처럼 줄 종이의 10% 넘는 여백만 잘라 냄)
    edge_trim_max_mm: float = 10.0

    # 그림자(경계선)로 판단할 최소 폭 (mm)
    shadow_min_width_mm: float = 0.5
    # 종이와 여백의 색 차이 점수(여백 색 흔들림의 몇 배인지)가 이보다 작으면 문서 외곽을 믿기 어려워 검수 대상으로 보낸다
    # (미농지가 여백과 거의 같은 색일 때. 점수 2.5는 색 차이 ΔE 약 4~5에 해당)
    low_contrast_review_score: float = 2.5

    # 1차 탐색 모델(색으로 종이를 가려냄) 다음에 2차 탐색 모델(곧은 변 네 개로 둘러싸인 사각형을 직접 맞춤)도 돌려,
    # 확실하고 1차 결과보다 낫다고 확인되면 그 외곽·기울기를 쓴다 (예전 이름 use_outline_model)
    use_second_search_model: bool = True

    # 확인용 이미지의 긴 변 크기 (픽셀)
    review_image_size: int = 1600

    # 동시에 처리할 파일 수 (0이면 자동: CPU 코어 수보다 하나 적게, 최대 4).
    # 파일 1장 처리에 메모리 약 0.5GB. 쓰는 PC의 메모리가 4GB일 수 있어 기본은 1장씩 (2026-12-02 사용자 결정).
    # 메모리가 8GB 이상이면 settings.txt에서 2~4로 늘려 더 빨리 처리할 수 있다
    worker_count: int = 1


def settings_file_path() -> Path:
    """설정 파일 위치: exe로 실행하면 exe 옆, 파이썬으로 실행하면 저장소 최상위 폴더."""
    # CASE 1: exe로 묶어 실행 중
    if getattr(sys, "frozen", False):
        return Path(sys.executable).with_name(SETTINGS_FILE_NAME)
    # CASE 2: 파이썬으로 실행 중
    return Path(__file__).resolve().parents[1] / SETTINGS_FILE_NAME


def parse_setting_value(text: str, default):
    """설정 파일의 값 글자를 기본값과 같은 종류(참/거짓, 정수, 실수)로 바꾼다. 바꿀 수 없으면 ValueError."""
    # CASE 1: 참/거짓 값
    if isinstance(default, bool):
        lowered = text.lower()
        # CASE: 참으로 읽히는 글자
        if lowered in ("true", "1", "yes", "예", "켜기"):
            return True
        # CASE: 거짓으로 읽히는 글자
        if lowered in ("false", "0", "no", "아니오", "끄기"):
            return False
        raise ValueError(text)
    # CASE 2: 정수 값
    if isinstance(default, int):
        value = int(text)
    # CASE 3: 실수 값
    else:
        value = float(text)
    # CASE: 음수는 어떤 기준값에도 맞지 않음
    if value < 0:
        raise ValueError(text)
    return value


def load_settings(path: Path | None = None) -> tuple:
    """설정 파일이 있으면 읽어 기본값을 바꾼다.

    파일 형식: 한 줄에 "이름 = 값". #으로 시작하는 줄과 # 뒤의 글자는 설명으로 보고 무시한다.
    돌려주는 값: (Settings, 화면·기록에 보여 줄 안내 문장 목록)
    """
    path = path or settings_file_path()
    settings = Settings()
    messages = []
    # CASE: 설정 파일이 없음 → 기본값 그대로
    if not path.exists():
        return settings, messages
    defaults = {item.name: getattr(settings, item.name) for item in fields(Settings)}
    raw = path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:  # 메모장에서 ANSI(한국어 Windows 기본 인코딩)로 저장한 파일
        content = raw.decode("cp949", errors="replace")
    for line_number, raw_line in enumerate(content.splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        # CASE: 빈 줄이나 설명 줄 → 건너뜀
        if not line:
            continue
        # CASE: "이름 = 값" 형식이 아님
        if "=" not in line:
            messages.append(f"settings.txt {line_number}번째 줄을 이해할 수 없어 무시함: {raw_line.strip()}")
            continue
        name, value_text = (part.strip() for part in line.split("=", 1))
        # CASE: 이름이 바뀐 설정의 옛 이름 → 새 이름으로 읽고 알린다
        if name in RENAMED_SETTINGS:
            messages.append(f"settings.txt {line_number}번째 줄: '{name}'은(는) 이름이 '{RENAMED_SETTINGS[name]}'(으)로 바뀌어 새 이름으로 읽음")
            name = RENAMED_SETTINGS[name]
        # CASE: 없는 설정 이름
        if name not in defaults:
            messages.append(f"settings.txt {line_number}번째 줄: 알 수 없는 이름 '{name}' (무시함)")
            continue
        try:
            value = parse_setting_value(value_text, defaults[name])
        except ValueError:  # 숫자가 아니거나 음수 등
            messages.append(f"settings.txt {line_number}번째 줄: '{name}'의 값 '{value_text}'을(를) 읽을 수 없어 기본값 {defaults[name]} 사용")
            continue
        setattr(settings, name, value)
        # CASE: 기본값과 다른 값 → 바뀐 설정으로 알린다
        if value != defaults[name]:
            messages.append(f"설정 변경: {name} = {value} (기본값 {defaults[name]})")
    return settings, messages
