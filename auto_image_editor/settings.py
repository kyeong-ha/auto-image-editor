"""처리 기준값 모음.

알고리즘의 기준값을 한곳에 모아 두어 결과를 보며 조정하기 쉽게 한다.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 결과 분류 이름 (폴더 이름으로도 쓰인다)
STATUS_DONE = "완료"
STATUS_REVIEW = "검수필요"
STATUS_ERROR = "오류"

# 넘버링 형식: 숫자 3~5자리 + (선택) -숫자 1자리
NUMBERING_PATTERN = re.compile(r"^\d{3,5}(-\d)?$")

# 처리할 수 있는 이미지 확장자
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp")


@dataclass
class Settings:
    """처리 기준값."""

    # 파일에 DPI 정보가 없거나 이상할 때 쓰는 해상도
    default_dpi: float = 300.0
    # 문서를 찾을 때 쓰는 축소 이미지의 해상도
    work_dpi: float = 150.0

    # 넘버링 주변에 남길 여백 (mm)
    numbering_margin_mm: float = 1.0
    # 넘버링 인식 결과를 믿을 최소 확신도 (0~1)
    numbering_min_score: float = 0.80
    # 넘버링 도장이 찍히는 모서리 구역: 가로 끝에서 이 폭, 세로 끝에서 이 높이 안 (mm)
    # (이 밖에서 찾은 숫자는 쪽번호·날짜 같은 본문 숫자일 수 있어 검수 대상으로 보낸다)
    numbering_zone_width_mm: float = 50.0
    numbering_zone_height_mm: float = 35.0
    # 넘버링 상자 한 변 바로 바깥(종이 위 1.5mm 띠)에서 종이 색이 아닌 부분이 이 비율을 넘으면
    # 포스트잇·검정 영역에 일부가 가려졌을 수 있어 검수 대상으로 보낸다
    numbering_surroundings_limit: float = 0.5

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

    # 그림자(경계선)로 판단할 최소 폭 (mm)
    shadow_min_width_mm: float = 0.5

    # 확인용 이미지의 긴 변 크기 (픽셀)
    review_image_size: int = 1600
