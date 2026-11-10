"""우측 하단 모서리 구역의 '넘버링을 가릴 수 있는 덩어리' 비율 테스트 (검정 영역·포스트잇만 세고, 얼룩·덮개 틈은 세지 않는다)."""

import cv2
import numpy as np

from auto_image_editor.first_search_model import BackgroundModel, PaperDetection, to_lab
from auto_image_editor.pipeline import hidden_area_in_main_corner
from auto_image_editor.settings import Settings

PX_PER_MM = 4.0
PAPER_BGR = (235, 240, 242)
COVER_BGR = (70, 70, 72)


def make_scene(paper_box: tuple, shape: tuple = (600, 480)) -> tuple:
    """덮개 위에 종이 한 장이 놓인 작업 이미지와 문서 찾기 결과를 만든다. paper_box = (x0, y0, x1, y1)."""
    height, width = shape
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:] = COVER_BGR
    x0, y0, x1, y1 = paper_box
    image[y0:y1, x0:x1] = PAPER_BGR
    paper_mask = np.zeros((height, width), dtype=np.uint8)
    paper_mask[y0:y1, x0:x1] = 255
    quad = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    paper_lab = to_lab(np.array([[PAPER_BGR]], dtype=np.uint8))[0, 0]
    cover_lab = to_lab(np.array([[COVER_BGR]], dtype=np.uint8))[0, 0]
    background = BackgroundModel(mean_lab=cover_lab, inverse_covariance=np.eye(3), color_bgr=COVER_BGR)
    detection = PaperDetection(
        paper_mask=paper_mask, component_mask=paper_mask.copy(), sides={}, quad=quad,
        coarse_angle_deg=0.0, paper_lab=paper_lab, background=background,
    )
    return image, detection


def hidden_ratio(image: np.ndarray, detection: PaperDetection) -> float:
    """바로 놓인 문서의 우측 하단 가려짐 비율."""
    return hidden_area_in_main_corner(image, detection, 0.0, PX_PER_MM, Settings())


def test_black_region_in_corner_counts():
    """우측 하단의 검정 영역은 넘버링을 가릴 수 있는 덩어리로 센다."""
    image, detection = make_scene((40, 40, 440, 560))
    image[480:555, 300:435] = (30, 30, 32)
    assert hidden_ratio(image, detection) > 0.1


def test_postit_in_corner_counts():
    """우측 하단의 포스트잇(종이와 색이 다름)은 넘버링을 가릴 수 있는 덩어리로 센다."""
    image, detection = make_scene((40, 40, 440, 560))
    image[470:550, 320:430] = (110, 236, 250)  # 노란 포스트잇 (BGR)
    assert hidden_ratio(image, detection) > 0.1


def test_light_stains_do_not_count():
    """오래된 종이의 얼룩·그늘(종이보다 조금 어두움)은 가릴 수 있는 덩어리가 아니다.

    2026-11-10 실제 스캔 추가 세트 09번: 찢긴 끝의 때와 얼룩이 구역의 15%를 차지해 바르게 읽은 넘버링이 검수로 갔다.
    """
    image, detection = make_scene((40, 40, 440, 560))
    image[500:530, 380:420] = (170, 178, 182)  # L 차이 약 20인 얼룩 (10×7.5mm)
    cv2.circle(image, (360, 540), 12, (150, 158, 162), -1)  # 찢긴 끝의 때
    assert hidden_ratio(image, detection) < 0.02


def test_cover_through_torn_corner_does_not_count():
    """찢어진 모서리로 종이 모양 안에 들어온 덮개(덮개 색이면서 종이 끝과 이어짐)는 세지 않는다."""
    image, detection = make_scene((40, 40, 440, 560))
    torn = np.array([[440, 480], [440, 560], [360, 560]], dtype=np.int32)
    cv2.fillPoly(image, [torn], COVER_BGR)  # 종이 마스크는 그대로 직사각형이라 그 자리에 덮개가 보인다
    assert hidden_ratio(image, detection) < 0.02


def test_thin_text_strokes_do_not_count():
    """글자 획처럼 가는 검정은 2mm 열기에서 사라져 세지 않는다."""
    image, detection = make_scene((40, 40, 440, 560))
    for row in range(480, 550, 12):
        image[row:row + 3, 300:430] = (20, 20, 20)
    assert hidden_ratio(image, detection) < 0.02


def test_picture_document_keeps_strict_rule():
    """그림·사진이 종이 대부분을 차지한 문서(종이 색을 종이 끝 띠에서 잼)는 조금 어두운 덩어리도 예전처럼 센다.

    사진 문서의 자르기는 아직 믿을 만하지 않아 검수필요로 막아 둔다 (설계 8장 2026-11-05 시험).
    """
    image, detection = make_scene((40, 40, 440, 560))
    image[470:555, 330:435] = (170, 178, 182)  # L 차이 약 20인 회색 덩어리 (사진의 일부)
    detection.paper_color_from_edge = True
    assert hidden_ratio(image, detection) > 0.1


def test_dark_paper_color_means_picture():
    """잰 종이 색이 종이일 수 없게 어두우면(어두운 사진을 종이 색으로 잼) 조금 밝거나 어두운 덩어리도 예전처럼 센다."""
    image, detection = make_scene((40, 40, 440, 560))
    image[40:560, 40:440] = (60, 60, 62)  # 종이 전체가 어두운 사진
    detection.paper_lab = to_lab(np.array([[(60, 60, 62)]], dtype=np.uint8))[0, 0]
    image[470:555, 330:435] = (120, 120, 122)  # 사진 속 조금 밝은 부분
    assert hidden_ratio(image, detection) > 0.1


def test_corner_mostly_picture_keeps_strict_rule():
    """모서리 구역의 절반 넘게 종이 색이 아니면(넘버링이 사진 위) 예전 기준대로 센다 (2026-11-10 합성 사진 문서)."""
    image, detection = make_scene((40, 40, 440, 560))
    image[380:560, 40:440] = (170, 178, 182)  # 아래쪽 넓게 회색 사진 (L 차이 약 20)
    assert hidden_ratio(image, detection) > 0.5
