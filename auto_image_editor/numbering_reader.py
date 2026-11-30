"""넘버링(도장 번호) 찾기와 읽기.

- OCR 엔진은 RapidOCR(ONNX)을 쓰며, 모델 파일은 프로그램에 들어 있는 것만 쓴다 (인터넷 사용 없음).
- OCR 계산기(ONNX Runtime)의 사용 통계(텔레메트리) 기능은 끈다 (아래 disable_onnxruntime_telemetry 참고).
- 바로 세운 문서의 우측 하단에서만 찾는다 (없으면 '넘버링 미인식'으로 검수필요. 2026-10-25부터 다른 모서리·문서 전체는 찾지 않는다).
- 어두운 배경이나 연한 잉크에 대비해 대비를 높인 이미지로도 다시 읽어 본다.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .settings import NUMBERING_PATTERN

# ONNX Runtime은 기본으로 사용 통계(기기·OS 정보, 프로그램 경로, 모델 이름, 처리 시간)를 Microsoft로 보내려 한다.
# 이미지는 보내지 않지만 PC 밖으로 아무것도 나가지 않도록 끈다.
# Linux·Mac 판은 이 환경 변수를 ONNX Runtime을 불러오기 "전에" 설정해야 꺼진다 (여러 장 동시 처리용 작업 프로세스도 물려받음).
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

# OCR이 자주 헷갈리는 글자 바로잡기
CHARACTER_FIXES = {
    "O": "0", "o": "0", "〇": "0",
    "I": "1", "l": "1", "|": "1", "i": "1", "!": "1",
    "−": "-", "–": "-", "—": "-", "_": "-", "~": "-", "一": "-", "ー": "-",
}

# 넘버링은 문서 우측 하단에서만 찾는다. 찾는 영역과 도장 모서리 구역의 크기는 설정(문서 폭·높이에 대한 비율)으로 정한다.
# 읽을 때는 주변 글자를 확인하려고 찾는 영역보다 이만큼 더 넓게 읽고 (mm),
SEARCH_CONTEXT_MM = 12.0
# 종이 끝에 걸쳐 찍힌 도장도 읽도록 종이 밖으로 이만큼 더 본다 (mm)
SEARCH_OUTSIDE_MM = 3.0


@dataclass
class OcrItem:
    """OCR로 찾은 글자 한 덩어리."""

    box: np.ndarray  # 네 꼭짓점 (입력 이미지 좌표)
    text: str | None  # 읽은 글자 (긴 줄처럼 넘버링일 수 없어 읽지 않은 덩어리는 None)
    score: float


# 넘버링 후보로 읽어 볼 글자 상자의 최대 가로세로 비 (이보다 긴 상자는 본문 줄이라 읽지 않는다)
MAX_CANDIDATE_ASPECT = 9.0


def crop_text_box(image_bgr: np.ndarray, box: np.ndarray) -> np.ndarray:
    """글자 상자(네 꼭짓점)를 똑바른 직사각형 이미지로 잘라 낸다."""
    width = int(round(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3]))))
    height = int(round(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2]))))
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(box.astype(np.float32), target)
    return cv2.warpPerspective(image_bgr, matrix, (max(width, 1), max(height, 1)), borderMode=cv2.BORDER_REPLICATE)


@dataclass
class NumberingResult:
    """넘버링 찾기 결과."""

    text: str
    score: float
    polygon: np.ndarray  # 넘버링 영역 네 꼭짓점 (호출한 쪽이 넘겨 준 좌표계)
    angle_deg: float  # 넘버링 글자줄의 기울기 (넘겨 준 이미지 기준)
    isolated: bool = True  # 주변(옆·위·아래)에 다른 글자가 없는지 (본문 숫자와 구별)
    in_corner_zone: bool = True  # 문서 모서리 구역(도장이 찍히는 자리) 안에 있는지
    smudged_character: bool = False  # 또렷한 도장에서 한 글자 칸만 잉크가 흩어져 있는지 (뭉개진 자국을 숫자로 읽었을 수 있음)

    @property
    def trustworthy(self) -> bool:
        """본문 숫자가 아니라 넘버링 도장이라고 믿을 만한지 (확신도는 따로 본다)."""
        return self.isolated and self.in_corner_zone


def model_directory() -> Path:
    """OCR 모델 파일이 있는 폴더를 찾는다 (개발 환경과 exe 모두 지원)."""
    candidates = []
    # CASE 1: exe로 묶인 프로그램 → 묶음 폴더 안의 rapidocr/models
    if getattr(sys, "frozen", False):
        bundle_dir = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
        candidates.append(bundle_dir / "rapidocr" / "models")
    # CASE 2: 개발 환경 → 설치된 rapidocr 패키지 안의 models
    import rapidocr

    candidates.append(Path(rapidocr.__file__).parent / "models")
    for candidate in candidates:
        # CASE: 모델 파일이 있는 폴더를 찾음
        if (candidate / "PP-OCRv6_det_small.onnx").exists():
            return candidate
    raise FileNotFoundError("OCR 모델 파일을 찾을 수 없습니다")


def normalize_text(text: str) -> str:
    """OCR 결과에서 공백·마침표를 지우고 자주 틀리는 글자를 바로잡는다."""
    cleaned = "".join(CHARACTER_FIXES.get(character, character) for character in text)
    return "".join(character for character in cleaned if character not in " .,'`\"")


def disable_onnxruntime_telemetry() -> None:
    """ONNX Runtime의 사용 통계 기록을 끈다 (Windows 판은 Windows 진단 데이터로 남기는 기능이라 이 함수로 끈다)."""
    import onnxruntime

    onnxruntime.disable_telemetry_events()


class NumberingReader:
    """OCR 엔진을 감싸 넘버링을 읽는다. 엔진은 처음 쓸 때 한 번만 준비한다."""

    def __init__(self, threads: int | None = None) -> None:
        self._engine = None
        # OCR 계산에 쓸 CPU 스레드 수 (여러 파일을 동시에 처리할 때는 1로 줄인다)
        self._threads = threads if threads is not None else max(1, min(4, os.cpu_count() or 1))

    def _get_engine(self):
        """OCR 엔진을 준비한다 (프로그램에 들어 있는 모델 파일만 사용)."""
        # CASE: 처음 쓸 때만 엔진을 만든다
        if self._engine is None:
            # 엔진(모델)을 만들기 전에 사용 통계 기록을 끈다
            disable_onnxruntime_telemetry()
            from rapidocr import RapidOCR

            models = model_directory()
            self._engine = RapidOCR(params={
                "Global.log_level": "critical",
                "Global.use_cls": False,
                "Det.model_path": str(models / "PP-OCRv6_det_small.onnx"),
                "Rec.model_path": str(models / "PP-OCRv6_rec_small.onnx"),
                "Cls.model_path": str(models / "ch_ppocr_mobile_v2.0_cls_mobile.onnx"),
                "EngineConfig.onnxruntime.intra_op_num_threads": self._threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
            })
        return self._engine

    def read_items(self, image_bgr: np.ndarray, should_read=None) -> list:
        """이미지에서 글자 덩어리들의 위치를 찾고, 넘버링이 될 수 있는 짧은 덩어리만 글자를 읽는다.

        주변 글자 확인에는 위치만 있으면 되므로, 긴 본문 줄은 읽지 않아 시간을 아낀다.
        should_read(상자 네 꼭짓점) → bool 을 주면 '짧은 덩어리' 대신 그 함수가 고른 덩어리를 읽는다
        (복사 띠 옆 구역의 글자 확인처럼 긴 줄도 읽어야 할 때).
        """
        height, width = image_bgr.shape[:2]
        # CASE: 아주 좁거나 길쭉한 이미지 → OCR이 이미지를 크게 늘려 메모리를 많이 쓰므로 읽지 않는다
        if min(height, width) < 16 or max(height, width) > 25 * min(height, width):
            return []
        engine = self._get_engine()
        detected = engine(image_bgr, use_det=True, use_cls=False, use_rec=False)
        # CASE: 글자를 하나도 못 찾음
        if detected is None or detected.boxes is None or len(detected.boxes) == 0:
            return []
        boxes = [np.asarray(box, dtype=np.float64) for box in detected.boxes]
        short_indexes = []
        for index, box in enumerate(boxes):
            # CASE: 읽을 상자를 고르는 함수를 받음 → 그 함수가 고른 상자만 읽는다
            if should_read is not None:
                if should_read(box):
                    short_indexes.append(index)
                continue
            box_width = max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3]))
            box_height = max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2]), 1.0)
            # CASE: 짧은 상자 → 넘버링일 수 있으니 읽는다
            if box_width / box_height <= MAX_CANDIDATE_ASPECT:
                short_indexes.append(index)
        texts = {}
        if short_indexes:
            from rapidocr.ch_ppocr_rec.typings import TextRecInput

            crops = [crop_text_box(image_bgr, boxes[index]) for index in short_indexes]
            recognized = engine._load_rec_model()(TextRecInput(img=crops, return_word_box=False))
            for index, text, score in zip(short_indexes, recognized.txts, recognized.scores):
                texts[index] = (str(text), float(score))
        return [
            OcrItem(box=box, text=texts[index][0] if index in texts else None, score=texts[index][1] if index in texts else 0.0)
            for index, box in enumerate(boxes)
        ]


def enhanced_variants(image_bgr: np.ndarray, stroke_px: float) -> list:
    """넘버링이 잘 안 보일 때 쓸 대비 강화 이미지들을 만든다.

    1. 원본
    2. 어두운 가는 선만 뽑아 흰 바탕에 검정 글씨로 만든 이미지 (검정 바탕 위 검정 도장에 효과적)
    3. 부분별 대비 강화 (연한 잉크에 효과적)
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    kernel_size = max(5, int(round(stroke_px * 4)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    high = max(float(np.percentile(blackhat, 99.7)), 8.0)
    strokes = np.clip(blackhat.astype(np.float32) * (255.0 / high), 0, 255).astype(np.uint8)
    strokes_image = cv2.cvtColor(255 - strokes, cv2.COLOR_GRAY2BGR)

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    contrast_image = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)
    return [("원본", image_bgr), ("선 강조", strokes_image), ("대비 강화", contrast_image)]


# 윗줄·아랫줄 판단에서 글자 줄로 볼 이웃 덩어리의 최대 높이 (넘버링 높이의 배수). 이보다 높으면 세로쓰기 글 기둥·그림이다
ISOLATION_MAX_NEIGHBOR_HEIGHT_RATIO = 3.0


def is_isolated(item: OcrItem, items: list) -> bool:
    """글자 덩어리 주변(같은 줄 옆, 바로 윗줄·아랫줄)에 다른 글자가 없는지 확인한다.

    도장은 여백에 따로 찍히지만, 본문 숫자는 같은 줄이나 위·아래 줄에 다른 글자가 있다.
    """
    height = max(np.ptp(item.box[:, 1]), 1.0)
    x0, x1 = item.box[:, 0].min(), item.box[:, 0].max()
    y0, y1 = item.box[:, 1].min(), item.box[:, 1].max()
    y_center = (y0 + y1) / 2
    for other in items:
        # CASE: 자기 자신이거나, 읽었는데 글자가 없는 덩어리 → 건너뜀 (읽지 않은 긴 줄은 글자로 본다)
        if other is item or (other.text is not None and not any(character.isalnum() for character in other.text)):
            continue
        other_x0, other_x1 = other.box[:, 0].min(), other.box[:, 0].max()
        other_y0, other_y1 = other.box[:, 1].min(), other.box[:, 1].max()
        horizontal_gap = max(other_x0 - x1, x0 - other_x1)
        vertical_gap = max(other_y0 - y1, y0 - other_y1)
        same_row = abs((other_y0 + other_y1) / 2 - y_center) <= height * 0.8
        # CASE: 같은 줄에 바로 붙은 글자가 있음 → 본문 일부일 수 있음
        if same_row and horizontal_gap < height * 1.5:
            return False
        # CASE: 넘버링보다 훨씬 높은 덩어리(세로쓰기 글 기둥·큰 그림) → 문단의 윗줄·아랫줄이 아니므로 아래 판단에서 뺀다
        # (2026-11-10 실제 스캔: 세로쓰기 문서에서 본문 기둥 바로 아래 여백에 찍힌 넘버링을 본문 숫자로 봤다)
        if other_y1 - other_y0 > height * ISOLATION_MAX_NEIGHBOR_HEIGHT_RATIO:
            continue
        # CASE: 바로 윗줄·아랫줄에 겹쳐 놓인 글자가 있음 → 문단 안의 숫자일 수 있음
        if horizontal_gap < height * 0.5 and vertical_gap < height * 0.8:
            return False
    return True


def text_line_angle(image_bgr: np.ndarray, box: np.ndarray) -> float:
    """글자 상자 안의 잉크 픽셀 분포로 글자줄 기울기(도)를 구한다."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mask = np.zeros_like(gray)
    cv2.fillPoly(mask, [np.round(box).astype(np.int32)], 255)
    values = gray[mask > 0]
    # CASE: 상자가 너무 작음 → 기울기 0으로 본다
    if len(values) < 20:
        return 0.0
    threshold, _ = cv2.threshold(values.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = np.argwhere((gray <= threshold) & (mask > 0))[:, ::-1].astype(np.float64)
    # CASE: 잉크가 거의 없음 → 기울기 0으로 본다
    if len(ink) < 20:
        return 0.0
    centered = ink - ink.mean(axis=0)
    _, _, vectors = np.linalg.svd(centered, full_matrices=False)
    dx, dy = vectors[0]
    # 방향이 왼쪽을 향하면 뒤집는다
    if dx < 0:
        dx, dy = -dx, -dy
    return math.degrees(math.atan2(-dy, dx))


def tighten_to_ink(image_bgr: np.ndarray, box: np.ndarray, stroke_px: float) -> np.ndarray:
    """OCR 상자(여유가 있음)를 실제 도장 잉크를 감싸는 상자로 좁힌다. 잉크를 못 찾으면 OCR 상자를 그대로 쓴다."""
    height, width = image_bgr.shape[:2]
    pad = int(round(stroke_px * 2))
    x0 = max(0, int(np.floor(box[:, 0].min())) - pad)
    y0 = max(0, int(np.floor(box[:, 1].min())) - pad)
    x1 = min(width, int(np.ceil(box[:, 0].max())) + pad)
    y1 = min(height, int(np.ceil(box[:, 1].max())) + pad)
    # CASE: 상자가 너무 작음 → OCR 상자 그대로
    if x1 - x0 < 5 or y1 - y0 < 5:
        return box
    gray = cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    kernel_size = max(5, int(round(stroke_px * 4)) | 1)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
    otsu, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink = (blackhat > max(otsu, 12)).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(ink, connectivity=8)
    contour = (box - [x0, y0]).astype(np.float32).reshape(-1, 1, 2)
    kept = np.zeros_like(ink)
    for label in range(1, count):
        # CASE: 아주 작은 점(잡음) → 무시
        if stats[label, cv2.CC_STAT_AREA] < 4:
            continue
        # OCR 상자 안에 중심이 있는 잉크 덩어리만 넘버링으로 본다
        if cv2.pointPolygonTest(contour, (float(centroids[label][0]), float(centroids[label][1])), False) >= 0:
            kept[labels == label] = 1
    points = np.argwhere(kept > 0)
    # CASE: 잉크를 거의 못 찾음 → OCR 상자 그대로
    if len(points) < 20:
        return box
    top, left = points.min(axis=0)
    bottom, right = points.max(axis=0) + 1
    return np.array([[left, top], [right, top], [right, bottom], [left, bottom]], dtype=np.float64) + [x0, y0]


# 넘버링 상자를 글자 수만큼 같은 폭의 칸으로 나눴을 때, 한 칸만 잉크가 흩어져 있고(가장 큰 덩어리가 그 칸 잉크의 이 비율 미만)
# 나머지 칸은 모두 또렷하면(이 비율 이상) 그 칸은 숫자가 아니라 뭉개진 자국일 수 있다.
# (2026-11-12 실제 스캔 추가 세트 11번: 네 자리 넘버링 앞의 뭉개진 자국이 '1'로 읽혀 다섯 자리(확신도 0.89~0.97)가 됐다. 그 칸은 0.45, 나머지는 0.98~1.0.
#  또렷한 실제 도장은 모든 칸이 0.8 이상이고, 연한 도장은 여러 칸이 함께 낮아 이 판정에 걸리지 않는다)
SMUDGE_MAX_MAIN_SHARE = 0.5
SMUDGE_MIN_OTHER_SHARE = 0.9


def has_smudged_character(image_bgr: np.ndarray, box: np.ndarray, text: str) -> bool:
    """읽은 넘버링 가운데 한 글자 칸만 잉크가 흩어져 있는지 본다 (또렷한 숫자 옆의 뭉개진 자국을 숫자로 읽은 경우).

    box는 잉크에 맞춘 넘버링 상자(네 꼭짓점), text는 읽은 문자열. 도장 숫자는 간격이 일정하므로 상자를 글자 수만큼 같은 폭으로 나눈다.
    """
    # CASE: 줄표가 든 넘버링('1234-1')은 칸 폭이 같지 않아 보지 않는다
    if not text.isdigit() or len(text) < 3:
        return False
    crop = crop_text_box(image_bgr, np.asarray(box, dtype=np.float64))
    # CASE: 상자가 너무 작음 → 판단하지 않는다
    if crop.shape[0] < 8 or crop.shape[1] < 8 * len(text):
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    width = ink.shape[1]
    main_shares = []
    for index in range(len(text)):
        cell = ink[:, int(round(index * width / len(text))):int(round((index + 1) * width / len(text)))]
        _, _, stats, _ = cv2.connectedComponentsWithStats(cell, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        # CASE: 칸에 잉크가 없음 → 몫 0 (흩어진 것으로 본다)
        main_shares.append(float(areas.max()) / float(areas.sum()) if len(areas) and areas.sum() > 0 else 0.0)
    scattered = [share < SMUDGE_MAX_MAIN_SHARE for share in main_shares]
    others_clear = all(share >= SMUDGE_MIN_OTHER_SHARE for share, is_scattered in zip(main_shares, scattered) if not is_scattered)
    # CASE: 흩어진 칸이 꼭 하나이고 나머지 칸은 모두 또렷함 → 그 칸은 뭉개진 자국일 수 있다
    return sum(scattered) == 1 and others_clear


def pick_candidate(items: list, core_box: tuple, anchor_point: tuple, zone_box: tuple) -> tuple | None:
    """형식에 맞는 글자 덩어리 중 넘버링으로 가장 그럴듯한 것을 고른다.

    core_box 안에 중심이 있는 것만 후보로 보고(주변 글자 판단에는 영역 밖 글자도 쓴다),
    우선순위는 도장답다(모서리 구역 안 + 주변에 글자 없음) → 주변에 글자 없음 → 확신도 → 기준 모서리에 가까움.
    돌려주는 값: (글자 덩어리, 정리한 문자열, 외따로 찍혔는지, 모서리 구역 안인지) 또는 None
    """
    core_x0, core_y0, core_x1, core_y1 = core_box
    zone_x0, zone_y0, zone_x1, zone_y1 = zone_box
    diagonal = math.hypot(core_x1 - core_x0, core_y1 - core_y0)
    best = None
    for item in items:
        # CASE: 읽지 않은 긴 줄 → 넘버링 후보가 아님
        if item.text is None:
            continue
        text = normalize_text(item.text)
        # CASE: 넘버링 형식이 아님 → 후보에서 제외
        if not NUMBERING_PATTERN.match(text):
            continue
        center_x, center_y = item.box.mean(axis=0)
        # CASE: 탐색 영역 바깥(주변 확인용으로 넓게 읽은 부분)에 있음 → 후보에서 제외
        if not (core_x0 <= center_x <= core_x1 and core_y0 <= center_y <= core_y1):
            continue
        isolated = is_isolated(item, items)
        in_zone = zone_x0 <= center_x <= zone_x1 and zone_y0 <= center_y <= zone_y1
        distance = math.hypot(center_x - anchor_point[0], center_y - anchor_point[1]) / diagonal
        rank = (isolated and in_zone, isolated, round(item.score, 2), -distance)
        # CASE: 지금까지 후보보다 더 그럴듯함
        if best is None or rank > best[0]:
            best = (rank, item, text, isolated, in_zone)
    # CASE: 형식에 맞는 글자가 없음
    if best is None:
        return None
    return best[1:]


def bottom_right_area(paper_box: tuple, width_ratio: float, height_ratio: float) -> tuple:
    """문서 우측 하단에서 폭·높이의 비율만큼 차지하는 영역 (바로 세운 좌표계 x0, y0, x1, y1).

    문서 크기에 대한 비율이라 세로·가로 문서와 다른 종이 크기에서도 같은 자리를 가리킨다.
    비율은 0~1로 제한한다 (설정 파일에 1보다 큰 값을 적어도 문서 밖으로 나가지 않게).
    """
    width_ratio = min(max(width_ratio, 0.0), 1.0)
    height_ratio = min(max(height_ratio, 0.0), 1.0)
    paper_x0, paper_y0, paper_x1, paper_y1 = paper_box
    return (
        paper_x1 - width_ratio * (paper_x1 - paper_x0),
        paper_y1 - height_ratio * (paper_y1 - paper_y0),
        paper_x1,
        paper_y1,
    )


def find_numbering(
    reader: NumberingReader,
    extract_region,
    paper_box: tuple,
    px_per_mm: float,
    min_score: float,
    search_ratio: tuple = (0.40, 0.25),
    zone_ratio: tuple = (0.25, 0.15),
) -> NumberingResult | None:
    """문서 우측 하단에서 넘버링을 찾는다. 다른 위치는 찾지 않는다.

    extract_region(x0, y0, x1, y1) → (영역 이미지, 영역 좌표 → 호출한 쪽 좌표 변환 함수)
    paper_box: 바로 세운 좌표계에서의 문서 범위 (x0, y0, x1, y1)
    px_per_mm: paper_box 좌표계에서 1mm의 픽셀 수
    search_ratio: 찾는 영역 (문서 폭의 비율, 문서 높이의 비율)
    zone_ratio: 도장이라고 믿을 모서리 구역 (문서 폭의 비율, 문서 높이의 비율)

    주변에 다른 글자가 없고(본문 숫자가 아님) 확신도가 충분한 후보를 찾으면 바로 돌려준다.
    그런 후보가 없으면 가장 나은 후보를 돌려주고(처리 흐름에서 검수 대상으로 보낸다), 후보가 아예 없으면 None.
    """
    paper_x0, paper_y0, paper_x1, paper_y1 = paper_box
    outside = SEARCH_OUTSIDE_MM * px_per_mm
    context = SEARCH_CONTEXT_MM * px_per_mm
    search_x0, search_y0, _, _ = bottom_right_area(paper_box, *search_ratio)
    # 후보로 볼 영역: 찾는 영역 + 종이 밖으로 조금 (종이 끝에 걸친 도장)
    core_x0, core_y0, core_x1, core_y1 = search_x0, search_y0, paper_x1 + outside, paper_y1 + outside
    # 읽는 영역: 후보 영역 둘레의 글자까지 (본문 숫자인지 판단용)
    x0 = max(core_x0 - context, paper_x0 - outside)
    y0 = max(core_y0 - context, paper_y0 - outside)
    x1, y1 = core_x1, core_y1
    region_image, to_caller = extract_region(x0, y0, x1, y1)

    # 읽은 영역 이미지 좌표로 바꾼 후보 영역·기준 모서리·도장 구역
    scale_x = region_image.shape[1] / max(x1 - x0, 1e-6)
    scale_y = region_image.shape[0] / max(y1 - y0, 1e-6)
    core_box = ((core_x0 - x0) * scale_x, (core_y0 - y0) * scale_y, (core_x1 - x0) * scale_x, (core_y1 - y0) * scale_y)
    anchor_point = (core_box[2], core_box[3])
    zone_x0, zone_y0, _, _ = bottom_right_area(paper_box, *zone_ratio)
    zone_box = ((zone_x0 - x0) * scale_x, (zone_y0 - y0) * scale_y, float("inf"), float("inf"))
    # 도장 획 굵기 (약 0.5mm)를 읽은 영역 이미지의 픽셀 수로
    stroke_px = 0.5 * px_per_mm * scale_x

    best = None
    for _, variant in enhanced_variants(region_image, stroke_px):
        picked = pick_candidate(reader.read_items(variant), core_box, anchor_point, zone_box)
        # CASE: 이 이미지에서는 넘버링을 못 찾음 → 다음 이미지로
        if picked is None:
            continue
        item, text, isolated, in_zone = picked
        ink_box = tighten_to_ink(region_image, item.box, stroke_px)
        result = NumberingResult(
            text=text,
            score=item.score,
            polygon=to_caller(ink_box),
            angle_deg=text_line_angle(region_image, item.box),
            isolated=isolated,
            in_corner_zone=in_zone,
            smudged_character=has_smudged_character(region_image, ink_box, text),
        )
        # CASE 1: 도장답고 확신도도 충분함 → 바로 끝낸다
        if result.trustworthy and item.score >= min_score:
            return result
        # CASE 2: 확실하지 않음 → 다른 보정 이미지에서 더 나은 결과를 찾아보고, 없으면 가장 나은 것을 돌려준다
        if best is None or (result.trustworthy, isolated, item.score) > (best.trustworthy, best.isolated, best.score):
            best = result
    return best
