"""넘버링(도장 번호) 찾기와 읽기.

- OCR 엔진은 RapidOCR(ONNX)을 쓰며, 모델 파일은 프로그램에 들어 있는 것만 쓴다 (인터넷 사용 없음).
- 우측 하단부터 찾고, 없으면 다른 모서리와 문서 전체로 넓힌다.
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

# OCR이 자주 헷갈리는 글자 바로잡기
CHARACTER_FIXES = {
    "O": "0", "o": "0", "〇": "0",
    "I": "1", "l": "1", "|": "1", "i": "1", "!": "1",
    "−": "-", "–": "-", "—": "-", "_": "-", "~": "-", "一": "-", "ー": "-",
}

# 넘버링을 찾아볼 영역 (문서 크기에 대한 비율: x0, y0, x1, y1)와 기준 모서리
SEARCH_REGIONS = [
    ("우측 하단", (0.55, 0.78, 1.0, 1.0), (1.0, 1.0)),
    ("좌측 하단", (0.0, 0.78, 0.45, 1.0), (0.0, 1.0)),
    ("우측 상단", (0.55, 0.0, 1.0, 0.22), (1.0, 0.0)),
    ("좌측 상단", (0.0, 0.0, 0.45, 0.22), (0.0, 0.0)),
    ("하단 가운데", (0.25, 0.78, 0.75, 1.0), (0.5, 1.0)),
    ("문서 전체", (0.0, 0.0, 1.0, 1.0), (1.0, 1.0)),
]


@dataclass
class OcrItem:
    """OCR로 읽은 글자 한 덩어리."""

    box: np.ndarray  # 네 꼭짓점 (입력 이미지 좌표)
    text: str
    score: float


@dataclass
class NumberingResult:
    """넘버링 찾기 결과."""

    text: str
    score: float
    polygon: np.ndarray  # 넘버링 영역 네 꼭짓점 (호출한 쪽이 넘겨 준 좌표계)
    region_name: str
    angle_deg: float  # 넘버링 글자줄의 기울기 (넘겨 준 이미지 기준)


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

    def read_items(self, image_bgr: np.ndarray) -> list:
        """이미지에서 글자 덩어리들을 읽는다."""
        height, width = image_bgr.shape[:2]
        # CASE: 아주 좁거나 길쭉한 이미지 → OCR이 이미지를 크게 늘려 메모리를 많이 쓰므로 읽지 않는다
        if min(height, width) < 16 or max(height, width) > 25 * min(height, width):
            return []
        result = self._get_engine()(image_bgr)
        # CASE: 글자를 하나도 못 찾음
        if result is None or result.boxes is None or result.txts is None:
            return []
        return [
            OcrItem(box=np.asarray(box, dtype=np.float64), text=str(text), score=float(score))
            for box, text, score in zip(result.boxes, result.txts, result.scores)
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


def is_isolated(item: OcrItem, items: list) -> bool:
    """글자 덩어리 옆(같은 줄)에 다른 글자가 바로 붙어 있지 않은지 확인한다."""
    height = max(np.ptp(item.box[:, 1]), 1.0)
    x0, x1 = item.box[:, 0].min(), item.box[:, 0].max()
    y_center = item.box[:, 1].mean()
    for other in items:
        # CASE: 자기 자신 → 건너뜀
        if other is item:
            continue
        other_y = other.box[:, 1].mean()
        # CASE: 다른 줄의 글자 → 상관없음
        if abs(other_y - y_center) > height * 0.8:
            continue
        other_x0, other_x1 = other.box[:, 0].min(), other.box[:, 0].max()
        gap = max(other_x0 - x1, x0 - other_x1)
        # CASE: 같은 줄에 바로 붙은 글자가 있음 → 본문 일부일 수 있음
        if gap < height * 1.5:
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


def pick_candidate(items: list, region_size: tuple, anchor: tuple) -> tuple | None:
    """형식에 맞는 글자 덩어리 중 넘버링으로 가장 그럴듯한 것을 고른다.

    우선순위: 옆에 다른 글자가 없는 것 → 확신도 → 기준 모서리에 가까운 것
    """
    width, height = region_size
    anchor_point = np.array([anchor[0] * width, anchor[1] * height])
    diagonal = math.hypot(width, height)
    best = None
    for item in items:
        text = normalize_text(item.text)
        # CASE: 넘버링 형식이 아님 → 후보에서 제외
        if not NUMBERING_PATTERN.match(text):
            continue
        distance = np.linalg.norm(item.box.mean(axis=0) - anchor_point) / diagonal
        rank = (is_isolated(item, items), round(item.score, 2), -distance)
        # CASE: 지금까지 후보보다 더 그럴듯함
        if best is None or rank > best[0]:
            best = (rank, item, text)
    # CASE: 형식에 맞는 글자가 없음
    if best is None:
        return None
    return best[1], best[2]


def find_numbering(
    reader: NumberingReader,
    extract_region,
    paper_box: tuple,
    px_per_mm: float,
    min_score: float,
) -> NumberingResult | None:
    """문서에서 넘버링을 찾는다.

    extract_region(x0, y0, x1, y1) → (영역 이미지, 영역 좌표 → 호출한 쪽 좌표 변환 함수)
    paper_box: 바로 세운 좌표계에서의 문서 범위 (x0, y0, x1, y1)
    """
    paper_x0, paper_y0, paper_x1, paper_y1 = paper_box
    paper_w, paper_h = paper_x1 - paper_x0, paper_y1 - paper_y0
    extra = 3.0 * px_per_mm
    stroke_px = 0.5 * px_per_mm
    best_uncertain = None

    for region_name, (fx0, fy0, fx1, fy1), anchor in SEARCH_REGIONS:
        x0 = paper_x0 + fx0 * paper_w - (extra if fx0 == 0.0 else 0)
        y0 = paper_y0 + fy0 * paper_h - (extra if fy0 == 0.0 else 0)
        x1 = paper_x0 + fx1 * paper_w + (extra if fx1 == 1.0 else 0)
        y1 = paper_y0 + fy1 * paper_h + (extra if fy1 == 1.0 else 0)
        region_image, to_caller = extract_region(x0, y0, x1, y1)
        region_size = (region_image.shape[1], region_image.shape[0])

        for variant_name, variant in enhanced_variants(region_image, stroke_px):
            picked = pick_candidate(reader.read_items(variant), region_size, anchor)
            # CASE: 이 이미지에서는 넘버링을 못 찾음 → 다음 이미지로
            if picked is None:
                continue
            item, text = picked
            result = NumberingResult(
                text=text,
                score=item.score,
                polygon=to_caller(tighten_to_ink(region_image, item.box, stroke_px)),
                region_name=f"{region_name}({variant_name})",
                angle_deg=text_line_angle(region_image, item.box),
            )
            # CASE 1: 확신도가 충분함 → 바로 결정
            if item.score >= min_score:
                return result
            # CASE 2: 확신도가 낮음 → 더 나은 결과가 있는지 계속 찾아보고, 없으면 이것을 돌려준다
            if best_uncertain is None or item.score > best_uncertain.score:
                best_uncertain = result
    return best_uncertain
