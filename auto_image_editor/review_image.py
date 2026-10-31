"""확인용 이미지 만들기.

원본을 줄인 이미지 위에 검출 결과를 그리고 위쪽에 사유를 한글로 적는다.
- 초록: 찾은 문서 외곽
- 파랑: 경계선(그림자)
- 빨강: 넘버링 위치와 읽은 값
- 노랑: 실제로 자른 영역
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/malgun.ttf"),
    Path("C:/Windows/Fonts/gulim.ttc"),
    Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    Path("/System/Library/Fonts/AppleSDGothicNeo.ttc"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
]

COLOR_PAPER = (0, 180, 0)
COLOR_SHADOW = (255, 120, 0)
COLOR_NUMBERING = (0, 0, 255)
COLOR_CROP = (0, 220, 255)

# 아주 작은 이미지도 알아볼 수 있도록: 미리보기 긴 변 최소 크기, 사유 글 상자 최소 폭 (픽셀)
MIN_PREVIEW_SIZE = 300
MIN_HEADER_WIDTH = 800


def load_font(size: int) -> ImageFont.ImageFont:
    """한글을 쓸 수 있는 글꼴을 찾아 연다 (Windows는 맑은 고딕). 없으면 기본 글꼴."""
    for candidate in FONT_CANDIDATES:
        # CASE: 글꼴 파일이 있으면 사용
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def draw_polygon(image: np.ndarray, polygon, scale: float, color: tuple, thickness: int) -> None:
    """원본 좌표의 다각형을 축소 이미지 위에 그린다."""
    # CASE: 그릴 도형이 없음
    if polygon is None or len(polygon) == 0:
        return
    points = np.round(np.asarray(polygon, dtype=np.float64) * scale).astype(np.int32)
    cv2.polylines(image, [points], isClosed=True, color=color, thickness=thickness, lineType=cv2.LINE_AA)


def make_review_image(full_bgr: np.ndarray, geometry: dict, title: str, lines: list, max_size: int) -> np.ndarray:
    """확인용 이미지를 만든다. title은 결과 분류, lines는 사유·설명 문장 목록."""
    height, width = full_bgr.shape[:2]
    scale = min(1.0, max_size / max(height, width))
    interpolation = cv2.INTER_AREA
    # CASE: 아주 작은 이미지 → 알아볼 수 있게 키운다 (픽셀이 보이도록 가장 가까운 점으로)
    if max(height, width) < MIN_PREVIEW_SIZE:
        scale = MIN_PREVIEW_SIZE / max(height, width)
        interpolation = cv2.INTER_NEAREST
    preview = cv2.resize(full_bgr, (max(1, int(round(width * scale))), max(1, int(round(height * scale)))), interpolation=interpolation)
    thickness = max(2, int(round(max(preview.shape[:2]) / 500)))

    draw_polygon(preview, geometry.get("paper_quad"), scale, COLOR_PAPER, thickness)
    for segment in geometry.get("shadow_segments", []):
        draw_polygon(preview, segment, scale, COLOR_SHADOW, thickness + 1)
    draw_polygon(preview, geometry.get("crop_polygon"), scale, COLOR_CROP, thickness)
    numbering_polygon = geometry.get("numbering_polygon")
    draw_polygon(preview, numbering_polygon, scale, COLOR_NUMBERING, thickness)

    # 위쪽에 글 상자를 붙여 사유를 한글로 적는다 (좁은 이미지도 글이 잘리지 않도록 최소 폭을 둔다)
    canvas_width = max(preview.shape[1], MIN_HEADER_WIDTH)
    font_size = max(16, int(round(canvas_width / 45)))
    font = load_font(font_size)
    text_lines = [title] + list(lines)
    line_height = int(font_size * 1.5)
    header_height = line_height * len(text_lines) + font_size
    header = Image.new("RGB", (canvas_width, header_height), (255, 255, 255))
    draw = ImageDraw.Draw(header)
    for index, text in enumerate(text_lines):
        color = (200, 0, 0) if index == 0 else (20, 20, 20)
        draw.text((font_size // 2, font_size // 2 + index * line_height), text, font=font, fill=color)
    header_bgr = cv2.cvtColor(np.array(header), cv2.COLOR_RGB2BGR)

    # 넘버링 값은 상자 옆에 적는다
    if numbering_polygon is not None and geometry.get("numbering_text"):
        pil_preview = Image.fromarray(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB))
        label_draw = ImageDraw.Draw(pil_preview)
        anchor = np.asarray(numbering_polygon).min(axis=0) * scale
        label_position = (int(anchor[0]), max(0, int(anchor[1]) - font_size - 4))
        label = geometry["numbering_text"]
        box = label_draw.textbbox(label_position, label, font=font)
        label_draw.rectangle(box, fill=(255, 255, 255))
        label_draw.text(label_position, label, font=font, fill=(255, 0, 0))
        preview = cv2.cvtColor(np.array(pil_preview), cv2.COLOR_RGB2BGR)

    # CASE: 미리보기가 글 상자보다 좁음 → 오른쪽을 흰색으로 채워 폭을 맞춘다
    if preview.shape[1] < canvas_width:
        preview = cv2.copyMakeBorder(preview, 0, 0, 0, canvas_width - preview.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return np.vstack([header_bgr, preview])
