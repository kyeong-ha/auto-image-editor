"""문서용 전후 비교 그림 만들기.

사전 테스트용 합성 이미지(tools/make_pretest_set.py)를 프로그램으로 처리하고,
왼쪽에 처리 전(스캔 원본), 오른쪽에 처리 후(결과 또는 검수필요 확인용 이미지)를 나란히 놓은 그림을 만든다.
합성 이미지만 쓰며 실제 문서는 쓰지 않는다.

사용법:
    python -m tools.make_before_after --data 사전테스트폴더 --out docs/images
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from auto_image_editor.batch_runner import review_lines
from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.pipeline import process_loaded
from auto_image_editor.review_image import load_font, make_review_image
from auto_image_editor.settings import STATUS_DONE, Settings

# 문서에 넣을 상황 (파일 이름, 그림 제목)
SHOWCASE = [
    ("01_mino_similar_margin", "미농지 + 여백 색이 비슷함"),
    ("03_mino_torn_corner", "미농지 모서리가 살짝 찢어짐 → 찢어진 자리는 여백으로 남기고 완료"),
    ("05_mino_tilt_25", "미농지가 25° 기울어짐"),
    ("08_mino_shadow", "미농지 + 왼쪽 경계선(그림자)"),
    ("11_orange_tilt_30", "주황 종이 30° 기울어짐 + 검정 덮개"),
    ("12_brown_trapezoid_wing", "사다리꼴 종이, 날개 부분에 글자"),
    ("16_postit", "포스트잇이 튀어나옴"),
    ("19_stamp_near_edge", "넘버링이 종이 끝에 붙어 있음"),
    ("17_dark_corner_stamp", "검정 영역 위 넘버링 → 검수필요"),
    ("18_two_pages_overlap", "2장이 겹침 → 검수필요"),
]
PANEL_HEIGHT = 760
TITLE_HEIGHT = 46


def fit_height(image_bgr: np.ndarray, height: int) -> np.ndarray:
    """이미지를 정해진 높이로 줄인다."""
    scale = height / image_bgr.shape[0]
    return cv2.resize(image_bgr, (max(1, int(round(image_bgr.shape[1] * scale))), height), interpolation=cv2.INTER_AREA)


def add_caption(panel_bgr: np.ndarray, caption: str) -> np.ndarray:
    """그림 위에 한글 제목 띠를 붙인다."""
    image = Image.fromarray(cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB))
    canvas = Image.new("RGB", (image.width, image.height + TITLE_HEIGHT), (255, 255, 255))
    canvas.paste(image, (0, TITLE_HEIGHT))
    ImageDraw.Draw(canvas).text((10, 10), caption, font=load_font(24), fill=(20, 20, 20))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def make_comparison(path: Path, title: str, reader: NumberingReader, settings: Settings) -> np.ndarray:
    """한 장을 처리해 처리 전·후를 나란히 놓은 그림을 만든다."""
    loaded = read_image(path, settings.default_dpi, settings.small_image_max_px, settings.small_image_assumed_long_mm)
    result = process_loaded(loaded, settings, reader, path)
    before = add_caption(fit_height(loaded.bgr, PANEL_HEIGHT), "처리 전 (스캔 원본)")
    # CASE 1: 완료 → 잘라 낸 결과 이미지
    if result.status == STATUS_DONE:
        after_image = fit_height(result.output_bgr, PANEL_HEIGHT)
        after_caption = f"처리 후 (완료) — 넘버링 {result.numbering}, 보정 {result.correction_deg:+.1f}°"
    # CASE 2: 검수필요 → 사유를 적은 확인용 이미지
    else:
        review = make_review_image(loaded.bgr, result.geometry, f"[{result.status}] {path.name}", review_lines(result), 1400)
        after_image = fit_height(review, PANEL_HEIGHT)
        after_caption = "처리 후 (검수필요) — 확인용 이미지"
    after = add_caption(after_image, after_caption)
    gap = np.full((before.shape[0], 24, 3), 255, dtype=np.uint8)
    body = np.hstack([before, gap, after])
    header = Image.new("RGB", (body.shape[1], 56), (240, 240, 240))
    ImageDraw.Draw(header).text((12, 12), title, font=load_font(28), fill=(0, 0, 0))
    return np.vstack([cv2.cvtColor(np.array(header), cv2.COLOR_RGB2BGR), body])


def main() -> None:
    """명령줄 인자를 받아 전후 비교 그림들을 만든다."""
    parser = argparse.ArgumentParser(description="전후 비교 그림 만들기")
    parser.add_argument("--data", required=True, help="사전 테스트용 합성 이미지 폴더")
    parser.add_argument("--out", required=True, help="그림을 저장할 폴더")
    args = parser.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = NumberingReader()
    settings = Settings()
    for stem, title in SHOWCASE:
        comparison = make_comparison(Path(args.data) / f"{stem}.jpg", title, reader, settings)
        target = out_dir / f"before_after_{stem}.jpg"
        cv2.imwrite(str(target), comparison, [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(target.name, flush=True)


if __name__ == "__main__":
    main()
