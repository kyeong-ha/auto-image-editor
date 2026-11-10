"""문서(docs/)에 넣는 설명 그림 만들기. 합성 이미지만 쓰며 실제 문서는 쓰지 않는다.

만드는 그림 (docs/images/)
- steps_pipeline.jpg       한 장이 처리되는 단계: 스캔 원본 → 문서 찾기 → 기울기·넘버링·자를 영역 → 결과
- steps_search_models.jpg  1차·2차 탐색 모델이 찾은 외곽과 실제로 쓴 쪽 (같은 외곽 / 1차가 놓친 흰 종이 / 1차가 그림을 문서로 본 경우)

사용법:
    python -m tools.make_pretest_set --out 사전테스트폴더
    python -m tools.make_doc_figures --pretest 사전테스트폴더 --out docs/images
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from auto_image_editor.first_search_model import run_first_search
from auto_image_editor.geometry import transform_points
from auto_image_editor.image_io import LoadedImage, read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.pipeline import ScaleMapping, make_work_image, process_loaded
from auto_image_editor.review_image import load_font
from auto_image_editor.search_model_choice import choose_search_model
from auto_image_editor.settings import Settings
from tools.make_synthetic import generate_sample, random_varied_options

# 그림 색 (BGR). 문서 전체에서 같은 뜻에 같은 색을 쓴다: 확인용 이미지와 같은 규칙
COLOR_PAPER = (60, 170, 60)        # 초록: 찾은 문서 외곽
COLOR_SHADOW = (214, 120, 42)      # 파랑: 경계선(그림자)
COLOR_NUMBERING = (60, 60, 220)    # 빨강: 넘버링
COLOR_CROP = (0, 200, 240)         # 노랑: 실제로 자른 영역
COLOR_FIRST = (52, 104, 235)       # 주황: 1차 탐색 모델 외곽
COLOR_SECOND = (214, 120, 42)      # 파랑: 2차 탐색 모델 외곽

PANEL_HEIGHT = 620
CAPTION_HEIGHT = 122
GAP = 18

# 처리 단계 그림에 쓸 사전 테스트 이미지 (한글 문서, 20° 기울어진 갈색 B5)
STEPS_IMAGE = "83_korean_tilt_20.jpg"
# 1차·2차 비교에 쓸 사전 테스트 이미지 (같은 외곽을 찾는 보통 문서, 그림자 없는 흰 덮개 위 흰 종이)
SAME_OUTLINE_IMAGE = "77_korean_text.jpg"
WHITE_ON_WHITE_IMAGE = "63_white_on_white_no_shadow.jpg"


def fit_height(image_bgr: np.ndarray, height: int) -> tuple:
    """이미지를 정해진 높이로 줄인다. 돌려주는 값: (줄인 이미지, 배율)"""
    scale = height / image_bgr.shape[0]
    size = (max(1, int(round(image_bgr.shape[1] * scale))), height)
    return cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA), scale


def draw_polygon(image_bgr: np.ndarray, points, scale: float, color: tuple, thickness: int, dashed: bool = False) -> None:
    """원본 좌표 다각형을 줄인 이미지에 그린다 (dashed면 점선)."""
    # CASE: 그릴 다각형이 없음
    if points is None:
        return
    polygon = np.round(np.asarray(points, dtype=np.float64) * scale).astype(np.int32)
    # CASE 1: 실선
    if not dashed:
        cv2.polylines(image_bgr, [polygon], True, color, thickness, cv2.LINE_AA)
        return
    # CASE 2: 점선 → 변마다 짧은 토막으로 나눠 하나 건너 하나씩 그린다
    for index in range(len(polygon)):
        start, end = polygon[index].astype(np.float64), polygon[(index + 1) % len(polygon)].astype(np.float64)
        length = float(np.linalg.norm(end - start))
        pieces = max(1, int(length // 12))
        for piece in range(0, pieces, 2):
            a = start + (end - start) * piece / pieces
            b = start + (end - start) * min(piece + 1, pieces) / pieces
            cv2.line(image_bgr, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, thickness, cv2.LINE_AA)


def with_caption(panel_bgr: np.ndarray, title: str, details: list) -> np.ndarray:
    """그림 위에 제목과 설명 줄(최대 두 줄)을 붙인다."""
    image = Image.fromarray(cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB))
    canvas = Image.new("RGB", (image.width, image.height + CAPTION_HEIGHT), (255, 255, 255))
    canvas.paste(image, (0, CAPTION_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 8), title, font=load_font(27), fill=(20, 20, 20))
    for line_index, line in enumerate(details[:2]):
        draw.text((6, 50 + 32 * line_index), line, font=load_font(19), fill=(80, 80, 80))
    return cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR)


def join_panels(panels: list, header: str) -> np.ndarray:
    """그림 여러 개를 같은 높이로 가로로 잇고 맨 위에 제목 띠를 붙인다."""
    height = max(panel.shape[0] for panel in panels)
    padded = []
    for index, panel in enumerate(panels):
        # CASE: 높이가 모자람 → 아래를 흰색으로 채운다
        if panel.shape[0] < height:
            panel = np.vstack([panel, np.full((height - panel.shape[0], panel.shape[1], 3), 255, dtype=np.uint8)])
        padded.append(panel)
        # CASE: 마지막 그림이 아님 → 사이에 빈 칸
        if index < len(panels) - 1:
            padded.append(np.full((height, GAP, 3), 255, dtype=np.uint8))
    body = np.hstack(padded)
    top = Image.new("RGB", (body.shape[1], 58), (244, 244, 242))
    ImageDraw.Draw(top).text((12, 12), header, font=load_font(30), fill=(10, 10, 10))
    return np.vstack([cv2.cvtColor(np.array(top), cv2.COLOR_RGB2BGR), body])


def make_pipeline_steps(path: Path, reader: NumberingReader, settings: Settings) -> np.ndarray:
    """한 장이 처리되는 단계를 네 칸 그림으로 만든다."""
    loaded = read_image(path, settings.default_dpi, settings.small_image_max_px, settings.small_image_assumed_long_mm)
    result = process_loaded(loaded, settings, reader, path)
    geometry = result.geometry
    original, scale = fit_height(loaded.bgr, PANEL_HEIGHT)

    found = original.copy()
    draw_polygon(found, geometry.get("paper_quad"), scale, COLOR_PAPER, 4)
    for segment in geometry.get("shadow_segments", []):
        draw_polygon(found, segment, scale, COLOR_SHADOW, 4)

    planned = original.copy()
    draw_polygon(planned, geometry.get("paper_quad"), scale, COLOR_PAPER, 2)
    draw_polygon(planned, geometry.get("numbering_polygon"), scale, COLOR_NUMBERING, 4)
    draw_polygon(planned, geometry.get("crop_polygon"), scale, COLOR_CROP, 4)

    output, _ = fit_height(result.output_bgr, PANEL_HEIGHT)
    panels = [
        with_caption(original, "① 스캔 원본", ["덮개 위에 문서가 기울어져 있다"]),
        with_caption(found, "② 문서 찾기", ["초록 = 찾은 종이 외곽", "(1차·2차 탐색 모델)"]),
        with_caption(planned, "③ 기울기·넘버링·자를 영역", [f"빨강 = 넘버링 {result.numbering}", "노랑 = 자를 영역"]),
        with_caption(output, "④ 결과 (완료)", [f"기울기 {result.correction_deg:+.1f}° 바로잡음", "종이에 딱 맞게 자름"]),
    ]
    return join_panels(panels, "한 장이 처리되는 과정 (합성 이미지)")


def search_model_panel(loaded: LoadedImage, settings: Settings, title: str) -> np.ndarray:
    """1차·2차 탐색 모델이 찾은 외곽을 그리고 실제로 쓴 쪽을 적은 그림 한 칸을 만든다."""
    work = make_work_image(loaded.bgr, loaded.dpi, settings.work_dpi)
    mapping = ScaleMapping(loaded.bgr.shape, work.shape)
    px_per_mm = loaded.dpi / 25.4 / mapping.factor
    first_detection = run_first_search(work, px_per_mm, settings.shadow_min_width_mm, settings.low_contrast_review_score)
    second_fit, second_detection = choose_search_model(first_detection, work, px_per_mm, settings)
    image, scale = fit_height(loaded.bgr, PANEL_HEIGHT)
    # CASE: 2차 탐색 모델이 사각형을 냄 → 파란 실선 (1차 점선이 위에 보이도록 먼저 그린다)
    if second_fit.quad is not None:
        draw_polygon(image, transform_points(mapping.work_to_full, second_fit.quad), scale, COLOR_SECOND, 5)
    draw_polygon(image, transform_points(mapping.work_to_full, first_detection.quad), scale, COLOR_FIRST, 3, dashed=True)
    used = "2차 탐색 모델" if second_detection is not None else "1차 탐색 모델"
    return with_caption(image, title, ["주황 점선 = 1차, 파랑 실선 = 2차", f"실제로 쓴 결과: {used}"])


def make_search_model_cases(pretest: Path, settings: Settings) -> np.ndarray:
    """1차·2차 탐색 모델 비교 그림 (세 칸)을 만든다."""
    same = read_image(pretest / SAME_OUTLINE_IMAGE, settings.default_dpi, settings.small_image_max_px, settings.small_image_assumed_long_mm)
    white = read_image(pretest / WHITE_ON_WHITE_IMAGE, settings.default_dpi, settings.small_image_max_px, settings.small_image_assumed_long_mm)
    # 그림이 종이 대부분을 차지하고 위·왼쪽이 이미지 끝에 걸린 문서 (새 상황 세트 시드 107의 274번, 종단 테스트와 같은 이미지)
    seed = 107 * 100000 + 274
    options = random_varied_options(274, random.Random(seed))
    picture_bgr, truth = generate_sample(options, seed=seed)
    picture = LoadedImage(bgr=picture_bgr, dpi=float(truth.get("dpi", 300.0)), source=None)
    panels = [
        search_model_panel(same, settings, "보통 문서"),
        search_model_panel(white, settings, "흰 덮개 위 흰 종이"),
        search_model_panel(picture, settings, "그림이 큰 문서"),
    ]
    return join_panels(panels, "1차 탐색 모델과 2차 탐색 모델 (합성 이미지)")


def save_jpeg(path: Path, image_bgr: np.ndarray, max_width: int = 2000) -> None:
    """문서용 JPG로 저장한다 (너무 넓으면 줄임)."""
    # CASE: 너무 넓음 → 폭을 줄인다
    if image_bgr.shape[1] > max_width:
        scale = max_width / image_bgr.shape[1]
        image_bgr = cv2.resize(image_bgr, (max_width, int(round(image_bgr.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, 86])
    # CASE: 인코딩 실패
    if not ok:
        raise RuntimeError(f"그림을 저장할 수 없습니다: {path}")
    path.write_bytes(encoded.tobytes())


def main() -> None:
    """명령줄 인자를 읽어 문서용 그림을 만든다."""
    parser = argparse.ArgumentParser(description="문서용 설명 그림 만들기 (합성 이미지)")
    parser.add_argument("--pretest", required=True, help="tools.make_pretest_set으로 만든 사전 테스트 폴더")
    parser.add_argument("--out", default="docs/images", help="그림을 저장할 폴더")
    args = parser.parse_args()
    pretest, out = Path(args.pretest), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings()
    reader = NumberingReader()
    save_jpeg(out / "steps_pipeline.jpg", make_pipeline_steps(pretest / STEPS_IMAGE, reader, settings))
    save_jpeg(out / "steps_search_models.jpg", make_search_model_cases(pretest, settings))
    print(f"저장: {out / 'steps_pipeline.jpg'}, {out / 'steps_search_models.jpg'}")


if __name__ == "__main__":
    main()
