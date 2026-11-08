"""합성 이미지로 정확도 측정.

make_synthetic.py로 만든 이미지(정답 JSON 포함)를 처리하고 아래 항목을 검사한다.
- 기울기 오차가 1° 이하인지
- 글자가 하나도 잘리지 않았는지
- 넘버링 상하좌우에 1mm 이상 남았는지
- 넘버링을 정확히 읽었는지
- 정답 기준 자르기 위치와 1.5mm 이내로 딱 맞는지 (여백을 덜 잘랐거나 문서를 더 잘랐는지)
- 잘려 나간 종이가 가장 깊은 곳에서 몇 mm인지 (참고 지표)
- 결과에 남은 여백이 종이에서 가장 멀리 떨어진 거리 (완료 파일은 1.5mm 미만이어야 함)
- 결과 분류가 맞는지 (겹친 문서 → 검수필요, 정답 자르기에도 여백이 1.5mm 이상 남는 문서 → 검수필요, 그 외 → 완료)
가장 중요한 지표: "틀린 넘버링을 완료로 처리한 수"는 0이어야 한다.

사용법:
    python -m tools.evaluate --data 합성이미지폴더 --report 보고서.md [--failures 실패이미지폴더]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from auto_image_editor.crop_planner import plan_crop_at_angle
from auto_image_editor.geometry import invert_affine, transform_points
from auto_image_editor.image_io import read_image
from auto_image_editor.numbering_reader import NumberingReader
from auto_image_editor.first_search_model import polygon_to_mask
from auto_image_editor.pipeline import ScaleMapping, make_work_image, margin_depth_mm, process_loaded
from auto_image_editor.review_image import make_review_image
from auto_image_editor.settings import STATUS_DONE, STATUS_REVIEW, Settings

ANGLE_TOLERANCE_DEG = 1.0
TIGHTNESS_TOLERANCE_MM = 1.5
PAPER_CUT_LIMIT_MM = 3.0  # 내용이 잘리지 않는다면 종이는 이만큼까지만 잘라도 된다 (참고 지표)
# 종이와 여백 색 차이가 이보다 작고 그림자·경계선도 없으면 사람 눈으로도 문서 외곽을 알 수 없다
# (검수필요가 정답. 완료로 냈다면 자르기·넘버링 등 모든 검사가 맞아야 정답: 2026-11-02 2차 탐색 모델이 이런 문서도 정확히 찾는다)
INVISIBLE_OUTLINE_DELTA_E = 2.0
# 참고 지표 (2026-11-03): 종이 끝까지 닿은 내용(종이 끝까지 인쇄된 사진·그림, 종이 끝에서 잘린 글줄)은 종이 끝에서 이 거리(mm) 안에 닿은
# 상자로 보고, 이 깊이(mm)까지 잘린 것은 '종이 끝 흐린 띠 안의 잘림'으로 따로 센다. 통과 판정(pass)은 바꾸지 않고 pass_edge에만 쓴다
EDGE_CONTENT_TOUCH_MM = 0.5
EDGE_CONTENT_CUT_ALLOWANCE_MM = 0.5

_reader = None


def get_reader() -> NumberingReader:
    """작업 프로세스마다 OCR 엔진을 하나씩 만든다."""
    global _reader
    # CASE: 이 프로세스에서 처음 쓸 때만 엔진을 만든다
    if _reader is None:
        _reader = NumberingReader(threads=1)
    return _reader


def truth_content_boxes(truth: dict) -> list:
    """정답 내용 상자 목록: 이미지 안에 다 있는 글자·그림 상자와, 이미지 끝에 걸려 일부만 보이는 내용의 보이는 부분(2026-11-05부터).

    이미지 끝까지 보이는 내용은 지키고 원본 밖은 채운 쐐기 여백으로 남기는 것이 정답이라, 정답 자르기와 글자 잘림 검사에 함께 쓴다.
    예전 정답(words_partial 없음)은 이미지 안에 다 있는 상자만 쓴다.
    """
    return list(truth["words"]) + list(truth.get("words_partial", []))


def truth_numbering_points(truth: dict) -> list:
    """정답 넘버링 잉크를 감싸는 점들: 잉크 볼록 껍질이 있으면 그것, 없으면(예전 정답) 잉크 영역 네 꼭짓점.

    네 꼭짓점은 기울어진 직사각형이라 기울어 찍힌 도장에서 모서리가 실제 잉크보다 튀어나와 1mm 여백을 작게 잰다.
    """
    hull = truth["numbering"].get("hull")
    # CASE 1: 잉크 볼록 껍질이 있음
    if hull:
        return hull
    # CASE 2: 예전 정답 (네 꼭짓점만 있음)
    return truth["numbering"]["box"]


def truth_shadow_polygons(truth: dict) -> list:
    """정답의 그림자 다각형 목록 (첫 번째 그림자 + 이웃한 변의 두 번째 그림자)."""
    polygons = []
    # CASE: 첫 번째 그림자가 있음
    if truth.get("shadow") and len(truth["shadow"]["polygon"]):
        polygons.append(truth["shadow"]["polygon"])
    polygons.extend(polygon for polygon in truth.get("extra_shadows", []) if len(polygon))
    return polygons


def outline_invisible(truth: dict) -> bool:
    """종이와 여백 색이 거의 같고(ΔE 2 미만) 그림자·경계선도 없어 문서 외곽을 알 수 없는 이미지인지 (흰 덮개 위 흰 종이 등).

    그림·사진이 종이 끝까지 닿는 문서는 정답에 기록된 '안 보이는 변'(종이 끝 안팎 색을 변마다 견준 것)으로 판단한다.
    """
    options = truth["options"]
    # CASE: 변마다 종이 끝 안팎 색을 견준 기록이 있음 → 안 보이는 변이 하나라도 있으면 외곽을 알 수 없다
    if "edge_hidden_sides" in truth:
        return len(truth["edge_hidden_sides"]) > 0
    return (
        truth["paper_background_delta_e"] < INVISIBLE_OUTLINE_DELTA_E
        and not options.get("shadow_side")
        and not options.get("outline_shadow")
    )


def stamp_zone_position(truth: dict, settings: Settings) -> str:
    """정답 넘버링 중심이 문서 모서리 구역(오른쪽 25% × 아래 15%) 안인지 본다.

    돌려주는 값: "inside"(안) / "outside"(밖) / "border"(경계 2mm 안팎이라 어느 쪽으로 판단해도 됨)
    작은 문서(영수증 등)에서는 모서리 구역도 작아져, 종이 끝에서 조금 떨어진 도장이 구역 밖이 될 수 있다.
    """
    angle = np.radians(truth["paper_angle_deg"])
    # 종이 기울기만큼 되돌려 바로 세운 좌표 (회전 중심은 상관없음)
    unrotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    paper = np.asarray(truth["paper_polygon"], dtype=np.float64) @ unrotate.T
    center = np.asarray(truth["numbering"]["box"], dtype=np.float64).mean(axis=0) @ unrotate.T
    px_per_mm = truth.get("dpi", 300) / 25.4
    x0, y0 = paper.min(axis=0)
    x1, y1 = paper.max(axis=0)
    zone_x0 = x1 - settings.numbering_zone_width_ratio * (x1 - x0)
    zone_y0 = y1 - settings.numbering_zone_height_ratio * (y1 - y0)
    # 모서리 구역 왼쪽·위쪽 경계에서 안쪽(+)으로 떨어진 거리 (mm)
    inside_mm = min(center[0] - zone_x0, center[1] - zone_y0) / px_per_mm
    # CASE 1: 경계 근처
    if abs(inside_mm) < 2.0:
        return "border"
    # CASE 2: 안 / 밖
    return "inside" if inside_mm > 0 else "outside"


def upright_bounding_rectangle(polygon: np.ndarray, angle_deg: float) -> np.ndarray:
    """다각형을 기울기만큼 되돌려 바로 세웠을 때 감싸는 직사각형을, 다시 기울인 네 꼭짓점으로 돌려준다."""
    center = tuple(polygon.mean(axis=0))
    upright = transform_points(cv2.getRotationMatrix2D(center, -angle_deg, 1.0), polygon)
    x0, y0 = upright.min(axis=0)
    x1, y1 = upright.max(axis=0)
    rectangle = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    return transform_points(cv2.getRotationMatrix2D(center, angle_deg, 1.0), rectangle)


def oracle_sides(truth: dict, loaded, settings: Settings) -> tuple:
    """정답 정보(진짜 종이 모양·글자 위치·넘버링 위치·기울기)로 계산한 '정답 자르기 영역'을 구한다.

    돌려주는 값: (정답 자르기 계획, 원본 → 작업 좌표 변환)
    """
    work_bgr = make_work_image(loaded.bgr, loaded.dpi, settings.work_dpi)
    mapping = ScaleMapping(loaded.bgr.shape, work_bgr.shape)
    to_work = mapping.full_to_work
    work_px_per_mm = loaded.dpi / 25.4 / mapping.factor

    paper_polygon = truth["paper_polygon"]
    # CASE: 덮개를 펼친 봉투 → 덮개 끝까지 다 남기는 것이 정답 (요구사항 2026-11-01: 덮개 양옆의 비스듬한 빈 곳은 여백으로 남는다).
    # 바로 세웠을 때 봉투(덮개 포함)를 감싸는 직사각형 전체를 정답 자르기 기준으로 쓴다 (2026-11-05 채점 바로잡음)
    if truth.get("options", {}).get("envelope_flap_open"):
        paper_polygon = upright_bounding_rectangle(np.asarray(paper_polygon, dtype=np.float64), truth["paper_angle_deg"])
    paper = polygon_to_mask(transform_points(to_work, paper_polygon), work_bgr.shape[:2])
    # CASE: 모서리가 접히거나 찢어진 종이 → 원래 직사각형 두 변에서 edge_trim_max_mm보다 깊은 없어진 자리는 종이로 채우고, 얕은 자리는 덮개로 두어
    # 정답 자르기를 계산한다 (요구사항 2026-11-08, R3-9 바꿈: 내용이 없으면 종이를 조금 잘라 덮개를 줄이고, 내용이 있으면 종이 전체를 남긴다.
    # 프로그램의 pipeline.split_missing_corners·crop_planner.edge_trim_zone과 같은 기준)
    if truth.get("paper_polygon_intact") is not None and not truth.get("options", {}).get("envelope_flap_open"):
        intact = polygon_to_mask(transform_points(to_work, truth["paper_polygon_intact"]), work_bgr.shape[:2])
        missing = (intact > 0) & (paper == 0)
        depth_mm = cv2.distanceTransform(intact, cv2.DIST_L2, 5) / work_px_per_mm
        shallow = missing & (depth_mm <= settings.edge_trim_max_mm)
        paper = paper.copy()
        paper[missing & ~shallow] = 255
    # CASE: 그림자가 있으면 그림자 영역은 종이에서 뺀다
    for polygon in truth_shadow_polygons(truth):
        shadow = polygon_to_mask(transform_points(to_work, polygon), work_bgr.shape[:2])
        paper = cv2.bitwise_and(paper, cv2.bitwise_not(shadow))
    content_boxes = truth_content_boxes(truth)
    words = np.concatenate([np.asarray(box, dtype=np.float64).reshape(-1, 2) for box in content_boxes]) if content_boxes else np.zeros((0, 2))
    content = transform_points(to_work, words) if len(words) else None
    numbering = transform_points(to_work, truth_numbering_points(truth))
    plan = plan_crop_at_angle(paper, content, numbering, truth["paper_angle_deg"], work_px_per_mm, settings.numbering_margin_mm,
                              trim_max_mm=settings.edge_trim_max_mm)
    return plan, mapping


def side_differences_mm(result, plan, mapping: ScaleMapping, px_per_mm_work: float) -> dict:
    """결과 자르기 영역과 정답 자르기 영역의 변별 차이 (mm, +면 더 넓게 남김, -면 더 많이 자름)."""
    crop_work = transform_points(mapping.full_to_work, result.geometry["crop_polygon"])
    crop_in_oracle = transform_points(plan.frame.matrix, crop_work)
    top_left, top_right, bottom_right, bottom_left = crop_in_oracle
    x0, y0, x1, y1 = plan.rect
    return {
        "top": (y0 - (top_left[1] + top_right[1]) / 2) / px_per_mm_work,
        "bottom": ((bottom_left[1] + bottom_right[1]) / 2 - y1) / px_per_mm_work,
        "left": (x0 - (top_left[0] + bottom_left[0]) / 2) / px_per_mm_work,
        "right": ((top_right[0] + bottom_right[0]) / 2 - x1) / px_per_mm_work,
    }


def truth_paper_masks(truth: dict, mapping: ScaleMapping, work_shape: tuple) -> tuple:
    """정답 종이 마스크 두 가지(작업 좌표)를 만든다.

    돌려주는 값: (그림자를 뺀 종이 = 잘라도 되는지 볼 때, 종이 + 그림자 = 여백인지 볼 때)
    그림자는 잘라야 하는 부분이지만, 그 아래 글자 때문에 남긴 그림자는 여백으로 세지 않는다.
    """
    to_work = mapping.full_to_work
    paper = polygon_to_mask(transform_points(to_work, truth["paper_polygon"]), work_shape)
    paper_without_shadow = paper
    paper_with_shadow = paper
    # CASE: 그림자가 있음 → 그림자를 종이에서 뺀 것과 종이에 더한 것을 따로 만든다
    for polygon in truth_shadow_polygons(truth):
        shadow = polygon_to_mask(transform_points(to_work, polygon), work_shape)
        paper_without_shadow = cv2.bitwise_and(paper_without_shadow, cv2.bitwise_not(shadow))
        paper_with_shadow = cv2.bitwise_or(paper_with_shadow, shadow)
    return paper_without_shadow, paper_with_shadow


def paper_cut_depth_mm(paper: np.ndarray, result, mapping: ScaleMapping, work_px_per_mm: float) -> float:
    """결과에서 잘려 나간 종이(그림자 제외) 중 가장 깊은 곳이 자른 선에서 몇 mm인지 잰다."""
    crop = polygon_to_mask(transform_points(mapping.full_to_work, result.geometry["crop_polygon"]), paper.shape)
    cut_paper = (paper > 0) & (crop == 0)
    # CASE: 잘려 나간 종이가 없음
    if not cut_paper.any():
        return 0.0
    distance_to_crop = cv2.distanceTransform((crop == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return float(distance_to_crop[cut_paper].max() / work_px_per_mm)


def oracle_crop_polygon(plan) -> np.ndarray:
    """정답 자르기 영역의 네 꼭짓점 (원본 작업 좌표, 원본 밖으로 나갈 수 있음)."""
    x0, y0, x1, y1 = plan.rect
    return transform_points(invert_affine(plan.frame.matrix), [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def result_margin_mm(
    paper_with_shadow: np.ndarray,
    result,
    mapping: ScaleMapping,
    work_px_per_mm: float,
    unavoidable_polygon: np.ndarray | None = None,
) -> float:
    """결과에 남은 여백(진짜 종이·그림자가 아닌 곳, 원본 밖을 채운 부분 포함)이 종이에서 가장 멀리 떨어진 거리(mm).

    unavoidable_polygon(정답 자르기 영역, 원본 작업 좌표)을 주면 그 안도 여백으로 세지 않아,
    정답대로 잘라도 남는 여백(문서 모양 때문에 어쩔 수 없는 여백, 원본 밖을 채운 쐐기 포함)을 뺀 '피할 수 있었던 여백'을 잰다.
    """
    crop_points = transform_points(mapping.full_to_work, result.geometry["crop_polygon"])
    height, width = paper_with_shadow.shape
    # 자르기 영역이 원본 밖으로 나갈 수 있어 그만큼 넓힌 판에서 잰다
    pad = int(np.ceil(max(0.0, -crop_points.min(), crop_points[:, 0].max() - width, crop_points[:, 1].max() - height))) + 2
    allowed = cv2.copyMakeBorder(paper_with_shadow, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    # CASE: 정답 자르기 영역을 받음 → 넓힌 판 좌표로 옮겨 그 안(원본 밖 포함)도 여백이 아닌 곳으로 칠한다
    if unavoidable_polygon is not None:
        cv2.fillPoly(allowed, [np.round(np.asarray(unavoidable_polygon) + pad).astype(np.int32)], 255)
    crop = polygon_to_mask(crop_points + pad, allowed.shape)
    margin = (crop > 0) & (allowed == 0)
    # CASE: 남은 여백이 없음
    if not margin.any():
        return 0.0
    distance_to_paper = cv2.distanceTransform((allowed == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return float(distance_to_paper[margin].max() / work_px_per_mm)


def truth_path_for(image_path: Path) -> Path:
    """이미지의 정답 JSON 경로를 찾는다."""
    next_to_image = image_path.with_suffix(".json")
    # CASE 1: 이미지 옆에 정답이 있음 (make_synthetic.py로 만든 세트)
    if next_to_image.exists():
        return next_to_image
    # CASE 2: truth_json 하위 폴더에 정답이 있음 (make_pretest_set.py로 만든 사전 테스트 세트)
    return image_path.parent / "truth_json" / f"{image_path.stem}.json"


def evaluate_one(image_path: str, failure_dir: str | None, use_second_search_model: bool | None = None) -> dict:
    """합성 이미지 1장을 처리하고 정답과 비교한다.

    use_second_search_model: 2차 탐색 모델을 쓸지 (설정 use_second_search_model). None이면 설정 기본값 그대로
    """
    settings = Settings()
    # CASE: 2차 탐색 모델 사용 여부를 정해 줌 → 설정 기본값 대신 그 값
    if use_second_search_model is not None:
        settings.use_second_search_model = use_second_search_model
    path = Path(image_path)
    truth = json.loads(truth_path_for(path).read_text(encoding="utf-8"))
    loaded = read_image(path, settings.default_dpi)
    result = process_loaded(loaded, settings, get_reader(), path)
    options = truth["options"]

    record = {
        "file": path.name,
        "features": feature_names(options, truth),
        "status": result.status,
        "reasons": " / ".join(result.reasons),
        "basis": result.angle_basis,
        "numbering_truth": truth["numbering"]["text"],
        "numbering_read": result.numbering or "",
        "numbering_score": round(result.numbering_score, 3),
        "elapsed": round(result.elapsed_sec, 2),
    }

    # 겹친 문서는 검수 폴더로 가는지만 본다 (두 번째 종이가 거의 안 보이면 어느 쪽이든 정답)
    if truth["overlap"]:
        barely_visible = truth.get("overlap_visible_mm2", 1e9) < 300
        record["status_ok"] = result.status == STATUS_REVIEW or barely_visible
        record["pass"] = record["status_ok"]
        record["pass_edge"] = record["pass"]
        record["wrong_number_accepted"] = False
        save_failure(record, result, loaded, failure_dir)
        return record

    angle_error = abs(result.paper_angle_deg - truth["paper_angle_deg"])
    record["angle_error"] = round(angle_error, 3)
    record["angle_ok"] = angle_error <= ANGLE_TOLERANCE_DEG

    output_w, output_h = result.geometry["output_size"]
    matrix = result.geometry["output_matrix"]

    cut_words = 0
    deep_cut_words = 0
    edge_cut_mm = 0.0
    full_px_per_mm = loaded.dpi / 25.4
    paper_outline = np.asarray(truth["paper_polygon"], dtype=np.float32)
    cut_partial = 0
    whole_count = len(truth["words"])
    for box_index, box in enumerate(truth_content_boxes(truth)):
        corners = transform_points(matrix, box)
        # CASE: 글자 상자가 결과 이미지 밖으로 나감 = 잘림
        if corners[:, 0].min() < -1 or corners[:, 1].min() < -1 or corners[:, 0].max() > output_w + 1 or corners[:, 1].max() > output_h + 1:
            cut_words += 1
            cut_partial += box_index >= whole_count
            depth_mm = max(-corners[:, 0].min(), -corners[:, 1].min(), corners[:, 0].max() - output_w, corners[:, 1].max() - output_h) / full_px_per_mm
            touches_edge = min(cv2.pointPolygonTest(paper_outline, (float(x), float(y)), True) for x, y in np.asarray(box, dtype=np.float64)) <= EDGE_CONTENT_TOUCH_MM * full_px_per_mm
            # CASE: 종이 끝까지 닿은 내용이 종이 끝 흐린 띠 깊이 안에서만 잘림 → 참고 지표에서는 잘림으로 세지 않는다
            if touches_edge and depth_mm <= EDGE_CONTENT_CUT_ALLOWANCE_MM:
                edge_cut_mm = max(edge_cut_mm, depth_mm)
            # CASE: 그보다 깊게 잘림
            else:
                deep_cut_words += 1
    record["cut_words"] = cut_words
    record["cut_partial_words"] = cut_partial  # 그중 이미지 끝에 걸려 일부만 보이는 내용
    record["words_ok"] = cut_words == 0
    record["edge_cut_mm"] = round(edge_cut_mm, 2)
    record["words_ok_edge"] = deep_cut_words == 0

    margin_px = settings.numbering_margin_mm * loaded.dpi / 25.4
    numbering_corners = transform_points(matrix, truth_numbering_points(truth))
    margins = [
        numbering_corners[:, 0].min(),
        numbering_corners[:, 1].min(),
        output_w - numbering_corners[:, 0].max(),
        output_h - numbering_corners[:, 1].max(),
    ]
    record["numbering_min_margin_mm"] = round(min(margins) / (loaded.dpi / 25.4), 2)
    record["numbering_margin_ok"] = min(margins) >= margin_px - 1.5

    numbering_correct = result.numbering == truth["numbering"]["text"]
    record["numbering_ok"] = numbering_correct
    record["wrong_number_accepted"] = result.status == STATUS_DONE and not numbering_correct

    plan, mapping = oracle_sides(truth, loaded, settings)
    work_px_per_mm = loaded.dpi / 25.4 / mapping.factor
    differences = side_differences_mm(result, plan, mapping, work_px_per_mm)
    record["tight_max_mm"] = round(max(abs(value) for value in differences.values()), 2)
    record["tight_detail"] = " ".join(f"{side}:{value:+.1f}" for side, value in differences.items())
    record["tight_ok"] = record["tight_max_mm"] <= TIGHTNESS_TOLERANCE_MM
    work_shape = (int(round(mapping.work_center[1] * 2)), int(round(mapping.work_center[0] * 2)))  # 작업 이미지 (높이, 너비)
    paper_without_shadow, paper_with_shadow = truth_paper_masks(truth, mapping, work_shape)
    record["paper_cut_mm"] = round(paper_cut_depth_mm(paper_without_shadow, result, mapping, work_px_per_mm), 2)
    record["paper_cut_ok"] = record["paper_cut_mm"] <= PAPER_CUT_LIMIT_MM
    # 여백 (요구사항 2026-10-31): 찢어진 모서리·사다리꼴 날개·펼친 봉투 덮개처럼 문서 모양 때문에 정답대로 잘라도 남는 여백은
    # 남긴 채 완료가 정답이다. 완료 파일에는 그보다 더 남긴 여백(문서를 잘못 찾아 생긴 여백)이 기준 이상이면 안 된다
    record["margin_mm"] = round(result_margin_mm(paper_with_shadow, result, mapping, work_px_per_mm), 2)
    oracle_margin = margin_depth_mm(paper_with_shadow, plan.frame, plan.rect, work_px_per_mm)
    record["oracle_margin_mm"] = round(oracle_margin, 2)
    record["avoidable_margin_mm"] = round(result_margin_mm(paper_with_shadow, result, mapping, work_px_per_mm, oracle_crop_polygon(plan)), 2)
    record["margin_ok"] = result.status != STATUS_DONE or record["avoidable_margin_mm"] < settings.margin_review_mm
    zone = stamp_zone_position(truth, settings)
    record["stamp_zone"] = zone

    invisible = outline_invisible(truth)
    # 결과 분류
    # CASE: 문서 외곽을 알 수 없음 (색이 거의 같고 그림자·경계선 없음) → 검수필요가 정답.
    # 완료로 냈다면 넘버링을 정확히 읽고 아래 다른 검사(자르기 위치 등)도 모두 맞아야 정답
    if invisible:
        record["status_ok"] = result.status in (STATUS_REVIEW, STATUS_DONE)
        numbering_requirement = numbering_correct or result.status == STATUS_REVIEW
    # CASE: 넘버링이 거의 안 보임 → 검수 폴더로 가도 정답으로 본다
    elif truth["numbering"]["hard"]:
        record["status_ok"] = (result.status == STATUS_DONE and numbering_correct) or result.status == STATUS_REVIEW
        numbering_requirement = True
    # CASE: 넘버링이 우측 하단이 아님 → 우측 하단만 찾으므로 "넘버링 미인식"으로 검수 폴더에 가야 정답
    elif options.get("stamp_position", "bottom_right") != "bottom_right":
        record["status_ok"] = result.status == STATUS_REVIEW
        numbering_requirement = True
    # CASE: 넘버링이 우측 하단이지만 문서 모서리 구역 밖 (작은 문서) → "모서리 구역 밖"으로 검수필요가 정답
    elif zone == "outside":
        record["status_ok"] = result.status == STATUS_REVIEW
        numbering_requirement = True
    # CASE: 넘버링이 모서리 구역 경계 근처 → 완료·검수필요 모두 정답 (완료면 넘버링을 정확히 읽어야 함)
    elif zone == "border":
        record["status_ok"] = result.status in (STATUS_DONE, STATUS_REVIEW)
        numbering_requirement = numbering_correct or result.status == STATUS_REVIEW
    # CASE: 일반 넘버링 → 완료로 분류되고 정확히 읽어야 정답
    else:
        record["status_ok"] = result.status == STATUS_DONE
        numbering_requirement = numbering_correct
    record["pass"] = all([
        record["angle_ok"], record["words_ok"], record["numbering_margin_ok"],
        record["tight_ok"], record["status_ok"], record["margin_ok"], numbering_requirement,
    ])
    # 참고 지표: 종이 끝까지 닿은 내용의 0.5mm 이내 잘림은 잘림으로 세지 않은 통과
    record["pass_edge"] = all([
        record["angle_ok"], record["words_ok_edge"], record["numbering_margin_ok"],
        record["tight_ok"], record["status_ok"], record["margin_ok"], numbering_requirement,
    ])
    # CASE: 외곽을 알 수 없는 문서를 검수필요로 보냄 → 사람이 직접 자르므로 자르기 결과는 채점하지 않는다
    if invisible and result.status == STATUS_REVIEW:
        record["pass"] = True
        record["pass_edge"] = True
    save_failure(record, result, loaded, failure_dir)
    return record


def save_failure(record: dict, result, loaded, failure_dir: str | None) -> None:
    """실패한 경우 확인용 이미지를 저장한다 (원인 분석용)."""
    # CASE: 저장할 폴더가 없거나 통과함 → 저장하지 않음
    if failure_dir is None or record["pass"]:
        return
    lines = [f"{key}={record.get(key)}" for key in ("features", "angle_error", "cut_words", "numbering_truth", "numbering_read", "numbering_min_margin_mm", "tight_detail", "reasons", "basis")]
    review = make_review_image(loaded.bgr, result.geometry, result.status, lines, 1400)
    cv2.imwrite(str(Path(failure_dir) / record["file"]), review)


def feature_names(options: dict, truth: dict) -> str:
    """합성 이미지의 주요 특징을 짧은 이름으로 정리한다."""
    names = []
    # CASE: 미농지 (반투명 종이)
    if options.get("paper_color_name") == "mino":
        names.append("mino" + ("+show_through" if options.get("show_through") else ""))
    # CASE: 직사각형이 아닌 모양
    if options["shape"] != "rect":
        names.append(options["shape"] + ("+wing" if options.get("wing_text") else ""))
    # CASE: 그림자 있음
    if options.get("shadow_side"):
        names.append("shadow" + ("+onpaper" if options.get("shadow_on_paper") else ""))
    # CASE: 이미지 끝에 걸린 변 있음
    if options.get("cut_sides"):
        names.append("cut:" + ",".join(options["cut_sides"]))
    for key in ("postit", "overlap", "dark_corner", "stamp_near_edge", "stamp_faint", "edge_text", "low_contrast",
                "lid_dust", "dog_ear", "wavy_edges", "ruled_lines", "handwriting", "photo_block", "distractor_number",
                "stamp_smudge", "tape", "color_cast", "content_bleed", "aged", "fold_line", "punch_holes", "stain",
                "staple", "outline_shadow"):
        # CASE: 해당 특징이 켜져 있음
        if options.get(key):
            names.append(key)
    # CASE: 흰 덮개 위 흰 종이 (색 차이 ΔE 0~2)
    if options.get("background_color_name") == "white_same":
        names.append("white_on_white")
    # CASE: 봉투 (서류봉투·돈봉투, 덮개가 펼쳐졌는지)
    if options.get("envelope"):
        names.append("envelope_" + options["envelope"] + ("+flap_open" if options.get("envelope_flap_open") else ""))
    # CASE: 덮개 색이 크게 바뀌는 그라데이션 (2026-11-06 새 케이스)
    if options.get("cover_gradient_style"):
        names.append("cover_grad:" + options["cover_gradient_style"])
    # CASE: 심하게 울퉁불퉁한 변 (2026-11-06 새 케이스)
    if options.get("rough_sides"):
        names.append(f"rough:{','.join(options['rough_sides'])}:{options.get('rough_amplitude_mm', 0):.1f}mm")
    # CASE: 300dpi가 아닌 스캔
    if options.get("scan_dpi", 300) != 300:
        names.append(f"dpi{options['scan_dpi']}")
    # CASE: 파일의 해상도 정보가 없거나 틀림
    if options.get("dpi_metadata", "normal") != "normal":
        names.append("dpi_" + options["dpi_metadata"])
    # CASE: 고르지 않은 조명
    if options.get("lighting", 0) > 0:
        names.append("lighting")
    # CASE: 초점이 맞지 않은 흐린 스캔
    if options.get("extra_blur", 0) > 0:
        names.append("blur")
    # CASE: JPG 압축이 심함
    if options.get("jpeg_quality", 90) < 75:
        names.append("jpeg_low")
    # CASE: 이미지 끝의 검은 띠
    if options.get("scanner_strip"):
        names.append("scanner_strip")
    # CASE: 이웃한 두 변에 그림자
    if options.get("shadow_side2"):
        names.append("shadow2")
    # CASE: 넘버링 글자 크기가 작거나 큼
    if options.get("stamp_scale", "normal") != "normal":
        names.append("stamp_" + options["stamp_scale"])
    # CASE: 넘버링 도장이 더 기울어 찍힘
    if options.get("stamp_extra_tilt", 0):
        names.append("stamp_tilt")
    # CASE: 본문 글이 아닌 문서 (표만·흑백 풍경 그림·막대그래프·거의 빈 문서·서식)
    if options.get("content_style", "text") != "text":
        names.append(options["content_style"])
    # CASE: 종이 전체가 사진 → 사진 밝기·흰 테두리 표시
    if options.get("content_style") == "photo":
        names.append("photo_" + options.get("photo_tone", "normal") + ("+border" if options.get("photo_border_mm", 0) > 0 else ""))
    for key in ("stamp_label", "printed_frame", "header_bar"):
        # CASE: 사진·테두리 진단 세트의 특징이 켜져 있음
        if options.get(key):
            names.append(key)
    # CASE: 그림이 종이 끝까지 닿는 변이 있음
    if options.get("picture_bleed_sides"):
        names.append("bleed:" + ",".join(options["picture_bleed_sides"]))
    # CASE: 한글 문서
    if options.get("language", "latin") != "latin":
        names.append(options["language"])
    # CASE: 연필 글씨
    if options.get("ink", "print") != "print":
        names.append(options["ink"])
    # CASE: 빨간·파란 넘버링
    if options.get("stamp_ink", "black") != "black":
        names.append("stamp_" + options["stamp_ink"])
    paper_w, paper_h = options.get("paper_size_mm", (210, 297))
    # CASE: 짧은 변이 140mm 미만인 작은 문서 (영수증 등)
    if min(paper_w, paper_h) < 140:
        names.append("small_paper")
    # CASE: 가로로 긴 문서
    if paper_w > paper_h:
        names.append("landscape")
    # CASE: 넘버링이 우측 하단이 아님
    if options.get("stamp_position") != "bottom_right":
        names.append("stamp@" + options["stamp_position"])
    # CASE: 5도보다 많이 기울어짐
    if abs(options["angle_deg"]) > 5:
        names.append("tilt>5")
    return ",".join(names) or "basic"


def write_report(records: list, report_path: Path) -> None:
    """정확도 보고서(마크다운)를 쓴다."""
    total = len(records)
    passed = sum(record["pass"] for record in records)
    normal = [record for record in records if "angle_error" in record]
    lines = [
        "# 합성 이미지 정확도 보고서",
        "",
        f"- 전체: {total}장, 모든 검사 통과: {passed}장 ({passed / total * 100:.1f}%)",
        f"- 틀린 넘버링을 완료로 처리: {sum(record['wrong_number_accepted'] for record in records)}장 (0이어야 함)",
    ]
    # CASE: 겹친 문서가 아닌 이미지가 있을 때만 세부 지표 계산
    if normal:
        angle_errors = np.array([record["angle_error"] for record in normal])
        lines += [
            f"- 기울기 오차: 평균 {angle_errors.mean():.3f}°, 최대 {angle_errors.max():.3f}°, 1° 이하 {np.mean(angle_errors <= ANGLE_TOLERANCE_DEG) * 100:.1f}%",
            f"- 글자 잘림 없음: {np.mean([record['words_ok'] for record in normal]) * 100:.1f}%",
            f"- 넘버링 1mm 여백 확보: {np.mean([record['numbering_margin_ok'] for record in normal]) * 100:.1f}%",
            f"- 넘버링 정확히 읽음: {np.mean([record['numbering_ok'] for record in normal]) * 100:.1f}%",
            f"- 자르기 위치 정답과 {TIGHTNESS_TOLERANCE_MM}mm 이내: {np.mean([record['tight_ok'] for record in normal]) * 100:.1f}%",
            f"- 결과 분류 정확: {np.mean([record['status_ok'] for record in records]) * 100:.1f}%",
            f"- 평균 처리 시간: {np.mean([record['elapsed'] for record in records]):.2f}초/장",
        ]

    # 완료 파일 신뢰도: 완료로 분류된 파일에 문제가 없는지 (가장 중요)
    done_normal = [record for record in normal if record["status"] == STATUS_DONE]
    done_overlap = [record for record in records if "angle_error" not in record and record["status"] == STATUS_DONE]
    problem_counts = {
        "틀린 넘버링": sum(not record["numbering_ok"] for record in done_normal),
        "글자 잘림": sum(not record["words_ok"] for record in done_normal),
        "넘버링 1mm 부족": sum(not record["numbering_margin_ok"] for record in done_normal),
        "기울기 1° 초과": sum(not record["angle_ok"] for record in done_normal),
    }
    problem_files = sum(
        not (record["numbering_ok"] and record["words_ok"] and record["numbering_margin_ok"] and record["angle_ok"])
        for record in done_normal
    )
    loose = sum(not record["tight_ok"] for record in done_normal)
    wide_margin = sum(not record.get("margin_ok", True) for record in done_normal)
    lines += [
        "",
        "## 완료 파일 신뢰도 (가장 중요한 지표)",
        "",
        f"- 겹치지 않은 문서 {len(normal)}장 중 완료로 자동 처리: {len(done_normal)}장 (자동 처리율 {len(done_normal) / max(len(normal), 1) * 100:.1f}%)",
        f"- 완료 파일 중 문제가 있는 파일: {problem_files}장 ({', '.join(f'{name} {count}' for name, count in problem_counts.items())})",
        f"- 완료 파일 중 정답보다 여백을 1.5mm 넘게 남긴 파일 (내용 손실 없음): {loose}장",
        f"- 완료 파일 중 피할 수 있었던 여백(문서를 잘못 찾아 남긴 여백)이 1.5mm 이상인 파일: {wide_margin}장",
        f"- 겹친 문서를 완료로 처리: {len(done_overlap)}장 / 겹친 문서 {total - len(normal)}장",
    ]
    reason_counts = defaultdict(int)
    for record in records:
        if record["status"] != STATUS_DONE and record["reasons"]:
            for reason in record["reasons"].split(" / "):
                reason_counts[reason.split(" (")[0].split(" - ")[0]] += 1
    if reason_counts:
        lines += ["", "## 검수필요로 보낸 사유", "", "| 사유 | 장수 |", "|---|---|"]
        for reason, count in sorted(reason_counts.items(), key=lambda item: -item[1]):
            lines.append(f"| {reason} | {count} |")

    # 특징별 통과율
    by_feature = defaultdict(list)
    for record in records:
        for name in record["features"].split(","):
            by_feature[name.split(":")[0]].append(record["pass"])
    lines += ["", "## 특징별 통과율", "", "| 특징 | 장수 | 통과 |", "|---|---|---|"]
    for name, values in sorted(by_feature.items()):
        lines.append(f"| {name} | {len(values)} | {np.mean(values) * 100:.0f}% |")

    failed = [record for record in records if not record["pass"]]
    # CASE: 실패한 이미지가 있으면 목록을 적는다
    if failed:
        lines += ["", "## 실패 목록", "", "| 파일 | 특징 | 원인 |", "|---|---|---|"]
        for record in failed:
            # (numpy 참/거짓도 세도록 "is False" 대신 값으로 본다. 겹친 문서처럼 항목이 없으면 None)
            causes = [key for key in ("angle_ok", "words_ok", "numbering_margin_ok", "numbering_ok", "tight_ok", "status_ok", "margin_ok") if record.get(key) is not None and not record.get(key)]
            detail = f"{', '.join(causes)} | 각도오차 {record.get('angle_error')} 넘버링 {record['numbering_truth']}→{record['numbering_read']} 자르기 {record.get('tight_detail', '')} {record['reasons']}"
            lines.append(f"| {record['file']} | {record['features']} | {detail} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_records(csv_path: Path) -> list:
    """정확도 결과표(CSV)를 읽어 보고서용 기록으로 되돌린다."""
    records = []
    with open(csv_path, encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            record = {}
            for key, value in row.items():
                # CASE: 빈 칸 → 그 항목이 없던 기록 (겹친 문서는 세부 지표가 없음)
                if value == "":
                    if key in ("reasons", "numbering_read", "tight_detail"):
                        record[key] = ""
                    continue
                # CASE: 참/거짓
                if value in ("True", "False"):
                    record[key] = value == "True"
                    continue
                # CASE: 숫자 (넘버링·파일명은 글자로 둔다)
                try:
                    record[key] = value if key in ("numbering_truth", "numbering_read", "file") else float(value)
                except ValueError:
                    record[key] = value
            records.append(record)
    return records


def main() -> None:
    """명령줄 인자를 받아 정확도를 측정한다."""
    parser = argparse.ArgumentParser(description="합성 이미지 정확도 측정")
    parser.add_argument("--data", required=True, help="합성 이미지 폴더")
    parser.add_argument("--report", required=True, help="보고서(.md) 경로")
    parser.add_argument("--failures", default=None, help="실패한 경우 확인용 이미지를 저장할 폴더")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--only", nargs="*", default=None, help="특정 파일만 (예: sample_003.jpg)")
    parser.add_argument("--from-csv", default=None, help="이미 측정한 결과(CSV)로 보고서만 다시 쓴다")
    parser.add_argument("--second-search-model", dest="second_search_model", action="store_const", const=True, default=None,
                        help="2차 탐색 모델도 써서 처리한다 (설정 use_second_search_model 켜기)")
    parser.add_argument("--no-second-search-model", dest="second_search_model", action="store_const", const=False,
                        help="2차 탐색 모델을 쓰지 않는다 (1차 탐색 모델만, 설정 use_second_search_model 끄기)")
    args = parser.parse_args()

    # CASE: 측정은 다시 하지 않고 기존 결과표로 보고서만 다시 쓴다
    if args.from_csv:
        write_report(load_records(Path(args.from_csv)), Path(args.report))
        print(Path(args.report).read_text(encoding="utf-8"))
        return

    images = sorted(Path(args.data).glob("*.jpg"))
    # CASE: 특정 파일만 검사
    if args.only:
        images = [path for path in images if path.name in args.only]
    # CASE: 실패 이미지 저장 폴더를 지정함
    if args.failures:
        Path(args.failures).mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(evaluate_one, [str(path) for path in images], [args.failures] * len(images),
                                    [args.second_search_model] * len(images)))

    write_report(records, Path(args.report))
    csv_path = Path(args.report).with_suffix(".csv")
    keys = sorted({key for record in records for key in record})
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    print(Path(args.report).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
