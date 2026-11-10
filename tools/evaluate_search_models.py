"""문서 외곽 찾기만 따로 채점한다 (2026-11-01 1단계: 2차 탐색 모델(외곽 맞추기)과 1차 탐색 모델 비교).

합성 이미지의 정답 종이 모양과, 두 방법이 찾은 종이 외곽을 정답 기울기로 바로 세운 좌표에서 변마다 비교한다.
- 오차(mm): +는 찾은 변이 정답보다 바깥(여백이 남음), -는 안쪽(종이를 잘라 들어감)
- 이미지 끝에 걸린 변은 '이미지 안에 보이는 종이'를 정답으로 삼고 따로 표시한다
- 그림자는 정답 종이에서 뺀다 (요구사항: 경계선은 결과에서 뺀다)
- 모서리가 접히거나 찢어진 종이는 원래 직사각형 전체가 정답이다 (요구사항 2026-11-01)

사용 예:
    python -m tools.evaluate_search_models --data 시험폴더 --csv 결과.csv --report 결과.md
    python -m tools.evaluate_search_models 이미지1.jpg 이미지2.jpg
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import cv2
import numpy as np

from auto_image_editor import angle_selector
from auto_image_editor.crop_planner import make_rotated_frame
from auto_image_editor.geometry import transform_points
from auto_image_editor.image_io import read_image
from auto_image_editor.second_search_model import run_second_search
from auto_image_editor.first_search_model import run_first_search, polygon_to_mask
from auto_image_editor.pipeline import ScaleMapping, make_work_image
from auto_image_editor.settings import Settings
from tools.evaluate import feature_names, truth_path_for, truth_shadow_polygons

SIDE_NAMES = ("top", "bottom", "left", "right")
# 변 위치로 치는 최소 픽셀 수 (바로 세운 좌표의 한 행·열에 이만큼 종이가 있어야 그 행·열을 종이 끝으로 본다)
EXTREME_MIN_PIXELS = 3
# 정답 종이가 이미지 밖으로 이만큼(mm) 넘게 나가면 그 변은 '이미지 끝에 걸린 변'이다
CUT_SIDE_MIN_MM = 1.0
# 요약에서 '맞음'으로 치는 변 오차 (mm)
GOOD_ERROR_MM = 1.0


def side_extremes(mask: np.ndarray, frame) -> dict | None:
    """마스크를 바로 세운 좌표로 돌려 위·아래·왼쪽·오른쪽 끝 위치(픽셀)를 잰다. 종이가 없으면 None."""
    rotated = cv2.warpAffine(mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST) > 0
    row_counts = rotated.sum(axis=1)
    column_counts = rotated.sum(axis=0)
    rows = np.flatnonzero(row_counts >= EXTREME_MIN_PIXELS)
    columns = np.flatnonzero(column_counts >= EXTREME_MIN_PIXELS)
    # CASE: 종이로 볼 행·열이 없음
    if len(rows) == 0 or len(columns) == 0:
        return None
    return {"top": float(rows[0]), "bottom": float(rows[-1] + 1), "left": float(columns[0]), "right": float(columns[-1] + 1)}


def polygon_extremes(polygon: np.ndarray, frame) -> dict:
    """다각형 꼭짓점을 바로 세운 좌표로 옮겨 끝 위치를 잰다 (이미지 밖으로 나간 부분 포함)."""
    points = transform_points(frame.matrix, polygon)
    return {"top": float(points[:, 1].min()), "bottom": float(points[:, 1].max()),
            "left": float(points[:, 0].min()), "right": float(points[:, 0].max())}


def signed_errors(found: dict | None, truth: dict, px_per_mm: float) -> dict:
    """변마다 오차(mm). +는 바깥(여백 남음), -는 안쪽(종이 잘림). 찾은 외곽이 없으면 None 값."""
    # CASE: 찾은 외곽이 없음
    if found is None:
        return {side: None for side in SIDE_NAMES}
    return {
        "top": (truth["top"] - found["top"]) / px_per_mm,
        "bottom": (found["bottom"] - truth["bottom"]) / px_per_mm,
        "left": (truth["left"] - found["left"]) / px_per_mm,
        "right": (found["right"] - truth["right"]) / px_per_mm,
    }


def truth_outline(truth: dict, mapping: ScaleMapping, work_shape: tuple) -> tuple:
    """정답 종이 마스크(그림자 제외, 작업 좌표)와 원래 종이 다각형(작업 좌표)을 만든다."""
    polygon = truth.get("paper_polygon_intact") or truth["paper_polygon"]
    polygon_work = transform_points(mapping.full_to_work, polygon)
    paper = polygon_to_mask(polygon_work, work_shape)
    # CASE: 그림자가 있음 → 정답 종이에서 뺀다
    for shadow in truth_shadow_polygons(truth):
        paper = cv2.bitwise_and(paper, cv2.bitwise_not(polygon_to_mask(transform_points(mapping.full_to_work, shadow), work_shape)))
    return paper, polygon_work


def evaluate_one(image_path: str, use_hint: bool = False) -> dict:
    """이미지 1장에서 두 방법의 외곽을 찾아 정답과 비교한다.

    use_hint: 1차 탐색 모델이 찾은 기울기를 2차 탐색 모델의 기울기 후보로 준다 (두 방법을 늘 함께 돌릴 때).
    """
    path = Path(image_path)
    truth = json.loads(truth_path_for(path).read_text(encoding="utf-8"))
    record = {"set": path.parent.name, "file": path.name, "features": feature_names(truth["options"], truth)}
    # CASE: 겹친 문서 → 외곽 하나로 채점할 수 없어 건너뛴다
    if truth["overlap"]:
        record["skipped"] = "겹친 문서"
        return record
    settings = Settings()
    loaded = read_image(path, settings.default_dpi, settings.small_image_max_px, settings.small_image_assumed_long_mm)
    work_bgr = make_work_image(loaded.bgr, loaded.dpi, settings.work_dpi)
    mapping = ScaleMapping(loaded.bgr.shape, work_bgr.shape)
    px_per_mm = loaded.dpi / 25.4 / mapping.factor
    shape = work_bgr.shape[:2]

    truth_angle = float(truth["paper_angle_deg"])
    frame = make_rotated_frame(shape, truth_angle)
    truth_mask, truth_polygon = truth_outline(truth, mapping, shape)
    truth_sides = side_extremes(truth_mask, frame)
    # 이미지 끝에 걸린 변: 종이 다각형 전체의 끝이 이미지 안에 보이는 종이(그림자를 빼기 전)의 끝보다 바깥
    whole_paper = polygon_extremes(truth_polygon, frame)
    visible_paper = side_extremes(polygon_to_mask(truth_polygon, shape), frame)
    cut = [side for side in SIDE_NAMES if abs(whole_paper[side] - visible_paper[side]) / px_per_mm > CUT_SIDE_MIN_MM
           and (whole_paper[side] < visible_paper[side] if side in ("top", "left") else whole_paper[side] > visible_paper[side])]
    record["cut_sides"] = "+".join(cut)

    # 1차 탐색 모델 (프로그램과 같은 설정)
    started = time.perf_counter()
    detection = run_first_search(work_bgr, px_per_mm, settings.shadow_min_width_mm, settings.low_contrast_review_score)
    decision = angle_selector.choose_angle_from_sides(detection.sides, settings)
    first_angle = decision.angle_deg if decision is not None else detection.coarse_angle_deg
    record["first_seconds"] = round(time.perf_counter() - started, 2)
    first_errors = signed_errors(side_extremes(detection.paper_mask, frame), truth_sides, px_per_mm)
    record["first_angle_error"] = round(angle_difference(first_angle, truth_angle), 2)
    record["first_basis"] = decision.basis if decision is not None else "none"

    # 2차 탐색 모델(외곽 맞추기)
    started = time.perf_counter()
    fit = run_second_search(work_bgr, px_per_mm, hint_angles=(first_angle,) if use_hint else ())
    record["second_seconds"] = round(time.perf_counter() - started, 2)
    second_found = None
    # CASE: 사각형을 찾음 → 이미지 안쪽만 남겨 잰다 (정답도 이미지 안에 보이는 종이 기준)
    if fit.quad is not None:
        second_found = side_extremes(polygon_to_mask(fit.quad, shape), frame)
    second_errors = signed_errors(second_found, truth_sides, px_per_mm)
    record["second_angle_error"] = round(angle_difference(fit.angle_deg, truth_angle), 2)
    record["second_confident"] = fit.confident
    record["second_reasons"] = " / ".join(fit.reasons)
    record["second_candidates"] = fit.candidate_count
    record["second_outside_cover"] = round(fit.outside_cover_ratio, 3)
    record["second_inside_cover"] = round(fit.inside_cover_ratio, 3)
    record["second_support"] = " ".join(f"{name[0]}{side.support:.2f}" for name, side in fit.sides.items())

    for prefix, errors in (("first", first_errors), ("second", second_errors)):
        for side in SIDE_NAMES:
            record[f"{prefix}_{side}"] = None if errors[side] is None else round(errors[side], 2)
        values = [abs(value) for value in errors.values() if value is not None]
        record[f"{prefix}_max_abs"] = round(max(values), 2) if len(values) == 4 else None
    return record


def angle_difference(found: float, truth: float) -> float:
    """두 기울기의 차이 (도, -45~45로 맞춤)."""
    return float((found - truth + 45.0) % 90.0 - 45.0)


def write_report(records: list, report_path: Path) -> None:
    """요약 보고서(마크다운)를 쓴다."""
    scored = [record for record in records if "skipped" not in record]
    lines = ["# 외곽 찾기 비교 (1차 탐색 모델 first / 2차 탐색 모델 second)", "", f"채점한 이미지: {len(scored)}장 (겹친 문서 {len(records) - len(scored)}장 제외)", ""]
    lines += ["| 기준 | 1차 | 2차 |", "|---|---|---|"]
    for limit in (GOOD_ERROR_MM, 2.0, 5.0):
        counts = []
        for prefix in ("first", "second"):
            counts.append(sum(1 for record in scored if record[f"{prefix}_max_abs"] is not None and record[f"{prefix}_max_abs"] <= limit))
        lines.append(f"| 네 변 모두 오차 {limit:g}mm 이하 | {counts[0]} | {counts[1]} |")
    for prefix_name, prefix in (("1차", "first"), ("2차", "second")):
        missing = sum(1 for record in scored if record[f"{prefix}_max_abs"] is None)
        lines.append(f"| 외곽 못 찾음 ({prefix_name}) | {missing if prefix == 'first' else ''} | {missing if prefix == 'second' else ''} |")
    confident = [record for record in scored if record["second_confident"]]
    confident_good = sum(1 for record in confident if record["second_max_abs"] is not None and record["second_max_abs"] <= GOOD_ERROR_MM)
    lines += ["", f"2차 탐색 모델이 '확실'이라고 한 이미지: {len(confident)}장, 그중 네 변 오차 {GOOD_ERROR_MM:g}mm 이하 {confident_good}장", ""]
    lines += ["| 세트 | 파일 | 특징 | 걸린 변 | 1차 오차 (위/아래/왼/오) | 2차 오차 | 2차 확실 | 2차 지지율 |", "|---|---|---|---|---|---|---|---|"]
    for record in sorted(scored, key=lambda item: -(item["second_max_abs"] if item["second_max_abs"] is not None else 999)):
        first_text = "/".join("-" if record[f"first_{side}"] is None else f"{record[f'first_{side}']:+.1f}" for side in SIDE_NAMES)
        second_text = "/".join("-" if record[f"second_{side}"] is None else f"{record[f'second_{side}']:+.1f}" for side in SIDE_NAMES)
        lines.append(f"| {record['set']} | {record['file']} | {record['features']} | {record['cut_sides']} | {first_text} (각 {record['first_angle_error']:+.1f}) "
                     f"| {second_text} (각 {record['second_angle_error']:+.1f}) | {'O' if record['second_confident'] else 'X'} {record['second_reasons']} | {record['second_support']} |")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """명령줄에서 받은 이미지(또는 폴더)를 채점한다."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="*", help="채점할 이미지 파일")
    parser.add_argument("--data", action="append", default=[], help="이 폴더(하위 폴더 포함)의 jpg를 모두 채점")
    parser.add_argument("--csv", help="결과 표 (csv)")
    parser.add_argument("--report", help="요약 보고서 (md)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--hint", action="store_true", help="1차 탐색 모델이 찾은 기울기를 2차 탐색 모델의 기울기 후보로 준다")
    arguments = parser.parse_args()
    paths = [str(Path(item)) for item in arguments.images]
    for folder in arguments.data:
        paths += sorted(str(path) for path in Path(folder).rglob("*.jpg") if truth_path_for(path).exists())
    records = []
    # CASE: 여러 작업자로 나눠 돌림 → 끝나는 대로 한 줄씩 찍는다 (작업자마다 OpenCV 스레드는 하나만 써서 CPU를 겹쳐 쓰지 않게)
    if arguments.workers > 1:
        with ProcessPoolExecutor(arguments.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
            for record in pool.map(partial(evaluate_one, use_hint=arguments.hint), paths):
                records.append(record)
                print_record(record)
    else:
        for path in paths:
            records.append(evaluate_one(path, use_hint=arguments.hint))
            print_record(records[-1])
    # CASE: 표 파일을 달라고 함
    if arguments.csv:
        keys = sorted({key for record in records for key in record})
        with open(arguments.csv, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(records)
    # CASE: 보고서를 달라고 함
    if arguments.report:
        write_report(records, Path(arguments.report))


def print_record(record: dict) -> None:
    """채점 결과 한 줄을 찍는다."""
    # CASE: 건너뛴 이미지
    if "skipped" in record:
        print(record["set"], record["file"], "건너뜀:", record["skipped"], flush=True)
        return
    first_text = " ".join("-" if record[f"first_{side}"] is None else f"{record[f'first_{side}']:+.1f}" for side in SIDE_NAMES)
    second_text = " ".join("-" if record[f"second_{side}"] is None else f"{record[f'second_{side}']:+.1f}" for side in SIDE_NAMES)
    print(f"{record['set']}/{record['file']} [{record['cut_sides']}] 1차 {first_text} a{record['first_angle_error']:+.1f} | 2차 {second_text} "
          f"a{record['second_angle_error']:+.1f} {'O' if record['second_confident'] else 'X'} {record['second_support']} {record['second_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
