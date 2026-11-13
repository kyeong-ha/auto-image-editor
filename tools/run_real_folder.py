"""실제 스캔 폴더를 지금 코드(넘버링 읽기 포함)로 처리해 결과 이미지와 요약 JSON을 남긴다 (실제 이미지는 저장소에 넣지 않는다).

사용: python -m tools.run_real_folder 입력폴더 출력폴더 [작업 수]
출력: 출력폴더/결과/<이름>.jpg (잘린 결과), 출력폴더/summary.json (파일별 상태·사유·참고·넘버링·각도·자르기 다각형·종이 외곽)
"""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2
import numpy as np


def run_one(args):
    """한 장 처리"""
    path_text, out_dir = args
    from auto_image_editor import pipeline
    from auto_image_editor.image_io import read_image
    from auto_image_editor.settings import Settings
    from auto_image_editor.numbering_reader import NumberingReader
    global _reader
    # CASE: 이 작업 프로세스에서 처음 → OCR 엔진을 한 번만 만든다
    if '_reader' not in globals():
        _reader = NumberingReader(threads=1)
    path = Path(path_text)
    settings = Settings()
    try:
        result = pipeline.process_loaded(read_image(path, settings.default_dpi, settings.small_image_max_px, settings.small_image_assumed_long_mm), settings, _reader, path)
    except Exception as error:
        return {"file": path.name, "status": "예외", "reasons": [str(error)[:120]], "notes": []}
    # CASE: 결과 이미지가 있음 → 저장
    if result.output_bgr is not None:
        cv2.imwrite(str(Path(out_dir) / "결과" / path.name), result.output_bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    def points(key):
        value = result.geometry.get(key)
        return None if value is None else np.asarray(value, dtype=float).round(1).tolist()
    return {
        "file": path.name, "status": result.status, "reasons": result.reasons, "notes": result.notes,
        "numbering": result.numbering, "numbering_score": round(result.numbering_score, 2),
        "paper_angle_deg": None if result.paper_angle_deg is None else round(result.paper_angle_deg, 2),
        "angle_basis": result.angle_basis, "elapsed_sec": round(result.elapsed_sec, 1),
        "crop_polygon": points("crop_polygon"), "paper_quad": points("paper_quad"), "numbering_polygon": points("numbering_polygon"),
    }


if __name__ == "__main__":
    in_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    (out_dir / "결과").mkdir(parents=True, exist_ok=True)
    paths = sorted(str(p) for ext in ("*.jpg", "*.png") for p in in_dir.glob(ext))
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(run_one, [(p, str(out_dir)) for p in paths]))
    json.dump(rows, open(out_dir / "summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("done", len(rows), "status:", {s: sum(r["status"] == s for r in rows) for s in set(r["status"] for r in rows)})
