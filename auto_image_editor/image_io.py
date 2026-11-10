"""이미지 읽기·저장.

- Windows 한글 경로에서도 동작하도록 파일을 바이트로 읽어 변환한다.
- 저장할 때 원본 JPG의 압축 설정(양자화 테이블, 색 샘플링)과 DPI, 색 프로필, EXIF를 그대로 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, JpegImagePlugin


@dataclass
class SourceInfo:
    """원본 파일의 저장 관련 정보."""

    image_format: str  # "JPEG", "PNG" 등
    mode: str  # "RGB", "L" 등
    dpi: tuple | None  # 파일에 적힌 DPI (없으면 None)
    save_options: dict = field(default_factory=dict)  # 저장할 때 그대로 넘길 옵션


@dataclass
class LoadedImage:
    """읽어 들인 이미지와 원본 정보."""

    bgr: np.ndarray
    dpi: float  # 처리에 쓸 DPI (파일에 없으면 기본값 또는 어림값)
    source: SourceInfo
    dpi_estimated: bool = False  # DPI 정보가 없는 작은 이미지라 긴 변 길이를 가정해 어림했는지


def read_source_info(path: Path) -> SourceInfo:
    """원본 파일의 형식, DPI, 저장 설정을 읽는다 (픽셀은 읽지 않음)."""
    with Image.open(path) as image:
        image_format = image.format or ""
        dpi = image.info.get("dpi")
        save_options = {}
        # CASE: 색 프로필이 있으면 그대로 저장
        if image.info.get("icc_profile"):
            save_options["icc_profile"] = image.info["icc_profile"]
        # CASE: EXIF 정보가 있으면 그대로 저장
        if image.info.get("exif"):
            save_options["exif"] = image.info["exif"]
        # CASE: DPI 정보가 있으면 그대로 저장
        if dpi:
            save_options["dpi"] = tuple(float(v) for v in dpi)

        # CASE 1: JPG → 원본과 같은 압축 설정으로 저장하기 위해 양자화 테이블과 색 샘플링을 기억
        if image_format == "JPEG":
            save_options["qtables"] = image.quantization
            sampling = JpegImagePlugin.get_sampling(image)
            # CASE: 색 샘플링 방식을 알 수 있을 때만 지정
            if sampling != -1:
                save_options["subsampling"] = sampling
            # CASE: 원본이 점진적(progressive) JPG
            if image.info.get("progressive") or image.info.get("progression"):
                save_options["progressive"] = True
        # CASE 2: TIFF → 원본 압축 방식 유지
        elif image_format == "TIFF":
            compression = image.info.get("compression")
            # CASE: 압축된 TIFF
            if compression and compression != "raw":
                save_options["compression"] = compression
        return SourceInfo(image_format=image_format, mode=image.mode, dpi=dpi, save_options=save_options)


# 어림한 해상도의 아래 한계 (dpi). 이보다 낮게 나오면 줄인 사본으로도 보기 어렵다
ESTIMATED_DPI_MIN = 30.0


def choose_dpi(file_dpi: tuple | None, default_dpi: float, image_size: tuple | None = None,
               small_image_max_px: int = 0, assumed_long_mm: float = 297.0) -> tuple:
    """처리에 쓸 DPI를 정한다. 돌려주는 값: (dpi, 어림했는지).

    파일에 적힌 DPI가 믿을 만하면 쓴다. 아니면 기본값을 쓰되, 이미지가 작으면(긴 변이 small_image_max_px 미만) 스캐너 출력이
    아니라 줄인 사본으로 보고 긴 변을 assumed_long_mm로 가정해 어림한다 (small_image_max_px가 0이면 어림하지 않는다).
    image_size: (너비, 높이) 픽셀.
    """
    # CASE 1: 믿을 만한 DPI 정보가 있음 (스캐너 해상도 범위)
    if file_dpi and 100 <= float(file_dpi[0]) <= 1200:
        return float(file_dpi[0]), False
    # CASE 2: DPI 정보가 없거나 이상한데(72dpi 기본값 등) 이미지가 작음 → 줄인 사본으로 보고 긴 변 길이를 가정해 어림한다
    if image_size is not None and small_image_max_px > 0 and max(image_size) < small_image_max_px:
        estimated = max(image_size) / assumed_long_mm * 25.4
        return float(min(default_dpi, max(ESTIMATED_DPI_MIN, estimated))), True
    # CASE 3: 그 밖에는 기본값
    return default_dpi, False


def read_image(path: Path, default_dpi: float, small_image_max_px: int = 0, assumed_long_mm: float = 297.0) -> LoadedImage:
    """이미지 파일을 읽는다. 한글 경로도 지원한다. small_image_max_px를 주면 DPI 정보가 없는 작은 이미지의 해상도를 어림한다 (choose_dpi)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    # CASE: 빈 파일 (0바이트) → OpenCV의 영어 오류 대신 알기 쉬운 문장으로 알린다
    if data.size == 0:
        raise ValueError("파일이 비어 있습니다 (0바이트, 저장이나 복사가 덜 되었을 수 있음)")
    bgr = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    # CASE: 이미지로 읽을 수 없는 파일
    if bgr is None:
        raise ValueError("이미지를 열 수 없습니다 (파일이 손상되었거나 이미지 파일이 아님)")
    source = read_source_info(path)
    dpi, estimated = choose_dpi(source.dpi, default_dpi, (bgr.shape[1], bgr.shape[0]), small_image_max_px, assumed_long_mm)
    return LoadedImage(bgr=bgr, dpi=dpi, source=source, dpi_estimated=estimated)


def save_image(path: Path, bgr: np.ndarray, source: SourceInfo) -> None:
    """이미지를 원본과 같은 형식·품질 설정으로 저장한다."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(rgb)
    # CASE 1: 원본이 흑백 이미지 → 흑백으로 저장
    if source.mode in ("L", "1"):
        image = image.convert("L")
    image_format = source.image_format or "JPEG"
    image.save(path, format=image_format, **source.save_options)


def save_jpeg_preview(path: Path, bgr: np.ndarray, quality: int = 90) -> None:
    """확인용 이미지처럼 품질 유지가 필요 없는 이미지를 JPG로 저장한다."""
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    # CASE: 변환 실패
    if not ok:
        raise ValueError("확인용 이미지를 만들 수 없습니다")
    encoded.tofile(str(path))
