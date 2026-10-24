"""글자(내용) 영역 찾기.

자를 때 글자가 잘리지 않게 하기 위해, 문서 안의 잉크(주변보다 어두운 가는 획)를 찾는다.
- 문서 색이 주황·갈색이어도 동작하도록 주변 밝기와 비교한다 (블랙햇 연산).
- 종이 바로 바깥 띠(종이 위까지 걸친 그림자 등) 안의 글자는, 변을 따라 길게 이어지는 그림자와 구별하기 위해
  변 방향으로 긴 커널을 써서 찾는다.
- 결과는 원본 작업 좌표의 볼록 껍질 점들이다. 어떤 각도로 돌려도 글자를 감싸는 상자는
  이 점들만으로 정확히 구할 수 있어, 기울기를 다시 맞춰 볼 때 다시 계산할 필요가 없다.
"""

from __future__ import annotations

import cv2
import numpy as np

from .crop_planner import make_rotated_frame
from .geometry import invert_affine, transform_points

INK_THRESHOLD = 18  # 주변보다 이만큼 어두우면 잉크로 본다 (0~255)


def remove_small_components(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """먼지 같은 아주 작은 점을 지운다."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_px
    return (keep[labels] * 255).astype(np.uint8)


def remove_thin_across_side(mask: np.ndarray, side: str, min_thickness_px: float) -> np.ndarray:
    """변을 가로지르는 방향의 두께가 얇은 덩어리를 지운다.

    기울어진 종이 끝을 바로 세우면 종이 끝 줄의 밝기가 물결처럼 오르내려 변을 따라 가는 잉크처럼 보인다.
    글자는 변을 가로지르는 방향으로 글자 높이(1.5mm 이상)만큼 두껍지만, 이 물결은 1~3픽셀이라 두께로 구별한다.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # CASE 1: 위/아래 변 → 세로 높이가 두께
    if side in ("top", "bottom"):
        thickness = stats[:, cv2.CC_STAT_HEIGHT]
    # CASE 2: 왼쪽/오른쪽 변 → 가로 폭이 두께
    else:
        thickness = stats[:, cv2.CC_STAT_WIDTH]
    keep = thickness >= min_thickness_px
    keep[0] = False
    return (keep[labels] * 255).astype(np.uint8)


def detect_content_points(
    work_bgr: np.ndarray,
    paper_mask: np.ndarray,
    edge_band_masks: dict,
    paper_angle_deg: float,
    px_per_mm: float,
) -> np.ndarray:
    """문서 안 글자들을 감싸는 볼록 껍질 점들(원본 작업 좌표)을 돌려준다. 글자가 없으면 빈 배열."""
    frame = make_rotated_frame(paper_mask.shape, paper_angle_deg)
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    gray_rotated = cv2.warpAffine(gray, frame.matrix, frame.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    paper_rotated = cv2.warpAffine(paper_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)

    # 종이 끝 자체가 잉크로 잡히지 않도록 종이 영역을 살짝 줄인다
    erode_size = max(3, int(round(0.4 * px_per_mm * 2)) | 1)
    paper_inner = cv2.erode(paper_rotated, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size)))

    kernel_size = max(5, int(round(2.5 * px_per_mm)) | 1)
    blackhat = cv2.morphologyEx(gray_rotated, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)))
    ink = ((blackhat > INK_THRESHOLD) & (paper_inner > 0)).astype(np.uint8) * 255

    # 종이 바로 바깥 띠(그림자 등) 안의 글자: 그림자는 변을 따라 길게 이어지므로 변 방향 긴 커널로 닫으면 그림자는 남고 글자만 빠진다
    long_size = max(9, int(round(6.0 * px_per_mm)) | 1)
    for side, band_mask in edge_band_masks.items():
        band_rotated = cv2.warpAffine(band_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
        # 종이 영역을 줄인 폭만큼 띠를 안쪽으로 넓혀, 그림자 경계에 걸친 글자 끝도 놓치지 않게 한다
        band_rotated = cv2.dilate(band_rotated, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size * 2 + 1, erode_size * 2 + 1)))
        # CASE 1: 위/아래 변의 그림자 → 가로로 긴 커널
        if side in ("top", "bottom"):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (long_size, 1))
        # CASE 2: 왼쪽/오른쪽 변의 그림자 → 세로로 긴 커널
        else:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, long_size))
        band_blackhat = cv2.morphologyEx(gray_rotated, cv2.MORPH_BLACKHAT, kernel)
        band_ink = ((band_blackhat > INK_THRESHOLD) & (band_rotated > 0)).astype(np.uint8) * 255
        # 그림자 띠 양 끝(그림자가 끝나는 곳)은 긴 커널 때문에 글자처럼 보이므로 제외한다
        end_margin = long_size // 2 + int(round(1.0 * px_per_mm))
        band_rows = np.where(band_rotated.any(axis=1))[0]
        band_columns = np.where(band_rotated.any(axis=0))[0]
        # CASE: 띠가 비어 있지 않을 때만 양 끝을 지운다
        if len(band_rows) and len(band_columns):
            # CASE 1: 위/아래 변 → 띠가 가로로 길다 → 왼쪽·오른쪽 끝 제외
            if side in ("top", "bottom"):
                band_ink[:, : band_columns[0] + end_margin] = 0
                band_ink[:, band_columns[-1] + 1 - end_margin:] = 0
            # CASE 2: 왼쪽/오른쪽 변 → 띠가 세로로 길다 → 위·아래 끝 제외
            else:
                band_ink[: band_rows[0] + end_margin] = 0
                band_ink[band_rows[-1] + 1 - end_margin:] = 0
        # 종이 끝의 물결(가는 줄)은 글자가 아니므로 지운다 (글자는 변을 가로지르는 방향으로 0.8mm 넘게 두껍다)
        band_ink = remove_thin_across_side(band_ink, side, 0.8 * px_per_mm)
        ink = cv2.bitwise_or(ink, band_ink)

    min_area = max(3, int(round(0.1 * px_per_mm * px_per_mm)))
    ink = remove_small_components(ink, min_area)
    rows_with_ink = np.where(ink.any(axis=1))[0]
    # CASE: 글자가 하나도 없음 (빈 문서)
    if len(rows_with_ink) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    # 볼록 껍질은 각 행의 가장 왼쪽·오른쪽 잉크 점만으로 충분하다 (계산량 절약)
    row_masks = ink[rows_with_ink] > 0
    first_columns = row_masks.argmax(axis=1)
    last_columns = row_masks.shape[1] - 1 - row_masks[:, ::-1].argmax(axis=1)
    left_points = np.stack([first_columns, rows_with_ink], axis=1)
    right_points = np.stack([last_columns + 1, rows_with_ink], axis=1)
    # 픽셀 칸 전체를 덮도록 위·아래 모서리도 포함한다
    points = np.concatenate([left_points, right_points, left_points + [0, 1], right_points + [0, 1]], axis=0).astype(np.float32)
    hull = cv2.convexHull(points).reshape(-1, 2).astype(np.float64)
    return transform_points(invert_affine(frame.matrix), hull)
