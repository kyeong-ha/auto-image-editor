"""글자(내용) 영역 찾기.

자를 때 글자가 잘리지 않게 하기 위해, 문서 안의 잉크(주변보다 어두운 가는 획)를 찾는다.
- 문서 색이 주황·갈색이어도 동작하도록 주변 밝기와 비교한다 (블랙햇 연산).
- 작업 이미지를 돌리지 않고 기울어진 원래 모습 그대로에서 찾는다.
  축소 이미지를 돌리면 종이 끝 줄의 밝기가 물결처럼 오르내려(리플) 가는 잉크처럼 잡히기 때문이다.
  찾은 잉크(흑백 표시)만 바로 세운 좌표로 옮긴다. 흑백 표시는 옮겨도 새 점이 생기지 않는다.
- 종이 바로 바깥 띠(종이 위까지 걸친 그림자 등) 안의 글자는, 변을 따라 길게 이어지는 그림자와 구별하기 위해
  변 기울기대로 비스듬히 놓은 긴 직선 커널로 찾는다.
- 종이 결·찢어진 보풀·얼룩 같은 작고 외딴 점은 글자로 보지 않는다 (여백을 남기는 원인).
- 종이 끝 테두리 띠(2.5mm)에만 있는 잉크(변색된 종이 끝·물결 진 끝·닳은 끝)는 글자로 보지 않는다.
  더 안쪽 잉크에서 1mm 안에 있는 띠 잉크(종이 끝까지 닿은 괘선, 종이 끝 가까이 놓인 글자의 획)는 남긴다 (2026-11-07 실제 스캔 시험).
- 종이보다 뚜렷이 밝은 가장자리 띠(배접지·대지·라벨)는 종이 위 그림자가 아니므로 그 띠의 잉크는 글자로 보지 않는다.
- 그림·사진처럼 넓게 칠해진 영역은 가는 획이 아니라 블랙햇으로 잡히지 않으므로, 종이 색과 크게 다른 넓은 영역도 내용으로 본다
  (종이 끝까지 닿은 그림이 종이 끝을 살짝 잘라 내는 자르기 때문에 잘리지 않도록. 2026-11-01).
- 결과는 원본 작업 좌표의 볼록 껍질 점들이다. 어떤 각도로 돌려도 글자를 감싸는 상자는
  이 점들만으로 정확히 구할 수 있어, 기울기를 다시 맞춰 볼 때 다시 계산할 필요가 없다.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .attachments import attachment_like_color
from .crop_planner import make_rotated_frame
from .geometry import invert_affine, transform_points

INK_THRESHOLD = 18  # 주변보다 이만큼 어두우면 잉크로 본다 (0~255)
# 색 채널(파랑·초록·빨강) 하나라도 주변보다 이만큼 어두우면 잉크로 본다.
# 회색 밝기로는 종이와 거의 같은 색 잉크(주황 종이 위 회색·하늘색 줄 등)를 놓치기 때문이다. 잡음에 덜 흔들리도록 회색 기준보다 높다
COLOR_INK_THRESHOLD = 22
# 색 채널로 잉크를 찾을 때 주변 밝기를 '종이 색 + 이 값'까지만 친다 (종이보다 밝은 덮개가 종이 끝을 잉크처럼 보이게 하지 않도록)
COLOR_PAPER_CAP = 10
# 가장자리 띠 안의 잉크가 덩어리 바깥(여백)에서 이 거리(mm) 안에 있으면 글자로 보지 않는다
# (종이 끝에 붙은 덮개 먼지·머리카락, 휜 변 끝의 가는 종이 조각. 그림자 아래 글자는 그림자 진 종이 안에 있어 여백에 닿지 않는다)
BAND_INK_COVER_GAP_MM = 0.3
# 단, 종이 안쪽 잉크와 이 거리(mm) 안으로 이어지면 종이 끝까지 이어진 내용(끝이 잘린 표 선·글자)으로 보고 남긴다
BAND_INK_LINK_MM = 0.5
# 가장자리 띠의 밝기 중앙값이 종이보다 이만큼(0~255) 넘게 밝으면 그림자가 아니라 배접지·대지·라벨 등으로 본다 (그림자는 종이보다 어둡다)
BAND_LIGHTER_THAN_PAPER = 10.0
# 밝은 띠 안이라도 띠보다 이만큼(0~255, 어두운 10% 밝기 기준) 넘게 어둡고 짧은 쪽이 BAND_PRINT_MIN_SIZE_MM 이상인 잉크는 검은 인쇄 글자로 보고 남긴다.
# (2026-11-08 전체 회귀: 밝은 사진이 종이 대부분을 덮으면 종이 색이 사진 색으로 잡혀 흰 종이 테두리가 '종이보다 밝은 띠'가 되고,
#  그 위 글자 덩어리가 띠보다 198~224 어두웠다. 실제 한지 배접지 띠의 결·얼룩은 많아야 133 어둡다)
BAND_PRINT_MIN_DARKNESS = 160.0
BAND_PRINT_MIN_SIZE_MM = 0.5

# 작고 외딴 점: 이보다 작고(mm²) 주변 SPECK_GAP_MM 안에 점이 아닌 잉크가 없으면 글자로 보지 않는다
SPECK_MAX_AREA_MM2 = 0.3
SPECK_GAP_MM = 2.0
# 가늘고 짧은 외딴 줄(포스트잇·종이 끝을 따라 생기는 얼룩): 이보다 작고, 이보다 가늘고, 이보다 짧으면 글자로 보지 않는다
SLIVER_MAX_AREA_MM2 = 0.6
SLIVER_MAX_THICKNESS_MM = 0.35
SLIVER_MAX_LENGTH_MM = 2.0

# 넓게 칠해진 영역(그림·사진): 종이 색과 이 색 차이(ΔE)보다 크게 다르고,
# 이 지름(mm) 원으로 열어도 남으며(글자·선 같은 가는 획은 사라짐), 이 넓이(mm²) 이상인 덩어리
BLOCK_MIN_DELTA_E = 25.0
BLOCK_OPEN_MM = 3.0
BLOCK_MIN_AREA_MM2 = 100.0


def remove_small_components(mask: np.ndarray, min_area_px: int) -> np.ndarray:
    """먼지 같은 아주 작은 점을 지운다."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area_px
    return (keep[labels] * 255).astype(np.uint8)


def remove_isolated_specks(
    mask: np.ndarray,
    max_area_px: float,
    gap_px: int,
    sliver_area_px: float = 0.0,
    sliver_thickness_px: float = 0.0,
    sliver_length_px: float = 0.0,
) -> np.ndarray:
    """작고 외딴 점과 가늘고 짧은 외딴 줄을 지운다.

    - 점: max_area_px보다 작은 덩어리
    - 가늘고 짧은 줄: sliver_area_px보다 작고, 짧은 쪽이 sliver_thickness_px 이하, 긴 쪽이 sliver_length_px 미만인 덩어리
    둘 다 주변 gap_px 안에 점이 아닌(max_area_px 이상) 잉크가 없을 때만 지운다.
    종이 결·찢어진 보풀·그림자 얼룩이 종이 끝에 있으면 자르기 영역을 여백 쪽으로 밀어내기 때문이다.
    글자의 점(i의 점, 마침표)은 옆 글자와 2mm 안에 있어 지워지지 않는다.
    점끼리만 모인 점선 모양 얼룩은 서로를 이웃으로 보지 않아 함께 지워진다.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    result = mask.copy()
    height, width = mask.shape
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        thin_short = min(w, h) <= sliver_thickness_px and max(w, h) < sliver_length_px
        # CASE: 점도 아니고 가늘고 짧은 줄도 아님 → 글자일 수 있어 그대로 둔다
        if area >= max_area_px and not (area < sliver_area_px and thin_short):
            continue
        window = labels[max(0, y - gap_px):min(height, y + h + gap_px), max(0, x - gap_px):min(width, x + w + gap_px)]
        neighbours = np.unique(window[(window > 0) & (window != label)])
        # CASE: 가까이에 점이 아닌 잉크가 있음 → 글자의 일부(i의 점·마침표)일 수 있어 그대로 둔다
        if len(neighbours) and (stats[neighbours, cv2.CC_STAT_AREA] >= max_area_px).any():
            continue
        box = result[y:y + h, x:x + w]
        box[labels[y:y + h, x:x + w] == label] = 0
    return result


# 울퉁불퉁한 변의 종이 끝 띠에서 종이 밖(덮개)에 이 거리(mm) 안으로 닿은 잉크 덩어리는 종이 이빨로 보고 지운다
ROUGH_INK_COVER_GAP_MM = 0.5
# 단, 종이보다 뚜렷이 어둡거나(밝기 L 가운데 값이 이만큼 넘게 어두움) 크기가 이 이상(mm)인 덩어리는 글자·괘선이라 남긴다.
# 종이 이빨은 종이 색이라 종이보다 L 0~11 어둡고 크기 5mm 아래다 (2026-11-08 실제 스캔 14번: 종이 끝 가까이 세로로 쓴 손글씨 줄이
# 괘선과 이어진 큰 덩어리(가운데 L 29, 198mm)로 덮개에 한 점 닿아 통째로 지워져 잘렸다)
ROUGH_TOOTH_MAX_DARKNESS_L = 20.0
ROUGH_TOOTH_MAX_SIZE_MM = 10.0

# 종이 끝 테두리 띠: 종이 끝에서 이 거리(mm) 안의 잉크는 종이 끝의 결(변색된 테두리·물결 진 끝·닳은 끝)로 본다
# (실제 오래된 종이는 끝이 1~2mm 폭으로 어둡게 변색되거나 조금씩 물결 져 있어, 종이 끝을 따라 가는 잉크처럼 잡힌다. 2026-11-07 실제 스캔 시험:
#  1.5mm로는 2mm 폭 변색 띠가 남아 2.5mm로 정함)
EDGE_RIM_MM = 2.5
# 단, 띠 밖(더 안쪽) 잉크와 이 거리(mm) 안에 있는 띠 잉크는 그 내용의 일부(종이 끝 가까이 놓인 글자의 떨어진 획)로 보고 남긴다
EDGE_RIM_LINK_MM = 1.0
# 띠 잉크 중 주변 종이보다 밝기(L)가 이만큼 넘게 어두운 픽셀은, 남긴 잉크에서 어느 방향으로든(종이 끝과 나란히도) 이어 간다.
# 종이 끝 가까이 놓인 글자의 종이 끝과 나란한 획(기운 문서의 'd' 세로획 등)이 지워지지 않게 한다
# (2026-11-08 전체 회귀: 종이 끝에 붙은 낱말 "ad"의 d 세로획 윗부분을 지워 0.4mm 잘랐다. 변색 띠·바랜 띠는 L 3~8 어둡다)
EDGE_RIM_STROKE_MIN_DARKNESS_L = 30.0


# 종이 끝 테두리 띠 안이라도, 종이 끝에서 이만큼(mm) 넘게 떨어져 이 길이(mm) 넘게 곧게 이어지는 선은 인쇄된 테두리·괘선으로 보고 남긴다
# (2026-11-08: 붉은 괘선 편지의 테두리가 종이 끝 1.5~3mm 안을 나란히 달려 띠 규칙에 지워졌다. 변색 띠는 종이 끝에 붙어 있고 군데군데 끊긴다)
EDGE_RIM_LINE_GAP_MM = 0.8
EDGE_RIM_LINE_LENGTH_MM = 20.0
# 인쇄 선으로 남기려면 그 선이 주변 종이보다 밝기(L)가 이만큼 넘게 어두워야 한다 (가운데 값).
# 종이 끝을 따라 바랜 띠도 곧고 길게 이어져, 진하기로 가른다 (2026-11-08: 실제 붉은 괘선 편지 테두리 L 41~56, 합성 바랜 띠 L 3~8)
EDGE_RIM_LINE_MIN_DARKNESS_L = 15.0


def local_paper_lightness(lightness: np.ndarray, paper_only: np.ndarray, window_px: int) -> np.ndarray:
    """픽셀마다 둘레 window_px 창 안의 종이 픽셀(paper_only) 평균 밝기(L). 창 안에 종이가 없으면 0에 가깝다."""
    weight = cv2.blur(paper_only.astype(np.float32), (window_px, window_px))
    total = cv2.blur(np.where(paper_only, lightness, 0).astype(np.float32), (window_px, window_px))
    return total / np.maximum(weight, 1e-3)


def dark_strokes_reached(rim_ink: np.ndarray, kept: np.ndarray, lab: np.ndarray, paper: np.ndarray, ink: np.ndarray,
                         px_per_mm: float) -> np.ndarray:
    """띠 잉크(rim_ink) 중 주변 종이보다 L EDGE_RIM_STROKE_MIN_DARKNESS_L 넘게 어두운 픽셀을, 남긴 잉크(kept)에서 어두운 픽셀만 밟아
    어느 방향으로든 이어 갈 수 있는 것만 돌려준다 (종이 끝과 나란한 글자 획)."""
    window = max(3, int(round(EDGE_WEAK_PAPER_WINDOW_MM * px_per_mm)) | 1)
    lightness = lab[..., 0]
    darkness = local_paper_lightness(lightness, (paper > 0) & ~ink, window) - lightness
    dark_rim = rim_ink & (darkness > EDGE_RIM_STROKE_MIN_DARKNESS_L)
    # CASE: 어두운 띠 잉크가 없음 → 더할 것이 없다
    if not dark_rim.any():
        return dark_rim
    count, labels = cv2.connectedComponents((dark_rim | kept).astype(np.uint8), connectivity=8)
    reached = np.zeros(count, dtype=bool)
    reached[np.unique(labels[kept])] = True
    reached[0] = False
    return dark_rim & reached[labels]


def dark_enough_lines(lines: np.ndarray, lab: np.ndarray, paper: np.ndarray, ink: np.ndarray, px_per_mm: float) -> np.ndarray:
    """곧은 선 픽셀(lines)을 이어진 덩어리로 묶어, 주변 종이보다 밝기(L)가 가운데 값으로 EDGE_RIM_LINE_MIN_DARKNESS_L 넘게 어두운 덩어리만 돌려준다."""
    count, labels = cv2.connectedComponents(lines.astype(np.uint8), connectivity=8)
    # CASE: 선이 없음
    if count <= 1:
        return lines
    window = max(3, int(round(EDGE_WEAK_PAPER_WINDOW_MM * px_per_mm)) | 1)
    lightness = lab[..., 0]
    darkness = local_paper_lightness(lightness, (paper > 0) & ~ink, window) - lightness
    keep = np.zeros(count, dtype=bool)
    for label in range(1, count):
        keep[label] = float(np.median(darkness[labels == label])) > EDGE_RIM_LINE_MIN_DARKNESS_L
    return keep[labels]


def straight_line_pixels(mask: np.ndarray, directions: list, length_px: int) -> np.ndarray:
    """mask에서 directions 방향마다 length_px 넘게 곧게 이어지는 픽셀을 True로 돌려준다 (그 방향 직선 커널로 열기)."""
    result = np.zeros(mask.shape, dtype=bool)
    for direction in directions:
        kernel = make_line_kernel(direction, length_px)
        result |= cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel) > 0
    return result


# 종이 끝 가까이의 작고 외딴 잡티 (2026-11-08 실제 스캔: 갈색 반점·복사 잡티·찢긴 섬유가 종이 끝 몇 mm 안에 흩어져 변을 종이 끝까지 붙들었다)
# 종이 끝에서 이 거리(mm) 안에 있는 잉크 덩어리(1mm 넓혀 묶음) 중, 넓이·크기가 이보다 작고 큰 내용에서 이만큼 넘게 떨어진 것은 내용으로 보지 않는다.
# 합성 이미지 360장에서 진짜 내용(종이 끝 가까이의 짧은 낱말 "in"·숫자 "0" 2.4mm 등)이 걸리지 않게 정했다
EDGE_SPECK_ZONE_MM = 15.0
EDGE_SPECK_MAX_AREA_MM2 = 1.5
EDGE_SPECK_MAX_SIZE_MM = 2.2
EDGE_SPECK_MIN_GAP_MM = 3.0
# 큰 내용: 넓이가 이 이상(mm²)이거나 크기가 이 이상(mm)인 덩어리
EDGE_SPECK_SUBSTANTIAL_AREA_MM2 = 3.0
EDGE_SPECK_SUBSTANTIAL_SIZE_MM = 4.0
# 종이 끝 가까이의 옅은 자국 (2026-11-08 실제 스캔: 주름·접힌 선·물자국·얼룩·종이 끝 그늘이 변을 종이 끝까지 붙들었다).
# 종이 끝에서 이 거리(mm) 안에 닿은 덩어리 중, 가장 진한 쪽(90%)도 주변 종이보다 밝기(L)가 이만큼 덜 어둡고 크기·넓이가 이보다 작으면 내용으로 보지 않는다.
# 글자·표·도장은 종이보다 L 30 넘게 어둡다 (합성 이미지 종이 끝 내용의 90%가 L 28 이상, 실제 스캔의 주름·얼룩은 대부분 L 15 미만)
EDGE_WEAK_ZONE_MM = 10.0
EDGE_WEAK_MAX_DARKNESS_L = 15.0
EDGE_WEAK_MAX_SIZE_MM = 20.0
EDGE_WEAK_MAX_AREA_MM2 = 30.0
# 주변 종이 밝기를 재는 창 크기 (mm)
EDGE_WEAK_PAPER_WINDOW_MM = 5.0
# 종이 끝에 딱 붙은(이 거리(mm) 안) 자국은 진하기 가운데 값이 이보다 옅으면(크기·넓이 조건은 위와 같음) 내용으로 보지 않는다.
# 닳은 종이 끝의 그늘·얼룩은 몇 픽셀만 진해 90% 값이 L 19~25까지 올라간다 (2026-11-08 실제 스캔 8번 아래 끝: 가운데 L 5~6)
EDGE_HUG_TOUCH_MM = 0.5
EDGE_HUG_MAX_MEDIAN_L = 12.0
# 옅은 자국은 종이 전체 밝기보다도 어두운 정도 평균이 이보다 작아야 한다: 종이 위 그림자 아래 글자는 주변(그림자 진 종이)보다는 옅게 보여도
# 종이보다는 뚜렷이 어둡다 (2026-11-08 전체 회귀: 위 그림자 아래 종이 끝 글자 "nostrud"·"duis"를 옅은 자국으로 지워 잘랐다.
# 실제 스캔에서 지운 옅은 자국은 종이보다 L 2~31 어둡다(90%))
EDGE_WEAK_MAX_GLOBAL_DARKNESS_L = 25.0
# 옅은 자국(가장 진한 쪽 90%가 L 15 미만)이라도, 진하기 가운데 값이 이 값(L) 이상이고 잉크가 묶음 상자의 이 비율 이상을 채우며
# 크기가 이 값(mm) 이상인 덩어리는 대비가 낮은 글자로 보고 지우지 않는다 (2026-11-08 전체 회귀: 물결진 아래 변 1~1.5mm 안의 회색 낱말
# "magna"(가운데 L 10.4~11.1, 채움 0.32~0.39, 높이 2mm)를 옅은 자국으로 지워 글자 아랫부분을 잘랐다.
# 실제 스캔에서 지운 얼룩·한지 결 중 2mm 넘는 것은 가운데 L 9.2 이하·채움 0.27 이하). 종이 끝에 딱 붙은 자국 규칙에는 쓰지 않는다
# (실제 스캔 찢긴 끝에 붙은 자국이 이 모양이라 글자로 남기면 기울기까지 바뀌었다)
EDGE_WEAK_TEXT_MIN_MEDIAN_L = 10.0
EDGE_WEAK_TEXT_MIN_FILL = 0.28
EDGE_WEAK_TEXT_MIN_SIZE_MM = 2.0
# 옅은 자국이라도 가장 가까운 종이 끝과 직각으로 뻗은 가늘고 곧은 선 조각(이 길이(mm) 이상, 길이가 두께의 이 배 이상)은 괘선·표 선의 끝으로 보고
# 지우지 않는다 (2026-11-09 전체 회귀: 사다리꼴 문서에서 왼쪽·오른쪽 끝 가까이의 가로 괘선 조각이 150dpi 작업 이미지에서 흐려져
# L 1~6으로 잡혀 옅은 자국으로 지워졌고, 비스듬한 변에 맞춰 자르며 괘선 끝을 최대 4mm 잘랐다. 종이 끝을 따라 생기는 그늘·주름은 끝과 나란하다)
EDGE_WEAK_LINE_MIN_LENGTH_MM = 3.0
EDGE_WEAK_LINE_MIN_ASPECT = 6.0
# 종이 끝을 따라 길게 이어진 옅은 그늘 띠 (2026-11-08 실제 스캔 8번: 복사할 때 생긴 종이 아래 끝 그늘 띠가 내용으로 잡혀,
# 기운 아래 변을 따라 덮개 띠가 1.5mm 남았다). 종이 끝에서 이 거리(mm) 안의 잉크를 1mm 닫아 묶은 덩어리가 변 방향으로 이 길이(mm) 넘게 이어지고,
# 종이 끝에서 이 거리(mm) 안에 닿으며, 진하기(주변 종이보다 어두운 L)가 가운데 값·90% 모두 이보다 옅으면 내용으로 보지 않는다.
# 실제 8번 그늘 띠: 길이 39~85mm, 가운데 L 7~10, 90% L 13~17. 글자 묶음은 가운데 L 29 이상
EDGE_BAND_ZONE_MM = 6.0
EDGE_BAND_JOIN_MM = 1.0
EDGE_BAND_MIN_LENGTH_MM = 20.0
EDGE_BAND_TOUCH_MM = 2.0
EDGE_BAND_MAX_MEDIAN_L = 12.0
EDGE_BAND_MAX_P90_L = 20.0
# 그늘 띠는 가늘어야 한다(잉크 넓이 / 길이가 이 두께(mm) 이하). 띠 구역 밖 안쪽 잉크와 이어졌고 그 덩어리 잉크 대부분이 띠 구역 밖이면
# 안쪽 내용(종이 끝까지 번진 그림·머리띠)의 끝자락이라 지우지 않는다 (2026-11-08 전체 회귀: 종이 끝까지 번진 그림의 가장자리를 그늘 띠로 지워 0.3~1mm 잘랐다)
EDGE_BAND_MAX_THICKNESS_MM = 2.5
# 잉크의 이 비율 넘게가 찾은 종이 바깥에 있는 덩어리는 종이 끝 잡티 규칙(크기로만 판단)으로 지우지 않는다
EDGE_OUTSIDE_MAX_SHARE = 0.5
# 종이 끝 홈: 종이 끝에서 이 거리(mm) 안에 닿고 픽셀의 절반 넘게가 덮개 색(ΔE 이 값 미만)인 덩어리는 종이 끝 홈으로 보이는 덮개다
EDGE_NICK_TOUCH_MM = 0.5
EDGE_NICK_COVER_DELTA_E = 12.0
# 종이 끝 홈은 이보다(mm) 작다: 덮개와 비슷한 색으로 인쇄된 머리띠·그림이 종이 끝에 닿아 홈으로 지워졌다 (2026-11-08 전체 회귀)
EDGE_NICK_MAX_SIZE_MM = 5.0


def distance_to_paper_edge(paper: np.ndarray, inside_image: np.ndarray | None, px_per_mm: float) -> tuple:
    """종이 영역의 바깥 경계까지 거리(mm) 지도와 바깥 경계로 메운 종이 마스크를 돌려준다.

    inside_image(바로 세운 좌표에서 원본 이미지가 있는 곳)를 주면, 이미지 밖은 종이로 쳐서 이미지 테두리를 종이 끝으로 보지 않는다
    (이미지 끝에 걸린 문서에서 이미지 끝까지 보이는 잘린 내용 조각을 종이 끝 잡티로 지우지 않도록, 2026-11-08 전체 회귀)
    """
    outer = np.zeros_like(paper)
    contours, _ = cv2.findContours((paper > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outer, contours, -1, 255, thickness=cv2.FILLED)
    paper_like = outer > 0
    # CASE: 이미지 범위를 앎 → 이미지 밖도 종이로 친다
    if inside_image is not None:
        paper_like |= inside_image == 0
    return cv2.distanceTransform(paper_like.astype(np.uint8), cv2.DIST_L2, 5) / px_per_mm, outer


def remove_isolated_edge_specks(ink: np.ndarray, paper: np.ndarray, px_per_mm: float, lab: np.ndarray | None = None,
                                cover_lab: np.ndarray | None = None, inside_image: np.ndarray | None = None) -> np.ndarray:
    """종이 끝 가까이에서 내용이 아닌 잉크 덩어리를 지운다 (바로 세운 좌표). 덩어리는 잉크를 1mm 넓혀 묶은 것이다 (한 낱말의 글자들은 한 덩어리).

    - 작고 외딴 잡티: 종이 끝 EDGE_SPECK_ZONE_MM 안, 넓이 EDGE_SPECK_MAX_AREA_MM2 미만·크기 EDGE_SPECK_MAX_SIZE_MM 미만이고,
      큰 내용(넓이 3mm² 이상 또는 크기 4mm 이상)에서 EDGE_SPECK_MIN_GAP_MM 넘게 떨어진 것 (큰 내용 옆의 마침표·도장 조각은 남는다)
    - 옅은 자국 (lab을 줄 때): 종이 끝 EDGE_WEAK_ZONE_MM 안에 닿고, 가장 진한 쪽도 주변 종이보다 L EDGE_WEAK_MAX_DARKNESS_L 덜 어두우며
      크기·넓이가 작은 것 (주름·접힌 선·물자국·얼룩·종이 끝 그늘). 단, 대비가 낮은 글자처럼 생긴 것(EDGE_WEAK_TEXT_*)은 뺀다.
      종이 끝 EDGE_HUG_TOUCH_MM 안에 딱 붙은 것은 진하기 가운데 값이 EDGE_HUG_MAX_MEDIAN_L보다 옅으면 옅은 자국으로 본다
      종이 끝과 직각으로 뻗은 가늘고 곧은 선 조각(EDGE_WEAK_LINE_*, 괘선·표 선의 끝)도 옅은 자국으로 보지 않는다.
    - 종이 끝 홈 (lab·cover_lab을 줄 때): 종이 끝 EDGE_NICK_TOUCH_MM 안에 닿고 픽셀 절반 넘게가 덮개 색이며 잉크가 한 조각인 것 (홈으로 들여다보이는 덮개)
    lab: 바로 세운 좌표의 Lab (조명을 평평하게 고친 것), cover_lab: 덮개 평균 색
    """
    # CASE: 잉크가 없음
    if not ink.any():
        return ink
    grow = max(3, int(round(1.0 * px_per_mm)) * 2 + 1)
    grouped = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)
    # CASE: 덩어리가 없음
    if count <= 1:
        return ink
    ink_on = ink > 0
    ink_count = np.bincount(labels[ink_on], minlength=count)
    mm2 = px_per_mm * px_per_mm
    # 덩어리마다 잉크 넓이·크기 (크기는 묶은 덩어리 상자에서 넓힌 만큼 뺀 값)
    widths = np.maximum(stats[:, cv2.CC_STAT_WIDTH] - (grow - 1), 1) / px_per_mm
    heights = np.maximum(stats[:, cv2.CC_STAT_HEIGHT] - (grow - 1), 1) / px_per_mm
    areas = ink_count / mm2
    sizes = np.maximum(widths, heights)
    substantial = (areas >= EDGE_SPECK_SUBSTANTIAL_AREA_MM2) | (sizes >= EDGE_SPECK_SUBSTANTIAL_SIZE_MM)
    substantial[0] = False
    small = (areas < EDGE_SPECK_MAX_AREA_MM2) & (sizes < EDGE_SPECK_MAX_SIZE_MM)
    small[0] = False
    substantial_ink = (substantial[labels] & ink_on).astype(np.uint8)
    to_substantial = cv2.distanceTransform((substantial_ink == 0).astype(np.uint8), cv2.DIST_L2, 5) / px_per_mm
    to_edge, outer = distance_to_paper_edge(paper, inside_image, px_per_mm)
    # 덩어리마다 큰 내용까지 가장 가까운 거리, 종이 끝까지 가장 가까운 거리
    labels_on = labels[ink_on]
    gap = np.full(count, np.inf)
    np.minimum.at(gap, labels_on, to_substantial[ink_on])
    near_edge = np.full(count, np.inf)
    np.minimum.at(near_edge, labels_on, to_edge[ink_on])
    # 잉크가 주로 찾은 종이 바깥(경계선 띠 등)에 있는 덩어리는 작고 외따로 있어도 잡티로 지우지 않는다: 종이 끝을 안쪽 인쇄 선으로 잘못 잡았을 때
    # 그 바깥의 원래 잘린 글자 조각이 잡티로 지워졌다 (2026-11-08 붉은 괘선 편지). 옅은 자국·홈 규칙은 진하기·색으로 판단해 그대로 적용한다
    outside_share = np.bincount(labels_on, weights=(outer[ink_on] == 0).astype(np.float64), minlength=count) / np.maximum(ink_count, 1)
    remove = small & (gap > EDGE_SPECK_MIN_GAP_MM) & (near_edge <= EDGE_SPECK_ZONE_MM) & (outside_share <= EDGE_OUTSIDE_MAX_SHARE)
    # CASE: Lab을 앎 → 종이 끝 가까이의 옅은 자국과 종이 끝 홈도 찾는다
    if lab is not None:
        lightness = lab[..., 0]
        window = max(3, int(round(EDGE_WEAK_PAPER_WINDOW_MM * px_per_mm)) | 1)
        local_paper = local_paper_lightness(lightness, (paper > 0) & ~ink_on, window)
        # 찾은 종이 바깥의 잉크 픽셀은, 주변의 종이 바깥 바탕이 종이보다 밝으면 그 바탕과 견준다 (2026-11-08 전체 회귀: 사진이 종이 대부분을 덮어
        # 종이로 잡히면 그 바깥 흰 종이 테두리 위 검은 글자가 어두운 사진보다 밝아 옅은 자국으로 지워졌다).
        # 바탕이 종이보다 어두우면(그림자 띠) 예전처럼 종이와 견준다: 그림자와 견주면 그림자 아래 글자가 옅은 자국으로 지워졌다
        outside_background = (outer == 0) & ~ink_on
        # CASE: 이미지 범위를 앎 → 이미지 밖(빈 곳)은 바탕에서 뺀다
        if inside_image is not None:
            outside_background &= inside_image > 0
        # CASE: 종이 바깥 바탕이 있음 → 종이 바깥 픽셀은 종이와 바탕 중 밝은 쪽과, 종이 안 픽셀은 종이와 견준다
        if outside_background.any():
            local_outside = local_paper_lightness(lightness, outside_background, window)
            local_paper = np.where(outer == 0, np.maximum(local_outside, local_paper), local_paper)
        darkness = (local_paper - lightness)[ink_on]
        # 덩어리마다 진한 쪽 90% 값 (덩어리별로 정렬해 90% 위치를 고른다)
        order = np.lexsort((darkness, labels_on))
        sorted_labels, sorted_darkness = labels_on[order], darkness[order]
        starts = np.searchsorted(sorted_labels, np.arange(count))
        ends = np.searchsorted(sorted_labels, np.arange(count), side="right")
        dark90 = np.full(count, np.inf)
        dark50 = np.full(count, np.inf)
        has_ink = ends > starts
        positions = starts + np.floor((ends - starts - 1) * 0.9).astype(int)
        dark90[has_ink] = sorted_darkness[positions[has_ink]]
        middles = starts + np.floor((ends - starts - 1) * 0.5).astype(int)
        dark50[has_ink] = sorted_darkness[middles[has_ink]]
        # 종이 전체 밝기(종이 픽셀 가운데 값)보다 어두운 정도의 가운데 값: 그림자 아래 글자는 주변(그림자 진 종이)보다는 옅어도 종이보다는 뚜렷이 어둡다
        paper_pixels = lightness[(paper > 0) & ~ink_on]
        paper_lightness = float(np.median(paper_pixels)) if paper_pixels.size else float(np.median(lightness))
        global_darkness = np.bincount(labels_on, weights=(paper_lightness - lightness[ink_on]).astype(np.float64), minlength=count) / np.maximum(ink_count, 1)
        faint_overall = global_darkness < EDGE_WEAK_MAX_GLOBAL_DARKNESS_L
        small_enough = (sizes < EDGE_WEAK_MAX_SIZE_MM) & (areas < EDGE_WEAK_MAX_AREA_MM2) & faint_overall
        # 대비가 낮은 글자처럼 생긴 덩어리: 가운데 값이 진하고 잉크가 묶음 상자를 꽤 채우며 글자 크기 이상
        fill = areas / np.maximum(widths * heights, 1e-6)
        text_like = (dark50 >= EDGE_WEAK_TEXT_MIN_MEDIAN_L) & (fill >= EDGE_WEAK_TEXT_MIN_FILL) & (sizes >= EDGE_WEAK_TEXT_MIN_SIZE_MM)
        # 종이 끝과 직각으로 뻗은 가늘고 곧은 선 조각 (괘선·표 선의 끝): 가장 가까운 종이 끝이 왼쪽·오른쪽이면 가로로, 위·아래면 세로로 길다
        paper_rows = np.where((paper > 0).any(axis=1))[0]
        paper_columns = np.where((paper > 0).any(axis=0))[0]
        centers_x = stats[:, cv2.CC_STAT_LEFT] + stats[:, cv2.CC_STAT_WIDTH] / 2.0
        centers_y = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] / 2.0
        to_sides = np.stack([centers_x - paper_columns[0], paper_columns[-1] - centers_x, centers_y - paper_rows[0], paper_rows[-1] - centers_y], axis=1)
        nearest_is_left_right = np.argmin(to_sides, axis=1) < 2
        long_side = np.maximum(widths, heights)
        short_side = np.maximum(np.minimum(widths, heights), 0.1)
        thin_straight = (long_side >= EDGE_WEAK_LINE_MIN_LENGTH_MM) & (long_side >= EDGE_WEAK_LINE_MIN_ASPECT * short_side)
        # 가장 가까운 끝이 왼쪽·오른쪽이면 가로로 긴 것, 위·아래면 세로로 긴 것이 끝과 직각이다
        across_edge = np.where(nearest_is_left_right, widths > heights, heights > widths)
        line_across = thin_straight & across_edge
        weak = small_enough & (dark90 < EDGE_WEAK_MAX_DARKNESS_L) & (near_edge <= EDGE_WEAK_ZONE_MM) & ~text_like & ~line_across
        # 종이 끝에 딱 붙은 자국은 진하기 가운데 값으로 본다 (닳은 끝의 그늘·얼룩)
        weak |= small_enough & (dark50 < EDGE_HUG_MAX_MEDIAN_L) & (near_edge <= EDGE_HUG_TOUCH_MM)
        weak[0] = False
        remove |= weak
        # CASE: 덮개 색을 앎 → 종이 끝에 닿은 덮개 색 덩어리(종이 끝 홈)
        if cover_lab is not None:
            cover_like = (np.linalg.norm(lab - np.asarray(cover_lab, dtype=np.float32), axis=2) < EDGE_NICK_COVER_DELTA_E)[ink_on]
            cover_share = np.bincount(labels_on, weights=cover_like.astype(np.float64), minlength=count) / np.maximum(ink_count, 1)
            # 덩어리마다 이어진 잉크 조각 수: 홈은 덮개가 들여다보이는 한 조각이고, 낱말은 글자 여러 조각이다
            # (2026-11-09 전체 회귀: 위 그림자 아래 진한 낱말 "ad"가 덮개 색과 비슷해 홈으로 지워져 1.7mm 잘렸다)
            _, piece_labels = cv2.connectedComponents(ink, connectivity=8)
            group_piece_pairs = np.unique(np.stack([labels_on, piece_labels[ink_on]], axis=1), axis=0)
            pieces = np.bincount(group_piece_pairs[:, 0], minlength=count)
            nick = (cover_share > 0.5) & (near_edge <= EDGE_NICK_TOUCH_MM) & (sizes < EDGE_NICK_MAX_SIZE_MM) & (pieces == 1)
            nick[0] = False
            remove |= nick
    # CASE: 지울 덩어리가 없음
    if not remove.any():
        return ink
    result = ink.copy()
    result[remove[labels] & ink_on] = 0
    return result


def remove_faint_edge_bands(ink: np.ndarray, paper: np.ndarray, px_per_mm: float, lab: np.ndarray,
                            inside_image: np.ndarray | None = None) -> np.ndarray:
    """종이 끝을 따라 길게 이어진 옅은 그늘 띠(복사 그늘·바랜 끝)를 지운다 (바로 세운 좌표, 종이 끝 EDGE_BAND_ZONE_MM 안의 픽셀만).

    종이 끝 띠 구역 안의 잉크를 EDGE_BAND_JOIN_MM 닫아 묶은 덩어리 중, 변 방향 길이가 EDGE_BAND_MIN_LENGTH_MM 넘고 종이 끝에서
    EDGE_BAND_TOUCH_MM 안에 닿으며, 주변 종이보다 어두운 정도가 가운데 값 EDGE_BAND_MAX_MEDIAN_L·90% EDGE_BAND_MAX_P90_L 미만인 것.
    글자·괘선·도장은 이보다 진하다. 두께가 EDGE_BAND_MAX_THICKNESS_MM를 넘거나 띠 구역 밖 안쪽 잉크와 이어진 덩어리
    (종이 끝까지 번진 그림·머리띠의 끝자락)는 지우지 않는다. inside_image를 주면 이미지 테두리는 종이 끝으로 보지 않는다
    """
    to_edge, outer = distance_to_paper_edge(paper, inside_image, px_per_mm)
    zone = (to_edge <= EDGE_BAND_ZONE_MM) & (outer > 0)
    zone_ink = (ink > 0) & zone
    # CASE: 종이 끝 띠 구역에 잉크가 없음
    if not zone_ink.any():
        return ink
    join = max(3, int(round(EDGE_BAND_JOIN_MM * px_per_mm)) | 1)
    joined = (cv2.morphologyEx(zone_ink.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (join, join))) > 0) & zone
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined.astype(np.uint8), connectivity=8)
    window = max(3, int(round(EDGE_WEAK_PAPER_WINDOW_MM * px_per_mm)) | 1)
    lightness = lab[..., 0]
    darkness = local_paper_lightness(lightness, (outer > 0) & ~(ink > 0), window) - lightness
    # 잉크 전체의 이어진 덩어리마다 종이 끝에서 가장 먼 거리 (띠 구역 밖 안쪽 내용과 이어졌는지 보려고)
    ink_count, ink_labels = cv2.connectedComponents((ink > 0).astype(np.uint8), connectivity=8)
    deepest = np.zeros(ink_count)
    np.maximum.at(deepest, ink_labels[ink > 0], to_edge[ink > 0])
    result = ink
    for label in range(1, count):
        length_px = max(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT])
        # CASE: 변 방향으로 짧음 → 그늘 띠가 아니다
        if length_px < EDGE_BAND_MIN_LENGTH_MM * px_per_mm:
            continue
        part = (labels == label) & zone_ink
        # CASE: 잉크가 없거나 종이 끝에 닿지 않음
        if not part.any() or float(to_edge[part].min()) > EDGE_BAND_TOUCH_MM:
            continue
        # CASE: 두꺼움 → 가는 그늘 띠가 아니다 (종이 끝까지 번진 그림·머리띠)
        if part.sum() / length_px > EDGE_BAND_MAX_THICKNESS_MM * px_per_mm:
            continue
        # CASE: 띠 구역 밖 안쪽 내용과 이어졌고 그 덩어리 잉크 대부분이 띠 구역 밖 → 안쪽 내용의 끝자락이라 그늘 띠가 아니다
        touched = np.unique(ink_labels[part])
        if float(deepest[touched].max()) > EDGE_BAND_ZONE_MM + EDGE_BAND_JOIN_MM and part.sum() < 0.5 * np.isin(ink_labels, touched).sum():
            continue
        values = darkness[part]
        # CASE: 옅음 → 그늘 띠로 보고 지운다
        if float(np.median(values)) < EDGE_BAND_MAX_MEDIAN_L and float(np.percentile(values, 90)) < EDGE_BAND_MAX_P90_L:
            # CASE: 처음 지움 → 원본을 건드리지 않도록 복사
            if result is ink:
                result = ink.copy()
            result[part] = 0
    return result


def remove_edge_rim_ink(ink: np.ndarray, paper_mask: np.ndarray, px_per_mm: float, line_directions: list | None = None,
                        lab: np.ndarray | None = None) -> np.ndarray:
    """종이 끝 테두리 띠(종이 끝에서 EDGE_RIM_MM 안)의 잉크 중, 더 안쪽 잉크에서 이어져 나오지 않은 픽셀을 지운다.

    띠 잉크를 남기는 경우는 둘이다.
    - 더 안쪽 잉크에서 종이 끝 쪽으로만(종이 끝까지 거리가 줄어드는 쪽으로만) 이어져 나온 픽셀:
      종이 끝까지 곧게(또는 비스듬히) 닿은 괘선·글자 획은 끝까지 남는다.
      종이 끝과 나란히 달리는 변색 띠는 같은 거리로만 이어지므로, 괘선과 붙어 있어도 붙은 곳 말고는 지워진다.
    - 더 안쪽 잉크에서 곧은 거리로 EDGE_RIM_LINK_MM 안의 픽셀: 종이 끝 가까이 놓인 글자의 떨어진 획
    - line_directions(종이 변 방향들)를 주면, 종이 끝에서 EDGE_RIM_LINE_GAP_MM 넘게 떨어져 그 방향으로 EDGE_RIM_LINE_LENGTH_MM 넘게
      곧게 이어지는 픽셀: 종이 끝 가까이 인쇄된 테두리·괘선.
      lab(작업 이미지 Lab)을 주면 주변 종이보다 뚜렷이 어두운 선만 남긴다 (종이 끝을 따라 바랜 띠는 곧고 길어도 옅다)
    종이 끝은 종이 영역의 바깥 경계만 본다 (종이 안의 구멍 둘레나 이미지 끝에 걸린 종이의 이미지 테두리는 종이 끝이 아니다).
    """
    # CASE: 잉크가 없음 → 그대로
    if not ink.any():
        return ink
    # 종이 안의 구멍(그림·검정 영역 등)을 메워 바깥 경계만 남긴다
    outer_paper = np.zeros_like(paper_mask)
    contours, _ = cv2.findContours((paper_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(outer_paper, contours, -1, 255, thickness=cv2.FILLED)
    # 종이 끝에서 떨어진 거리 (이미지 테두리는 종이 끝으로 치지 않는다: 거리 변환은 이미지 안의 0 픽셀만 기준으로 삼는다)
    distance = cv2.distanceTransform((outer_paper > 0).astype(np.uint8), cv2.DIST_L2, 5)
    rim_px = EDGE_RIM_MM * px_per_mm
    rim = distance <= rim_px
    rim_ink = rim & (ink > 0)
    # CASE: 종이 끝 띠에 잉크가 없음 → 그대로
    if not rim_ink.any():
        return ink
    deep_ink = ((ink > 0) & ~rim).astype(np.uint8) * 255
    # 안쪽 잉크에서 종이 끝 쪽으로만 이어 간다: 거리 1픽셀 층마다 바깥쪽으로 한 층씩, 바로 안쪽 층에서 이어진 픽셀만 더한다
    # (같은 층 안에서 옆으로 퍼지지 않으므로 종이 끝과 나란한 띠는 따라가지 않는다)
    reached = deep_ink.copy()
    step_kernel = np.ones((3, 3), np.uint8)
    levels = np.floor(distance).astype(np.int32)
    for level in range(int(math.floor(rim_px)), -1, -1):
        layer_ink = rim_ink & (levels == level)
        # CASE: 이 층에 잉크가 없음 → 다음 층
        if not layer_ink.any():
            continue
        reached[layer_ink & (cv2.dilate(reached, step_kernel) > 0)] = 255
    # 안쪽 잉크에서 곧은 거리로 EDGE_RIM_LINK_MM 안
    link_size = max(3, int(round(EDGE_RIM_LINK_MM * px_per_mm)) * 2 + 1)
    deep_near = cv2.dilate(deep_ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (link_size, link_size))) > 0
    keep = deep_near | (reached > 0)
    # CASE: Lab을 앎 → 뚜렷이 어두운 띠 잉크(글자 획)는 남긴 잉크에서 옆으로도 이어 간다
    if lab is not None:
        kept_ink = (keep & rim_ink) | (~rim & (ink > 0))
        keep |= dark_strokes_reached(rim_ink, kept_ink, lab, outer_paper, ink > 0, px_per_mm)
    # CASE: 종이 변 방향을 앎 → 종이 끝에서 떨어져 곧게 길게 이어지는 인쇄 선은 남긴다
    if line_directions:
        printed = straight_line_pixels(rim_ink.astype(np.uint8) * 255, line_directions, max(9, int(round(EDGE_RIM_LINE_LENGTH_MM * px_per_mm)) | 1))
        printed &= distance > EDGE_RIM_LINE_GAP_MM * px_per_mm
        # CASE: Lab을 앎 → 주변 종이보다 뚜렷이 어두운 선만 인쇄 선으로 본다
        if lab is not None and printed.any():
            printed = dark_enough_lines(printed, lab, outer_paper, ink > 0, px_per_mm)
        keep |= printed
    result = ink.copy()
    result[rim_ink & ~keep] = 0
    return result


def content_like_ink(ink: np.ndarray, lab: np.ndarray, paper_lab: np.ndarray, px_per_mm: float) -> np.ndarray:
    """잉크 덩어리 중 종이 이빨이 아니라 글자·괘선으로 보이는 것(종이보다 뚜렷이 어둡거나 큰 것)의 픽셀을 돌려준다."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
    keep = np.zeros(count, dtype=bool)
    on = labels > 0
    darkness = float(paper_lab[0]) - lab[..., 0]
    for label in range(1, count):
        size_mm = max(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]) / px_per_mm
        # CASE 1: 큼 → 종이 이빨이 아니다
        if size_mm >= ROUGH_TOOTH_MAX_SIZE_MM:
            keep[label] = True
        # CASE 2: 종이보다 뚜렷이 어두움 → 종이 색인 종이 이빨이 아니다
        elif float(np.median(darkness[labels == label])) > ROUGH_TOOTH_MAX_DARKNESS_L:
            keep[label] = True
    return on & keep[labels]


def keep_ink_touching(ink: np.ndarray, anchor: np.ndarray | None) -> np.ndarray:
    """anchor 영역에 닿은 잉크 덩어리만 남긴다. anchor가 없으면 모두 지운다."""
    # CASE: 기준 영역이 없음 → 남길 것이 없다
    if anchor is None:
        return np.zeros_like(ink)
    count, labels = cv2.connectedComponents(ink, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[(anchor > 0) & (ink > 0)])] = True
    keep[0] = False
    return (keep[labels] * 255).astype(np.uint8)


def dark_print_ink(ink: np.ndarray, gray: np.ndarray, background_gray: float, px_per_mm: float) -> np.ndarray:
    """잉크 덩어리 중 바탕(background_gray)보다 아주 어둡고 글자 크기인 것(검은 인쇄 글자)만 남긴다.

    덩어리의 어두운 10% 밝기가 바탕보다 BAND_PRINT_MIN_DARKNESS 넘게 어둡고, 바깥 상자의 짧은 쪽이 BAND_PRINT_MIN_SIZE_MM 이상이어야 한다.
    """
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    min_size = BAND_PRINT_MIN_SIZE_MM * px_per_mm
    for label in range(1, count):
        # CASE: 가늘거나 작은 덩어리(결·얼룩·먼지) → 글자로 보지 않는다
        if min(stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]) < min_size:
            continue
        darkest = float(np.percentile(gray[labels == label], 10))
        # CASE: 바탕보다 아주 어두움 → 검은 인쇄 글자로 남긴다
        if background_gray - darkest > BAND_PRINT_MIN_DARKNESS:
            keep[label] = True
    return (keep[labels] * 255).astype(np.uint8)


def remove_ink_touching(ink: np.ndarray, forbidden: np.ndarray, rescue: np.ndarray | None = None) -> np.ndarray:
    """forbidden 영역에 한 픽셀이라도 닿은 잉크 덩어리를 통째로 지운다.

    rescue가 있으면, forbidden에 닿았더라도 rescue 영역에도 닿은 덩어리는 남긴다.
    """
    count, labels = cv2.connectedComponents(ink, connectivity=8)
    # CASE: 잉크가 없음
    if count <= 1:
        return ink
    touching = np.unique(labels[(forbidden > 0) & (ink > 0)])
    # CASE: 살려 줄 영역이 있음 → 거기에 닿은 덩어리는 지울 목록에서 뺀다
    if rescue is not None:
        touching = np.setdiff1d(touching, np.unique(labels[(rescue > 0) & (ink > 0)]))
    keep = np.ones(count, dtype=bool)
    keep[0] = False
    keep[touching] = False
    return (keep[labels] * 255).astype(np.uint8)


def make_line_kernel(direction: np.ndarray, length_px: int) -> np.ndarray:
    """변 방향(direction)으로 비스듬히 놓인 1픽셀 두께 직선 커널을 만든다.

    주축(가로 또는 세로)으로 한 칸씩 가면서 다른 축 위치를 정확한 기울기로 반올림한다.
    양 끝점만 반올림해 선을 그리면 커널 각도가 실제 변과 0.5° 가까이 어긋나 종이 끝이 점선처럼 잡힌다.
    """
    half = length_px // 2
    kernel = np.zeros((length_px, length_px), dtype=np.uint8)
    direction_x, direction_y = np.asarray(direction, dtype=np.float64) / np.linalg.norm(direction)
    steps = np.arange(-half, half + 1)
    # CASE 1: 가로에 가까운 방향 → 가로로 한 칸씩, 세로 위치는 기울기대로
    if abs(direction_x) >= abs(direction_y):
        columns = half + steps
        rows = half + np.round(steps * direction_y / direction_x).astype(int)
    # CASE 2: 세로에 가까운 방향 → 세로로 한 칸씩, 가로 위치는 기울기대로
    else:
        rows = half + steps
        columns = half + np.round(steps * direction_x / direction_y).astype(int)
    kernel[rows, columns] = 1
    return kernel


def find_filled_blocks(work_lab: np.ndarray, paper_lab: np.ndarray, paper_inner: np.ndarray, frame, px_per_mm: float,
                       paper_mask: np.ndarray | None = None) -> np.ndarray:
    """종이 안에서 종이 색과 크게 다른 넓은 영역(그림·사진 등)을 찾아 바로 세운 좌표의 흑백 표시로 돌려준다.

    찾기는 종이 끝을 조금 깎은 paper_inner 안에서 하고, paper_mask(깎기 전 종이)를 주면 되살릴 때는 종이 끝까지 되살린다
    (종이 끝까지 번진 그림의 끝이 깎인 폭만큼 내용에서 빠지지 않게 한다).
    """
    color_distance = np.linalg.norm(work_lab - paper_lab, axis=2) > BLOCK_MIN_DELTA_E
    different = color_distance & (paper_inner > 0)
    # CASE: 깎기 전 종이를 앎 → 종이 끝까지 되살린다 / CASE: 모름 → 깎은 종이 안까지만
    regrow_area = different if paper_mask is None else color_distance & (paper_mask > 0)
    open_size = max(3, int(round(BLOCK_OPEN_MM * px_per_mm)) | 1)
    blocks = cv2.morphologyEx(different.astype(np.uint8) * 255, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size)))
    # 열기는 덩어리 끝을 조금 깎으므로, 깎인 만큼 원래 다른 색이던 곳까지 되살린다 (그림 끝이 종이 끝에 닿은 경우를 놓치지 않도록)
    # (2026-11-08 전체 회귀: 종이 끝을 깎은 0.4mm만큼 위 끝까지 번진 그림이 내용에서 빠져, 변을 따라 덮개 띠를 잘라 내다 그림을 0.4mm 잘랐다)
    blocks = cv2.bitwise_and(cv2.dilate(blocks, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))), regrow_area.astype(np.uint8) * 255)
    blocks = remove_small_components(blocks, int(round(BLOCK_MIN_AREA_MM2 * px_per_mm * px_per_mm)))
    return cv2.warpAffine(blocks, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)


def detect_content_points(
    work_bgr: np.ndarray,
    paper_mask: np.ndarray,
    edge_band_masks: dict,
    paper_angle_deg: float,
    px_per_mm: float,
    component_mask: np.ndarray | None = None,
    paper_lab: np.ndarray | None = None,
    work_lab: np.ndarray | None = None,
    rough_zone: np.ndarray | None = None,
    attachment_mask: np.ndarray | None = None,
    cover_lab: np.ndarray | None = None,
) -> np.ndarray:
    """문서 안 글자들을 감싸는 볼록 껍질 점들(원본 작업 좌표)을 돌려준다. 글자가 없으면 빈 배열.

    작업 이미지를 돌리지 않고 기울어진 원래 모습 그대로에서 잉크를 찾고, 잉크 표시만 바로 세운 좌표로 옮긴다.
    component_mask: 여백과 다른 색으로 잡힌 덩어리 (종이 + 그림자 등). 있으면 가장자리 띠 잉크 중 덩어리 바깥(여백)에 닿은 것을 뺀다
    paper_lab, work_lab: 종이 색과 작업 이미지의 Lab (조명을 평평하게 고친 것). 둘 다 있으면 넓게 칠해진 그림·사진 영역도 내용으로 본다
    rough_zone: 울퉁불퉁한 변의 종이 끝 띠. 있으면 이 띠 안에서 종이 밖(덮개)에 0.5mm 안으로 닿은 잉크 덩어리를 지운다
    (밝은 덮개 사이로 튀어나온 어두운 종이 이빨이 글자처럼 보인다. 종이 끝 가까이의 글자는 덮개에 닿지 않아 남는다)
    attachment_mask: 종이 끝을 넘어 튀어나온 부착물(포스트잇 등) 영역 (attachments.find_protruding_attachments).
        있으면 그 안의 잉크·색 덩어리(부착물 위 손글씨, 부착물 자체)는 문서 내용으로 보지 않는다 (요구사항 R1-4)
    cover_lab: 덮개 평균 색. 있으면 종이 끝 홈으로 보이는 덮개를 내용으로 보지 않는다
    """
    frame = make_rotated_frame(paper_mask.shape, paper_angle_deg)
    inverse_linear = np.linalg.inv(frame.matrix[:, :2])
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)

    # 종이 끝 자체가 잉크로 잡히지 않도록 종이 영역을 살짝 줄인다.
    # 이미지 바깥은 종이가 아닌 것으로 본다 (이미지 끝에 걸려 잘린 문서에서 이미지 테두리를 잉크로 잡지 않도록)
    erode_size = max(3, int(round(0.4 * px_per_mm * 2)) | 1)
    paper_inner = cv2.erode(
        paper_mask,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size)),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )

    kernel_size = max(5, int(round(2.5 * px_per_mm)) | 1)
    long_size = max(9, int(round(6.0 * px_per_mm)) | 1)
    # 이미지 테두리 밖은 테두리 픽셀을 이어 붙여 계산한다 (이미지 끝에 걸린 얇은 여백 줄이 글자처럼 잡히지 않게)
    pad = long_size
    gray_padded = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    ink_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray_padded, cv2.MORPH_BLACKHAT, ink_kernel)[pad:-pad, pad:-pad]
    dark = blackhat > INK_THRESHOLD
    # 색 채널마다 블랙햇(닫기 - 원래)을 구해 가장 큰 값 (회색 밝기로는 종이와 비슷한 색 잉크용).
    # 닫기 전에 채널마다 밝기를 종이 색 + COLOR_PAPER_CAP 까지만 남겨, 종이보다 밝은 덮개 옆의 종이 끝(찢어진 이빨 등)이
    # 잉크처럼 보이지 않게 한다 (주황 종이는 회색 덮개보다 파랑 채널이 훨씬 어둡다).
    # 닫기(팽창 후 침식)라 넓고 어두운 곳(이미지 끝에 걸린 문서 옆 덮개 등)은 글자로 보지 않는다
    paper_pixels = work_bgr[paper_inner > 0]
    # CASE: 종이 안쪽이 있을 때만 (아주 작은 문서는 건너뜀)
    if len(paper_pixels) > 0:
        paper_reference = np.median(paper_pixels[:: max(1, len(paper_pixels) // 50000)], axis=0)
        cap = np.clip(paper_reference + COLOR_PAPER_CAP, 0, 255).astype(np.uint8)
        capped = np.minimum(cv2.copyMakeBorder(work_bgr, pad, pad, pad, pad, cv2.BORDER_REPLICATE), cap)
        color_blackhat = cv2.morphologyEx(capped, cv2.MORPH_BLACKHAT, ink_kernel)[pad:-pad, pad:-pad]
        dark |= color_blackhat.max(axis=2) > COLOR_INK_THRESHOLD
    ink_original = (dark & (paper_inner > 0)).astype(np.uint8) * 255
    # CASE: 울퉁불퉁한 변이 있음 → 그 종이 끝 띠 안에서 덮개에 닿은 잉크 덩어리(종이 이빨)는 글자가 아니다
    if rough_zone is not None:
        touch_size = max(3, int(round(ROUGH_INK_COVER_GAP_MM * px_per_mm)) * 2 + 1)
        cover_near = cv2.dilate((paper_mask == 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (touch_size, touch_size)))
        # 종이보다 뚜렷이 어둡거나 큰 덩어리(글자·괘선)는 덮개에 닿아도 남긴다
        rescue = None if work_lab is None or paper_lab is None else content_like_ink(ink_original, work_lab, paper_lab, px_per_mm).astype(np.uint8)
        ink_original = remove_ink_touching(ink_original, cv2.bitwise_and(cover_near, rough_zone), rescue)
    # 종이 끝 테두리 띠 안에만 있는 잉크(변색된 종이 끝·물결 진 끝·닳은 끝)는 글자로 보지 않는다
    ink_original = remove_edge_rim_ink(ink_original, paper_mask, px_per_mm,
                                       [inverse_linear @ np.array([1.0, 0.0]), inverse_linear @ np.array([0.0, 1.0])], work_lab)
    ink = cv2.warpAffine(ink_original, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)

    # 덩어리 바깥(여백)과 그 둘레 0.3mm: 가장자리 띠에서 여기에 닿은 잉크는 글자가 아니다.
    # 단, 종이 안쪽 잉크와 0.5mm 안으로 이어진 잉크는 종이 끝까지 이어진 내용(끝이 잘린 표 선 등)이라 남긴다
    cover_near = None
    inner_ink_near = None
    # CASE: 덩어리 마스크가 있을 때만
    if component_mask is not None:
        gap_size = max(3, int(round(BAND_INK_COVER_GAP_MM * px_per_mm)) * 2 + 1)
        cover_near = cv2.dilate((component_mask == 0).astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (gap_size, gap_size)))
        link_size = max(3, int(round(BAND_INK_LINK_MM * px_per_mm)) * 2 + 1)
        inner_ink_near = cv2.dilate(ink_original, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (link_size, link_size)))

    # 종이 바로 바깥 띠(그림자 등) 안의 글자: 그림자는 변을 따라 길게 이어지므로 변 방향 긴 커널로 닫으면 그림자는 남고 글자만 빠진다
    height, width = gray.shape
    paper_gray = float(np.median(gray[paper_inner > 0])) if paper_inner.any() else None
    # 가장자리 띠 중 부착물(포스트잇·색 라벨 등)처럼 색이 진하고 종이와 색상이 다른 곳은 그림자가 아니므로 띠에서 뺀다
    # (그림자는 종이를 어둡게 할 뿐 색이 진해지지 않는다. 2026-11-08 실제 스캔: 종이 끝에 걸친 포스트잇 손글씨를 그림자 아래 글자로 봄)
    colored_outside = None
    # CASE: 종이 색과 보정 Lab을 앎 → 부착물 색 픽셀을 0.5mm 넓혀 둔다
    if paper_lab is not None and work_lab is not None and edge_band_masks:
        colored = attachment_like_color(cv2.GaussianBlur(work_lab, (0, 0), max(0.5, 0.3 * px_per_mm)), paper_lab).astype(np.uint8) * 255
        grow_size = max(3, int(round(0.5 * px_per_mm)) * 2 + 1)
        colored_outside = cv2.dilate(colored, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow_size, grow_size)))
    for side, band_mask in edge_band_masks.items():
        # CASE: 부착물 색 픽셀을 앎 → 띠에서 뺀다
        if colored_outside is not None:
            band_mask = cv2.bitwise_and(band_mask, cv2.bitwise_not(colored_outside))
        # 띠가 종이보다 뚜렷이 밝으면 종이 위에 걸친 그림자가 아니다 (배접지·대지·라벨 등). 이 띠의 잉크는 종이 안쪽 내용과 이어진 것만 남긴다
        # (2026-11-08 전체 회귀: 종이 끝까지 이어진 밝은 사진의 테두리 띠를 통째로 버려 사진을 잘랐다)
        band_gray = float(np.median(gray[band_mask > 0])) if band_mask.any() else None
        lighter_band = paper_gray is not None and band_gray is not None and band_gray > paper_gray + BAND_LIGHTER_THAN_PAPER
        # 종이 영역을 줄인 폭만큼 띠를 안쪽으로 넓혀, 그림자 경계에 걸친 글자 끝도 놓치지 않게 한다
        band_original = cv2.dilate(band_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size * 2 + 1, erode_size * 2 + 1)))
        band_rows = np.where(band_original.any(axis=1))[0]
        band_columns = np.where(band_original.any(axis=0))[0]
        # CASE: 띠가 비어 있음 → 이 변은 건너뜀
        if len(band_rows) == 0 or len(band_columns) == 0:
            continue
        # CASE 1: 위/아래 변 → 바로 세운 좌표의 가로 방향을 원래 이미지 방향으로 바꾼 직선 커널
        if side in ("top", "bottom"):
            direction = inverse_linear @ np.array([1.0, 0.0])
        # CASE 2: 왼쪽/오른쪽 변 → 바로 세운 좌표의 세로 방향을 원래 이미지 방향으로 바꾼 직선 커널
        else:
            direction = inverse_linear @ np.array([0.0, 1.0])
        kernel = make_line_kernel(direction, long_size)
        # 계산량을 줄이려고 띠 주변(커널 길이만큼 여유)만 잘라서 계산한다
        y0 = max(0, band_rows[0] - long_size)
        y1 = min(height, band_rows[-1] + 1 + long_size)
        x0 = max(0, band_columns[0] - long_size)
        x1 = min(width, band_columns[-1] + 1 + long_size)
        band_blackhat = cv2.morphologyEx(gray_padded[y0:y1 + 2 * pad, x0:x1 + 2 * pad], cv2.MORPH_BLACKHAT, kernel)[pad:-pad, pad:-pad]
        band_ink_original = np.zeros_like(gray)
        band_ink_original[y0:y1, x0:x1] = ((band_blackhat > INK_THRESHOLD) & (band_original[y0:y1, x0:x1] > 0)).astype(np.uint8) * 255
        # CASE: 덩어리 마스크가 있음 → 여백에 닿은 띠 잉크(종이 끝에 붙은 먼지·머리카락, 휜 변 끝의 가는 종이)는 지운다
        # (종이 안쪽 잉크와 이어진 것은 종이 끝까지 이어진 내용이라 남긴다)
        if cover_near is not None:
            band_ink_original = remove_ink_touching(band_ink_original, cover_near, inner_ink_near)
        # CASE: 종이보다 밝은 띠 → 종이 안쪽 잉크와 이어진 띠 잉크(종이 끝까지 이어진 내용)와 검은 인쇄 글자만 남긴다
        # (검은 인쇄 글자: 사진이 종이 대부분을 덮어 흰 종이 테두리가 밝은 띠로 잡힌 경우의 테두리 글자)
        if lighter_band:
            band_ink_original = cv2.bitwise_or(keep_ink_touching(band_ink_original, inner_ink_near),
                                               dark_print_ink(band_ink_original, gray, band_gray, px_per_mm))

        band_rotated = cv2.warpAffine(band_original, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
        band_ink = cv2.warpAffine(band_ink_original, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
        # 그림자 띠 양 끝(그림자가 끝나는 곳)은 긴 커널 때문에 글자처럼 보이므로 제외한다.
        # 비스듬한 커널은 띠 끝에서 커널 길이만큼 떨어진 곳까지 가는 줄을 잡으므로 커널 전체 길이 + 1mm를 제외한다
        end_margin = long_size + int(round(1.0 * px_per_mm))
        rotated_rows = np.where(band_rotated.any(axis=1))[0]
        rotated_columns = np.where(band_rotated.any(axis=0))[0]
        # CASE: 띠가 비어 있지 않을 때만 양 끝을 지운다
        if len(rotated_rows) and len(rotated_columns):
            # CASE 1: 위/아래 변 → 띠가 가로로 길다 → 왼쪽·오른쪽 끝 제외
            if side in ("top", "bottom"):
                band_ink[:, : rotated_columns[0] + end_margin] = 0
                band_ink[:, rotated_columns[-1] + 1 - end_margin:] = 0
            # CASE 2: 왼쪽/오른쪽 변 → 띠가 세로로 길다 → 위·아래 끝 제외
            else:
                band_ink[: rotated_rows[0] + end_margin] = 0
                band_ink[rotated_rows[-1] + 1 - end_margin:] = 0
        ink = cv2.bitwise_or(ink, band_ink)

    min_area = max(3, int(round(0.1 * px_per_mm * px_per_mm)))
    ink = remove_small_components(ink, min_area)
    # 작고 외딴 점·가늘고 짧은 외딴 줄은 글자로 보지 않는다
    ink = remove_isolated_specks(
        ink,
        SPECK_MAX_AREA_MM2 * px_per_mm * px_per_mm,
        int(round(SPECK_GAP_MM * px_per_mm)),
        sliver_area_px=SLIVER_MAX_AREA_MM2 * px_per_mm * px_per_mm,
        sliver_thickness_px=SLIVER_MAX_THICKNESS_MM * px_per_mm,
        sliver_length_px=SLIVER_MAX_LENGTH_MM * px_per_mm,
    )
    # CASE: 종이 색을 알 때만 → 그림·사진처럼 넓게 칠해진 영역도 내용으로 더한다
    if paper_lab is not None and work_lab is not None:
        ink = cv2.bitwise_or(ink, find_filled_blocks(work_lab, paper_lab, paper_inner, frame, px_per_mm, paper_mask))
    # CASE: 종이 끝을 넘어 튀어나온 부착물이 있음 → 그 위의 잉크와 부착물 색 덩어리는 문서 내용이 아니다 (요구사항 R1-4)
    if attachment_mask is not None:
        ink[cv2.warpAffine(attachment_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST) > 0] = 0
    # 종이 끝 가까이의 작고 외딴 잡티, 옅은 자국(주름·물자국·얼룩·그늘), 종이 끝 홈으로 보이는 덮개는 내용으로 보지 않는다
    upright_lab = None if work_lab is None else cv2.warpAffine(work_lab, frame.matrix, frame.size, flags=cv2.INTER_LINEAR, borderValue=(100.0, 0.0, 0.0))
    upright_paper = cv2.warpAffine(paper_mask, frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
    upright_image = cv2.warpAffine(np.full(paper_mask.shape, 255, dtype=np.uint8), frame.matrix, frame.size, flags=cv2.INTER_NEAREST)
    # CASE: Lab을 앎 → 종이 끝을 따라 길게 이어진 옅은 그늘 띠(복사 그늘)를 먼저 지운다 (잡티·옅은 자국 판단에서 띠와 묶이지 않도록)
    if upright_lab is not None:
        ink = remove_faint_edge_bands(ink, upright_paper, px_per_mm, upright_lab, upright_image)
    ink = remove_isolated_edge_specks(ink, upright_paper, px_per_mm, upright_lab, cover_lab, upright_image)
    return ink_hull_points(ink, frame)


def ink_hull_points(ink: np.ndarray, frame) -> np.ndarray:
    """바로 세운 좌표의 잉크 표시를 감싸는 볼록 껍질 점들을 원본 작업 좌표로 돌려준다. 잉크가 없으면 빈 배열."""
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
