"""이미지 전체가 문서인 경우(흰 종이가 흰 바탕을 가득 채운 복사본 등) 알아보기.

종이와 덮개 색이 같으면 1차 탐색 모델은 '덮개와 다른 색' 덩어리(검은 복사 띠·표)를 종이로 잡는다. 그 밖에 잉크(글자)가 넓고 멀리
남아 있으면 찾은 외곽이 틀린 것이므로, 이미지 전체를 문서로 보고 자르지 않은 채 검수필요로 보낸다 (2026-11-11 신규 세트 01번).
"""
from dataclasses import replace

import cv2
import numpy as np

from .first_search_model import SIDES, PaperDetection, SideLine
from .geometry import Line

# 종이 색과 덮개 색 차이(ΔE)가 이보다 작으면 색으로 종이를 가를 수 없다 (실제 복사본: ΔE 0.3)
SAME_COLOR_MAX_DELTA_E = 3.0
# 찾은 '종이'가 밝은 덮개(L 80 이상) 위의 어두운(덮개보다 L 40 넘게) 작은 조각(이미지의 30% 이하)이면,
# 검은 복사 띠·테두리를 종이로 잘못 잡은 것일 수 있다 (흰 종이와 흰 덮개는 가를 수 없어 띠만 '덮개와 다른 색'으로 남는다)
BRIGHT_COVER_MIN_L = 80.0
DARK_FRAGMENT_MIN_DARKNESS_L = 40.0
DARK_FRAGMENT_MAX_AREA_RATIO = 0.3
# 종이·덮개 중 밝은 쪽보다 L이 이만큼 어두우면 잉크로 본다
INK_MIN_DARKNESS_L = 35.0
# 종이 모양 바로 바깥 이 폭(mm)은 종이 끝 그림자·번짐이라 밖 잉크로 세지 않는다
OUTSIDE_GAP_MM = 2.0
# 찾은 종이 밖 잉크가 이 넓이(mm²) 이상이어야 '밖에 글이 있다'고 본다 (실제 복사본 3,508mm², 글줄 몇 줄이면 수백 mm²)
OUTSIDE_INK_MIN_AREA_MM2 = 300.0
# 밖 잉크의 90%가 종이 모양에서 이 거리(mm) 안에 있으면 겹친 문서·얼룩이지 '밖에 퍼진 글자'가 아니다
OUTSIDE_INK_MIN_EXTENT_MM = 30.0


def ink_inside_and_outside(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """잉크 마스크를 찾은 종이 안·밖으로 나눈다. 잉크는 종이·덮개 중 밝은 쪽보다 뚜렷이 어두운 픽셀이다.

    돌려주는 값: (안 잉크 마스크, 밖 잉크 마스크, 밖 잉크 픽셀마다 종이 모양에서의 거리(mm)).
    """
    lab = detection.corrected_lab(work_bgr)
    reference_l = max(float(detection.paper_lab[0]), float(detection.background.mean_lab[0]))
    ink = (lab[..., 0] < reference_l - INK_MIN_DARKNESS_L).astype(np.uint8) * 255
    gap = max(1, int(round(OUTSIDE_GAP_MM * px_per_mm)))
    near_paper = cv2.dilate(detection.paper_mask, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    inside = cv2.bitwise_and(ink, detection.paper_mask)
    outside = cv2.bitwise_and(ink, cv2.bitwise_not(near_paper))
    distance_mm = cv2.distanceTransform(cv2.bitwise_not(detection.paper_mask), cv2.DIST_L2, 5) / px_per_mm
    return inside, outside, distance_mm[outside > 0]


def document_fills_image(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """이미지 전체를 문서로 봐야 하는지 판정한다. 돌려주는 값: (판정, 사람이 읽을 설명)."""
    # CASE 1: 2차 탐색 모델이나 한 변 그림자(경계선)로 외곽을 확실히 찾음 → 그 외곽을 믿는다
    if detection.found_by_second_search or detection.shadow_anchored:
        return False, ""
    paper_l = float(detection.paper_lab[0])
    cover_l = float(detection.background.mean_lab[0])
    delta_e = float(np.linalg.norm(np.asarray(detection.paper_lab, dtype=float) - np.asarray(detection.background.mean_lab, dtype=float)))
    area_ratio = cv2.countNonZero(detection.paper_mask) / float(detection.paper_mask.size)
    same_color = delta_e < SAME_COLOR_MAX_DELTA_E
    dark_fragment = (cover_l >= BRIGHT_COVER_MIN_L and paper_l <= cover_l - DARK_FRAGMENT_MIN_DARKNESS_L
                     and area_ratio <= DARK_FRAGMENT_MAX_AREA_RATIO)
    # CASE 2: 종이와 덮개 색이 다르고, 찾은 종이가 밝은 덮개 위의 작은 어두운 조각도 아님 → 색으로 가른 외곽을 믿는다
    if not same_color and not dark_fragment:
        return False, ""
    inside, outside, distances_mm = ink_inside_and_outside(detection, work_bgr, px_per_mm)
    mm2 = px_per_mm ** 2
    inside_area = cv2.countNonZero(inside) / mm2
    outside_area = cv2.countNonZero(outside) / mm2
    extent_mm = float(np.percentile(distances_mm, 90)) if distances_mm.size else 0.0
    # CASE 3: 찾은 종이 밖에 잉크가 넓고 멀리까지 퍼져 있음 → 외곽이 틀렸다 (이미지 전체가 문서)
    if outside_area >= OUTSIDE_INK_MIN_AREA_MM2 and extent_mm >= OUTSIDE_INK_MIN_EXTENT_MM:
        # CASE 3-1: 종이와 덮개가 같은 색
        if same_color:
            why = f"종이·덮개 색 차이 ΔE {delta_e:.1f}"
        # CASE 3-2: 찾은 종이가 밝은 덮개 위의 어두운 조각 (검은 복사 띠 등)
        else:
            why = f"찾은 종이가 밝은 바탕 위 어두운 조각 (L {paper_l:.0f}, 이미지의 {area_ratio * 100:.0f}%)"
        return True, f"{why}, 찾은 종이 밖 잉크 {outside_area:.0f}mm² (안 {inside_area:.0f}mm²), 종이 모양에서 {extent_mm:.0f}mm 밖까지 퍼짐"
    # CASE 4: 그 밖에는 찾은 외곽을 쓴다
    return False, ""


def whole_image_detection(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float, reason: str) -> PaperDetection:
    """이미지 전체를 종이로 하는 문서 찾기 결과를 만든다 (네 변은 이미지 끝, 기울기 0, 그림자·겹침 없음)."""
    height, width = work_bgr.shape[:2]
    full = np.full((height, width), 255, np.uint8)
    quad = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float64)
    # 종이 색은 잉크가 아닌 픽셀(종이·덮개 중 밝은 쪽보다 L 35 안)의 중앙값으로 다시 잰다.
    # 1차 탐색 모델이 검은 띠를 종이로 잡았으면 종이 색이 검정이라, 그대로 두면 내용 찾기가 흰 종이 전체를 그림으로 본다
    lab = detection.corrected_lab(work_bgr)
    reference_l = max(float(detection.paper_lab[0]), float(detection.background.mean_lab[0]))
    not_ink = lab[..., 0] >= reference_l - INK_MIN_DARKNESS_L
    paper_lab = np.median(lab[not_ink], axis=0) if not_ink.any() else np.asarray(detection.background.mean_lab, dtype=float)
    edge_lines = {
        "top": Line(np.array([0.0, 0.0]), np.array([1.0, 0.0])),
        "bottom": Line(np.array([0.0, height - 1.0]), np.array([1.0, 0.0])),
        "left": Line(np.array([0.0, 0.0]), np.array([0.0, 1.0])),
        "right": Line(np.array([width - 1.0, 0.0]), np.array([0.0, 1.0])),
    }
    sides = {}
    for name in SIDES:
        length_mm = (width if name in ("top", "bottom") else height) / px_per_mm
        # 이미지 끝은 종이 변이 아니므로 기울기 기준으로 쓰지 않는다 (valid=False)
        sides[name] = SideLine(side=name, line=edge_lines[name], angle_deg=0.0, inlier_ratio=1.0, span_mm=0.0, length_mm=length_mm, valid=False)
    return replace(
        detection,
        paper_mask=full,
        component_mask=full.copy(),
        sides=sides,
        quad=quad,
        coarse_angle_deg=0.0,
        paper_lab=np.asarray(paper_lab, dtype=np.float64),
        overlap_suspected=False,
        overlap_detail="",
        overlap_kind="",
        other_blobs_mask=None,
        border_touch_ratio=0.0,
        shape_reliable=True,
        edge_band_masks={},
        transition_band_masks={},
        shadow_anchored=False,
        shadow_anchor_note="",
        paper_color_from_edge=False,
        found_by_second_search=False,
        rough_sides=(),
        rough_zone_mask=None,
        whole_image_reason=reason,
    )


# ---- 종이 끝이 없는 복사본의 복사 띠 자르기와 글줄 기울기 (2026-11-12, wip/model-v3) ----
# 종이·덮개 중 밝은 쪽보다 이만큼 어두우면 복사 띠 후보 (잉크 기준 35보다 엄격: 순검정에 가까운 것)
COPY_BAND_MIN_DARKNESS_L = 60.0
# 이보다 가는 것(괘선·표 선·글자 줄)은 띠가 아니다 (mm). 글줄은 보통 2.5~4mm 높이라 3mm 열기(opening)에서 사라진다
COPY_BAND_MIN_THICKNESS_MM = 3.0
# 띠의 시작이 변에서 이미지 크기의 이 비율 안에 있어야 한다
COPY_BAND_ZONE_RATIO = 0.2
# 띠의 안쪽 끝이 변에서 이 비율을 넘으면 띠로 보지 않는다 (큰 사진·그림)
COPY_BAND_MAX_DEPTH_RATIO = 0.35
# 변 길이의 이 비율 넘게 이어져야 띠다
COPY_BAND_MIN_SPAN_RATIO = 0.5
# 띠와 이미지 끝 사이의 잉크 중 띠에서 2mm 넘게 떨어지고 한 덩어리가 1mm² 이상인 것(글자)이 모두 2mm² 넘으면 그 변은 자르지 않는다
# (띠 가장자리의 토너 얼룩은 작고 띠 가까이에 있다)
OUTSIDE_TEXT_GAP_MM = 2.0
OUTSIDE_TEXT_MIN_PIECE_MM2 = 1.0
OUTSIDE_TEXT_MIN_AREA_MM2 = 2.0
# 한 덩어리가 변과 직각 방향으로 15mm 넘게 두껍거나, 넓이 50mm² 이상이면서 5mm 넘게 두꺼우면 글자·괘선이 아니라
# 띠 가장자리의 토너 얼룩 덩어리로 본다 (글줄·괘선은 두께 5mm 이하)
OUTSIDE_TEXT_MAX_THICKNESS_MM = 15.0
OUTSIDE_TEXT_SMEAR_MIN_AREA_MM2 = 50.0
OUTSIDE_TEXT_SMEAR_MIN_THICKNESS_MM = 5.0
# 글줄 기울기를 재는 범위(°)와, 가장 또렷한 각도의 점수가 다른 각도 중앙값의 몇 배여야 믿는지
TEXT_ANGLE_MAX_DEG = 5.0
TEXT_ANGLE_MIN_PEAK_RATIO = 1.5
# 복사 띠는 흰 점(토너 얼룩)이 섞여 있어 1mm 닫기로 메운 뒤 굵기를 본다. 메운 영역 안에서 원래 짙은 픽셀이 이 비율 이상이어야 띠다
# (글줄을 닫기로 메우면 글자 사이 흰 틈 때문에 0.3~0.5, 토너 띠는 0.8 이상)
COPY_BAND_FILL_MM = 1.0
COPY_BAND_MIN_DENSITY = 0.7
# 띠의 안쪽 끝은 위치별 깊이의 90% 값 + 1mm로 잡는다 (모서리에서 이웃 변의 띠와 이어진 몇 줄이 아주 깊게 나오는 것을 막는다)
COPY_BAND_DEPTH_PERCENTILE = 90.0
COPY_BAND_DEPTH_EXTRA_MM = 1.0


def ink_and_dark_masks(detection: PaperDetection, work_bgr: np.ndarray) -> tuple:
    """잉크 마스크(종이·덮개 중 밝은 쪽보다 L 35 넘게 어두움)와 짙은 잉크 마스크(L 60 넘게 어두움)를 만든다."""
    lab = detection.corrected_lab(work_bgr)
    reference_l = max(float(detection.paper_lab[0]), float(detection.background.mean_lab[0]))
    ink = (lab[..., 0] < reference_l - INK_MIN_DARKNESS_L).astype(np.uint8) * 255
    dark = (lab[..., 0] < reference_l - COPY_BAND_MIN_DARKNESS_L).astype(np.uint8) * 255
    return ink, dark


def side_strip(shape: tuple, side: str, depth: int) -> np.ndarray:
    """이미지 한 변에서 안쪽으로 depth 픽셀까지의 곧은 띠 마스크."""
    height, width = shape
    strip = np.zeros((height, width), np.uint8)
    # CASE 1: 위 변
    if side == "top":
        strip[:depth, :] = 255
    # CASE 2: 아래 변
    elif side == "bottom":
        strip[height - depth:, :] = 255
    # CASE 3: 왼쪽 변
    elif side == "left":
        strip[:, :depth] = 255
    # CASE 4: 오른쪽 변
    else:
        strip[:, width - depth:] = 255
    return strip


def solid_dark_blocks(dark: np.ndarray, px_per_mm: float) -> np.ndarray:
    """짙은 픽셀 중 굵고(3mm 열기에 남고) 빽빽한(원래 짙은 픽셀 70% 이상) 덩어리만 남긴다 — 복사 띠·사진 같은 것.

    흰 점이 섞인 토너 띠를 1mm 닫기로 먼저 메운다. 글줄은 메워도 글자 사이 틈 때문에 빽빽하지 않아 빠진다.
    """
    fill = max(3, int(round(COPY_BAND_FILL_MM * px_per_mm)) | 1)
    thickness = max(3, int(round(COPY_BAND_MIN_THICKNESS_MM * px_per_mm)) | 1)
    filled = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((fill, fill), np.uint8))
    thick = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((thickness, thickness), np.uint8))
    count, labels, _, _ = cv2.connectedComponentsWithStats(thick)
    solid = np.zeros_like(thick)
    for index in range(1, count):
        region = labels == index
        # CASE: 메운 영역 안에 원래 짙은 픽셀이 충분히 빽빽함 → 띠·사진
        if dark[region].mean() / 255.0 >= COPY_BAND_MIN_DENSITY:
            solid[region] = 255
    return solid


def oriented_to_side(mask: np.ndarray, side: str) -> np.ndarray:
    """마스크를 돌려 그 변이 0번 행(위)이 되게 한다. 결과 모양: (변에서의 깊이, 변 방향 위치)."""
    # CASE 1: 위 변 → 그대로
    if side == "top":
        return mask
    # CASE 2: 아래 변 → 위아래 뒤집기
    if side == "bottom":
        return mask[::-1, :]
    # CASE 3: 왼쪽 변 → 전치 (열이 행이 된다)
    if side == "left":
        return mask.T
    # CASE 4: 오른쪽 변 → 전치 뒤 뒤집기
    return mask.T[::-1, :]


def band_depth_profile(thick: np.ndarray, side: str, zone_px: int, max_depth_px: int) -> np.ndarray:
    """변 방향 위치마다 변에서 시작하는 첫 짙은 덩어리의 끝 깊이(px)를 잰다. 덩어리가 없거나 너무 깊으면 -1.

    위치마다 따로 재므로 위 띠와 왼쪽 띠가 모서리에서 붙어 있어도 서로 섞이지 않고, 들쭉날쭉한 안쪽 끝도 그대로 잡힌다.
    """
    oriented = oriented_to_side(thick, side) > 0
    depths = np.full(oriented.shape[1], -1, dtype=np.int32)
    for position in range(oriented.shape[1]):
        column = oriented[:, position]
        # CASE: 이 위치에 짙은 픽셀이 없음
        if not column.any():
            continue
        first = int(np.argmax(column))
        # CASE: 변에서 너무 멀리 시작함 → 띠가 아니다 (본문의 표·그림)
        if first > zone_px:
            continue
        after = np.where(~column[first:])[0]
        end = first + int(after[0]) if after.size else oriented.shape[0]
        # CASE: 너무 깊이 들어옴 → 띠가 아니다 (사진·그림, 또는 이웃 변의 띠)
        if end > max_depth_px:
            continue
        depths[position] = end
    return depths


def text_like_area_mm2(ink: np.ndarray, px_per_mm: float, side: str) -> float:
    """잉크 중 글자·괘선으로 볼 만한 덩어리의 넓이 합(mm²).

    세지 않는 것: 1mm² 미만의 점(토너 얼룩), 변과 직각 방향으로 15mm 넘게 두꺼운 덩어리, 50mm² 이상이면서 5mm 넘게 두꺼운 덩어리
    (띠 가장자리를 따라 넓게 번진 토너 얼룩. 글줄·괘선은 길어도 두께가 5mm 이하다).
    """
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    mm2 = px_per_mm ** 2
    total = 0.0
    for index in range(1, count):
        area_mm2 = stats[index, cv2.CC_STAT_AREA] / mm2
        thickness_mm = (stats[index, cv2.CC_STAT_HEIGHT] if side in ("top", "bottom") else stats[index, cv2.CC_STAT_WIDTH]) / px_per_mm
        # CASE 1: 너무 작은 점 → 세지 않음
        if area_mm2 < OUTSIDE_TEXT_MIN_PIECE_MM2:
            continue
        # CASE 2: 얼룩 덩어리 (아주 두껍거나, 넓고 두꺼움) → 세지 않음
        if thickness_mm >= OUTSIDE_TEXT_MAX_THICKNESS_MM or (area_mm2 >= OUTSIDE_TEXT_SMEAR_MIN_AREA_MM2 and thickness_mm > OUTSIDE_TEXT_SMEAR_MIN_THICKNESS_MM):
            continue
        # CASE 3: 글자·괘선만 한 덩어리
        total += area_mm2
    return total


def find_copy_bands(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> tuple:
    """변마다 복사 띠(검은 복사 자국)를 찾아 자를 깊이를 정한다.

    돌려주는 값: ({변: 자를 깊이(px, 띠의 안쪽 끝 중 가장 깊은 곳)}, 띠 마스크(자를 변의 띠), {변: 자르지 않는 이유}).
    띠와 이미지 끝 사이에 띠가 아닌 잉크(글자)가 있으면 그 변은 자르지 않는다 (사용자 결정 2026-11-12).
    """
    ink, dark = ink_and_dark_masks(detection, work_bgr)
    thick = solid_dark_blocks(dark, px_per_mm)
    height, width = dark.shape
    gap = max(1, int(round(px_per_mm)))
    thick_around = cv2.dilate(thick, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    text_gap = max(1, int(round(OUTSIDE_TEXT_GAP_MM * px_per_mm)))
    far_from_bands = cv2.bitwise_not(cv2.dilate(thick, np.ones((2 * text_gap + 1, 2 * text_gap + 1), np.uint8)))
    depths, skipped = {}, {}
    band_mask = np.zeros((height, width), np.uint8)
    for side in SIDES:
        along = width if side in ("top", "bottom") else height
        across = height if side in ("top", "bottom") else width
        profile = band_depth_profile(thick, side, int(COPY_BAND_ZONE_RATIO * across), int(COPY_BAND_MAX_DEPTH_RATIO * across))
        valid = profile >= 0
        # CASE: 변 길이의 절반에 못 미침 → 띠가 아니다
        if valid.sum() < COPY_BAND_MIN_SPAN_RATIO * along:
            continue
        depth = int(np.percentile(profile[valid], COPY_BAND_DEPTH_PERCENTILE) + COPY_BAND_DEPTH_EXTRA_MM * px_per_mm)
        strip = side_strip((height, width), side, depth)
        other_ink = cv2.bitwise_and(cv2.bitwise_and(ink, far_from_bands), strip)
        # CASE: 띠와 이미지 끝 사이에 글자가 있음 → 자르지 않는다
        if text_like_area_mm2(other_ink, px_per_mm, side) > OUTSIDE_TEXT_MIN_AREA_MM2:
            skipped[side] = "띠와 이미지 끝 사이에 글자가 있음"
            continue
        depths[side] = depth
        # 띠 둘레 1mm까지 함께 내용에서 뺀다 (넓게 칠해진 그림 찾기가 띠보다 조금 넓게 잡아 테두리가 남는다)
        band_mask = cv2.bitwise_or(band_mask, cv2.bitwise_and(thick_around, strip))
    return depths, band_mask, skipped


def text_ink_mask(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float) -> np.ndarray:
    """글줄 기울기를 잴 잉크: 잉크에서 짙고 굵은 덩어리(복사 띠·사진)를 뺀 것."""
    ink, dark = ink_and_dark_masks(detection, work_bgr)
    thick = solid_dark_blocks(dark, px_per_mm)
    gap = max(1, int(round(px_per_mm)))
    thick_around = cv2.dilate(thick, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    return cv2.bitwise_and(ink, cv2.bitwise_not(thick_around))


def estimate_text_angle(ink: np.ndarray, px_per_mm: float) -> tuple:
    """글줄(가로쓰기) 또는 글 기둥(세로쓰기)이 가장 또렷하게 정렬되는 종이 기울기(°)를 잰다.

    돌려주는 값: (종이 기울기, 봉우리 비율). 봉우리 비율 = 가장 또렷한 각도의 점수 ÷ 다른 각도 점수의 중앙값.
    종이 기울기는 pipeline의 paper_angle과 같은 부호 (바로잡을 때는 반대로 돌린다).
    """
    scale = min(1.0, 2.0 / px_per_mm)  # 약 2px/mm로 줄여 빠르게 잰다
    small = cv2.resize(ink, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    height, width = small.shape
    # CASE: 잉크가 거의 없음 → 잴 수 없다
    if small.sum() < 10:
        return 0.0, 0.0
    center = (width / 2.0, height / 2.0)

    def sharpness(rotation_deg: float) -> float:
        """이 각도로 돌렸을 때 가로줄·세로줄 투영의 또렷함 (이웃 줄 차이 제곱합 중 큰 쪽)."""
        matrix = cv2.getRotationMatrix2D(center, rotation_deg, 1.0)
        rotated = cv2.warpAffine(small, matrix, (width, height), flags=cv2.INTER_LINEAR)
        rows, cols = rotated.sum(axis=1), rotated.sum(axis=0)
        return float(max(np.sum(np.diff(rows) ** 2), np.sum(np.diff(cols) ** 2)))

    coarse = np.arange(-TEXT_ANGLE_MAX_DEG, TEXT_ANGLE_MAX_DEG + 0.01, 0.5)
    coarse_scores = np.array([sharpness(a) for a in coarse])
    best_coarse = coarse[int(coarse_scores.argmax())]
    fine = np.arange(best_coarse - 0.5, best_coarse + 0.501, 0.05)
    fine_scores = np.array([sharpness(a) for a in fine])
    best_rotation = float(fine[int(fine_scores.argmax())])
    peak_ratio = float(fine_scores.max() / max(float(np.median(coarse_scores)), 1e-6))
    # 종이 기울기 = 바로 세우는 회전의 반대 (합성 이미지로 확인: 종이 +2.0° → 바로 세우는 회전 -2.0°)
    return -best_rotation, peak_ratio


def remove_copy_band_strips(paper_mask: np.ndarray, depths: dict) -> np.ndarray:
    """자를 변의 띠 자리(변에서 띠 안쪽 끝까지)를 종이에서 빼 덮개처럼 잘려 나가게 한다."""
    result = paper_mask.copy()
    for side, depth in depths.items():
        result[side_strip(paper_mask.shape, side, depth) > 0] = 0
    return result
