"""이미지 전체가 문서인 경우(흰 종이가 흰 바탕을 가득 채운 복사본 등) 알아보기와, 그런 복사본을 복사 테두리에 맞춰 자르기.

종이와 덮개 색이 같으면 1차 탐색 모델은 '덮개와 다른 색' 덩어리(검은 복사 자국·표)를 종이로 잡는다. 그 밖에 잉크(글자)가 넓고 멀리
남아 있으면 찾은 외곽이 틀린 것이므로 이미지 전체를 문서로 본다 (2026-11-11 신규 세트 01번).
이런 문서는 변마다 바깥 여백(이미지 끝에 닿아 있는 고른 바탕)이 끝나는 곳을 찾는다: 여백과 뚜렷이 다른 것(검은 복사 테두리, 옅은 그림자 선,
색 선, 다른 색 바탕)이 변을 따라 길게 이어지며 처음 나타나는 곳이 그 변의 종이 끝이다. 여백의 색은 변마다 이미지 끝에서 재므로 흰색이
아니어도 되고, 테두리가 검지 않아도 된다. 그 바깥의 여백만 잘라 내고 기울기는 글줄로 재서 바로 세운다 (2026-11-12, 요구사항 R1-8).
처음 보는 경우에도 글자를 자르지 않도록 두 가지를 지킨다: (1) 잘라 내는 것은 글자가 없음을 확인한 테두리 바깥 여백뿐이고 테두리 안쪽은
어떤 것도 자르지 않는다, (2) 여백이 끝나는 곳을 찾지 못했거나 그 바깥에 글자가 없음을 확인하지 못한 변은 자르지 않는다.
"""
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .crop_planner import make_rotated_frame
from .first_search_model import SIDES, PaperDetection, SideLine
from .geometry import Line, invert_affine, transform_points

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


# ---- 종이 끝이 없는 문서: 바깥 여백이 끝나는 곳(테두리)에 맞춰 자르기 (2026-11-12, model-v3) ----
# 사용자가 손으로 자른 정답(신규 세트 01번)의 네 변은 모두 '이미지 끝에서 처음 만나는 검은 줄이 시작되는 깊이'와 0.4mm 안에서 같았다
# (정답: 위 10.5 / 아래 6.8 / 왼쪽 9.0 / 오른쪽 10.8mm, 검은 줄 시작 깊이의 중앙값: 10.4 / 7.2 / 9.0 / 10.5mm).
# 테두리 안쪽의 검은 얼룩·굵은 띠·바닥글은 문서로 남는다. 처음에는 굵은 띠의 안쪽 끝에서 자르려 했으나(첫 판),
# 띠 안쪽에 제목·바닥글이 있어 자를 수 없거나 문서 안쪽을 잘라 내 정답과 달랐다.
# 다른 문서는 테두리가 검지 않거나 여백이 흰색이 아닐 수 있으므로(사용자 지적), '검은 선'이 아니라 '여백과 다른 것'을 찾는다.
#
# 여백 재기: 이미지 끝에서 이 폭(mm)의 띠로 그 변의 여백 색(Lab 중앙값)과 잡음을 잰다
MARGIN_SAMPLE_MM = 1.0
# 여백 색과 이만큼(ΔE) 넘게 다르면 '여백이 아닌 것'이다. 여백 잡음의 MARGIN_NOISE_FACTOR배가 더 크면 그 값을 쓴다
# (깨끗한 흰 여백의 잡음은 ΔE 0.5 안팎. 옅은 그림자 선은 ΔE 12~30, 검은 선은 60 이상)
MARGIN_MIN_DIFFERENCE = 12.0
MARGIN_NOISE_FACTOR = 6.0
# 잡음이 커서 기준이 이보다 커지거나, 이미지 끝 띠에서 여백 색인 위치가 이 비율에 못 미치면 그 변에는 고른 여백이 없다 → 자르지 않는다
# (내용이 이미지 끝에 닿아 있거나 바탕이 얼룩덜룩한 경우)
MARGIN_MAX_DIFFERENCE = 25.0
MARGIN_MIN_UNIFORM_RATIO = 0.7
# 테두리는 변에서 이 거리 안에 있어야 한다: 이미지 크기의 이 비율과 이 길이(mm) 중 작은 쪽
# (여백은 이미지 끝 가까이에서 끝난다. 쪽 테두리·표 테두리 같은 인쇄 선은 보통 종이 끝에서 20mm 넘게 안쪽이다)
FRAME_ZONE_RATIO = 0.2
FRAME_ZONE_MAX_MM = 20.0
# 테두리 후보는 변 방향으로 이 길이(mm) 이상 이어진 '여백이 아닌 것' 덩어리다 (선·띠·다른 색 바탕). 글자는 한 자씩 떨어져 있어 이만큼
# 이어지지 않으므로, 왼쪽 맞춤 글줄의 첫 글자들이나 첫 글줄이 '곧은 줄'처럼 보여도 테두리가 되지 않는다. 토너 점도 빠진다
FRAME_MIN_PIECE_LENGTH_MM = 10.0
# 테두리는 자기 진하기의 이 비율을 기준으로 다시 봐도 길게 이어져 있어야 한다. 낮은 기준에서는 글자 사이의 흐린 번짐이 글자들을
# 이어 붙여 글줄이 '긴 줄'처럼 보이지만, 글줄 진하기의 절반 기준에서는 글자가 다시 떨어진다 (선·띠는 그대로 이어져 있다)
FRAME_SELF_LEVEL_RATIO = 0.5
# 위치별 '처음 만나는 줄의 시작 깊이'에 직선을 맞춰, 직선에서 이 거리(mm) 안인 위치가 변 길이의 이 비율 넘게 있어야 테두리다
FRAME_LINE_TOLERANCE_MM = 0.7
FRAME_MIN_SPAN_RATIO = 0.5
# 곧은 줄이 변 길이의 절반에 못 미쳐도 이 비율은 넘고, 이웃 변의 테두리와 모서리에서(이 거리 mm 안에서) 만나면 테두리다
# (테두리가 모서리를 돌아 이어진 것. 신규 세트 01번 위 변: 가는 선이 왼쪽 띠에서 시작해 폭의 44~51%만 이어져 있다)
FRAME_MIN_SPAN_RATIO_AT_CORNER = 0.3
FRAME_CORNER_REACH_MM = 5.0
# 테두리 직선이 변과 이루는 각의 한도 (°)
FRAME_MAX_TILT_DEG = 6.0
# 테두리는 또렷하게 시작해야 한다: 테두리에서 이 거리(mm) 바깥은 아직 여백이어야 한다 ('다름'이 기준의 이 비율 이하).
# 서서히 어두워지는 그늘·비네팅은 어디서 끝나는지 알 수 없으므로 경계로 쓰지 않는다
FRAME_SHARP_DISTANCE_MM = 1.0
FRAME_SHARP_RATIO = 0.5
# 여백이 이보다(mm) 얕으면 잘라 낼 것이 없다 (테두리가 이미지 끝에 붙어 있음)
FRAME_MIN_DEPTH_MM = 0.5
# 테두리의 '다름'(ΔE)이 이보다 작으면 옅은 테두리다 → 자르되 검수필요로 보낸다 (검은 선·띠는 60 이상)
FRAME_STRONG_DIFFERENCE = 30.0
# 테두리 자국(선·띠 자체)으로 보는 두께: 테두리 위치들에서 잰 줄 두께의 중앙값 + 여유. 두께가 한도를 넘으면 선이 아니라
# 다른 색 바탕이 시작되는 계단이므로 자국이 없다. 자국은 글줄 기울기를 잴 때만 뺀다 (테두리는 글줄과 다른 각도로 놓일 수 있다).
# 내용 찾기에서는 빼지 않는다: 테두리 안쪽은 자국이든 글자든 모두 남긴다
FRAME_MARK_EXTRA_MM = 1.0
FRAME_MARK_MAX_MM = 6.0
# 테두리 바깥이 빈 여백인지 확인: 테두리 바깥의 '여백이 아닌 것'(테두리가 아무리 진해도 여백 기준 그대로 가장 민감하게 본다) 중
# 테두리에서 이 거리(mm) 넘게 떨어지고 한 덩어리가 1mm² 이상인 것(글자·그림)이 모두 2mm² 넘으면 그 변은 자르지 않는다
# (테두리 가장자리의 번짐과 토너 점은 작고 테두리 가까이에 있다)
OUTSIDE_FRAME_GAP_MM = 1.0
OUTSIDE_TEXT_MIN_PIECE_MM2 = 1.0
OUTSIDE_TEXT_MIN_AREA_MM2 = 2.0
# 테두리 바로 바깥 이 거리(mm) 안에 통째로 들어 있는 덩어리 중, 테두리와 한 덩어리이거나(테두리가 바깥으로 불거진 곳)
# 테두리와 나란한 줄(길이 5mm 이상, 길이가 두께의 4배 이상 — 테두리의 겹선)은 글자로 세지 않는다
# (신규 세트 01번 왼쪽 위: 띠 1mm 바깥에 길이 9.7mm·두께 1mm 줄이 한 가닥 더 있다. 사용자 정답도 이 줄을 잘라 냈다.
#  글자의 세로획은 4mm를 넘지 않는다)
FRAME_NEAR_OUTSIDE_MM = 3.0
FRAME_DOUBLE_EDGE_MIN_LENGTH_MM = 5.0
FRAME_DOUBLE_EDGE_MIN_ASPECT = 4.0
# 테두리 바깥의 글자는 OCR로도 확인한다 (작은 쪽 번호, 테두리에 붙은 바닥글은 덩어리만으로는 번짐과 가를 수 없다).
# 읽힌 글자가 한 글자 이상이고 확신도가 이 값 이상이면 글자다 (쪽 번호 '1' 같은 한 글자도 놓치지 않는다)
READABLE_TEXT_MIN_SCORE = 0.8
# 세 글자 이상 읽혔으면 이보다 낮은 확신도도 글자로 본다 (토너 줄이 글자처럼 읽힌 것: 두 글자 이하, 확신도 0.38~0.79)
READABLE_TEXT_MIN_SCORE_LONG = 0.6
READABLE_TEXT_LONG_LENGTH = 3

# ---- 옅은 종이 끝 (색 계단) ----
# 종이와 바탕 색이 거의 같으면(ΔE 2~4) 종이 끝은 픽셀 하나로는 잡음에 묻혀 '여백이 아닌 것'(ΔE 12)으로 잡히지 않는다. 변을 따라
# 여러 픽셀의 색을 모으면 잡음은 줄고 계단은 남는다 (2026-11-13 합성 미농지 33번: 위 ΔE 3.0·오른쪽 2.4의 계단이 잡음의 11~24배.
# 사용자가 "바탕이 남은 채 완료로 나가는 것을 다룰 방법"을 물어 넣음). 변을 이 길이(mm)의 구간으로 나눠 구간마다 깊이별 색을 잰다
# (구간마다 따로 재므로 종이 끝이 이미지 변과 나란하지 않아도 되고, 종이 끝이 구간들에 걸쳐 곧게 이어지는지도 볼 수 있다)
FAINT_EDGE_SEGMENT_MM = 15.0
FAINT_EDGE_MIN_SEGMENTS = 6
# 깊이별 색은 잉크(여백과 ΔE 12 넘게 다른 것)와 그 둘레 이만큼(mm)을 뺀 픽셀의 중앙값이다. 잉크를 빼지 않으면 글줄 덩어리가
# 시작되는 곳이 '조금 어두워지는 계단'(ΔE 1~2)으로 잡혀 본문 바깥의 빈 종이를 깎는다. 남은 픽셀이 이 비율에 못 미치는 깊이는 재지 않는다
FAINT_EDGE_INK_GROW_MM = 0.7
FAINT_EDGE_MIN_CLEAN_RATIO = 0.3
# 계단 = 그 깊이의 안쪽·바깥쪽 띠(이 폭 mm, 경계에서 이 거리 mm 띄움)의 색 차이. 이 값(ΔE)과 그 구간 계단 크기 중앙값의 이 배수 중
# 큰 쪽을 넘어야 한다
FAINT_EDGE_BAND_MM = 1.0
FAINT_EDGE_BAND_GAP_MM = 0.3
FAINT_EDGE_MIN_STEP = 1.5
FAINT_EDGE_NOISE_FACTOR = 5.0
# 계단은 색이 바뀐 채로 이어져야 한다 (종이와 바탕): 경계에서 1mm 띄운 안쪽·바깥쪽 이 폭(mm)의 색(깊이별 색의 중앙값) 차이가 계단 크기의
# 이 비율 이상이고 방향이 같아야 한다. 접힌 자국·괘선·옅은 그림자 선처럼 잠깐 어두워졌다 돌아오는 것은 종이 안에도 있으므로 쓰지 않는다.
# 평균이 아니라 중앙값으로 재야 옅은 두 줄 테두리(인쇄된 장식 테두리)의 둘째 줄이 '바뀐 채로 이어지는 색'처럼 보이지 않는다
# (2026-11-13 실제 1차 01번 결과: 종이 끝 6.6mm 안쪽의 옅은 두 줄 테두리가 네 변 모두 계단으로 잡혔다)
# 바깥쪽은 이미지 끝부터 계단까지 전체의 색으로도 한 번 더 본다: 바탕은 이미지 끝에서 종이 끝까지 이어져 있어야 한다
# (폭 4mm의 두 줄 테두리는 바로 바깥 5mm의 절반을 넘게 차지해 '바뀐 색'처럼 보이지만, 그 바깥은 다시 종이 색이다)
# 안쪽도 같은 까닭으로 이 배수만큼 더 깊은 띠로 한 번 더 본다: 종이는 계단 안쪽으로 계속 이어져 있어야 한다 (옅은 색 띠가 시작되는 곳이 아니다)
FAINT_EDGE_LEVEL_MM = 5.0
FAINT_EDGE_LEVEL_RATIO = 0.5
FAINT_EDGE_DEEP_LEVEL_FACTOR = 2.0
# 계단이 곧은 직선 위에 놓인 구간이 이 비율 이상이어야 종이 끝이다 (진한 테두리의 0.5보다 엄격하게)
FAINT_EDGE_MIN_SPAN_RATIO = 0.7
# 찾는 범위: 이미지 크기의 이 비율과 이 길이(mm) 중 작은 쪽 (진한 테두리의 20mm보다 깊이 본다: 종이가 스캐너 판보다 작으면 바탕이 넓게 남는다)
FAINT_EDGE_ZONE_RATIO = 0.2
FAINT_EDGE_ZONE_MAX_MM = 60.0
# 계단이 이미지 끝에서 이보다(mm) 얕으면 바깥쪽 색이 이어지는지 잴 자리가 없어 쓰지 않는다 (1mm 띄우고 FAINT_EDGE_LEVEL_MM의 절반)
FAINT_EDGE_MIN_DEPTH_MM = 3.5

# ---- 보통 문서의 검산 ----
# 종이 끝을 찾은 보통 문서에서도 변마다 바깥 여백이 끝나는 곳을 따로 재어, 찾은 종이의 끝(종이 마스크)과 이만큼(mm) 넘게 다르면 검수로 보낸다.
# 서로 다른 방법 둘이 같은 자리를 가리키면 믿을 만하고, 다르면 둘 중 하나가 틀렸거나 그림자·겹친 종이 같은 것이 있다.
# (2026-11-12 실제 49장: 두 방법이 모두 나온 77변 중 67변이 1mm 안에서 같았고, 2mm 넘게 다른 변은 5개였다)
OUTLINE_CHECK_MAX_DIFFERENCE_MM = 2.0
# 종이와 덮개 색 차이가 이보다(ΔE) 작은 문서는 검산하지 않는다: 여백 재기는 여백과 ΔE 12 넘게 다른 것만 보므로 그런 종이 끝은 보지 못하고,
# 종이 안쪽의 표 테두리·괘선을 '여백이 끝나는 곳'으로 잡아 엉뚱한 차이를 낸다
OUTLINE_CHECK_MIN_CONTRAST = 15.0
# 여백이 끝나는 곳의 진하기(여백과 다른 정도)가 종이·덮개 색 차이의 이 비율보다 옅으면 견주지 않는다: 그 여백을 끝낸 것은 종이가 아니라
# 옅은 그림자나 스캐너의 옅은 띠다 (2026-11-12 합성 회귀: 바르게 자른 문서가 종이 밖 2~3mm의 옅은 그림자, 20mm 넘게 떨어진 옅은 띠 때문에
# 검수로 갔다. 그 진하기는 색 차이의 0.16~0.43배였다)
OUTLINE_CHECK_MIN_EDGE_RATIO = 0.5
# 견줄 때 변의 양 끝에서 이만큼(mm)은 빼고 본다 (모서리는 둥글거나 접혀 있을 수 있다)
OUTLINE_CHECK_CORNER_SKIP_MM = 5.0
# 변 길이 가운데 견줄 수 있는 위치(종이가 있고 양 끝을 뺀 곳)가 이 비율보다 적으면 견주지 않는다
OUTLINE_CHECK_MIN_SPAN_RATIO = 0.3

# ---- 글줄 기울기 ----
# 종이·덮개 중 밝은 쪽보다 이만큼 어둡고(잉크 기준 35보다 엄격), 1mm 닫기로 메운 뒤 3mm 열기에 남으며, 메운 영역의 70% 이상이 원래
# 짙은 덩어리는 복사 얼룩·굵은 띠·사진이다 → 글줄 기울기를 잴 때 뺀다 (글줄은 높이 2.5~4mm에 글자 사이 틈이 있어 남지 않는다)
SOLID_BLOCK_MIN_DARKNESS_L = 60.0
SOLID_BLOCK_MIN_THICKNESS_MM = 3.0
SOLID_BLOCK_FILL_MM = 1.0
SOLID_BLOCK_MIN_DENSITY = 0.7
# 글줄 기울기를 재는 범위(°)와, 가장 또렷한 각도의 점수가 다른 각도 중앙값의 몇 배여야 믿는지
TEXT_ANGLE_MAX_DEG = 5.0
TEXT_ANGLE_MIN_PEAK_RATIO = 1.5


@dataclass
class MarginFrame:
    """찾은 테두리(바깥 여백이 끝나는 곳). 변마다 테두리가 시작되는 곳을 직선으로 나타낸다."""

    lines: dict  # {변: (기준 깊이 px, 기울기)} — 변 방향 위치 t에서 테두리가 시작되는 깊이 = 기준 깊이 + 기울기 × t (이미지 끝에서 잰 것)
    skipped: dict  # {변: 테두리가 있지만 자르지 않는 이유}
    outside_mask: np.ndarray  # 테두리 직선 바깥 (글자가 없음을 확인한 여백)
    mark_mask: np.ndarray  # 테두리 자국 (선·띠 자체. 글줄 기울기를 잴 때 뺀다)
    depths_mm: dict  # {변: 이미지 끝에서 테두리까지의 평균 깊이(mm)}
    faint_sides: list  # 테두리가 옅은 변 (자르되 검수필요)
    lone_sides: list  # 테두리가 다른 변의 테두리와 모서리에서 이어지지 않는 변 (자르되 검수필요)
    edge_differences: dict = field(default_factory=dict)  # {변: 테두리가 여백과 다른 정도(ΔE)}


@dataclass
class FrameSideCandidate:
    """한 변의 테두리 후보: 그 변이 위가 되게 돌린 좌표(행 = 변에서의 깊이, 열 = 변 방향 위치)에서 잰 것."""

    offset: float  # 테두리 직선의 기준 깊이 (위치 0에서의 깊이, px)
    slope: float  # 테두리 직선의 기울기 (위치 1px마다 깊이 변화)
    on_line: np.ndarray  # 위치마다 '처음 만나는 줄'이 직선 위에 놓였는지
    span_ratio: float  # 직선 위에 놓인 위치의 비율 (변 길이에 대해)
    mark_thickness_px: float  # 직선 위 위치들에서 잰 줄 두께의 중앙값
    difference: float  # 테두리가 여백과 다른 정도 (ΔE, 직선 위 위치들의 중앙값)
    not_margin: np.ndarray  # 여백이 아닌 것 (참·거짓. 여백 기준으로 가장 민감하게 본 것)
    long_pieces: np.ndarray  # 그중 변 방향으로 길게 이어진 덩어리 (참·거짓)
    frame_pieces: np.ndarray  # 그중 테두리 직선 위의 줄이 속한 덩어리 (참·거짓)
    is_color_step: bool = False  # 옅은 종이 끝(색 계단)으로 찾은 후보인지 (자르되 검수필요로 보낸다)

    def depth_at(self, position: float) -> float:
        """변 방향 위치에서 테두리가 시작되는 깊이 (px)."""
        return self.offset + self.slope * position


def ink_and_dark_masks(detection: PaperDetection, work_bgr: np.ndarray) -> tuple:
    """잉크 마스크(종이·덮개 중 밝은 쪽보다 L 35 넘게 어두움)와 짙은 잉크 마스크(L 60 넘게 어두움)를 만든다."""
    lab = detection.corrected_lab(work_bgr)
    reference_l = max(float(detection.paper_lab[0]), float(detection.background.mean_lab[0]))
    ink = (lab[..., 0] < reference_l - INK_MIN_DARKNESS_L).astype(np.uint8) * 255
    dark = (lab[..., 0] < reference_l - SOLID_BLOCK_MIN_DARKNESS_L).astype(np.uint8) * 255
    return ink, dark


def solid_dark_blocks(dark: np.ndarray, px_per_mm: float) -> np.ndarray:
    """짙은 픽셀 중 굵고(3mm 열기에 남고) 빽빽한(원래 짙은 픽셀 70% 이상) 덩어리만 남긴다 — 복사 얼룩·굵은 띠·사진 같은 것.

    흰 점이 섞인 토너 얼룩을 1mm 닫기로 먼저 메운다. 글줄은 메워도 글자 사이 틈 때문에 빽빽하지 않아 빠진다.
    """
    fill = max(3, int(round(SOLID_BLOCK_FILL_MM * px_per_mm)) | 1)
    thickness = max(3, int(round(SOLID_BLOCK_MIN_THICKNESS_MM * px_per_mm)) | 1)
    filled = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((fill, fill), np.uint8))
    thick = cv2.morphologyEx(filled, cv2.MORPH_OPEN, np.ones((thickness, thickness), np.uint8))
    count, labels, _, _ = cv2.connectedComponentsWithStats(thick)
    solid = np.zeros_like(thick)
    for index in range(1, count):
        region = labels == index
        # CASE: 메운 영역 안에 원래 짙은 픽셀이 충분히 빽빽함 → 얼룩·띠·사진
        if dark[region].mean() / 255.0 >= SOLID_BLOCK_MIN_DENSITY:
            solid[region] = 255
    return solid


def oriented_to_side(mask: np.ndarray, side: str) -> np.ndarray:
    """마스크를 돌려 그 변이 0번 행(위)이 되게 한다. 결과 모양: (변에서의 깊이, 변 방향 위치). 복사하지 않고 같은 메모리를 본다."""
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


def oriented_lab_to_side(lab: np.ndarray, side: str) -> np.ndarray:
    """색 이미지(높이, 너비, 3)를 돌려 그 변이 0번 행(위)이 되게 한다 (oriented_to_side의 색 이미지판). 복사하지 않는다."""
    # CASE 1: 위 변 → 그대로
    if side == "top":
        return lab
    # CASE 2: 아래 변 → 위아래 뒤집기
    if side == "bottom":
        return lab[::-1]
    # CASE 3: 왼쪽 변 → 행과 열 바꾸기
    if side == "left":
        return lab.transpose(1, 0, 2)
    # CASE 4: 오른쪽 변 → 행과 열을 바꾼 뒤 뒤집기
    return lab.transpose(1, 0, 2)[::-1]


def first_run_profile(side_mask: np.ndarray, zone_px: int) -> tuple:
    """변 방향 위치마다 변에서 처음 만나는 줄의 시작 깊이와 끝 깊이(px)를 잰다. zone_px 안에 없으면 -1.

    side_mask는 그 변이 위가 되게 돌린 참·거짓 마스크다 (행 = 변에서의 깊이). 돌려주는 값: (위치별 시작 깊이, 위치별 끝 깊이).
    """
    zone = side_mask[:zone_px]
    has_run = zone.any(axis=0)
    starts = np.where(has_run, zone.argmax(axis=0), -1).astype(np.int32)
    ends = np.full(side_mask.shape[1], -1, dtype=np.int32)
    for position in np.where(has_run)[0]:
        column = side_mask[starts[position]:, position]
        after = np.where(~column)[0]
        ends[position] = starts[position] + (int(after[0]) if after.size else len(column))
    return starts, ends


def fit_frame_line(starts: np.ndarray, px_per_mm: float) -> tuple | None:
    """위치별 시작 깊이에 직선(깊이 = 기준 + 기울기 × 위치)을 맞춘다. 직선 위에 놓인 위치가 가장 많은 직선을 고른다.

    글자·얼룩이 먼저 걸린 위치(직선에서 벗어난 위치)가 섞여 있어도 되게, 기울기를 조금씩 바꿔 가며 직선 둘레 허용 폭 안의 위치 수를 센다.
    돌려주는 값: (기준 깊이, 기울기, 직선 위에 놓인 위치의 참·거짓 배열). 줄이 있는 위치가 없으면 None.
    """
    positions = np.where(starts >= 0)[0]
    # CASE: 줄이 있는 위치가 없음
    if positions.size == 0:
        return None
    depths = starts[positions].astype(np.float64)
    tolerance = FRAME_LINE_TOLERANCE_MM * px_per_mm
    max_slope = float(np.tan(np.radians(FRAME_MAX_TILT_DEG)))
    best_count, best_offset, best_slope = 0, 0.0, 0.0
    for slope in np.linspace(-max_slope, max_slope, 121):
        residuals = np.sort(depths - slope * positions)
        # 허용 폭(±tolerance) 창에 가장 많이 들어오는 자리를 찾는다
        window_end = np.searchsorted(residuals, residuals + 2 * tolerance, side="right")
        counts = window_end - np.arange(residuals.size)
        index = int(counts.argmax())
        # CASE: 더 많은 위치가 놓임 (같으면 덜 기운 직선) → 이 직선으로 바꾼다
        if counts[index] > best_count or (counts[index] == best_count and abs(slope) < abs(best_slope)):
            best_count, best_offset, best_slope = int(counts[index]), float(residuals[index] + tolerance), float(slope)
    on_line = np.abs(depths - (best_offset + best_slope * positions)) <= tolerance
    # 직선 위의 위치들로 한 번 더 맞춘다 (기울기 눈금 사이 값)
    if on_line.sum() >= 2:
        best_slope, best_offset = (float(value) for value in np.polyfit(positions[on_line], depths[on_line], 1))
        on_line = np.abs(depths - (best_offset + best_slope * positions)) <= tolerance
    inliers = np.zeros(starts.shape, dtype=bool)
    inliers[positions[on_line]] = True
    return best_offset, best_slope, inliers


def side_margin_lab(lab: np.ndarray, side: str, px_per_mm: float) -> np.ndarray:
    """그 변의 이미지 끝 띠(MARGIN_SAMPLE_MM 폭)의 색 (Lab 중앙값) = 그 변의 바깥 여백 색."""
    sample = max(3, int(round(MARGIN_SAMPLE_MM * px_per_mm)))
    # CASE 1: 위 변
    if side == "top":
        strip = lab[:sample]
    # CASE 2: 아래 변
    elif side == "bottom":
        strip = lab[-sample:]
    # CASE 3: 왼쪽 변
    elif side == "left":
        strip = lab[:, :sample]
    # CASE 4: 오른쪽 변
    else:
        strip = lab[:, -sample:]
    return np.median(strip.reshape(-1, 3), axis=0)


def margin_difference(lab: np.ndarray, side: str, px_per_mm: float) -> tuple | None:
    """그 변의 바깥 여백(이미지 끝에 닿아 있는 고른 바탕)의 색을 재고, 픽셀마다 여백과 얼마나 다른지(ΔE)를 잰다.

    여백은 흰색이 아니어도 된다 (회색·검정·색 바탕). 돌려주는 값: (그 변이 위가 되게 돌린 '다름' 지도, '여백이 아닌 것'으로 보는 기준 ΔE).
    이미지 끝이 고른 바탕이 아니면(내용이 이미지 끝에 닿아 있거나 얼룩덜룩함) None.
    """
    sample = max(3, int(round(MARGIN_SAMPLE_MM * px_per_mm)))
    margin_lab = side_margin_lab(lab, side, px_per_mm)
    side_difference = oriented_to_side(np.linalg.norm(lab - margin_lab, axis=2), side)
    strip_difference = side_difference[:sample]
    noise = 1.4826 * float(np.median(strip_difference))
    threshold = max(MARGIN_MIN_DIFFERENCE, MARGIN_NOISE_FACTOR * noise)
    uniform_ratio = float((np.median(strip_difference, axis=0) <= threshold).mean())
    # CASE: 잡음이 너무 크거나 이미지 끝 띠가 한 가지 색이 아님 → 이 변에는 고른 여백이 없다
    if threshold > MARGIN_MAX_DIFFERENCE or uniform_ratio < MARGIN_MIN_UNIFORM_RATIO:
        return None
    return side_difference, threshold


def frame_line_at_level(side_difference: np.ndarray, level: float, px_per_mm: float) -> tuple | None:
    """'다름'이 level을 넘는 것 중 변 방향으로 길게 이어진 덩어리가 변에서 처음 나타나는 깊이에 직선을 맞춘다.

    돌려주는 값: (기준 깊이, 기울기, 직선 위 위치, 위치별 시작 깊이, 위치별 끝 깊이). 없으면 None.
    """
    across, _ = side_difference.shape
    zone_px = int(min(FRAME_ZONE_RATIO * across, FRAME_ZONE_MAX_MM * px_per_mm))
    not_margin = side_difference > level
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(not_margin.astype(np.uint8)), connectivity=8)
    # 변 방향(열 방향)으로 길게 이어진 덩어리만 테두리 후보다 (선·띠·다른 색 바탕). 글자는 한 자씩 떨어져 있어 빠지고 토너 점도 빠진다
    is_long = stats[:, cv2.CC_STAT_WIDTH] >= FRAME_MIN_PIECE_LENGTH_MM * px_per_mm
    is_long[0] = False  # 0번은 바탕
    long_pieces = is_long[labels]
    starts, ends = first_run_profile(long_pieces, zone_px)
    fitted = fit_frame_line(starts, px_per_mm)
    # CASE: 변을 따라 이어진 줄이 없음
    if fitted is None or not fitted[2].any():
        return None
    offset, slope, on_line = fitted
    return offset, slope, on_line, starts, ends


def frame_side_candidate(side_difference: np.ndarray, threshold: float, px_per_mm: float) -> FrameSideCandidate | None:
    """한 변의 테두리 후보를 찾는다: 여백이 아닌 것이 변을 따라 길게 이어지며 처음 나타나는 곳이 곧은 줄을 이루는지.

    side_difference는 그 변이 위가 되게 돌린 '여백과 다른 정도'(ΔE), threshold는 여백이 아니라고 보는 기준. 테두리가 없으면 None.
    """
    found = frame_line_at_level(side_difference, threshold, px_per_mm)
    # CASE: 변을 따라 이어진 줄이 없음
    if found is None:
        return None

    def difference_at_start(found_line: tuple) -> float:
        """직선 위 위치들에서 줄이 시작되는 곳(1mm 안)의 '다름' 가운데 가장 큰 값의 중앙값 = 테두리의 진하기."""
        _, _, on_line, starts, _ = found_line
        positions = np.where(on_line)[0]
        window = max(2, int(round(px_per_mm)))
        rows = np.clip(starts[positions][None, :] + np.arange(window)[:, None], 0, side_difference.shape[0] - 1)
        return float(np.median(side_difference[rows, positions[None, :]].max(axis=0)))

    difference = difference_at_start(found)
    # CASE: 테두리 진하기의 절반이 기준보다 높음 → 그 기준으로 다시 본다 (글자 사이의 번짐으로 이어 붙은 글줄은 여기서 다시 떨어진다)
    if FRAME_SELF_LEVEL_RATIO * difference > threshold:
        found = frame_line_at_level(side_difference, FRAME_SELF_LEVEL_RATIO * difference, px_per_mm)
        # CASE: 자기 진하기 기준에서는 길게 이어진 줄이 아님 → 테두리가 아니다
        if found is None:
            return None
        difference = difference_at_start(found)
    offset, slope, on_line, starts, ends = found
    positions = np.where(on_line)[0]
    # 테두리가 또렷하게 시작하는지: 테두리에서 1mm 바깥이 아직 여백이어야 한다
    sharp_distance = max(1, int(round(FRAME_SHARP_DISTANCE_MM * px_per_mm)))
    has_margin = starts[positions] >= sharp_distance
    # CASE: 테두리가 이미지 끝에 붙어 있음 (잘라 낼 여백이 없음)
    if has_margin.sum() < 0.5 * positions.size or offset + slope * positions.mean() < FRAME_MIN_DEPTH_MM * px_per_mm:
        return None
    before_frame = side_difference[starts[positions][has_margin] - sharp_distance, positions[has_margin]]
    # CASE: 테두리 바깥이 이미 여백과 다름 (서서히 변하는 그늘) → 경계로 쓰지 않는다
    if float(np.median(before_frame)) > FRAME_SHARP_RATIO * threshold:
        return None
    # 바깥이 빈 여백인지 확인할 때와 테두리 자국을 가릴 때는 여백 기준 그대로(가장 민감하게) 본 덩어리를 쓴다
    not_margin = side_difference > threshold
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(not_margin.astype(np.uint8)), connectivity=8)
    is_long = stats[:, cv2.CC_STAT_WIDTH] >= FRAME_MIN_PIECE_LENGTH_MM * px_per_mm
    is_frame = np.zeros(len(stats), dtype=bool)
    is_frame[np.unique(labels[starts[positions], positions])] = True
    is_long[0] = is_frame[0] = False  # 0번은 바탕
    return FrameSideCandidate(
        offset=offset, slope=slope, on_line=on_line, span_ratio=float(on_line.mean()),
        mark_thickness_px=float(np.median((ends - starts)[on_line])), difference=difference,
        not_margin=not_margin, long_pieces=is_long[labels], frame_pieces=is_frame[labels],
    )


def segment_color_profile(segment_lab: np.ndarray, segment_ink: np.ndarray) -> np.ndarray:
    """한 구간에서 깊이마다 잉크가 아닌 픽셀의 색(Lab 중앙값)을 잰다. 모양 (깊이 수, 3). 잉크가 아닌 픽셀이 적은 깊이는 NaN."""
    clean = np.where(segment_ink[..., None], np.nan, segment_lab.astype(np.float64))
    enough = (~segment_ink).mean(axis=1) >= FAINT_EDGE_MIN_CLEAN_RATIO
    profile = np.full((segment_lab.shape[0], 3), np.nan)
    # CASE: 잴 수 있는 깊이가 있음 → 그 깊이들만 중앙값을 낸다
    if enough.any():
        profile[enough] = np.nanmedian(clean[enough], axis=1)
    return profile


def band_color(profile: np.ndarray, start: int, end: int, use_median: bool = False) -> np.ndarray:
    """깊이 start 이상 end 미만 띠의 색 (Lab 평균, use_median이면 중앙값). 잴 수 있는 깊이가 띠의 절반에 못 미치면 NaN."""
    band = profile[max(0, start):max(0, end)]
    measured = np.isfinite(band[:, 0])
    # CASE: 띠가 비었거나 잰 깊이가 절반에 못 미침
    if len(band) == 0 or measured.sum() < 0.5 * (end - start):
        return np.full(3, np.nan)
    return np.median(band[measured], axis=0) if use_median else band[measured].mean(axis=0)


def color_steps_in_segment(profile: np.ndarray, px_per_mm: float) -> list:
    """한 구간의 깊이별 색에서 색 계단(색이 바뀐 채로 이어지는 곳)을 찾는다. 돌려주는 값: [(깊이 px, 색이 바뀐 방향·크기(Lab 벡터)), …]"""
    band = max(2, int(round(FAINT_EDGE_BAND_MM * px_per_mm)))
    gap = max(1, int(round(FAINT_EDGE_BAND_GAP_MM * px_per_mm)))
    far = max(1, int(round(px_per_mm)))
    level = max(band, int(round(FAINT_EDGE_LEVEL_MM * px_per_mm)))
    first = max(gap + band, int(round(FAINT_EDGE_MIN_DEPTH_MM * px_per_mm)))
    depths = np.arange(first, len(profile) - gap - band)
    changes = np.array([band_color(profile, depth + gap, depth + gap + band) - band_color(profile, depth - gap - band, depth - gap)
                        for depth in depths]).reshape(-1, 3)
    sizes = np.linalg.norm(changes, axis=1)
    measured = np.isfinite(sizes)
    # CASE: 이 구간에서는 잴 수 있는 깊이가 거의 없음 (잉크로 덮인 구간)
    if measured.sum() < 10:
        return []
    threshold = max(FAINT_EDGE_MIN_STEP, FAINT_EDGE_NOISE_FACTOR * float(np.median(sizes[measured])))
    sizes = np.where(measured, sizes, 0.0)
    steps = []
    for index in np.argsort(sizes)[::-1]:
        # CASE: 남은 것은 모두 기준보다 작음
        if sizes[index] < threshold:
            break
        depth = int(depths[index])
        # CASE: 이미 고른 계단에서 띠 폭 안 (같은 계단의 어깨) → 건너뜀
        if any(abs(depth - chosen) <= band + gap for chosen, _ in steps):
            continue
        # 견줄 색: 바로 안쪽·바로 바깥 띠, 이미지 끝부터 계단까지 전체(바탕이 이어지는지), 더 깊은 안쪽 띠(종이가 이어지는지)
        inside = band_color(profile, depth + far, depth + far + level, use_median=True)
        deep_inside = band_color(profile, depth + far, depth + far + int(round(FAINT_EDGE_DEEP_LEVEL_FACTOR * level)), use_median=True)
        outside = band_color(profile, depth - far - level, depth - far, use_median=True)
        whole_outside = band_color(profile, 0, depth - far, use_median=True)

        def stays_changed(inner_color: np.ndarray, outer_color: np.ndarray) -> bool:
            """안쪽 색이 바깥쪽 색과 계단만큼(크기의 절반 이상, 같은 방향으로) 다른지."""
            level_change = inner_color - outer_color
            return bool(np.isfinite(level_change[0]) and np.linalg.norm(level_change) >= FAINT_EDGE_LEVEL_RATIO * sizes[index]
                        and float(level_change @ changes[index]) > 0.5 * np.linalg.norm(level_change) * sizes[index])

        # CASE: 색이 바뀐 채로 이어지지 않음 (잠깐 어두워졌다 돌아오는 선·자국·두 줄 테두리·옅은 색 띠) → 계단이 아니다
        if not (stays_changed(inside, outside) and stays_changed(inside, whole_outside) and stays_changed(deep_inside, whole_outside)):
            continue
        steps.append((depth, changes[index]))
    return steps


def faint_edge_candidate(side_lab: np.ndarray, side_difference: np.ndarray, threshold: float, px_per_mm: float) -> FrameSideCandidate | None:
    """한 변에서 옅은 종이 끝을 찾는다: 색이 조금 바뀐 채로 이어지는 계단이 변을 따라 곧게 놓였는지.

    side_lab은 그 변이 위가 되게 돌린 Lab 이미지 (행 = 변에서의 깊이, 열 = 변 방향 위치), side_difference·threshold는 margin_difference의 값.
    변을 구간으로 나눠 구간마다 색 계단을 찾고, 여러 구간의 계단이 한 직선 위에 놓이면 그 직선이 종이 끝이다. 없으면 None.
    """
    across, along = side_difference.shape
    zone_px = int(min(FAINT_EDGE_ZONE_RATIO * across, FAINT_EDGE_ZONE_MAX_MM * px_per_mm))
    segment_count = int(round(along / (FAINT_EDGE_SEGMENT_MM * px_per_mm)))
    # CASE: 변이 짧아 구간을 충분히 나눌 수 없음
    if segment_count < FAINT_EDGE_MIN_SEGMENTS:
        return None
    not_margin = side_difference > threshold
    grow = max(1, int(round(FAINT_EDGE_INK_GROW_MM * px_per_mm)))
    ink = cv2.dilate(np.ascontiguousarray(not_margin[:zone_px].astype(np.uint8)), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)) > 0
    bounds = np.linspace(0, along, segment_count + 1).astype(int)
    centers = (bounds[:-1] + bounds[1:]) / 2.0
    points = []  # (구간 번호, 깊이, 색이 바뀐 방향)
    for index in range(segment_count):
        profile = segment_color_profile(side_lab[:zone_px, bounds[index]:bounds[index + 1]], ink[:, bounds[index]:bounds[index + 1]])
        points += [(index, depth, change) for depth, change in color_steps_in_segment(profile, px_per_mm)]
    # CASE: 계단이 있는 구간이 모자람
    if len({index for index, _, _ in points}) < FAINT_EDGE_MIN_SPAN_RATIO * segment_count:
        return None
    segment_of = np.array([index for index, _, _ in points])
    depths = np.array([depth for _, depth, _ in points], dtype=np.float64)
    changes = np.array([change for _, _, change in points])
    positions = centers[segment_of]
    tolerance = FRAME_LINE_TOLERANCE_MM * px_per_mm
    max_slope = float(np.tan(np.radians(FRAME_MAX_TILT_DEG)))
    best_count, best_tilt, best_depth, on_line = 0, 0.0, 0.0, np.zeros(len(points), dtype=bool)
    for slope in np.linspace(-max_slope, max_slope, 121):
        residuals = depths - slope * positions
        for anchor in residuals:
            near = np.abs(residuals - anchor) <= tolerance
            count = len(set(segment_of[near]))
            middle_depth = float(anchor + slope * along / 2.0)
            # CASE: 더 많은 구간이 놓임 (같으면 덜 기운 직선, 그것도 같으면 더 얕은 직선: 종이 끝은 바깥에서 처음 만나는 계단이다)
            if (count, -abs(slope), -middle_depth) > (best_count, -best_tilt, -best_depth):
                best_count, best_tilt, best_depth, on_line = count, abs(float(slope)), middle_depth, near
    # 색이 바뀐 방향이 다른 계단(우연히 직선 가까이에 놓인 다른 것)은 뺀다
    typical = np.median(changes[on_line], axis=0)
    same_direction = (changes @ typical) > 0.5 * np.linalg.norm(changes, axis=1) * np.linalg.norm(typical)
    on_line = on_line & same_direction
    supporting = sorted(set(segment_of[on_line]))
    # CASE: 직선 위에 놓인 구간이 모자람 → 종이 끝이 아니다
    if len(supporting) < FAINT_EDGE_MIN_SPAN_RATIO * segment_count:
        return None
    slope, offset = (float(value) for value in np.polyfit(positions[on_line], depths[on_line], 1))
    covered = np.zeros(along, dtype=bool)
    for index in supporting:
        covered[bounds[index]:bounds[index + 1]] = True
    empty = np.zeros(side_difference.shape, dtype=bool)
    return FrameSideCandidate(
        offset=offset, slope=slope, on_line=covered, span_ratio=len(supporting) / segment_count,
        mark_thickness_px=float("inf"), difference=float(np.median(np.linalg.norm(changes[on_line], axis=1))),
        not_margin=not_margin, long_pieces=empty, frame_pieces=empty, is_color_step=True,
    )


# 변마다 그 변의 처음 쪽·끝 쪽에서 만나는 이웃 변 (위·아래 변은 위치가 x, 왼쪽·오른쪽 변은 위치가 y)
SIDE_NEIGHBORS = {"top": ("left", "right"), "bottom": ("left", "right"), "left": ("top", "bottom"), "right": ("top", "bottom")}


def meets_neighbor_at_corner(side: str, candidates: dict, accepted: set, shape: tuple, px_per_mm: float) -> bool:
    """이 변의 테두리 후보가 이미 테두리로 받아들인 이웃 변의 테두리와 모서리에서 만나는지 (테두리가 모서리를 돌아 이어짐)."""
    height, width = shape
    candidate = candidates[side]
    along = len(candidate.on_line)
    neighbor_along = height if side in ("top", "bottom") else width
    reach = int(round(FRAME_CORNER_REACH_MM * px_per_mm))
    for at_end, neighbor in enumerate(SIDE_NEIGHBORS[side]):
        # CASE: 이웃 변에 받아들인 테두리가 없음
        if neighbor not in accepted:
            continue
        # 이 변의 테두리가 그쪽 끝에서 놓인 깊이 → 이웃 변에서의 위치 (아래·오른쪽 변은 깊이를 반대쪽 끝에서 잰다)
        own_depth = candidate.depth_at(along - 1 if at_end else 0)
        neighbor_position = neighbor_along - 1 - own_depth if side in ("bottom", "right") else own_depth
        neighbor_depth = candidates[neighbor].depth_at(neighbor_position)
        corner = int(round(along - 1 - neighbor_depth if at_end else neighbor_depth))
        # CASE: 모서리 둘레에 이 변의 테두리 줄이 있음 → 만난다
        if candidate.on_line[max(0, corner - reach):corner + reach + 1].any():
            return True
    return False


def things_outside_frame_mm2(candidate: FrameSideCandidate, px_per_mm: float) -> float:
    """테두리 바깥의 '여백이 아닌 것' 중 글자·그림으로 볼 만한 덩어리의 넓이 합(mm²). 0에 가까워야 바깥이 빈 여백이다.

    세지 않는 것: 테두리에서 1mm 안의 번짐, 1mm² 미만의 점(토너 얼룩), 그리고 테두리 바로 바깥 3mm 안에 통째로 들어 있으면서
    테두리와 한 덩어리이거나(테두리가 불거진 곳) 테두리와 나란한 줄(테두리의 겹선)인 것.
    """
    across, along = candidate.not_margin.shape
    line_depth = candidate.depth_at(np.arange(along))
    depth_grid = np.arange(across, dtype=np.float64)[:, None]
    outside = candidate.not_margin & (depth_grid < line_depth[None, :] - OUTSIDE_FRAME_GAP_MM * px_per_mm)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(outside.astype(np.uint8)), connectivity=8)
    total = 0.0
    for index in range(1, count):
        column, row, length_px, thickness_px, area_px = (int(value) for value in stats[index, :5])
        area_mm2 = area_px / px_per_mm ** 2
        # CASE 1: 너무 작은 점 → 세지 않음
        if area_mm2 < OUTSIDE_TEXT_MIN_PIECE_MM2:
            continue
        # 덩어리의 가장 바깥 끝에서 테두리까지의 거리 (덩어리가 걸친 위치들 가운데 가장 먼 곳)
        farthest_px = float(line_depth[column:column + length_px].max()) - row
        # CASE 2: 테두리 바로 바깥 3mm 안에 통째로 들어 있음 → 테두리가 불거진 곳이나 겹선이면 세지 않음
        if farthest_px <= FRAME_NEAR_OUTSIDE_MM * px_per_mm:
            piece = labels[row:row + thickness_px, column:column + length_px] == index
            joined_to_frame = bool(candidate.frame_pieces[row:row + thickness_px, column:column + length_px][piece].any())
            parallel_line = (length_px >= FRAME_DOUBLE_EDGE_MIN_LENGTH_MM * px_per_mm
                             and length_px >= FRAME_DOUBLE_EDGE_MIN_ASPECT * thickness_px)
            if joined_to_frame or parallel_line:
                continue
        # CASE 3: 글자·그림으로 볼 만한 덩어리
        total += area_mm2
    return total


def is_readable_text(text: str | None, score: float) -> bool:
    """OCR이 읽은 결과가 '글자'라고 믿을 만한지. 글자 수는 한글·한자·영문·숫자만 센다 (점·줄표·기호는 토너 얼룩에서도 나온다)."""
    letters = sum(character.isalnum() for character in (text or ""))
    # CASE 1: 또렷하게 읽힌 글자 (한 글자라도)
    if letters >= 1 and score >= READABLE_TEXT_MIN_SCORE:
        return True
    # CASE 2: 세 글자 이상 읽힘 → 조금 낮은 확신도도 글자로 본다
    return letters >= READABLE_TEXT_LONG_LENGTH and score >= READABLE_TEXT_MIN_SCORE_LONG


def find_margin_frame(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float, read_text_boxes=None,
                      find_faint_edges: bool = False) -> MarginFrame:
    """변마다 바깥 여백이 끝나는 곳(테두리)을 찾는다.

    여백 = 이미지 끝에 닿아 있는 고른 바탕 (색은 변마다 잰다). 테두리 = 여백과 뚜렷이 다른 것이 변을 따라 길게 이어지며 처음 나타나는 곳
    (검은 복사 테두리, 옅은 그림자 선, 색 선, 다른 색 바탕의 시작). 테두리가 시작되는 곳이 그 변의 종이 끝이다.
    테두리 바깥에 글자가 있으면 그 변은 자르지 않는다 (사용자 결정 2026-11-12).
    read_text_boxes(변, 깊이 px) → [(글자가 시작하는 깊이 px, 변 방향 위치 px), …] 를 주면 테두리 바깥·테두리 위의 글자를 OCR로도 확인한다.
    find_faint_edges: True면 테두리를 찾지 못한 변에서 옅은 종이 끝(색 계단, faint_edge_candidate)도 찾는다. 그렇게 찾은 변은
        자르되 faint_sides에 넣어 검수필요로 보낸다 (종이 끝이 보이지 않는 '이미지 전체' 문서에서만 쓴다. 사용자 결정 2026-11-13)
    """
    lab = detection.corrected_lab(work_bgr)
    height, width = lab.shape[:2]
    candidates = {}
    measures = {}
    for side in SIDES:
        measured = margin_difference(lab, side, px_per_mm)
        # CASE: 이 변에는 고른 여백이 없음 → 이미지 끝 그대로
        if measured is None:
            continue
        measures[side] = measured
        candidate = frame_side_candidate(measured[0], measured[1], px_per_mm)
        # CASE: 여백이 끝나는 곧은 줄이 있음 → 후보로 둔다
        if candidate is not None:
            candidates[side] = candidate
    # 곧은 줄이 변 길이의 절반 넘게 이어진 변이 테두리다. 그보다 짧아도 이웃 변의 테두리와 모서리에서 만나면 테두리다
    accepted = {side for side, candidate in candidates.items() if candidate.span_ratio >= FRAME_MIN_SPAN_RATIO}
    joined = {
        side for side, candidate in candidates.items()
        if side not in accepted and candidate.span_ratio >= FRAME_MIN_SPAN_RATIO_AT_CORNER
        and meets_neighbor_at_corner(side, candidates, accepted, (height, width), px_per_mm)
    }
    # CASE: 옅은 종이 끝도 찾음 → 테두리가 없는 변에서 색 계단을 찾아, 있으면 그 변의 테두리로 받아들인다
    if find_faint_edges:
        for side, (side_difference, threshold) in measures.items():
            # CASE: 이미 테두리를 찾은 변 → 그대로
            if side in accepted or side in joined:
                continue
            faint = faint_edge_candidate(oriented_lab_to_side(lab, side), side_difference, threshold, px_per_mm)
            # CASE: 이 변에 옅은 종이 끝이 있음 → 테두리로 받아들인다
            if faint is not None:
                candidates[side] = faint
                accepted.add(side)
    gap = OUTSIDE_FRAME_GAP_MM * px_per_mm
    lines, skipped, depths_mm, faint_sides, lone_sides = {}, {}, {}, [], []
    outside_mask = np.zeros((height, width), np.uint8)
    mark_mask = np.zeros((height, width), np.uint8)
    for side in SIDES:
        # CASE: 이 변에는 테두리가 없음 → 이미지 끝 그대로
        if side not in accepted and side not in joined:
            continue
        candidate = candidates[side]
        across, along = candidate.not_margin.shape
        line_depth = candidate.depth_at(np.arange(along))                   # 위치별 테두리 시작 깊이
        depth_grid = np.arange(across, dtype=np.float64)[:, None]           # 행 = 변에서의 깊이
        # CASE: 테두리 바깥에 글자·그림이 있음 (덩어리로 판정) → 자르지 않는다
        if things_outside_frame_mm2(candidate, px_per_mm) > OUTSIDE_TEXT_MIN_AREA_MM2:
            skipped[side] = "테두리 바깥에 글자가 있음"
            continue
        # 선·띠 테두리(두께가 한도 안)인지, 다른 색 바탕이 시작되는 계단(두께가 한도를 넘음)인지
        is_line_mark = candidate.mark_thickness_px <= FRAME_MARK_MAX_MM * px_per_mm
        # CASE: 글자를 읽는 함수를 받음 → 테두리 바깥이나 테두리 줄 위에서 시작하는 읽히는 글자가 있으면 자르지 않는다
        # (줄 위의 글자: 번져서 글자끼리 이어 붙은 글줄을 테두리로 잘못 본 것. 글줄 위의 빈 여백은 종이다)
        if read_text_boxes is not None:
            read_depth = candidate.mark_thickness_px if is_line_mark else 0.0
            boxes = read_text_boxes(side, int(np.ceil(line_depth.max() + read_depth)))
            if any(start < line_depth[int(np.clip(position, 0, along - 1))] - gap for start, position in boxes):
                skipped[side] = "테두리 바깥에 글자가 있음"
                continue
            if any(start < line_depth[int(np.clip(position, 0, along - 1))] + read_depth - gap for start, position in boxes):
                skipped[side] = "테두리로 본 줄이 글줄임"
                continue
        lines[side] = (float(candidate.offset), float(candidate.slope))
        depths_mm[side] = float(max(0.0, line_depth.mean()) / px_per_mm)
        # CASE: 테두리가 옅거나 옅은 종이 끝(색 계단)으로 찾았음 → 자르되 검수로 보낸다
        if candidate.difference < FRAME_STRONG_DIFFERENCE or candidate.is_color_step:
            faint_sides.append(side)
        # CASE: 다른 변의 테두리와 모서리에서 이어지지 않음 (한 변에만 따로 있는 줄) → 자르되 검수로 보낸다
        # (복사 테두리는 원본의 모서리를 따라 ㄱ·ㄷ·ㅁ 꼴로 이어진다. 따로 있는 줄은 글줄·괘선일 수도 있다)
        if not meets_neighbor_at_corner(side, candidates, (accepted | joined) - {side}, (height, width), px_per_mm):
            lone_sides.append(side)
        oriented_to_side(outside_mask, side)[depth_grid < line_depth[None, :]] = 255
        # CASE: 선·띠 테두리 → 테두리 직선에서 줄 두께 + 여유까지의 긴 덩어리가 자국이다 (계단이면 자국이 없다)
        if is_line_mark:
            mark_depth = candidate.mark_thickness_px + FRAME_MARK_EXTRA_MM * px_per_mm
            marks = candidate.long_pieces & (depth_grid >= line_depth[None, :] - gap) & (depth_grid <= line_depth[None, :] + mark_depth)
            oriented_to_side(mark_mask, side)[marks] = 255
    return MarginFrame(lines=lines, skipped=skipped, outside_mask=outside_mask, mark_mask=mark_mask, depths_mm=depths_mm,
                       faint_sides=faint_sides, lone_sides=lone_sides,
                       edge_differences={side: float(candidates[side].difference) for side in lines})


def frame_corner(horizontal: tuple, vertical: tuple) -> np.ndarray:
    """가로로 놓인 직선 y = p + q·x 와 세로로 놓인 직선 x = r + s·y 가 만나는 점."""
    p, q = horizontal
    r, s = vertical
    x = (r + s * p) / (1.0 - s * q)
    return np.array([x, p + q * x], dtype=np.float64)


def frame_quad(frame: MarginFrame, shape: tuple) -> np.ndarray:
    """테두리 직선들이 이루는 사각형의 네 꼭짓점 (왼쪽 위부터 시계 방향, 작업 좌표). 테두리가 없는 변은 이미지 끝이다."""
    height, width = shape[:2]
    # 변마다 이미지 좌표의 직선으로 바꾼다. 위·아래는 y = p + q·x, 왼쪽·오른쪽은 x = r + s·y
    top_offset, top_slope = frame.lines.get("top", (0.0, 0.0))
    bottom_offset, bottom_slope = frame.lines.get("bottom", (0.0, 0.0))
    left_offset, left_slope = frame.lines.get("left", (0.0, 0.0))
    right_offset, right_slope = frame.lines.get("right", (0.0, 0.0))
    top_line, bottom_line = (top_offset, top_slope), (height - 1 - bottom_offset, -bottom_slope)
    left_line, right_line = (left_offset, left_slope), (width - 1 - right_offset, -right_slope)
    return np.array([
        frame_corner(top_line, left_line), frame_corner(top_line, right_line),
        frame_corner(bottom_line, right_line), frame_corner(bottom_line, left_line),
    ])


# 변마다 그 변의 양 끝 꼭짓점 (frame_quad가 돌려주는 순서: 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래)
SIDE_CORNER_INDEXES = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}


def apply_margin_frame(detection: PaperDetection, frame: MarginFrame, paper_angle_deg: float) -> PaperDetection:
    """테두리를 찾은 변의 바깥 여백을 종이에서 뺀다 (찾지 못했거나 자르지 않는 변은 이미지 끝 그대로).

    결과물은 paper_angle_deg로 바로 세운 뒤 직사각형으로 자르므로, 바로 세운 방향의 곧은 띠를 뺀다. 띠의 깊이는 테두리가 가장 얕은 곳
    (그 변의 두 꼭짓점 중 변에 가까운 쪽)까지다. 테두리가 글줄과 나란하지 않으면 테두리 바깥에 쐐기 모양 여백이 조금 남지만,
    테두리 안쪽은 어디도 잘리지 않는다 (글자가 없음을 확인한 것은 테두리 바깥뿐이다).
    """
    # CASE: 자를 변이 없음 → 그대로
    if not frame.lines:
        return detection
    height, width = detection.paper_mask.shape
    quad = frame_quad(frame, (height, width))
    upright = make_rotated_frame((height, width), paper_angle_deg)
    upright_width, upright_height = upright.size
    upright_quad = transform_points(upright.matrix, quad)
    upright_outside = np.zeros((upright_height, upright_width), np.uint8)
    for side in frame.lines:
        corners = upright_quad[list(SIDE_CORNER_INDEXES[side])]
        # CASE 1: 위 변 → 두 꼭짓점 중 위쪽까지
        if side == "top":
            upright_outside[:max(0, int(np.floor(corners[:, 1].min()))), :] = 255
        # CASE 2: 아래 변 → 두 꼭짓점 중 아래쪽부터
        elif side == "bottom":
            upright_outside[min(upright_height, int(np.ceil(corners[:, 1].max())) + 1):, :] = 255
        # CASE 3: 왼쪽 변 → 두 꼭짓점 중 왼쪽까지
        elif side == "left":
            upright_outside[:, :max(0, int(np.floor(corners[:, 0].min())))] = 255
        # CASE 4: 오른쪽 변 → 두 꼭짓점 중 오른쪽부터
        else:
            upright_outside[:, min(upright_width, int(np.ceil(corners[:, 0].max())) + 1):] = 255
    outside = cv2.warpAffine(upright_outside, invert_affine(upright.matrix), (width, height), flags=cv2.INTER_NEAREST)
    paper_mask = cv2.bitwise_and(detection.paper_mask, cv2.bitwise_not(outside))
    return replace(detection, paper_mask=paper_mask, component_mask=paper_mask.copy(), quad=quad)


def paper_start_depths(paper_mask: np.ndarray, side: str) -> np.ndarray:
    """그 변에서 안쪽으로 들어가며 종이(마스크)를 처음 만나는 깊이(px)를 변 방향 위치마다 잰다. 종이가 없는 위치는 -1."""
    oriented = oriented_to_side(paper_mask, side) > 0
    return np.where(oriented.any(axis=0), oriented.argmax(axis=0), -1)


def outline_margin_mismatch(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float, crop_polygon=None) -> dict:
    """검산: 찾은 종이의 끝과 '바깥 여백이 끝나는 곳'이 크게 다른 변을 찾는다.

    돌려주는 값: {변: 차이(mm)}. 차이가 +면 여백이 찾은 종이보다 안쪽에서 끝나고(종이를 여백까지 넓게 잡음),
    -면 바깥에서 끝난다(찾은 종이 바깥에 종이만큼 진한 것이 변을 따라 이어짐: 못 찾은 종이·겹친 종이).
    찾은 종이의 끝은 자르기의 기준인 종이 마스크로 잰다 (외곽 사각형은 그늘진 종이 끝을 빼고 맞춰지기도 하지만 자르기는 마스크를 따른다).
    변을 따라 같은 위치끼리 견주어 중앙값을 쓴다 (기울어진 종이는 위치마다 깊이가 다르다).
    견주지 않는 변: 이미지 끝을 변으로 쓴 변, 그림자가 있는 변(여백은 그림자 바깥 끝에서 끝난다), 여백 끝을 못 찾았거나
    여백에 글자·그림이 있는 변, 이미지 끝의 색이 덮개 색이 아닌 변(스캐너의 검은 띠 등: 그 띠가 끝나는 곳은 종이 끝이 아니다),
    여백을 끝낸 것이 종이보다 훨씬 옅은 변(옅은 그림자·옅은 띠).
    종이와 덮개 색이 비슷한 문서는 통째로 견주지 않는다.
    crop_polygon(실제로 자를 사각형, 작업 좌표)을 주면, 찾은 종이가 여백 끝보다 안쪽이어도 자르기선이 여백 끝까지 닿아 있는 변은 뺀다
    (그늘진 종이 끝을 종이로 못 찾았지만 내용 보존으로 거기까지 남긴 경우: 잘린 것이 없다).
    """
    # CASE: 네 변 사각형이 없음 → 견줄 것이 없다
    if detection.quad is None:
        return {}
    contrast = float(np.linalg.norm(np.asarray(detection.paper_lab, dtype=float) - np.asarray(detection.background.mean_lab, dtype=float)))
    # CASE: 종이와 덮개 색이 비슷함 → 여백 재기로는 종이 끝을 볼 수 없어 검산하지 않는다
    if contrast < OUTLINE_CHECK_MIN_CONTRAST:
        return {}
    frame = find_margin_frame(detection, work_bgr, px_per_mm)
    lab = detection.corrected_lab(work_bgr)
    cover_lab = np.asarray(detection.background.mean_lab, dtype=float)
    height, width = work_bgr.shape[:2]
    quad = np.asarray(detection.quad, dtype=np.float64)
    # 찾은 외곽의 변마다 그 변이 놓인 범위 (변 방향 위치 px). 꼭짓점 순서: 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래
    side_range = {
        "top": (quad[0, 0], quad[1, 0]), "bottom": (quad[3, 0], quad[2, 0]),
        "left": (quad[0, 1], quad[3, 1]), "right": (quad[1, 1], quad[2, 1]),
    }
    corner_skip = OUTLINE_CHECK_CORNER_SKIP_MM * px_per_mm
    crop_mask = None
    # CASE: 자를 사각형을 받음 → 변마다 자르기선이 시작되는 깊이를 재려고 마스크로 그려 둔다
    if crop_polygon is not None:
        crop_mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(crop_mask, [np.round(np.asarray(crop_polygon, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)], 255)
    mismatch = {}
    for side, (offset, slope) in frame.lines.items():
        side_line = detection.sides.get(side)
        # CASE: 이미지 끝을 변으로 쓴 변, 그림자가 있는 변 → 견주지 않는다
        if side_line is None or not side_line.valid or side_line.has_shadow:
            continue
        # CASE: 그 변의 이미지 끝이 덮개 색이 아님 (스캐너의 검은 띠 등) → 그 여백의 끝은 종이 끝이 아니므로 견주지 않는다
        if float(np.linalg.norm(side_margin_lab(lab, side, px_per_mm) - cover_lab)) > MARGIN_MIN_DIFFERENCE:
            continue
        # CASE: 여백을 끝낸 것이 종이보다 훨씬 옅음 (옅은 그림자·옅은 띠) → 종이 끝이 아니므로 견주지 않는다
        if frame.edge_differences.get(side, 0.0) < OUTLINE_CHECK_MIN_EDGE_RATIO * contrast:
            continue
        paper_depth = paper_start_depths(detection.paper_mask, side)
        positions = np.arange(len(paper_depth))
        range_start, range_end = sorted(side_range[side])
        comparable = (paper_depth >= 0) & (positions >= range_start + corner_skip) & (positions <= range_end - corner_skip)
        # CASE: 견줄 수 있는 위치가 너무 적음 (변이 거의 이미지 밖이거나 종이가 그 변에서 조각나 있음) → 견주지 않는다
        if comparable.sum() < OUTLINE_CHECK_MIN_SPAN_RATIO * max(1.0, range_end - range_start):
            continue
        margin_end_depth = offset + slope * positions
        difference_mm = float(np.median((margin_end_depth - paper_depth)[comparable])) / px_per_mm
        # CASE: 두 방법이 가리키는 자리가 비슷함 → 이 변은 맞다
        if abs(difference_mm) <= OUTLINE_CHECK_MAX_DIFFERENCE_MM:
            continue
        # CASE: 찾은 종이가 여백 끝보다 안쪽인데 자를 사각형을 받음 → 자르기선이 여백 끝까지 닿아 있으면 잘린 것이 없으므로 뺀다
        if difference_mm < 0 and crop_mask is not None:
            crop_depth = paper_start_depths(crop_mask, side)
            crop_comparable = comparable & (crop_depth >= 0)
            if crop_comparable.any() and float(np.median((margin_end_depth - crop_depth)[crop_comparable])) / px_per_mm >= -OUTLINE_CHECK_MAX_DIFFERENCE_MM:
                continue
        mismatch[side] = round(difference_mm, 1)
    return mismatch


def text_ink_mask(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float, ignore_mask: np.ndarray | None = None) -> np.ndarray:
    """글줄 기울기를 잴 잉크: 종이 안의 잉크에서 짙고 굵은 덩어리(복사 얼룩·굵은 띠·사진)와 ignore_mask(테두리 바깥·테두리 자국)를 뺀 것."""
    ink, dark = ink_and_dark_masks(detection, work_bgr)
    thick = solid_dark_blocks(dark, px_per_mm)
    gap = max(1, int(round(px_per_mm)))
    thick_around = cv2.dilate(thick, np.ones((2 * gap + 1, 2 * gap + 1), np.uint8))
    text_ink = cv2.bitwise_and(cv2.bitwise_and(ink, detection.paper_mask), cv2.bitwise_not(thick_around))
    # CASE: 빼야 할 곳을 받음 → 테두리 바깥과 테두리 자국은 글줄이 아니다 (테두리는 글줄과 다른 각도로 놓일 수 있다)
    if ignore_mask is not None:
        text_ink = cv2.bitwise_and(text_ink, cv2.bitwise_not(ignore_mask))
    return text_ink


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
