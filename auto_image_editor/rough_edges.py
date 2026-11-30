"""심하게 울퉁불퉁한 종이 끝 따라가기 (2026-11-07, 새 케이스 시험에서 찾은 문제).

종이의 변이 물결치거나 들쭉날쭉하면(깊이 1.5~5mm), 문서 찾기(1차 탐색 모델·2차 탐색 모델)는 그 변을 곧은 선 하나로 맞추고 종이 모양을
그 곧은 사각형으로 둔다. 그러면 자르기는 튀어나온 끝과 들어간 곳의 가운데쯤에서 잘라, 튀어나온 종이를 2mm 안팎 자르면서도
들어간 곳에는 덮개가 1.3~3mm 남았다.

요구사항(2026-11-07 결정): 종이를 조금 잘라 덮개가 거의 안 보이게 하되, 잘라 낼 부분에 글자·표 등 내용이 있으면 자르지 않고 여백으로 둔다.
→ 변을 따라 1mm마다 실제 종이 끝(덮개 색에서 종이 색으로 바뀌는 곳)을 재어 울퉁불퉁한 변인지 보고, 그런 변은 종이 끝 띠 안에서
  픽셀마다 종이·덮개를 갈라(바깥 덮개와 이어진 덮개 색만 덮개) 종이 모양을 실제 종이 끝에 맞춘다.
  자르기 계산은 이 종이 모양으로 여백(덮개)은 줄이고 종이는 남기는 쪽을 고르며, 글자·넘버링은 원래대로 반드시 남긴다.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .first_search_model import PaperDetection, polygon_to_mask

CORNERS_OF_SIDE = {"top": (0, 1), "right": (1, 2), "bottom": (2, 3), "left": (3, 0)}
# 변을 따라 재는 곳: 변 길이의 이 비율 사이에서 1mm마다 (모서리·접힌 모서리를 피한다)
ROUGH_SAMPLE_RANGE = (0.04, 0.96)
ROUGH_SAMPLE_STEP_MM = 1.0
# 단면: 찾은 변 안쪽 10mm ~ 바깥 8mm, 0.25mm 간격. 종이 색은 안쪽 7~10mm, 덮개 색은 바깥 5~8mm에서 그 자리마다 잰다
ROUGH_PROFILE_MM = (-10.0, 8.0)
ROUGH_STEP_MM = 0.25
ROUGH_PAPER_RANGE_MM = (-10.0, -7.0)
ROUGH_COVER_RANGE_MM = (5.0, 8.0)
# 그 자리의 종이와 덮개 색이 이만큼(ΔE) 넘게 달라야 종이 끝을 잴 수 있다
ROUGH_MIN_CONTRAST = 6.0
# 종이·덮개 색 차이가 이보다(ΔE) 작은 자리에서는 '종이보다 덮개에 가까운 색'만으로 덮개라고 하지 않는다: 덮개 색에서 그 차이의
# 이 비율 안이어야 덮개다. 종이와 덮개 색이 비슷하면 종이 가장자리의 누런 얼룩·때(덮개보다도 어두움)가 종이보다 덮개에 가까워,
# 곧은 종이 끝을 '덮개가 들어온 울퉁불퉁한 끝'으로 읽고 빈 종이를 4~6mm 깎았다 (2026-11-12 사용자가 보낸 2장: 색 차이 ΔE 7~8,
# 얼룩은 덮개 색에서 그 차이의 0.75~0.79배 떨어져 있었다. 같은 색 차이의 진짜 울퉁불퉁한 변에서는 덮개 픽셀의 76~100%가 0.6배 안이다)
# 그림자 띠를 찾은 변(has_shadow)에서도 똑같이 쓴다: 종이 밖 그림자와 종이 가장자리의 때는 색만으로 가를 수 없다. 그림자 변에서만
# 예전 규칙(가까운 쪽)을 쓰면 합성 varied_906 143번의 그림자 띠 1.7mm는 없어지지만, 실제 4차 11번의 위 빈 종이 약 7mm를 다시 깎는다
# (2026-11-12 전체 회귀에서 시험하고 버림. 그림자 띠를 조금 남기는 쪽이 종이를 깎는 쪽보다 낫다)
ROUGH_LOW_CONTRAST = 12.0
ROUGH_LOW_CONTRAST_COVER_RATIO = 0.6
# 바깥에서 안쪽으로 오며 종이 색에 더 가까운 점이 이만큼(mm) 이어지는 첫 곳을 종이 끝으로 본다 (글자·잡티 한두 점에 속지 않게)
ROUGH_PAPER_RUN_MM = 0.75
# 울퉁불퉁한 변: 잰 곳이 이 비율 이상이고, 곧은 선을 뺀 나머지의 폭(5~95% 사이)이 이만큼(mm) 이상이며,
# 그 나머지가 가운데 값을 이만큼(mm) 넘게 오르내린 횟수가 이 이상 (물결이 여러 번. 포스트잇·홈·찢어진 모서리는 한두 번)
ROUGH_MIN_VALID_RATIO = 0.7
ROUGH_MIN_RANGE_MM = 1.2
ROUGH_CROSS_MM = 0.3
ROUGH_MIN_CROSSINGS = 4
# 변을 네 토막으로 나눠, 가운데 값에서 ROUGH_CROSS_MM 넘게 벗어난 곳이 이 비율 이상인 토막이 이만큼 이상 (울퉁불퉁함이 변 전체에 퍼짐.
# 찢어진 모서리·이미지 끝 검은 띠처럼 한두 곳만 크게 벗어나면 아니다: 양 끝만 -9mm·+6mm로 벗어난 곧은 변을 울퉁불퉁하다고 봐 자르기가 틀렸다)
ROUGH_QUARTER_MIN_RATIO = 0.15
ROUGH_MIN_QUARTERS = 3
# 이웃한 두 곳(1mm 사이)의 종이 끝이 이만큼(mm) 넘게 뛰는 곳이 이 비율 이하 (진짜 종이 끝은 이어진다.
# 종이 끝 가까이의 무늬·다른 종이에 속으면 두 값 사이를 뛰어다닌다: 돈봉투 위쪽 빨간 마름모 줄에서 0mm ↔ -6mm)
ROUGH_MAX_JUMP_MM = 2.5
ROUGH_MAX_JUMP_RATIO = 0.1
# 잰 종이 끝이 찾은 변에서 이만큼(mm)보다 멀면 종이 끝이 아니다 (다른 물체·그림자)
ROUGH_MAX_OFFSET_MM = 7.0
# 종이 끝 띠(픽셀마다 종이·덮개를 가르는 곳): 가장 들어간 곳에서 이만큼(mm) 더 안쪽부터, 가장 튀어나온 곳에서 이만큼(mm) 더 바깥까지.
# 바깥 끝에서 이만큼(mm) 안은 덮개로 보고, 거기와 이어진 덮개 색 픽셀만 덮개로 뺀다 (종이 안 글자는 덮개와 이어지지 않아 종이로 남는다).
# 1mm 간격으로 잰 끝만 따르면 0.2~1.5mm 잔 들쭉날쭉 사이 덮개가 종이 안에 남아 글자처럼 보여, 자르기가 덮개를 남겼다
ROUGH_ZONE_INNER_MM = 1.0
ROUGH_ZONE_OUTER_MM = 1.5
ROUGH_ZONE_SEED_MM = 0.75
# 덮개 색 픽셀은 이 폭(mm)보다 가는 부분을 지운 뒤 바깥 덮개와 이어지는지 본다 (검은 덮개 가까이의 글자 획(0.2~0.4mm)이
# 덮개 색으로 보여 덮개와 이어지면 글자가 종이에서 빠져 잘렸다. 가는 덮개 틈은 종이로 남지만, 거기 닿은 잉크는 글자 찾기에서 지운다)
ROUGH_COVER_MIN_WIDTH_MM = 0.6

# 변이 실제 종이 끝보다 바깥에 놓인 변(닳거나 찢겨 들쭉날쭉한 끝, 2026-11-10 실제 스캔 추가 세트 01·09·10번: 변이 종이 끝보다 0.9~1.6mm 바깥에 놓여
# 종이 모양 안에 덮개가 1~2.4mm 들어왔고, 그 덮개가 글자로 잡혀 자르기가 덮개를 남겼다):
# 울퉁불퉁하지 않아도 잰 종이 끝의 가운데 값이 변에서 이만큼(mm) 넘게 안쪽이면 그 변의 종이 끝 띠에서 픽셀마다 종이·덮개를 가른다.
# 곧은 변은 가운데 값이 ±0.4mm 안이다. 이보다 깊이(mm) 들어간 것은 종이 끝이 아니라 복사본 띠·사진 테두리 같은 종이 위 띠일 수 있어 하지 않는다
EDGE_OVERHANG_MIN_MM = 0.6
EDGE_OVERHANG_MAX_MM = 3.0
# 들어간 변 판정에 필요한 잰 곳의 비율 (가운데 값만 보므로 울퉁불퉁 판정보다 적어도 된다)
EDGE_OVERHANG_MIN_VALID_RATIO = 0.5
# 바깥에 놓인 변의 띠에서 덮개로 볼 픽셀: 그 자리 덮개 색과의 거리가 종이·덮개 색 거리의 이 비율 안 (외부 이미지 추가 세트 01·09·10번의 들어온 덮개는 0.2~0.3).
# '종이와 덮개 중 가까운 쪽'만으로 가르면 종이 위 그림자·비네팅처럼 어두워진 종이(덮개와 종이의 중간 색)까지 덮개로 보아 종이를 잘라 들어간다
# (2026-11-10 합성 broad_901 313번: 종이 위 그림자 띠를 덮개로 보아 위를 4.9mm 잘라 낱말 1개가 잘렸다)
EDGE_OVERHANG_COVER_RATIO = 0.4
# 바깥에 놓인 변으로 보고 종이 모양을 바꾸려면, 엄격한 기준의 덮개가 종이 모양 안에 변을 따라 평균 이 깊이(mm)는 있어야 하고
# EDGE_OVERHANG_MAX_MM보다 깊으면 안 된다 (곧은 변의 흐린 경계·종이 위 비네팅 띠는 엄격한 기준으로 0.1~0.5mm뿐이고, 실제 스캔 01·09·10번과
# 이전 실제 스캔 3장의 들어온 덮개는 0.85~1.6mm다. 복사본의 검은 띠는 5.8mm로 깊어 종이 위 띠다).
# 바꾸기로 하면 지우는 것은 울퉁불퉁한 변과 같은 '종이·덮개 중 가까운 쪽' 덮개다 (찢긴 끝의 때·섞인 경계 픽셀까지 지워야 결과에 덮개 선이 남지 않는다)
EDGE_OVERHANG_MIN_DEPTH_MM = 0.6


def outward_normal(start: np.ndarray, end: np.ndarray, center: np.ndarray) -> np.ndarray:
    """start → end 변의 사각형 바깥쪽 단위 법선."""
    direction = (end - start) / max(np.linalg.norm(end - start), 1e-9)
    normal = np.array([direction[1], -direction[0]])
    return normal if normal @ ((start + end) / 2 - center) > 0 else -normal


def looks_like_cover(distance_to_cover: np.ndarray, distance_to_paper: np.ndarray, contrast: np.ndarray | float) -> np.ndarray:
    """색이 그 자리의 덮개 색인지 가른다. 받는 값: 덮개 색과의 거리, 종이 색과의 거리, 그 자리 종이·덮개 색 차이 (모두 ΔE).

    종이보다 덮개에 가까우면 덮개다. 다만 종이와 덮개 색이 비슷한 자리(차이 ROUGH_LOW_CONTRAST 미만)에서는 덮개 색에서
    그 차이의 ROUGH_LOW_CONTRAST_COVER_RATIO배 안이어야 한다 (덮개보다 어두운 얼룩·때를 덮개로 보지 않게).
    """
    nearer_to_cover = distance_to_cover < distance_to_paper
    close_to_cover = distance_to_cover <= ROUGH_LOW_CONTRAST_COVER_RATIO * np.asarray(contrast)
    # CASE: 색 차이가 큰 자리는 가까운 쪽만 보고, 작은 자리는 덮개 색에 충분히 가까운지도 본다
    return nearer_to_cover & (close_to_cover | (np.asarray(contrast) >= ROUGH_LOW_CONTRAST))


def measure_paper_edge(lab: np.ndarray, start: np.ndarray, end: np.ndarray, normal: np.ndarray, px_per_mm: float) -> tuple:
    """변(start → end)을 따라 1mm마다 실제 종이 끝이 변에서 얼마나 떨어져 있는지(mm, +면 바깥) 잰다.

    돌려주는 값: (변 위 점들, 종이 끝 거리 배열(잴 수 없는 곳은 NaN), 자리마다 덮개 색(잴 수 없는 곳은 NaN), 종이 색(없으면 None))
    그 자리 안쪽 7~10mm를 종이 색, 바깥 5~8mm를 덮개 색으로 보고, 바깥에서 안쪽으로 오며 덮개 색이 아닌 점(looks_like_cover)이
    0.75mm 넘게 이어지는 첫 곳을 종이 끝으로 본다. 덮개 색이 이미지 위치에 따라 바뀌어도(그라데이션) 그 자리 색으로 견준다.
    """
    height, width = lab.shape[:2]
    length = float(np.linalg.norm(end - start))
    count = max(int(length * (ROUGH_SAMPLE_RANGE[1] - ROUGH_SAMPLE_RANGE[0]) / (ROUGH_SAMPLE_STEP_MM * px_per_mm)), 2)
    fractions = np.linspace(ROUGH_SAMPLE_RANGE[0], ROUGH_SAMPLE_RANGE[1], count)
    points = start[None, :] + fractions[:, None] * (end - start)[None, :]
    offsets = np.arange(ROUGH_PROFILE_MM[0], ROUGH_PROFILE_MM[1] + 1e-9, ROUGH_STEP_MM)
    paper_slice = (offsets >= ROUGH_PAPER_RANGE_MM[0]) & (offsets <= ROUGH_PAPER_RANGE_MM[1])
    cover_slice = (offsets >= ROUGH_COVER_RANGE_MM[0]) & (offsets <= ROUGH_COVER_RANGE_MM[1])
    run = max(int(round(ROUGH_PAPER_RUN_MM / ROUGH_STEP_MM)), 1)
    edges = np.full(count, np.nan)
    covers = np.full((count, 3), np.nan)
    profiles = {}
    for index, point in enumerate(points):
        samples = point[None, :] + offsets[:, None] * px_per_mm * normal[None, :]
        columns = np.round(samples[:, 0]).astype(int)
        rows = np.round(samples[:, 1]).astype(int)
        # CASE: 단면 일부가 이미지 밖 → 이 자리는 재지 않는다
        if columns.min() < 0 or rows.min() < 0 or columns.max() >= width or rows.max() >= height:
            continue
        profiles[index] = lab[rows, columns].astype(np.float64)
    # CASE: 잴 수 있는 곳이 없음
    if not profiles:
        return points, edges, covers, None
    # 종이 색은 변 전체에서 한 번 잰다 (종이 끝 가까이의 무늬·글자가 한 자리 값을 흔들지 않게. 종이 색은 덮개처럼 크게 바뀌지 않는다)
    paper = np.median(np.concatenate([colors[paper_slice] for colors in profiles.values()]), axis=0)
    for index, colors in profiles.items():
        cover = np.median(colors[cover_slice], axis=0)
        covers[index] = cover
        # CASE: 그 자리의 종이와 덮개 색이 비슷함 → 종이 끝을 잴 수 없다
        if np.linalg.norm(paper - cover) < ROUGH_MIN_CONTRAST:
            continue
        paper_like = ~looks_like_cover(np.linalg.norm(colors - cover, axis=1), np.linalg.norm(colors - paper, axis=1),
                                       float(np.linalg.norm(paper - cover)))
        # 바깥(끝)에서 안쪽으로 오며 종이 색 점이 run개 이어지는 첫 곳
        for position in range(len(offsets) - 1, run - 2, -1):
            # CASE: 여기서부터 안쪽으로 run개가 모두 종이 색 → 그 바깥 경계가 종이 끝
            if position - run + 1 >= 0 and paper_like[position - run + 1:position + 1].all():
                edges[index] = offsets[position] + ROUGH_STEP_MM / 2
                break
    return points, edges, covers, paper


def rough_profile(edges: np.ndarray) -> np.ndarray | None:
    """잰 종이 끝 거리에서 곧은 선(변의 기울기 오차)을 빼고, 울퉁불퉁한 변이면 다듬은 거리 배열을, 아니면 None을 돌려준다."""
    valid = np.isfinite(edges) & (np.abs(edges) <= ROUGH_MAX_OFFSET_MM)
    # CASE: 잰 곳이 적음 → 판단하지 않는다
    if valid.mean() < ROUGH_MIN_VALID_RATIO:
        return None
    positions = np.arange(len(edges), dtype=np.float64)
    # 곧은 선을 두 번 맞춘다 (두 번째는 많이 벗어난 점을 빼고)
    slope, intercept = np.polyfit(positions[valid], edges[valid], 1)
    residual = edges - (slope * positions + intercept)
    spread = np.nanpercentile(np.abs(residual[valid]), 80)
    keep = valid & (np.abs(residual) <= max(2.5 * spread, 0.5))
    # CASE: 남은 점이 충분함 → 그 점들로 다시 맞춘다
    if keep.sum() >= 10:
        slope, intercept = np.polyfit(positions[keep], edges[keep], 1)
        residual = edges - (slope * positions + intercept)
    jumps = np.abs(np.diff(edges[valid]))
    # CASE: 종이 끝이 이어지지 않고 두 값 사이를 뛰어다님 (종이 끝 가까이의 무늬·다른 종이) → 울퉁불퉁한 변이 아니다
    if len(jumps) and (jumps > ROUGH_MAX_JUMP_MM).mean() > ROUGH_MAX_JUMP_RATIO:
        return None
    filled = np.interp(positions, positions[valid], edges[valid])
    smoothed = cv2.medianBlur(filled.astype(np.float32).reshape(1, -1), 5).ravel().astype(np.float64)
    detrended = smoothed - (slope * positions + intercept)
    low, high = np.percentile(detrended, [5, 95])
    # CASE: 곧은 선에서 벗어나는 폭이 작음 (곧은 변·살짝 휜 변)
    if high - low < ROUGH_MIN_RANGE_MM:
        return None
    middle = np.median(detrended)
    crossings, state = 0, 0
    for value in detrended:
        # CASE: 가운데보다 확실히 바깥 / 안쪽 → 이전과 반대쪽이면 한 번 오르내린 것
        if value > middle + ROUGH_CROSS_MM and state <= 0:
            crossings += state < 0
            state = 1
        elif value < middle - ROUGH_CROSS_MM and state >= 0:
            crossings += state > 0
            state = -1
    # CASE: 오르내림이 적음 (포스트잇·홈·찢어진 모서리 같은 한두 군데 벗어남)
    if crossings < ROUGH_MIN_CROSSINGS:
        return None
    # 퍼짐은 곧은 선을 빼지 않은 값으로 본다 (한쪽 끝이 크게 벗어나면 맞춘 선이 기울어 변 전체가 벗어난 것처럼 보인다)
    off_middle = np.abs(smoothed - np.median(smoothed)) > ROUGH_CROSS_MM
    spread_quarters = sum(float(quarter.mean()) >= ROUGH_QUARTER_MIN_RATIO for quarter in np.array_split(off_middle, 4))
    # CASE: 벗어난 곳이 변 일부에만 몰림 (찢어진 모서리·이미지 끝 검은 띠 등)
    if spread_quarters < ROUGH_MIN_QUARTERS:
        return None
    return smoothed


def overhang_profile(edges: np.ndarray) -> np.ndarray | None:
    """울퉁불퉁하지는 않지만 변이 실제 종이 끝보다 바깥에 놓인 변이면 다듬은 종이 끝 거리 배열을, 아니면 None을 돌려준다.

    잰 종이 끝 거리의 가운데 값이 EDGE_OVERHANG_MIN_MM 넘게 안쪽(음수)이고 EDGE_OVERHANG_MAX_MM 안이어야 한다.
    종이 끝이 두 값 사이를 뛰어다니면(종이 끝 가까이의 무늬·다른 종이) 아니다.
    """
    valid = np.isfinite(edges) & (np.abs(edges) <= ROUGH_MAX_OFFSET_MM)
    # CASE: 잰 곳이 적음 → 판단하지 않는다
    if valid.mean() < EDGE_OVERHANG_MIN_VALID_RATIO:
        return None
    median = float(np.median(edges[valid]))
    # CASE: 변이 종이 끝에 맞음 (곧은 변), 또는 너무 깊이 들어감 (종이 위 띠일 수 있음)
    if median > -EDGE_OVERHANG_MIN_MM or median < -EDGE_OVERHANG_MAX_MM:
        return None
    jumps = np.abs(np.diff(edges[valid]))
    # CASE: 종이 끝이 이어지지 않고 뛰어다님 → 종이 끝이 아니다
    if len(jumps) and (jumps > ROUGH_MAX_JUMP_MM).mean() > ROUGH_MAX_JUMP_RATIO:
        return None
    positions = np.arange(len(edges), dtype=np.float64)
    filled = np.interp(positions, positions[valid], edges[valid])
    return cv2.medianBlur(filled.astype(np.float32).reshape(1, -1), 5).ravel().astype(np.float64)


def cover_in_zone(lab: np.ndarray, quad: np.ndarray, side: str, normal: np.ndarray, profile: np.ndarray, covers: np.ndarray,
                  paper: np.ndarray, px_per_mm: float, strict_cover_ratio: float | None = None) -> tuple:
    """울퉁불퉁한 변의 종이 끝 띠에서 덮개인 픽셀을 가른다. 돌려주는 값: (띠 마스크, 덮개 마스크, 흐린 경계를 더하기 전 덮개 마스크)

    띠는 잰 끝 중 가장 들어간 곳 1mm 안쪽부터 가장 튀어나온 곳 1.5mm 바깥까지다. 픽셀마다 그 자리(변을 따라 가장 가까운 잰 곳)의
    덮개 색인지 가르고(looks_like_cover), 덮개 색 픽셀 중 띠 바깥 끝(0.75mm)과 이어진 것만 덮개로 본다.
    strict_cover_ratio: 주면 세 번째 값으로, 그 자리 덮개 색과의 거리가 종이·덮개 색 거리의 이 비율 안인 픽셀만으로 가른 덮개도 돌려준다
        (바깥에 놓인 변의 판정용. 종이 위 그림자·비네팅처럼 어두워진 종이는 여기에 들어가지 않는다). 안 주면 세 번째 값은 두 번째와 같다
    """
    shape = lab.shape[:2]
    first, second = CORNERS_OF_SIDE[side]
    start, end = quad[first], quad[second]
    inner = (float(profile.min()) - ROUGH_ZONE_INNER_MM) * px_per_mm
    outer = (float(profile.max()) + ROUGH_ZONE_OUTER_MM) * px_per_mm
    zone = polygon_to_mask(np.array([start + normal * inner, end + normal * inner, end + normal * outer, start + normal * outer]), shape)
    rows, columns = np.nonzero(zone)
    cover = np.zeros(shape, dtype=np.uint8)
    # CASE: 띠가 비었음
    if len(rows) == 0:
        return zone, cover, cover
    points = np.stack([columns, rows], axis=1).astype(np.float64)
    along = end - start
    length = float(np.linalg.norm(along))
    fractions = (points - start) @ along / max(length * length, 1e-9)
    sample_fractions = np.linspace(ROUGH_SAMPLE_RANGE[0], ROUGH_SAMPLE_RANGE[1], len(covers))
    valid = np.isfinite(covers[:, 0])
    local_cover = np.stack([np.interp(fractions, sample_fractions[valid], covers[valid, channel]) for channel in range(3)], axis=1)
    colors = lab[rows, columns].astype(np.float64)
    distance_to_cover = np.linalg.norm(colors - local_cover, axis=1)
    nearer_to_cover = looks_like_cover(distance_to_cover, np.linalg.norm(colors - paper, axis=1),
                                       np.linalg.norm(local_cover - paper[None, :], axis=1))
    thin_size = max(3, int(round(ROUGH_COVER_MIN_WIDTH_MM * px_per_mm)) | 1)
    thin_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thin_size, thin_size))
    distance_out = (points - start) @ normal  # 변에서 바깥으로 떨어진 거리 (px)
    seed = np.zeros(shape, dtype=bool)
    near_outer = distance_out >= outer - ROUGH_ZONE_SEED_MM * px_per_mm
    seed[rows[near_outer], columns[near_outer]] = True

    def connected_cover(cover_like: np.ndarray) -> np.ndarray:
        """덮개 색 픽셀 중 가는 부분을 지운 뒤 띠 바깥 끝과 이어진 덩어리만 덮개로 돌려준다"""
        candidate = np.zeros(shape, dtype=np.uint8)
        candidate[rows[cover_like], columns[cover_like]] = 255
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, thin_kernel)
        count, labels = cv2.connectedComponents(candidate, connectivity=8)
        touching = np.unique(labels[seed & (candidate > 0)])
        touching = touching[touching > 0]
        found = np.zeros(shape, dtype=np.uint8)
        # CASE: 띠 바깥 끝과 이어진 덮개 색 덩어리가 있음 → 그것만 덮개
        if len(touching):
            found[np.isin(labels, touching)] = 255
        return found

    cover = connected_cover(nearer_to_cover)
    strict_cover = cover
    # CASE: 엄격한 기준도 요청함 → 그 자리 덮개 색에 충분히 가까운 픽셀만으로 다시 가른다
    if strict_cover_ratio is not None:
        strict_like = distance_to_cover < strict_cover_ratio * np.linalg.norm(local_cover - paper[None, :], axis=1)
        strict_cover = connected_cover(strict_like)
    return zone, cover, strict_cover


def follow_rough_edges(detection: PaperDetection, work_bgr: np.ndarray, px_per_mm: float, skip_overhang_sides: tuple = ()) -> tuple:
    """찾은 변 중 심하게 울퉁불퉁한 변과, 실제 종이 끝보다 바깥에 놓인 변은 종이 모양이 실제 종이 끝을 따르게 바꾼다.

    돌려주는 값: (바꾼 문서 찾기 결과, 울퉁불퉁한 변 이름 → 깊이(mm, 5~95% 폭), 종이 끝보다 바깥에 놓인 변 이름 → 들어간 깊이(mm)).
    바꾼 변이 없으면 받은 결과 그대로.
    이미지 끝을 변으로 쓴 변(기울기 기준으로 쓰지 않는 변)은 보지 않는다. 네 변 사각형(quad)과 기울기는 그대로 둔다.
    두 종류 변 모두 종이 끝 띠 안에서는 픽셀마다 종이·덮개를 갈라(바깥 덮개와 이어진 덮개 색만 덮개) 종이 모양을 정하고,
    띠 밖은 받은 종이 모양 그대로 둔다. 그 변은 그림자로 보지 않는다.
    skip_overhang_sides: 종이 끝보다 바깥에 놓였는지 보지 않을 변 (종이 끝의 어두운 띠를 종이로 보아 변을 옮긴 변: 그 띠는 덮개 색이라
        종이 끝이 안쪽에 있는 것처럼 재어진다). 울퉁불퉁 판정은 그대로 한다.
    rough_sides(접히거나 찢어진 모서리 판정에 쓰임)에는 울퉁불퉁한 변만 넣는다: 바깥에 놓인 변의 찢어진 모서리는 그대로 모서리로 본다.
    """
    # CASE: 네 변 사각형이 없음
    if detection.quad is None:
        return detection, {}, {}
    quad = np.asarray(detection.quad, dtype=np.float64)
    center = quad.mean(axis=0)
    lab = detection.corrected_lab(cv2.GaussianBlur(work_bgr, (0, 0), 1.0))
    shape = work_bgr.shape[:2]
    zones = np.zeros(shape, dtype=np.uint8)
    covers_found = np.zeros(shape, dtype=np.uint8)
    rough = {}
    overhang = {}
    for side, (first, second) in CORNERS_OF_SIDE.items():
        side_line = detection.sides.get(side)
        # CASE: 기울기 기준으로 쓰지 않는 변(이미지 끝 등) → 보지 않는다
        if side_line is None or not side_line.valid:
            continue
        normal = outward_normal(quad[first], quad[second], center)
        _, edges, covers, paper = measure_paper_edge(lab, quad[first], quad[second], normal, px_per_mm)
        profile = rough_profile(edges)
        is_rough = profile is not None
        # CASE: 울퉁불퉁하지 않음 → 변이 실제 종이 끝보다 바깥에 놓였는지 본다
        # (어두운 띠를 종이로 본 변과 그림자 띠가 있는 변은 보지 않는다: 그림자 띠 변은 종이 위 그림자가 종이 끝처럼 재어진다)
        if profile is None and side not in skip_overhang_sides and not side_line.has_shadow:
            profile = overhang_profile(edges)
        # CASE: 곧게 종이 끝에 맞는 변 → 그대로
        if profile is None or paper is None:
            continue
        zone, cover, strict_cover = cover_in_zone(lab, quad, side, normal, profile, covers, paper, px_per_mm,
                                                  None if is_rough else EDGE_OVERHANG_COVER_RATIO)
        # CASE: 바깥에 놓인 변인데 종이 모양 안으로 들어온 엄격한 기준의 덮개가 변을 따라 평균 EDGE_OVERHANG_MIN_DEPTH_MM 깊이가 안 됨
        #       (어두워진 종이였거나 종이 끝의 흐린 경계뿐) → 그대로
        if not is_rough:
            cover_inside_px = float(cv2.countNonZero(cv2.bitwise_and(strict_cover, detection.paper_mask)))
            side_length_px = max(float(np.linalg.norm(quad[second] - quad[first])), 1.0)
            depth_mm = cover_inside_px / side_length_px / px_per_mm
            if depth_mm < EDGE_OVERHANG_MIN_DEPTH_MM or depth_mm > EDGE_OVERHANG_MAX_MM:
                continue
        zones = cv2.bitwise_or(zones, zone)
        covers_found = cv2.bitwise_or(covers_found, cover)
        # CASE 1: 울퉁불퉁한 변 → 깊이(5~95% 폭)를 적는다
        if is_rough:
            low, high = np.percentile(profile, [5, 95])
            rough[side] = round(float(high - low), 1)
        # CASE 2: 종이 끝보다 바깥에 놓인 변 → 들어간 깊이(가운데 값)를 적는다
        else:
            overhang[side] = round(float(-np.median(profile)), 1)
    # CASE: 바꿀 변이 없음
    if not rough and not overhang:
        return detection, {}, {}
    zone_paper = cv2.bitwise_and(zones, cv2.bitwise_not(covers_found))
    paper = cv2.bitwise_or(cv2.bitwise_and(detection.paper_mask, cv2.bitwise_not(zones)), zone_paper)
    # 울퉁불퉁한 변은 그림자로 보지 않는다: 어두운 덮개가 들어간 곳마다 보이면 그 변 안쪽이 그림자 띠로 잡히고,
    # 띠 안 잔 들쭉날쭉이 글자로 보여 자르기가 덮개를 남겼다. 픽셀마다 가른 종이 끝이 그 띠를 대신한다
    changed = set(rough) | set(overhang)
    sides = dict(detection.sides)
    for side in changed:
        sides[side] = replace(sides[side], has_shadow=False, shadow_width_mm=0.0, shadow_outer_line=None)
    return replace(
        detection,
        paper_mask=paper,
        component_mask=cv2.bitwise_or(cv2.bitwise_and(detection.component_mask, cv2.bitwise_not(zones)), zone_paper),
        sides=sides,
        edge_band_masks={side: band for side, band in detection.edge_band_masks.items() if side not in changed},
        transition_band_masks={side: band for side, band in detection.transition_band_masks.items() if side not in changed},
        rough_sides=tuple(rough),
        rough_zone_mask=zones,
    ), rough, overhang

