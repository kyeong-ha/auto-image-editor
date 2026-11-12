"""기울기 기준 정하기.

우선순위:
1. 경계선(그림자)이 있는 변
2. 평행한 두 변 (윗변·아랫변 또는 왼쪽·오른쪽 변)
3. 서로 수직인 이웃한 두 변 (설정으로 끌 수 있음. 문서가 이미지 끝에 걸려 두 변만 보일 때 대비)
4. 넘버링 글자줄 (넘버링을 먼저 읽어야 하므로 pipeline에서 처리)
5. 가장 길고 곧은 변 (최후 수단, 검수 대상)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .settings import Settings

BASIS_SHADOW = "경계선"
BASIS_PARALLEL = "평행한 두 변"
BASIS_ADJACENT = "수직인 두 변"
BASIS_NUMBERING = "넘버링"
BASIS_LONGEST = "가장 긴 변"
BASIS_NONE = "기준 없음"
BASIS_SECOND_SEARCH = "2차 탐색 모델"
BASIS_WHOLE_IMAGE = "이미지 전체"  # 종이와 덮개 색이 같아 외곽을 못 찾아 이미지 전체를 문서로 봄 (기울기 0)

SIDE_NAMES_KO = {"top": "위", "bottom": "아래", "left": "왼쪽", "right": "오른쪽"}


@dataclass
class AngleDecision:
    """기울기 결정 결과."""

    angle_deg: float  # 종이 기울기 (바로잡을 때는 이 값의 반대로 돌린다)
    basis: str  # 어떤 기준으로 정했는지
    detail: str  # 사람이 읽을 설명
    reliable: bool  # 검수 없이 믿을 만한지


def weighted_angle(side_lines: list) -> float:
    """여러 변의 기울기를 변 길이로 가중 평균한다."""
    weights = np.array([side_line.span_mm for side_line in side_lines])
    angles = np.array([side_line.angle_deg for side_line in side_lines])
    return float((weights * angles).sum() / weights.sum())


def choose_angle_from_sides(sides: dict, settings: Settings) -> AngleDecision | None:
    """종이의 변들로 기울기를 정한다. 변으로 정할 수 없으면 None (넘버링 기준으로 넘어감)."""
    valid = {side: side_line for side, side_line in sides.items() if side_line.valid}
    tolerance = settings.parallel_tolerance_deg

    # 1순위: 경계선(그림자)
    shadow_sides = [side_line for side_line in valid.values() if side_line.has_shadow]
    # CASE: 그림자가 있는 곧은 변이 있음 → 가장 긴 그림자 변을 기준으로
    if shadow_sides:
        best = max(shadow_sides, key=lambda side_line: side_line.span_mm)
        return AngleDecision(best.angle_deg, BASIS_SHADOW, f"{SIDE_NAMES_KO[best.side]} 변 경계선", True)

    # 2순위: 평행한 두 변 (둘 다 해당하면 더 평행한 쌍)
    pair_candidates = []
    for first, second in (("top", "bottom"), ("left", "right")):
        # CASE: 두 변 모두 기준으로 쓸 수 있을 때만 비교
        if first in valid and second in valid:
            difference = abs(valid[first].angle_deg - valid[second].angle_deg)
            # CASE: 각도 차이가 허용값 이하 → 기준 후보
            if difference <= tolerance:
                pair_candidates.append((difference, first, second))
    # CASE: 평행한 쌍이 있음 → 가장 평행한 쌍 사용
    if pair_candidates:
        difference, first, second = min(pair_candidates)
        angle = weighted_angle([valid[first], valid[second]])
        detail = f"{SIDE_NAMES_KO[first]}·{SIDE_NAMES_KO[second]} 변 (각도 차이 {difference:.2f}°)"
        return AngleDecision(angle, BASIS_PARALLEL, detail, True)

    # 3순위: 서로 수직인 이웃한 두 변
    if settings.use_adjacent_sides:
        adjacent_candidates = []
        for first in ("top", "bottom"):
            for second in ("left", "right"):
                # CASE: 두 변 모두 기준으로 쓸 수 있을 때만 비교
                if first in valid and second in valid:
                    difference = abs(valid[first].angle_deg - valid[second].angle_deg)
                    # CASE: 각도 차이가 허용값 이하 → 기준 후보
                    if difference <= tolerance:
                        adjacent_candidates.append((difference, first, second))
        # CASE: 수직인 이웃 변 쌍이 있음 → 가장 직각에 가까운 쌍 사용
        if adjacent_candidates:
            difference, first, second = min(adjacent_candidates)
            angle = weighted_angle([valid[first], valid[second]])
            detail = f"{SIDE_NAMES_KO[first]}·{SIDE_NAMES_KO[second]} 변 (직각에서 {difference:.2f}° 차이)"
            return AngleDecision(angle, BASIS_ADJACENT, detail, True)
    return None


def choose_longest_side(sides: dict, fallback_angle: float) -> AngleDecision:
    """최후 수단: 가장 길고 곧은 변. 그마저 없으면 대략적인 기울기를 쓴다."""
    candidates = [side_line for side_line in sides.values() if side_line.inlier_ratio >= 0.3]
    # CASE 1: 쓸 만한 변이 하나라도 있음
    if candidates:
        best = max(candidates, key=lambda side_line: side_line.span_mm * side_line.inlier_ratio)
        return AngleDecision(best.angle_deg, BASIS_LONGEST, f"{SIDE_NAMES_KO[best.side]} 변", False)
    # CASE 2: 변을 하나도 못 찾음
    return AngleDecision(fallback_angle, BASIS_NONE, "외곽선 전체 방향", False)
