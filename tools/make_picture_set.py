"""그림·사진 문서 진단 세트 만들기 (2026-11-03).

2차 탐색 모델(설계 3-2)로도 풀지 못한 2장, 그와 비슷한 경우, 비슷하지만 다른 경우, 종이 전체가 흑백 풍경 사진인 경우,
그 밖의 여러 경우를 묶음(폴더)별로 만든다. 묶음마다 tools.evaluate로 채점해 어떤 경우에 정확도가 떨어지는지 본다.

묶음:
    A_unsolved     풀지 못한 2장을 같은 시드로 그대로 (그림 문서 varied 107번 세트 114번, 미농지 hard_mino 72번 세트 144번)
    B_like_picture A와 비슷한 그림 문서: 회색·흰·베이지 종이 + 하늘 색과 비슷한 회색 덮개 + 흑백 풍경 그림, 이미지 끝에 걸린 변
    C_like_mino    A와 비슷한 미농지: 미농지와 아주 비슷한 덮개, 고르지 않은 조명, 흐린 스캔, 이웃한 두 변이 이미지 끝에 걸림
    D_like_other   비슷하지만 다른 경우: 어두운 덮개 + 종이 끝까지 닿는 그림, 미농지 위 그림, 흰 덮개 위 흰 종이 + 그림,
                   큰 표·그래프·서식, 미농지 + 사진·손글씨, 그림 + 그림자
    E_photo        종이 전체가 흑백 풍경 사진 (사진 밝기 3가지 × 덮개 6가지, 일부는 흰 테두리·넘버링 라벨·그림자·잘린 변)
    F_diverse      그 밖의 여러 경우: 인쇄된 테두리 선, 머리글 띠, 가로 문서, 작은 문서, 사진 사각형, 포스트잇 + 그림,
                   어두운 색 종이, 종이 끝에서 잘린 표, 흰 덮개 위 흰 종이 + 테두리 선, 그림자 + 테두리 선

만들어지는 것:
    출력폴더/A_unsolved/A_unsolved_00.jpg, A_unsolved_00.json ...   ← 묶음 폴더마다 tools.evaluate --data 로 채점

사용법:
    python -m tools.make_picture_set --out 그림진단 [--groups A_unsolved E_photo] [--workers 4]
"""

from __future__ import annotations

import argparse
import random
from multiprocessing import Pool
from pathlib import Path

from tools.make_synthetic import (
    BACKGROUND_COLORS,
    PAPER_COLORS,
    RANDOM_BACKGROUND_COLOR_NAMES,
    SampleOptions,
    color_distance_lab,
    generate_sample,
    make_mino,
    random_hard_options,
    random_varied_options,
    save_sample,
)

A4 = (210.0, 297.0)
B5 = (182.0, 257.0)
A4_LANDSCAPE = (297.0, 210.0)
MIN_PAPER_COVER_DELTA_E = 8  # 무작위 세트와 같이, 종이와 덮개 색은 이만큼 다르게 고른다 (흰 덮개 위 흰 종이 경우는 빼고)


def pick_cover(options: SampleOptions, cover_names: list, rng: random.Random) -> None:
    """종이 색과 충분히 다른(ΔE 8 이상) 덮개 색을 고른다. 끝내 못 고르면 마지막에 고른 색을 쓴다."""
    for _ in range(50):
        options.background_color_name = rng.choice(cover_names)
        distance = color_distance_lab(PAPER_COLORS[options.paper_color_name], BACKGROUND_COLORS[options.background_color_name])
        # CASE: 종이와 덮개 색이 충분히 다름 → 확정
        if distance >= MIN_PAPER_COVER_DELTA_E:
            break
    options.low_contrast = distance < 20


def random_angle(rng: random.Random, large_ratio: float = 0.3, large_max: float = 20.0) -> float:
    """기울기를 정한다: 대부분 ±5° 안, large_ratio 비율만큼은 5°~large_max°."""
    # CASE: 작게 기울임
    if rng.random() >= large_ratio:
        return rng.uniform(-5, 5)
    # CASE: 크게 기울임
    return rng.choice([-1, 1]) * rng.uniform(5, large_max)


def random_paper_size(rng: random.Random) -> tuple:
    """종이 크기를 정한다 (A4 / B5 / 그 밖의 크기)."""
    choice = rng.random()
    # CASE: A4
    if choice < 0.45:
        return A4
    # CASE: B5
    if choice < 0.8:
        return B5
    # CASE: 그 밖의 크기
    return (rng.uniform(150, 215), rng.uniform(200, 300))


def unsolved_options(index: int) -> tuple:
    """풀지 못한 2장을 원래 세트의 시드·옵션 그대로 만든다. 돌려주는 값: (옵션, 이미지 시드)"""
    # CASE 1: 그림 문서 (varied 세트 시드 107, 114번)
    if index == 0:
        seed = 107 * 100000 + 114
        return random_varied_options(114, random.Random(seed)), seed
    # CASE 2: 미농지 (hard 미농지 세트 시드 72, 144번). make_mino는 같은 난수 흐름에서 이어 부른다
    seed = 72 * 100000 + 144
    sample_rng = random.Random(seed)
    options = random_hard_options(144, sample_rng)
    return make_mino(options, sample_rng), seed


def like_picture_options(index: int, rng: random.Random) -> SampleOptions:
    """풀지 못한 그림 문서(회색 종이 + 중간 회색 덮개 + 흑백 풍경 그림 + 두 변이 이미지 끝에 걸림)와 비슷한 경우.

    그림 위쪽 하늘(밝기 110~220)이 덮개(중간 회색 160·밝은 회색 214·푸른 회색)와 비슷해, 그림 둘레 종이 여백과 덮개를 헷갈리기 쉽다.
    """
    options = SampleOptions(content_style="scenery", paper_size_mm=random_paper_size(rng))
    options.paper_color_name = rng.choice(["gray", "gray", "white", "beige"])
    pick_cover(options, ["mid_gray", "mid_gray", "light_gray", "blue_gray"], rng)
    options.angle_deg = random_angle(rng, 0.3, 12)
    options.cut_sides = rng.choice([[], ["bottom"], ["bottom", "right"], ["top"], ["top", "left"], ["bottom", "left"], ["right"]])
    options.edge_text = rng.random() < 0.5
    # CASE: 40%는 그림이 위·왼쪽·오른쪽 중 1~2개 변의 종이 끝까지 닿음
    if rng.random() < 0.4:
        options.picture_bleed_sides = tuple(rng.sample(["top", "left", "right"], rng.choice([1, 2])))
    options.jpeg_quality = rng.randint(80, 95)
    return options


def like_mino_options(index: int, rng: random.Random) -> SampleOptions:
    """풀지 못한 미농지(미농지와 비슷한 덮개, 조명, 흐림, 위·왼쪽이 이미지 끝에 걸림, 손글씨·헷갈리는 숫자)와 비슷한 경우."""
    options = SampleOptions(paper_size_mm=rng.choice([B5, A4]), paper_color_name="mino", low_contrast=True, fibers=True)
    options.background_color_name = rng.choice(["mino_similar", "mino_very_similar"])
    options.paper_opacity = rng.uniform(0.85, 0.92)
    options.show_through = rng.random() < 0.5
    options.shape = rng.choice(["rect", "rect", "torn_small", "nick"])
    options.cut_sides = rng.choice([["top", "left"], ["top", "left"], ["top", "right"], ["bottom", "left"], ["top"], ["left"]])
    options.angle_deg = rng.uniform(-3, 3)
    # CASE: 80%는 고르지 않은 조명
    if rng.random() < 0.8:
        options.lighting = rng.uniform(0.15, 0.35)
    # CASE: 70%는 초점이 맞지 않은 흐린 스캔
    if rng.random() < 0.7:
        options.extra_blur = rng.uniform(1.0, 2.0)
    options.handwriting = rng.random() < 0.5
    options.distractor_number = rng.random() < 0.4
    options.jpeg_quality = rng.randint(80, 95)
    return options


def like_other_options(index: int, rng: random.Random) -> SampleOptions:
    """풀지 못한 2장과 비슷하지만 다른 경우를 번호 순서대로 돌려 만든다 (6가지)."""
    kind = index % 6
    options = SampleOptions(paper_size_mm=random_paper_size(rng), angle_deg=random_angle(rng, 0.25, 15), jpeg_quality=rng.randint(80, 95))
    # CASE 1: 어두운 덮개 + 그림이 1~2개 변의 종이 끝까지 닿음 (종이 끝 안쪽 그림 색이 덮개와 비슷할 수 있음)
    if kind == 0:
        options.content_style = "scenery"
        options.paper_color_name = rng.choice(["white", "beige"])
        pick_cover(options, ["dark_gray", "black"], rng)
        options.picture_bleed_sides = tuple(rng.sample(["top", "left", "right"], rng.choice([1, 2])))
        options.cut_sides = rng.choice([[], [], ["bottom"]])
    # CASE 2: 미농지 위 흑백 풍경 그림 (덮개는 미농지와 비슷하거나 흰색·밝은 회색)
    elif kind == 1:
        options.content_style = "scenery"
        options.paper_color_name = "mino"
        options.background_color_name = rng.choice(["mino_similar", "mino_very_similar", "white", "light_gray"])
        options.low_contrast = True
        options.paper_opacity = rng.uniform(0.85, 0.92)
        options.fibers = True
        options.cut_sides = rng.choice([[], ["top"], ["top", "left"]])
    # CASE 3: 흰 덮개 위 흰 종이 + 흑백 풍경 그림 (절반은 한 변 그림자)
    elif kind == 2:
        options.content_style = "scenery"
        options.paper_color_name = "white_plain"
        options.background_color_name = "white_same"
        options.cover_gradient = 0.25
        options.low_contrast = True
        # CASE: 절반은 한 변에 그림자 (그 변만 보인다)
        if rng.random() < 0.5:
            options.shadow_side = rng.choice(["top", "bottom", "left", "right"])
    # CASE 4: 종이 대부분을 차지하는 표·그래프·서식 + 그림 문서와 같은 회색 종이·덮개 + 잘린 변
    elif kind == 3:
        options.content_style = rng.choice(["table", "chart", "form"])
        options.language = "korean" if rng.random() < 0.5 else "latin"
        options.paper_color_name = rng.choice(["gray", "white"])
        pick_cover(options, ["mid_gray", "light_gray"], rng)
        options.cut_sides = rng.choice([[], ["bottom", "right"], ["top", "left"]])
    # CASE 5: 미농지 + 사진 사각형·손글씨가 종이 끝 가까이 + 잘린 변
    elif kind == 4:
        options.paper_color_name = "mino"
        options.background_color_name = rng.choice(["mino_similar", "mino_very_similar"])
        options.low_contrast = True
        options.paper_opacity = rng.uniform(0.85, 0.92)
        options.fibers = True
        options.photo_block = True
        options.handwriting = rng.random() < 0.6
        options.cut_sides = rng.choice([[], ["top"], ["top", "left"], ["bottom", "right"]])
    # CASE 6: 흑백 풍경 그림 + 한 변 그림자(종이 안쪽까지 걸치기도 함) + 잘린 변
    else:
        options.content_style = "scenery"
        options.paper_color_name = rng.choice(["white", "beige", "gray"])
        pick_cover(options, RANDOM_BACKGROUND_COLOR_NAMES, rng)
        options.shadow_side = rng.choice(["top", "bottom", "left", "right"])
        options.shadow_on_paper = rng.random() < 0.3
        options.shadow_inside_mm = rng.uniform(1.8, 3.0) if options.shadow_on_paper else 0.0
        options.cut_sides = rng.choice([[], ["bottom"], ["top", "right"]])
    return options


PHOTO_TONES = ("normal", "dark", "bright")


def photo_options(index: int, rng: random.Random) -> SampleOptions:
    """종이 전체가 흑백 풍경 사진인 문서. 덮개 6가지 × 사진 밝기 3가지를 번호 순서대로 돌리고 나머지는 무작위로 섞는다."""
    options = SampleOptions(content_style="photo", paper_color_name="white", jpeg_quality=rng.randint(80, 95))
    options.background_color_name = RANDOM_BACKGROUND_COLOR_NAMES[index % len(RANDOM_BACKGROUND_COLOR_NAMES)]
    options.photo_tone = PHOTO_TONES[(index // len(RANDOM_BACKGROUND_COLOR_NAMES)) % len(PHOTO_TONES)]
    size_choice = rng.random()
    # CASE: 종이 크기 (A4 / B5 / 가로 A4 / 그 밖의 크기)
    if size_choice < 0.5:
        options.paper_size_mm = A4
    # B5
    elif size_choice < 0.75:
        options.paper_size_mm = B5
    # 가로 A4
    elif size_choice < 0.9:
        options.paper_size_mm = A4_LANDSCAPE
    # 그 밖의 크기
    else:
        options.paper_size_mm = (rng.uniform(150, 215), rng.uniform(200, 300))
    options.angle_deg = random_angle(rng, 0.3, 20)
    # CASE: 30%는 사진 둘레에 흰 테두리 (3~10mm)
    if rng.random() < 0.3:
        options.photo_border_mm = rng.uniform(3, 10)
    options.stamp_label = rng.random() < 0.4
    # CASE: 20%는 1~2개 변이 이미지 끝에 걸림
    if rng.random() < 0.2:
        first = rng.choice(["top", "bottom"])
        options.cut_sides = [first] if rng.random() < 0.5 else [first, rng.choice(["left", "right"])]
    # CASE: 20%는 한 변에 그림자
    if rng.random() < 0.2:
        options.shadow_side = rng.choice(["top", "bottom", "left", "right"])
    options.low_contrast = color_distance_lab(PAPER_COLORS["white"], BACKGROUND_COLORS[options.background_color_name]) < 20
    return options


def diverse_options(index: int, rng: random.Random) -> SampleOptions:
    """그 밖의 여러 경우를 번호 순서대로 돌려 만든다 (10가지)."""
    kind = index % 10
    options = SampleOptions(paper_size_mm=random_paper_size(rng), angle_deg=random_angle(rng, 0.3, 20), jpeg_quality=rng.randint(80, 95))
    options.paper_color_name = rng.choice(["white", "white", "beige", "gray"])
    pick_cover(options, RANDOM_BACKGROUND_COLOR_NAMES, rng)
    # CASE 1: 종이 끝 안쪽 2.5~10mm의 인쇄된 굵은 테두리 선 (상장·증서)
    if kind == 0:
        options.printed_frame = True
        options.language = "korean" if rng.random() < 0.5 else "latin"
    # CASE 2: 위쪽 종이 끝까지 닿는 어두운 머리글 띠 (덮개도 어두운 경우를 섞는다)
    elif kind == 1:
        options.header_bar = True
        pick_cover(options, ["dark_gray", "black", "mid_gray", "white"], rng)
    # CASE 3: 가로로 긴 문서 (본문 또는 표)
    elif kind == 2:
        options.paper_size_mm = A4_LANDSCAPE
        options.content_style = rng.choice(["text", "table"])
    # CASE 4: 작은 문서 (영수증처럼 좁고 긴 종이 또는 A5)
    elif kind == 3:
        options.paper_size_mm = (rng.uniform(70, 90), rng.uniform(150, 220)) if rng.random() < 0.5 else (148.0, 210.0)
    # CASE 5: 사진 사각형이 있는 문서 + 잘린 변
    elif kind == 4:
        options.photo_block = True
        options.cut_sides = rng.choice([[], ["top"], ["bottom", "right"]])
    # CASE 6: 포스트잇이 붙은 그림 문서
    elif kind == 5:
        options.content_style = "scenery"
        options.postit = True
    # CASE 7: 어두운 색 종이(갈색·주황색) + 어두운 덮개 + 그래프·서식
    elif kind == 6:
        options.paper_color_name = rng.choice(["brown", "orange"])
        pick_cover(options, ["black", "dark_gray", "mid_gray"], rng)
        options.content_style = rng.choice(["chart", "form"])
    # CASE 8: 원본 자체가 표·글줄이 종이 끝에서 잘린 문서 + 잘린 변
    elif kind == 7:
        options.content_bleed = True
        options.cut_sides = rng.choice([[], ["bottom"], ["top", "left"]])
    # CASE 9: 흰 덮개 위 흰 종이 + 인쇄된 테두리 선 (테두리 선이 종이 끝처럼 보임)
    elif kind == 8:
        options.paper_color_name = "white_plain"
        options.background_color_name = "white_same"
        options.cover_gradient = 0.25
        options.low_contrast = True
        options.printed_frame = True
    # CASE 10: 한 변 그림자 + 인쇄된 테두리 선
    else:
        options.printed_frame = True
        options.shadow_side = rng.choice(["top", "bottom", "left", "right"])
    return options


# 묶음 이름: (만들 장수, 시드, 옵션 함수)
GROUPS = {
    "A_unsolved": (2, 0, None),
    "B_like_picture": (40, 301, like_picture_options),
    "C_like_mino": (40, 302, like_mino_options),
    "D_like_other": (48, 303, like_other_options),
    "E_photo": (72, 304, photo_options),
    "F_diverse": (60, 305, diverse_options),
}


def make_one(job: tuple) -> str:
    """묶음 하나의 한 장을 만들어 저장하고 파일 이름을 돌려준다."""
    out_dir, group, index = job
    count, group_seed, option_function = GROUPS[group]
    # CASE 1: 풀지 못한 2장 → 원래 세트의 옵션·시드 그대로
    if option_function is None:
        options, sample_seed = unsolved_options(index)
    # CASE 2: 다른 묶음 → 묶음 시드와 번호로 정한 난수로 옵션을 정한다
    else:
        sample_seed = group_seed * 100000 + index
        options = option_function(index, random.Random(sample_seed))
    image, truth = generate_sample(options, sample_seed)
    path = Path(out_dir) / group / f"{group}_{index:02d}.jpg"
    save_sample(image, truth, path, options.jpeg_quality)
    return path.name


def main() -> None:
    """명령줄 인자를 받아 그림·사진 문서 진단 세트를 묶음 폴더별로 만든다."""
    parser = argparse.ArgumentParser(description="그림·사진 문서 진단 세트 만들기")
    parser.add_argument("--out", required=True, help="출력 폴더 (묶음마다 하위 폴더가 생긴다)")
    parser.add_argument("--groups", nargs="*", default=list(GROUPS), help="만들 묶음 이름 (기본: 전부)")
    parser.add_argument("--workers", type=int, default=4, help="동시에 만들 장수")
    args = parser.parse_args()

    jobs = []
    for group in args.groups:
        (Path(args.out) / group).mkdir(parents=True, exist_ok=True)
        jobs += [(args.out, group, index) for index in range(GROUPS[group][0])]
    with Pool(args.workers) as pool:
        for name in pool.imap_unordered(make_one, jobs):
            print(name, flush=True)


if __name__ == "__main__":
    main()
