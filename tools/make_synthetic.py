"""합성 스캔 이미지 생성기.

실제 스캔 파일(개인정보)을 쓰지 않고 알고리즘을 개발·검증하기 위해
가짜 문서를 스캔한 것처럼 보이는 이미지를 만든다.
이미지마다 정답 정보(기울기, 종이 외곽, 글자 위치, 넘버링 값과 위치)를 JSON으로 함께 저장한다.

사용법:
    python -m tools.make_synthetic --out 출력폴더 --count 120 --seed 1
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DPI = 300
PX_PER_MM = DPI / 25.4

# 글꼴: 리눅스(DejaVu)와 Windows(기본 글꼴) 모두에서 동작하도록 (리눅스 이름, Windows 이름) 쌍으로 둔다
FONT_FOLDERS = [Path("/usr/share/fonts/truetype/dejavu"), Path("C:/Windows/Fonts")]
BODY_FONT_FILES = [("DejaVuSans.ttf", "arial.ttf"), ("DejaVuSerif.ttf", "times.ttf"), ("DejaVuSansMono.ttf", "cour.ttf")]
STAMP_FONT_FILES = [("DejaVuSansMono-Bold.ttf", "courbd.ttf"), ("DejaVuSans-Bold.ttf", "arialbd.ttf"), ("DejaVuSansMono.ttf", "cour.ttf")]


def font_path(names: tuple) -> str:
    """글꼴 파일 경로를 찾는다 (리눅스 → Windows 순서)."""
    for folder in FONT_FOLDERS:
        for name in names:
            # CASE: 글꼴 파일을 찾음
            if (folder / name).exists():
                return str(folder / name)
    raise FileNotFoundError(f"글꼴을 찾을 수 없습니다: {names}")

FAKE_WORDS = (
    "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor "
    "incididunt ut labore et dolore magna aliqua enim ad minim veniam quis nostrud "
    "exercitation ullamco laboris nisi aliquip ex ea commodo consequat duis aute irure "
    "in reprehenderit voluptate velit esse cillum fugiat nulla pariatur excepteur sint "
    "occaecat cupidatat non proident sunt culpa qui officia deserunt mollit anim id est "
    "2019 2020 2021 No. 12 345 6789 A-1 B-2 total date name"
).split()

# 종이 색 후보 (RGB): 흰색, 베이지색, 주황색, 갈색, 회색, 미농지(얇고 반투명한 연한 미색 종이)
PAPER_COLORS = {
    "white": (244, 243, 238),
    "beige": (226, 214, 186),
    "orange": (238, 170, 96),
    "brown": (176, 134, 92),
    "gray": (190, 190, 186),
    "mino": (240, 237, 227),
    # 오래되어 누렇게 빛바랜 미농지 (사전 테스트용, 무작위 세트에서는 고르지 않는다)
    "mino_faded": (233, 222, 192),
}

# 여백(스캐너 덮개) 색 후보 (RGB)
BACKGROUND_COLORS = {
    "white": (248, 248, 246),
    "light_gray": (214, 214, 210),
    "mid_gray": (160, 160, 158),
    "dark_gray": (78, 78, 80),
    "black": (22, 22, 24),
    "blue_gray": (150, 160, 175),
    # 미농지와 비슷한 여백 색 (미농지를 통해 비친 뒤의 색 차이 ΔE: 약 6 / 약 4.5)
    "mino_similar": (220, 217, 205),
    "mino_very_similar": (226, 223, 212),
}

# 무작위 세트에서 고르는 색 (미농지 관련 색은 --mino 옵션으로만 쓴다.
# 이 목록을 바꾸면 같은 시드로 만든 기존 검증 세트가 달라지므로 그대로 둔다)
RANDOM_PAPER_COLOR_NAMES = ["white", "beige", "orange", "brown", "gray"]
RANDOM_BACKGROUND_COLOR_NAMES = ["white", "light_gray", "mid_gray", "dark_gray", "black", "blue_gray"]
MINO_BACKGROUND_COLOR_NAMES = ["mino_similar", "mino_very_similar", "white", "light_gray"]

# 색을 무작위로 조금 바꿀 때의 폭: 미농지 관련 색은 색 차이가 정해 둔 만큼 유지되도록 작게 바꾼다
MINO_COLOR_JITTER = 2
DEFAULT_COLOR_JITTER = 6

# 포스트잇 색 후보 (RGB)
POSTIT_COLORS = [(250, 236, 110), (250, 170, 200), (170, 235, 160), (150, 200, 245)]


def mm_to_px(mm: float) -> float:
    """밀리미터를 300dpi 기준 픽셀로 바꾼다."""
    return mm * PX_PER_MM


def color_distance_lab(rgb_a, rgb_b) -> float:
    """두 RGB 색의 Lab 색공간 거리(사람 눈이 느끼는 색 차이에 가까움)를 구한다."""
    pixels = np.array([[rgb_a, rgb_b]], dtype=np.uint8)
    lab = cv2.cvtColor(pixels, cv2.COLOR_RGB2LAB).astype(np.float32)[0]
    lab[:, 0] *= 100.0 / 255.0
    lab[:, 1:] -= 128.0
    return float(np.linalg.norm(lab[0] - lab[1]))


def jitter_color(rgb, rng: random.Random, amount: int) -> tuple:
    """색을 무작위로 조금 바꾼다."""
    return tuple(int(np.clip(c + rng.randint(-amount, amount), 0, 255)) for c in rgb)


def color_jitter_amount(color_name: str) -> int:
    """색 이름에 맞는 무작위 변화 폭을 돌려준다."""
    # CASE 1: 미농지 또는 미농지와 비슷한 여백 색 → 정해 둔 색 차이가 유지되도록 조금만 바꾼다
    if color_name.startswith("mino"):
        return MINO_COLOR_JITTER
    # CASE 2: 그 밖의 색
    return DEFAULT_COLOR_JITTER


@dataclass
class SampleOptions:
    """합성 이미지 한 장의 특징 설정."""

    paper_size_mm: tuple = (210.0, 297.0)
    paper_color_name: str = "white"
    background_color_name: str = "mid_gray"
    angle_deg: float = 0.0
    # rect / trapezoid_tb(윗변·아랫변 평행) / trapezoid_lr(좌·우변 평행) / torn(크게 찢어진 모서리)
    # / torn_small(살짝 찢어진 모서리) / nick(변 가운데가 살짝 찢겨 파인 홈)
    shape: str = "rect"
    wing_text: bool = False  # 사다리꼴 날개 부분에 글자 넣기
    edge_text: bool = False  # 종이 끝 가까이에 글자 넣기
    shadow_side: str | None = None  # 그림자가 생기는 변 (top/bottom/left/right)
    shadow_on_paper: bool = False  # 그림자가 종이 안쪽까지 걸치고 그 아래 글자가 있음
    shadow_inside_mm: float = 0.0  # 종이 안쪽으로 걸친 그림자 폭
    cut_sides: list = field(default_factory=list)  # 이미지 끝에 걸려 여백이 없는 변
    postit: bool = False
    overlap: bool = False
    stamp_position: str = "bottom_right"
    stamp_faint: bool = False
    stamp_near_edge: bool = False
    dark_corner: bool = False
    low_contrast: bool = False
    jpeg_quality: int = 90
    # 미농지 특징
    paper_opacity: float = 1.0  # 1보다 작으면 반투명: 여백(덮개) 색이 종이를 통해 비친다
    fibers: bool = False  # 섬유 결·구름 무늬, 찢어진 곳의 보풀
    show_through: bool = False  # 뒷면 글자가 좌우 반전되어 옅게 비침
    # 추가 상황 (사전 테스트용). 기본값이면 아무것도 하지 않고 난수도 쓰지 않아 기존 세트가 그대로 만들어진다
    content_style: str = "text"  # text(본문 글) / table(표만 있는 문서)
    ink: str = "print"  # print(인쇄 글자) / pencil(연필 글씨: 옅은 회색, 줄이 조금씩 흔들리고 결이 거침)
    aged: bool = False  # 빛바램: 가장자리부터 누렇게 변색, 갈색 반점
    content_bleed: bool = False  # 원본 자체가 글자·표가 종이 끝에서 잘려 있음 (내용에 여백이 없음)
    outline_shadow: bool = False  # 네 변 모두에 얇은 경계선(그림자)
    fold_line: bool = False  # 가운데 가로로 접힌 자국
    punch_holes: bool = False  # 왼쪽 펀치 구멍 2개 (구멍으로 덮개가 보임)
    stain: bool = False  # 커피 얼룩
    staple: bool = False  # 왼쪽 위 스테이플러 심
    stamp_ink: str = "black"  # 넘버링 도장 잉크 색: black / red / blue


@dataclass
class PaperLayout:
    """종이 좌표계(기울기 0)에서 만든 종이 이미지와 정답 정보."""

    image: np.ndarray  # 종이 RGB 이미지
    alpha: np.ndarray  # 종이 모양 마스크 (0~255)
    polygon: np.ndarray  # 종이 외곽 다각형 (종이 좌표)
    word_boxes: list  # 글자 잉크 영역 사각형 목록 (각 4점, 종이 좌표)
    numbering_text: str | None
    numbering_box: np.ndarray | None  # 넘버링 잉크 영역 4점 (종이 좌표)
    numbering_hard: bool
    paper_rgb: tuple = (0, 0, 0)  # 글자를 넣기 전 종이 바탕색


def make_paper_polygon(width: float, height: float, options: SampleOptions, rng: random.Random) -> np.ndarray:
    """종이 모양 다각형을 만든다 (직사각형 / 사다리꼴 / 찢어짐)."""
    top_left = [0.0, 0.0]
    top_right = [width, 0.0]
    bottom_right = [width, height]
    bottom_left = [0.0, height]

    # CASE 1: 윗변·아랫변이 평행한 사다리꼴 → 위쪽 모서리를 안쪽으로 당겨 좌·우변을 기울게 한다
    if options.shape == "trapezoid_tb":
        top_left[0] += mm_to_px(rng.uniform(2, 9))
        top_right[0] -= mm_to_px(rng.uniform(0, 9))
        return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float64)

    # CASE 2: 좌·우변이 평행한 사다리꼴 → 왼쪽 모서리를 아래로 당겨 윗변·아랫변을 기울게 한다
    if options.shape == "trapezoid_lr":
        top_left[1] += mm_to_px(rng.uniform(2, 9))
        bottom_left[1] -= mm_to_px(rng.uniform(0, 9))
        return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float64)

    corners = [top_left, top_right, bottom_right, bottom_left]

    # CASE 3: 찢어진 문서 → 한 모서리를 들쭉날쭉하게 잘라낸다
    # (torn: 8~30mm 크게, torn_small: 3~8mm 살짝)
    if options.shape in ("torn", "torn_small"):
        stamp_corner = {"top_left": 0, "top_right": 1, "bottom_right": 2, "bottom_left": 3}.get(options.stamp_position)
        torn_corner = rng.choice([corner for corner in range(4) if corner != stamp_corner])
        # CASE: 살짝 찢어짐 → 얕게, 덜 들쭉날쭉하게
        if options.shape == "torn_small":
            depth_a = mm_to_px(rng.uniform(3, 8))
            depth_b = mm_to_px(rng.uniform(3, 8))
            jag_mm = 0.6
            steps = 10
        # CASE: 크게 찢어짐
        else:
            depth_a = mm_to_px(rng.uniform(8, 30))
            depth_b = mm_to_px(rng.uniform(8, 30))
            jag_mm = 1.5
            steps = 18
        points = []
        for index, corner in enumerate(corners):
            # CASE: 찢어지지 않은 모서리 → 그대로
            if index != torn_corner:
                points.append(corner)
                continue
            previous_corner = np.array(corners[index - 1])
            next_corner = np.array(corners[(index + 1) % 4])
            current = np.array(corner)
            start = current + (previous_corner - current) / np.linalg.norm(previous_corner - current) * depth_a
            end = current + (next_corner - current) / np.linalg.norm(next_corner - current) * depth_b
            inward = (previous_corner + next_corner) / 2 - current
            inward /= np.linalg.norm(inward)
            for step in range(steps + 1):
                ratio = step / steps
                point = start * (1 - ratio) + end * ratio
                # CASE: 양 끝점이 아닌 중간 점만 들쭉날쭉하게 흔든다
                if 0 < step < steps:
                    point = point + inward * rng.uniform(-1, 1) * mm_to_px(jag_mm)
                points.append(point.tolist())
        return np.array(points, dtype=np.float64)

    # CASE 4: 변 가운데가 살짝 찢겨 파인 홈 → 한 변의 가운데쯤에 폭 4~12mm, 깊이 2~5mm의 들쭉날쭉한 홈을 낸다
    if options.shape == "nick":
        nick_side = rng.randrange(4)  # 0: 위, 1: 오른쪽, 2: 아래, 3: 왼쪽 (모서리 순서대로 이어지는 변)
        side_start = np.array(corners[nick_side])
        side_end = np.array(corners[(nick_side + 1) % 4])
        side_length = np.linalg.norm(side_end - side_start)
        along_unit = (side_end - side_start) / side_length
        inward = np.array([-along_unit[1], along_unit[0]])  # 시계 방향으로 도는 변의 안쪽 방향
        nick_width = mm_to_px(rng.uniform(4, 12))
        nick_depth = mm_to_px(rng.uniform(2, 5))
        # 넘버링이 찍히는 모서리 근처를 피하려고 변 길이의 20~70% 구간에만 낸다
        nick_start = rng.uniform(0.2, 0.7) * side_length
        points = []
        for index, corner in enumerate(corners):
            points.append(corner)
            # CASE: 홈이 있는 변 → 이 모서리 다음에 홈의 점들을 넣는다
            if index == nick_side:
                steps = 9
                for step in range(steps + 1):
                    ratio = step / steps
                    depth = nick_depth * (1 - abs(2 * ratio - 1)) ** 0.8
                    # CASE: 양 끝점이 아닌 중간 점만 들쭉날쭉하게 흔든다
                    if 0 < step < steps:
                        depth *= rng.uniform(0.6, 1.0)
                    point = side_start + along_unit * (nick_start + nick_width * ratio) + inward * depth
                    points.append(point.tolist())
        return np.array(points, dtype=np.float64)

    # CASE 5: 일반 직사각형
    return np.array(corners, dtype=np.float64)


def torn_edge_points(polygon: np.ndarray, width: float, height: float) -> np.ndarray:
    """종이 다각형에서 찢어진 부분의 점(종이 직사각형 테두리 위에 있지 않은 점)을 돌려준다."""
    on_border = (
        (np.abs(polygon[:, 0]) < 0.5) | (np.abs(polygon[:, 0] - width) < 0.5)
        | (np.abs(polygon[:, 1]) < 0.5) | (np.abs(polygon[:, 1] - height) < 0.5)
    )
    return polygon[~on_border]


def add_mino_fibers(paper: np.ndarray, rng: random.Random) -> np.ndarray:
    """미농지의 구름 무늬(섬유가 몰린 곳과 성긴 곳)와 가는 섬유 결을 종이에 그린다."""
    height, width = paper.shape[:2]
    # 구름 무늬: 4mm 정도 크기의 밝기 얼룩
    cell = int(mm_to_px(4))
    cloud = np.array([[rng.random() for _ in range(width // cell + 2)] for _ in range(height // cell + 2)], dtype=np.float32)
    cloud = cv2.resize(cloud, (width, height), interpolation=cv2.INTER_CUBIC)
    delta = (cloud - 0.5) * 7

    # 섬유 결: 길이 2~12mm의 가늘고 조금 휜 선 (대부분 밝게, 일부 어둡게)
    bright_fibers = np.zeros((height, width), dtype=np.uint8)
    dark_fibers = np.zeros((height, width), dtype=np.uint8)
    fiber_count = int(width * height / mm_to_px(5) ** 2)
    for _ in range(fiber_count):
        x, y = rng.uniform(0, width), rng.uniform(0, height)
        direction = rng.uniform(0, np.pi)
        segment = mm_to_px(rng.uniform(2, 12)) / 4
        points = [(x, y)]
        for _ in range(4):
            direction += rng.uniform(-0.4, 0.4)
            x += np.cos(direction) * segment
            y += np.sin(direction) * segment
            points.append((x, y))
        # CASE: 80%는 밝은 섬유, 20%는 어두운 섬유
        target = bright_fibers if rng.random() < 0.8 else dark_fibers
        cv2.polylines(target, [np.round(np.array(points) * 16).astype(np.int32)], False, 255, 1, cv2.LINE_AA, shift=4)
    delta += (bright_fibers.astype(np.float32) - dark_fibers.astype(np.float32)) / 255.0 * rng.uniform(5, 8)
    delta = cv2.GaussianBlur(delta, (0, 0), 0.6)
    return np.clip(paper.astype(np.float32) + delta[..., None], 0, 255).astype(np.uint8)


def add_torn_fuzz(alpha: np.ndarray, torn_points: np.ndarray, rng: random.Random) -> None:
    """찢어진 가장자리에 바깥으로 삐져나온 미농지 보풀(가는 섬유)을 종이 모양 마스크에 그린다."""
    # CASE: 찢어진 곳이 없음
    if len(torn_points) < 2:
        return
    fuzz = np.zeros_like(alpha)
    for start, end in zip(torn_points[:-1], torn_points[1:]):
        segment_length = np.linalg.norm(end - start)
        for _ in range(int(segment_length / mm_to_px(0.4)) + 1):
            base = start + (end - start) * rng.random()
            direction = rng.uniform(0, 2 * np.pi)
            length = mm_to_px(rng.uniform(0.3, 1.5))
            tip = base + np.array([np.cos(direction), np.sin(direction)]) * length
            points = np.round(np.array([base, tip]) * 16).astype(np.int32)
            cv2.polylines(fuzz, [points], False, rng.randint(90, 200), 1, cv2.LINE_AA, shift=4)
    np.maximum(alpha, fuzz, out=alpha)


def add_show_through(paper: np.ndarray, width: int, height: int, rng: random.Random) -> np.ndarray:
    """뒷면에 인쇄된 글자가 좌우 반전되어 옅게 비치는 모습을 종이에 그린다."""
    back = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(back)
    font_px = int(mm_to_px(rng.uniform(2.6, 4.2)))
    font = ImageFont.truetype(font_path(rng.choice(BODY_FONT_FILES)), font_px)
    line_height = int(font_px * rng.uniform(1.5, 1.9))
    margin_x = mm_to_px(rng.uniform(15, 25))
    y = mm_to_px(rng.uniform(15, 30))
    while y < height - mm_to_px(35):
        x = margin_x
        while x < width - margin_x - font_px * 4:
            word = rng.choice(FAKE_WORDS)
            draw.text((x, y), word, font=font, fill=255)
            x += draw.textlength(word + " ", font=font)
        y += line_height
    # 종이를 지나며 번져 보이도록 흐리게 하고, 뒷면이라 좌우를 뒤집는다
    back_ink = cv2.GaussianBlur(np.array(back).astype(np.float32) / 255.0, (0, 0), 1.2)[:, ::-1]
    strength = rng.uniform(0.08, 0.16)
    ink_color = np.array([40, 40, 45], dtype=np.float32)
    paper_float = paper.astype(np.float32)
    weight = back_ink[..., None] * strength
    return np.clip(paper_float * (1 - weight) + ink_color * weight, 0, 255).astype(np.uint8)


def add_aging(paper: np.ndarray, rng: random.Random) -> np.ndarray:
    """오래되어 빛바랜 종이: 가장자리부터 누렇게 바래고, 고르지 않게 변색되며, 갈색 반점이 군데군데 생긴다."""
    height, width = paper.shape[:2]
    rows = np.arange(height, dtype=np.float32)
    columns = np.arange(width, dtype=np.float32)
    edge_distance = np.minimum(np.minimum(rows, height - 1 - rows)[:, None], np.minimum(columns, width - 1 - columns)[None, :])
    fade = np.clip(1 - edge_distance / mm_to_px(rng.uniform(12, 20)), 0, 1) ** 1.5
    # 고르지 않은 변색: 25mm 정도 크기의 큰 얼룩 무늬
    cell = int(mm_to_px(25))
    blotch = np.array([[rng.random() for _ in range(width // cell + 2)] for _ in range(height // cell + 2)], dtype=np.float32)
    blotch = cv2.resize(blotch, (width, height), interpolation=cv2.INTER_CUBIC)
    yellowing = fade * rng.uniform(0.6, 1.0) + np.clip(blotch, 0, 1) * 0.5
    tint = np.array([-6, -14, -34], dtype=np.float32)  # RGB: 파랑이 많이 빠져 누렇게 보인다
    aged = paper.astype(np.float32) + yellowing[..., None] * tint
    # 갈색 반점 (오래된 종이의 얼룩)
    spots = np.zeros((height, width), dtype=np.float32)
    for _ in range(rng.randint(4, 9)):
        center = (int(rng.uniform(0, width)), int(rng.uniform(0, height)))
        cv2.circle(spots, center, int(mm_to_px(rng.uniform(0.8, 3.0))), rng.uniform(0.3, 0.7), -1)
    spots = cv2.GaussianBlur(spots, (0, 0), mm_to_px(0.6))
    aged += spots[..., None] * np.array([-20, -35, -55], dtype=np.float32)
    return np.clip(aged, 0, 255).astype(np.uint8)


def punch_hole_centers(width: int, height: int) -> list:
    """왼쪽 펀치 구멍 2개의 중심 (종이 왼쪽 끝에서 12mm, 가운데에서 위아래로 40mm)."""
    return [(mm_to_px(12), height / 2 - mm_to_px(40)), (mm_to_px(12), height / 2 + mm_to_px(40))]


def add_fold_line(paper: np.ndarray, rng: random.Random) -> np.ndarray:
    """가운데 가로로 접혔다 편 자국: 가는 어두운 선과 그 양쪽의 약한 명암."""
    height, width = paper.shape[:2]
    center = height * rng.uniform(0.45, 0.55)
    slope = np.tan(np.radians(rng.uniform(-0.6, 0.6)))
    rows = np.arange(height, dtype=np.float32)[:, None]
    columns = np.arange(width, dtype=np.float32)[None, :]
    distance = (rows - (center + (columns - width / 2) * slope)) / mm_to_px(1.0)
    crease = -rng.uniform(12, 20) * np.exp(-(distance / 0.15) ** 2)
    shading = rng.uniform(4, 7) * np.tanh(distance / 1.5) * np.exp(-np.abs(distance) / 3)
    return np.clip(paper.astype(np.float32) + (crease + shading)[..., None], 0, 255).astype(np.uint8)


def add_coffee_stain(paper: np.ndarray, rng: random.Random) -> np.ndarray:
    """커피 얼룩: 가장자리가 진한 고리 모양의 옅은 갈색 얼룩 (종이 오른쪽 위 근처)."""
    height, width = paper.shape[:2]
    center = (int(width * rng.uniform(0.6, 0.85)), int(height * rng.uniform(0.15, 0.4)))
    radius = int(mm_to_px(rng.uniform(15, 25)))
    stain = np.zeros((height, width), dtype=np.float32)
    cv2.circle(stain, center, radius, 0.35, -1)
    cv2.circle(stain, center, radius, 1.0, max(2, int(mm_to_px(1.2))))
    stain = cv2.GaussianBlur(stain, (0, 0), mm_to_px(0.5)) * rng.uniform(0.25, 0.4)
    color = np.array([150, 100, 50], dtype=np.float32)
    paper_float = paper.astype(np.float32)
    return np.clip(paper_float * (1 - stain[..., None]) + color * stain[..., None], 0, 255).astype(np.uint8)


def add_staple(paper: np.ndarray, rng: random.Random) -> None:
    """왼쪽 위 모서리에 비스듬히 박힌 스테이플러 심 (회색 금속 선과 밝은 반사)."""
    center = np.array([mm_to_px(rng.uniform(7, 10)), mm_to_px(rng.uniform(7, 10))])
    angle = np.radians(rng.uniform(35, 55))
    half = np.array([np.cos(angle), -np.sin(angle)]) * mm_to_px(6)
    start, end = (center - half).astype(int), (center + half).astype(int)
    cv2.line(paper, tuple(int(v) for v in start), tuple(int(v) for v in end), (95, 98, 105), max(3, int(mm_to_px(0.7))), cv2.LINE_AA)
    cv2.line(paper, tuple(int(v) for v in start), tuple(int(v) for v in end), (190, 192, 198), 1, cv2.LINE_AA)


def add_pencil_grain(paper: np.ndarray, paper_rgb: tuple, text_color: tuple, rng: random.Random) -> np.ndarray:
    """연필 글씨의 거친 결: 글자 획의 일부를 종이 색 쪽으로 무작위로 옅게 한다."""
    difference = np.abs(paper.astype(np.int16) - np.array(text_color, dtype=np.int16)).max(axis=2)
    stroke = difference < 40
    noise = np.random.default_rng(rng.randint(0, 2**31)).random(paper.shape[:2]).astype(np.float32)
    lighten = np.where(stroke, noise * 0.45, 0)[..., None]
    paper_float = paper.astype(np.float32)
    return np.clip(paper_float + (np.array(paper_rgb, dtype=np.float32) - paper_float) * lighten, 0, 255).astype(np.uint8)


def polygon_mask(polygon: np.ndarray, width: int, height: int) -> np.ndarray:
    """다각형 내부를 255로 채운 마스크를 만든다 (가장자리는 부드럽게)."""
    mask = np.zeros((height, width), dtype=np.uint8)
    shift = 4
    points = np.round(polygon * (1 << shift)).astype(np.int32)
    cv2.fillPoly(mask, [points], 255, lineType=cv2.LINE_AA, shift=shift)
    return mask


def box_inside_mask(box: tuple, inside_mask: np.ndarray) -> bool:
    """글자 상자(x0, y0, x1, y1)가 마스크 안에 완전히 들어가는지 확인한다."""
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    height, width = inside_mask.shape
    # CASE: 종이 밖으로 나감
    if x0 < 0 or y0 < 0 or x1 >= width or y1 >= height:
        return False
    return bool(inside_mask[y0:y1 + 1, x0:x1 + 1].min() > 0)


def box_overlaps(box: tuple, other_boxes: list) -> bool:
    """글자 상자가 다른 상자들과 겹치는지 확인한다."""
    x0, y0, x1, y1 = box
    for ox0, oy0, ox1, oy1 in other_boxes:
        # CASE: 두 상자가 겹침
        if x0 < ox1 and ox0 < x1 and y0 < oy1 and oy0 < y1:
            return True
    return False


def box_corners(box: tuple) -> list:
    """(x0, y0, x1, y1) 상자를 네 꼭짓점 목록으로 바꾼다."""
    x0, y0, x1, y1 = box
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def make_stamp_text(rng: random.Random) -> str:
    """넘버링 문자열을 만든다 (숫자 3~5자리, 가끔 -숫자 1자리)."""
    digit_count = rng.choice([3, 4, 4, 5])
    number = rng.randint(1, 10 ** digit_count - 1)
    text = str(number).zfill(digit_count)
    # CASE: 30% 확률로 가지 번호(-숫자)를 붙인다
    if rng.random() < 0.3:
        text += f"-{rng.randint(1, 9)}"
    return text


def render_stamp_layer(text: str, options: SampleOptions, rng: random.Random) -> tuple:
    """넘버링 도장 잉크 레이어를 만든다.

    돌려주는 값: (잉크 농도 배열 0~1, 잉크 영역 네 꼭짓점(레이어 좌표), 잉크 색)
    """
    font_file = rng.choice(STAMP_FONT_FILES)
    digit_height_px = mm_to_px(rng.uniform(3.2, 5.0))
    font = ImageFont.truetype(font_path(font_file), int(digit_height_px * 1.35))

    probe = Image.new("L", (10, 10))
    left, top, right, bottom = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    pad = 20
    layer = Image.new("L", (right - left + pad * 2, bottom - top + pad * 2), 0)
    ImageDraw.Draw(layer).text((pad - left, pad - top), text, font=font, fill=255)
    ink = np.array(layer).astype(np.float32) / 255.0

    # 도장 잉크의 얼룩: 군데군데 옅어지거나 빠진 느낌을 낸다
    noise = np.array(
        [[rng.random() for _ in range(ink.shape[1] // 6 + 2)] for _ in range(ink.shape[0] // 6 + 2)],
        dtype=np.float32,
    )
    noise = cv2.resize(noise, (ink.shape[1], ink.shape[0]), interpolation=cv2.INTER_CUBIC)
    ink *= np.clip(0.55 + 0.6 * noise, 0.3, 1.0)

    # 사람이 찍은 도장이라 종이에 대해 조금 기울어 있다
    stamp_angle = rng.uniform(-2.5, 2.5)
    layer_h, layer_w = ink.shape
    rotation = cv2.getRotationMatrix2D((layer_w / 2, layer_h / 2), stamp_angle, 1.0)
    ink = cv2.warpAffine(ink, rotation, (layer_w, layer_h), flags=cv2.INTER_LINEAR)
    ink = cv2.GaussianBlur(ink, (0, 0), 0.8)

    # CASE 1: 잉크가 연한 도장 → 검정 잉크가 적게 묻어 옅게 찍힌다 (종이 색이 비쳐 보임)
    if options.stamp_faint:
        ink_color = np.array([rng.randint(15, 40)] * 3, dtype=np.float32)
        ink *= rng.uniform(0.35, 0.6)
    # CASE 2: 보통 검정 도장
    else:
        ink_color = np.array([rng.randint(12, 40)] * 3, dtype=np.float32)
    # CASE: 빨간 인주 도장 (RGB)
    if options.stamp_ink == "red":
        ink_color = np.array([196, 40, 52], dtype=np.float32)
    # CASE: 파란 잉크 도장 (RGB)
    elif options.stamp_ink == "blue":
        ink_color = np.array([40, 70, 170], dtype=np.float32)

    ink_points = np.argwhere(ink > 0.25)[:, ::-1].astype(np.float32)
    ink_corners = cv2.boxPoints(cv2.minAreaRect(ink_points)).astype(np.float64)
    return ink, ink_corners, ink_color


def stamp_on_paper(paper: np.ndarray, ink: np.ndarray, ink_color: np.ndarray, origin: tuple) -> None:
    """도장 잉크 레이어를 종이 이미지의 origin(왼쪽 위) 위치에 찍는다. 종이 밖으로 나간 부분은 버린다."""
    paper_h, paper_w = paper.shape[:2]
    layer_h, layer_w = ink.shape
    x0, y0 = origin
    paper_x0, paper_y0 = max(x0, 0), max(y0, 0)
    paper_x1, paper_y1 = min(x0 + layer_w, paper_w), min(y0 + layer_h, paper_h)
    # CASE: 도장이 종이와 전혀 겹치지 않음
    if paper_x1 <= paper_x0 or paper_y1 <= paper_y0:
        return
    alpha = ink[paper_y0 - y0:paper_y1 - y0, paper_x0 - x0:paper_x1 - x0, None]
    region = paper[paper_y0:paper_y1, paper_x0:paper_x1].astype(np.float32)
    paper[paper_y0:paper_y1, paper_x0:paper_x1] = np.clip(region * (1 - alpha) + ink_color * alpha, 0, 255).astype(np.uint8)


def choose_stamp_center(
    width: float,
    height: float,
    stamp_size: tuple,
    options: SampleOptions,
    rng: random.Random,
) -> tuple:
    """넘버링 도장을 찍을 위치(잉크 영역의 중심점)를 정한다. stamp_size는 실제 잉크 영역 크기."""
    stamp_w, stamp_h = stamp_size

    # CASE 1: 종이 끝에서 1mm보다 가까운 곳 (우측 하단 기준)
    if options.stamp_near_edge:
        gap = mm_to_px(rng.uniform(0.3, 0.8))
        # CASE: 오른쪽 끝에 붙임 (아니면 아래쪽 끝에 붙임)
        if rng.random() < 0.5:
            return (width - gap - stamp_w / 2, height - mm_to_px(rng.uniform(6, 15)) - stamp_h / 2)
        return (width - mm_to_px(rng.uniform(6, 15)) - stamp_w / 2, height - gap - stamp_h / 2)

    margin_x = mm_to_px(rng.uniform(6, 18)) + stamp_w / 2
    margin_y = mm_to_px(rng.uniform(5, 15)) + stamp_h / 2
    positions = {
        "bottom_right": (width - margin_x, height - margin_y),
        "bottom_left": (margin_x, height - margin_y),
        "top_right": (width - margin_x, margin_y),
        "top_left": (margin_x, margin_y),
        "bottom_center": (width / 2, height - margin_y),
    }
    return positions[options.stamp_position]


def build_paper(options: SampleOptions, rng: random.Random) -> PaperLayout:
    """기울기 0인 종이 좌표계에서 종이 이미지(배경색, 글자, 넘버링)를 만든다."""
    width_mm, height_mm = options.paper_size_mm
    width = int(round(mm_to_px(width_mm)))
    height = int(round(mm_to_px(height_mm)))

    paper_rgb = jitter_color(PAPER_COLORS[options.paper_color_name], rng, color_jitter_amount(options.paper_color_name))
    paper = np.empty((height, width, 3), dtype=np.uint8)
    paper[:] = paper_rgb

    # 종이 질감: 아주 약한 얼룩 무늬
    texture = np.array([[rng.random() for _ in range(width // 40 + 2)] for _ in range(height // 40 + 2)], dtype=np.float32)
    texture = cv2.resize(texture, (width, height), interpolation=cv2.INTER_CUBIC)
    paper = np.clip(paper.astype(np.float32) + (texture[..., None] - 0.5) * 8, 0, 255).astype(np.uint8)
    # CASE: 미농지 섬유 결
    if options.fibers:
        paper = add_mino_fibers(paper, rng)
    # CASE: 뒷면 글자 비침
    if options.show_through:
        paper = add_show_through(paper, width, height, rng)
    # CASE: 빛바랜 종이
    if options.aged:
        paper = add_aging(paper, rng)

    polygon = make_paper_polygon(width, height, options, rng)
    alpha = polygon_mask(polygon, width, height)
    # CASE: 펀치 구멍 → 구멍 자리는 종이가 없어 덮개가 보인다 (글자도 피해 간다)
    if options.punch_holes:
        for center in punch_hole_centers(width, height):
            cv2.circle(alpha, (int(center[0]), int(center[1])), int(mm_to_px(3)), 0, -1, cv2.LINE_AA)
    # CASE: 미농지가 찢어짐 → 찢어진 가장자리에 보풀을 그린다 (글자 영역 계산에는 넣지 않는다)
    fuzzy_alpha = alpha
    if options.fibers and options.shape in ("torn", "torn_small", "nick"):
        fuzzy_alpha = alpha.copy()
        add_torn_fuzz(fuzzy_alpha, torn_edge_points(polygon, width, height), rng)

    # 글자를 넣을 수 있는 영역: 종이 안쪽으로 2mm 들어온 곳
    erode_size = int(mm_to_px(2.0)) * 2 + 1
    safe_mask = cv2.erode(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_size, erode_size)), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    near_edge_size = int(mm_to_px(0.9)) * 2 + 1
    near_edge_mask = cv2.erode(alpha, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (near_edge_size, near_edge_size)), borderType=cv2.BORDER_CONSTANT, borderValue=0)

    pil_paper = Image.fromarray(paper)
    draw = ImageDraw.Draw(pil_paper)
    word_boxes = []
    reserved_boxes = []

    # 우측 하단 검정 영역
    dark_box = None
    # CASE: 우측 하단 검정 영역을 넣는 경우
    if options.dark_corner:
        dark_w = mm_to_px(rng.uniform(35, 80))
        dark_h = mm_to_px(rng.uniform(25, 50))
        inset = 0 if rng.random() < 0.5 else mm_to_px(rng.uniform(3, 10))
        dark_box = (width - inset - dark_w, height - inset - dark_h, width - inset, height - inset)
        dark_value = rng.randint(28, 60)
        draw.rectangle(dark_box, fill=(dark_value, dark_value, dark_value + 2))
        reserved_boxes.append(dark_box)

    # 넘버링 도장 위치 미리 정하기 (글자와 겹치지 않게)
    stamp_text = make_stamp_text(rng)
    stamp_ink, stamp_ink_corners, stamp_ink_color = render_stamp_layer(stamp_text, options, rng)
    ink_min = stamp_ink_corners.min(axis=0)
    ink_max = stamp_ink_corners.max(axis=0)
    stamp_size = tuple(ink_max - ink_min)
    stamp_center = choose_stamp_center(width, height, stamp_size, options, rng)
    stamp_origin = (
        int(round(stamp_center[0] - (ink_min[0] + ink_max[0]) / 2)),
        int(round(stamp_center[1] - (ink_min[1] + ink_max[1]) / 2)),
    )
    stamp_box = stamp_ink_corners + np.array(stamp_origin, dtype=np.float64)
    stamp_reserved = (
        stamp_box[:, 0].min() - mm_to_px(3),
        stamp_box[:, 1].min() - mm_to_px(3),
        stamp_box[:, 0].max() + mm_to_px(3),
        stamp_box[:, 1].max() + mm_to_px(3),
    )
    reserved_boxes.append(stamp_reserved)

    text_value = rng.randint(15, 60)
    text_color = (text_value, text_value, text_value + rng.randint(0, 25))
    # CASE: 연필 글씨 → 흑연처럼 옅은 회색
    if options.ink == "pencil":
        pencil_value = rng.randint(105, 135)
        text_color = (pencil_value, pencil_value, pencil_value + 6)
    font_file = rng.choice(BODY_FONT_FILES)
    font_px = int(mm_to_px(rng.uniform(2.6, 4.2)))
    font = ImageFont.truetype(font_path(font_file), font_px)
    line_height = int(font_px * rng.uniform(1.5, 1.9))

    def place_word(x: float, y: float, word: str, word_font, allowed_mask) -> tuple | None:
        """글자 하나를 놓을 수 있으면 그리고 잉크 상자를 돌려준다."""
        # CASE: 연필 손글씨 → 글자마다 줄이 조금씩 오르내린다
        if options.ink == "pencil":
            y += mm_to_px(rng.uniform(-0.35, 0.35))
        box = draw.textbbox((x, y), word, font=word_font)
        # CASE: 허용 영역 밖이거나 도장·검정 영역과 겹침 → 놓지 않음
        if not box_inside_mask(box, allowed_mask) or box_overlaps(box, reserved_boxes):
            return None
        draw.text((x, y), word, font=word_font, fill=text_color)
        word_boxes.append(box_corners(box))
        return box

    def add_clipped_box(box: tuple) -> None:
        """종이 밖으로 나간 부분을 잘라 낸 잉크 상자를 정답에 넣는다 (종이 끝에서 잘린 글자·선)."""
        x0, y0, x1, y1 = max(box[0], 0), max(box[1], 0), min(box[2], width - 1), min(box[3], height - 1)
        # CASE: 종이 안에 남은 부분이 있을 때만
        if x1 > x0 and y1 > y0:
            word_boxes.append(box_corners((x0, y0, x1, y1)))

    def draw_table(x0: float, y0: float, x1: float, y1: float, row_count: int, column_count: int) -> None:
        """표를 그린다 (가는 선 + 칸 안의 짧은 글). 종이 밖으로 나간 선은 종이 끝에서 잘린다."""
        line_width = max(2, int(round(mm_to_px(rng.uniform(0.2, 0.35)))))
        weights = [rng.uniform(0.6, 1.6) for _ in range(column_count)]
        column_edges = [x0]
        for weight in weights:
            column_edges.append(column_edges[-1] + (x1 - x0) * weight / sum(weights))
        row_edges = [y0 + (y1 - y0) * index / row_count for index in range(row_count + 1)]
        for y in row_edges:
            draw.line((x0, y, x1, y), fill=text_color, width=line_width)
            add_clipped_box((x0, y - line_width / 2, x1, y + line_width / 2))
        for x in column_edges:
            draw.line((x, y0, x, y1), fill=text_color, width=line_width)
            add_clipped_box((x - line_width / 2, y0, x + line_width / 2, y1))
        cell_font = ImageFont.truetype(font_path(font_file), max(12, int((row_edges[1] - row_edges[0]) * 0.42)))
        for top, bottom in zip(row_edges[:-1], row_edges[1:]):
            for left, right in zip(column_edges[:-1], column_edges[1:]):
                # CASE: 칸의 70%에만 글을 넣는다
                if rng.random() < 0.7:
                    word = rng.choice(FAKE_WORDS)
                    place_word(left + mm_to_px(1.5), top + (bottom - top) * 0.25, word, cell_font, safe_mask)

    # 본문
    margin_left = mm_to_px(rng.uniform(12, 25))
    margin_right = mm_to_px(rng.uniform(12, 25))
    margin_top = mm_to_px(rng.uniform(15, 30))
    margin_bottom = mm_to_px(rng.uniform(20, 35))
    # CASE 1: 표만 있는 문서 → 위아래로 표 1~2개 (넘버링 자리는 비운다)
    if options.content_style == "table":
        table_bottom = min(height - margin_bottom, stamp_reserved[1] - mm_to_px(2))
        table_count = rng.randint(1, 2)
        gap = mm_to_px(rng.uniform(8, 15))
        table_height = (table_bottom - margin_top - gap * (table_count - 1)) / table_count
        for index in range(table_count):
            top = margin_top + index * (table_height + gap)
            row_count = max(3, int(table_height / mm_to_px(rng.uniform(7, 10))))
            draw_table(margin_left, top, width - margin_right, top + table_height, row_count, rng.randint(3, 6))
    # CASE 2: 원본 자체가 내용이 종이 끝에서 잘린 문서 → 본문은 아래에서 종이 끝에서 잘린 글줄로 채운다
    elif options.content_bleed:
        pass
    # CASE 3: 보통 본문 글
    else:
        y = margin_top
        while y < height - margin_bottom - line_height:
            # CASE 3-1: 문단 사이 빈 줄
            if rng.random() < 0.12:
                y += line_height
                continue
            x = margin_left
            line_end = width - margin_right - (0 if rng.random() < 0.6 else rng.uniform(0, width * 0.4))
            while x < line_end:
                word = rng.choice(FAKE_WORDS)
                box = place_word(x, y, word, font, safe_mask)
                word_width = draw.textlength(word + " ", font=font)
                x += word_width
            y += line_height

    # 원본 자체가 내용이 종이 끝에서 잘린 문서: 위·왼쪽·오른쪽 밖으로 이어지는 표와 좌우 끝에서 잘린 글줄
    if options.content_bleed:
        bleed_bottom = mm_to_px(rng.uniform(35, 50))
        draw_table(-mm_to_px(rng.uniform(4, 10)), -mm_to_px(rng.uniform(3, 7)), width + mm_to_px(rng.uniform(4, 10)), bleed_bottom, rng.randint(4, 6), rng.randint(4, 6))
        y = bleed_bottom + mm_to_px(6)
        while y < height - margin_bottom - line_height:
            x = -mm_to_px(rng.uniform(3, 15))
            while x < width + mm_to_px(5):
                word = rng.choice(FAKE_WORDS)
                box = draw.textbbox((x, y), word, font=font)
                # CASE: 넘버링 자리와 겹치지 않을 때만 그린다
                if not box_overlaps(box, reserved_boxes):
                    draw.text((x, y), word, font=font, fill=text_color)
                    add_clipped_box(box)
                x += draw.textlength(word + " ", font=font)
            y += line_height

    # 위쪽 가로줄 (문서 안에 인쇄된 선: 그림자와 헷갈리지 않아야 함)
    if rng.random() < 0.4:
        rule_y = mm_to_px(rng.uniform(8, 14))
        draw.line((margin_left, rule_y, width - margin_right, rule_y), fill=text_color, width=max(2, int(mm_to_px(0.3))))

    # 종이 끝 가까이에 있는 글자
    if options.edge_text:
        for _ in range(rng.randint(1, 3)):
            side = rng.choice(["top", "bottom", "left", "right"])
            gap = mm_to_px(rng.uniform(1.0, 3.0))
            word = rng.choice(FAKE_WORDS)
            box = draw.textbbox((0, 0), word, font=font)
            word_w, word_h = box[2] - box[0], box[3] - box[1]
            # CASE: 어느 변 가까이에 놓을지에 따라 위치 계산
            if side == "top":
                position = (rng.uniform(width * 0.2, width * 0.7), gap - box[1])
            # 아래 변 가까이
            elif side == "bottom":
                position = (rng.uniform(width * 0.2, width * 0.6), height - gap - word_h - box[1])
            # 왼쪽 변 가까이
            elif side == "left":
                position = (gap - box[0], rng.uniform(height * 0.2, height * 0.7))
            # 오른쪽 변 가까이
            else:
                position = (width - gap - word_w - box[0], rng.uniform(height * 0.2, height * 0.6))
            place_word(position[0], position[1], word, font, near_edge_mask)

    # 종이 안쪽까지 걸친 그림자 아래 글자 (그림자를 잘라내면 이 글자가 잘린다)
    if options.shadow_on_paper and options.shadow_side is not None:
        side = options.shadow_side
        for _ in range(rng.randint(1, 2)):
            gap = mm_to_px(rng.uniform(1.0, options.shadow_inside_mm - 0.3))
            word = rng.choice(FAKE_WORDS)
            box = draw.textbbox((0, 0), word, font=font)
            word_w, word_h = box[2] - box[0], box[3] - box[1]
            # CASE: 그림자가 생긴 변에 따라 글자 위치 계산
            if side == "top":
                position = (rng.uniform(width * 0.2, width * 0.7), gap - box[1])
            # 아래 변 가까이
            elif side == "bottom":
                position = (rng.uniform(width * 0.2, width * 0.6), height - gap - word_h - box[1])
            # 왼쪽 변 가까이
            elif side == "left":
                position = (gap - box[0], rng.uniform(height * 0.2, height * 0.7))
            # 오른쪽 변 가까이
            else:
                position = (width - gap - word_w - box[0], rng.uniform(height * 0.2, height * 0.6))
            place_word(position[0], position[1], word, font, near_edge_mask)

    # 사다리꼴 날개 부분(직사각형으로 자르면 잘리는 부분)에 글자 넣기
    if options.wing_text and options.shape in ("trapezoid_tb", "trapezoid_lr"):
        word = rng.choice(FAKE_WORDS)
        box = draw.textbbox((0, 0), word, font=font)
        word_w, word_h = box[2] - box[0], box[3] - box[1]
        placed = False
        for _ in range(200):
            # CASE 1: 좌·우변이 기울어진 사다리꼴 → 왼쪽 위 날개 근처
            if options.shape == "trapezoid_tb":
                x = polygon[0][0] + mm_to_px(rng.uniform(1.0, 2.0)) - box[0] + mm_to_px(rng.uniform(0, 1))
                y = mm_to_px(rng.uniform(1.5, 25))
            # CASE 2: 윗변·아랫변이 기울어진 사다리꼴 → 위쪽 왼편 날개 근처
            else:
                x = mm_to_px(rng.uniform(1.5, 25))
                y = polygon[0][1] + mm_to_px(rng.uniform(1.0, 2.0)) - box[1]
            # CASE: 날개에 글자를 놓았음 → 끝
            if place_word(x, y, word, font, near_edge_mask) is not None:
                placed = True
                break
        options.wing_text = placed

    # 넘버링 도장
    paper = np.array(pil_paper)
    # CASE: 연필 글씨 → 획의 결을 거칠게
    if options.ink == "pencil":
        paper = add_pencil_grain(paper, paper_rgb, text_color, rng)
    # CASE: 접힌 자국
    if options.fold_line:
        paper = add_fold_line(paper, rng)
    # CASE: 커피 얼룩
    if options.stain:
        paper = add_coffee_stain(paper, rng)
    # CASE: 스테이플러 심
    if options.staple:
        add_staple(paper, rng)
    stamp_on_paper(paper, stamp_ink, stamp_ink_color, stamp_origin)
    numbering_hard = False
    # CASE: 검정 영역이 있으면 도장이 그 안에 있는지 기록
    if dark_box is not None:
        x0, y0, x1, y1 = dark_box
        center_x, center_y = stamp_box.mean(axis=0)
        numbering_hard = bool(x0 <= center_x <= x1 and y0 <= center_y <= y1)

    return PaperLayout(
        image=paper,
        alpha=fuzzy_alpha,
        polygon=polygon,
        word_boxes=word_boxes,
        numbering_text=stamp_text,
        numbering_box=stamp_box,
        numbering_hard=numbering_hard,
        paper_rgb=paper_rgb,
    )


def transform_points(matrix: np.ndarray, points) -> np.ndarray:
    """2x3 아핀 행렬로 점들을 옮긴다."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return points @ matrix[:, :2].T + matrix[:, 2]


def make_background(width: int, height: int, options: SampleOptions, rng: random.Random) -> tuple:
    """스캐너 덮개(여백) 이미지를 만든다. 약한 밝기 기울기와 질감 포함.

    돌려주는 값: (여백 이미지, 여백 바탕색 RGB)
    """
    base = np.array(
        jitter_color(BACKGROUND_COLORS[options.background_color_name], rng, color_jitter_amount(options.background_color_name)),
        dtype=np.float32,
    )
    gradient_x = np.linspace(-1, 1, width, dtype=np.float32)[None, :] * rng.uniform(-6, 6)
    gradient_y = np.linspace(-1, 1, height, dtype=np.float32)[:, None] * rng.uniform(-6, 6)
    background = base[None, None, :] + (gradient_x + gradient_y)[..., None]
    return np.clip(background, 0, 255).astype(np.uint8), tuple(int(value) for value in base)


def paper_background_delta_e(paper_rgb, background_rgb, paper_opacity: float) -> float:
    """스캔에 보이는 종이 색(반투명이면 여백 색이 섞인 색)과 여백 색의 차이(ΔE)를 구한다."""
    seen_paper = [paper * (paper_opacity + (1 - paper_opacity) * background / paper) for paper, background in zip(paper_rgb, background_rgb)]
    return color_distance_lab(np.clip(np.round(seen_paper), 0, 255), background_rgb)


def compose_affine(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """두 아핀 변환을 합친다 (inner를 먼저, outer를 나중에 적용)."""
    combined = np.zeros((2, 3), dtype=np.float64)
    combined[:, :2] = outer[:, :2] @ inner[:, :2]
    combined[:, 2] = outer[:, :2] @ inner[:, 2] + outer[:, 2]
    return combined


def side_endpoints(polygon_scan: np.ndarray, side: str) -> tuple:
    """회전된 종이의 사각형 꼭짓점(TL, TR, BR, BL)에서 지정한 변의 양 끝점을 돌려준다."""
    top_left, top_right, bottom_right, bottom_left = polygon_scan
    pairs = {
        "top": (top_left, top_right),
        "right": (top_right, bottom_right),
        "bottom": (bottom_right, bottom_left),
        "left": (bottom_left, top_left),
    }
    return pairs[side]


def apply_shadow(
    scan: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    paper_center: np.ndarray,
    width_start_mm: float,
    width_end_mm: float,
    strength: float,
    inside_mm: float,
    draw_outside: bool = True,
) -> np.ndarray:
    """종이 한 변을 따라 회색 그림자를 그리고, 그림자 영역 다각형을 돌려준다.

    그림자는 종이 바깥쪽에 생기며 폭이 한쪽 끝에서 다른 쪽 끝으로 변한다.
    inside_mm > 0 이면 종이 안쪽까지 그림자가 걸친다.
    draw_outside=False 이면 종이 안쪽 부분만 그린다.
    """
    direction = end - start
    length = np.linalg.norm(direction)
    direction /= length
    outward = np.array([direction[1], -direction[0]])
    # CASE: 법선이 종이 안쪽을 향함 → 뒤집어 바깥쪽으로
    if np.dot(outward, (start + end) / 2 - paper_center) < 0:
        outward = -outward

    max_width = mm_to_px(max(width_start_mm, width_end_mm)) + 4
    inside_px = mm_to_px(inside_mm)
    corners = np.array([
        start - outward * (inside_px + 4),
        end - outward * (inside_px + 4),
        end + outward * max_width,
        start + outward * max_width,
    ])
    x0, y0 = np.floor(corners.min(axis=0)).astype(int)
    x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, scan.shape[1] - 1), min(y1, scan.shape[0] - 1)
    # CASE: 그림자가 이미지 밖에만 있음
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 2))

    grid_y, grid_x = np.mgrid[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    relative_x = grid_x - start[0]
    relative_y = grid_y - start[1]
    along = relative_x * direction[0] + relative_y * direction[1]
    across = relative_x * outward[0] + relative_y * outward[1]
    ratio = np.clip(along / length, 0, 1)
    shadow_width = mm_to_px(width_start_mm) * (1 - ratio) + mm_to_px(width_end_mm) * ratio

    inside_band = (along >= 0) & (along <= length)
    darkness = np.zeros_like(across)
    # 종이 바깥쪽 그림자: 종이 끝에서 가장 진하고 바깥으로 갈수록 옅어진다
    outside = inside_band & (across >= 0) & (across <= shadow_width) & draw_outside
    darkness[outside] = strength * (1 - across[outside] / shadow_width[outside]) ** 0.6
    # 종이 안쪽까지 걸친 그림자
    if inside_px > 0:
        on_paper = inside_band & (across < 0) & (across >= -inside_px)
        darkness[on_paper] = strength * 0.9 * (1 - (-across[on_paper] / inside_px) ** 2)
    darkness = cv2.GaussianBlur(darkness, (0, 0), 1.2)

    region = scan[y0:y1 + 1, x0:x1 + 1].astype(np.float32)
    scan[y0:y1 + 1, x0:x1 + 1] = np.clip(region * (1 - darkness[..., None]), 0, 255).astype(np.uint8)

    shadow_polygon = np.array([
        start - outward * inside_px,
        end - outward * inside_px,
        end + outward * mm_to_px(width_end_mm),
        start + outward * mm_to_px(width_start_mm),
    ])
    return shadow_polygon


def composite(scan: np.ndarray, layer: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """알파 마스크로 레이어를 스캔 이미지 위에 덮는다."""
    weight = alpha.astype(np.float32)[..., None] / 255.0
    return np.clip(scan.astype(np.float32) * (1 - weight) + layer.astype(np.float32) * weight, 0, 255).astype(np.uint8)


def generate_sample(options: SampleOptions, seed: int) -> tuple:
    """옵션대로 합성 스캔 이미지 한 장과 정답 정보를 만든다."""
    rng = random.Random(seed)
    layout = build_paper(options, rng)
    paper_h, paper_w = layout.alpha.shape

    # 회전 후 종이가 차지하는 크기 계산
    angle = options.angle_deg
    rotation = cv2.getRotationMatrix2D((paper_w / 2, paper_h / 2), angle, 1.0)
    rotated_corners = transform_points(rotation, [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]])
    min_corner = rotated_corners.min(axis=0)
    max_corner = rotated_corners.max(axis=0)

    # 변마다 여백 크기 정하기 (이미지 끝에 걸리는 변은 음수 = 종이가 잘림)
    margins = {}
    for side in ("top", "bottom", "left", "right"):
        # CASE 1: 이 변은 이미지 끝에 걸려 여백이 없다
        if side in options.cut_sides:
            margins[side] = -mm_to_px(rng.uniform(0, 8))
        # CASE 2: 일반 여백
        else:
            margins[side] = mm_to_px(rng.uniform(4, 30))

    scan_w = int(round(max_corner[0] - min_corner[0] + margins["left"] + margins["right"]))
    scan_h = int(round(max_corner[1] - min_corner[1] + margins["top"] + margins["bottom"]))
    placement = rotation.copy()
    placement[0, 2] += margins["left"] - min_corner[0]
    placement[1, 2] += margins["top"] - min_corner[1]

    scan, background_rgb = make_background(scan_w, scan_h, options, rng)
    paper_scan_polygon = transform_points(placement, layout.polygon)
    paper_center = transform_points(placement, [[paper_w / 2, paper_h / 2]])[0]

    # 겹친 두 번째 문서 (주 문서 아래에 깔림)
    overlap_visible_mm2 = 0.0
    if options.overlap:
        second_options = SampleOptions(
            paper_size_mm=options.paper_size_mm,
            paper_color_name=options.paper_color_name if rng.random() < 0.7 else rng.choice(RANDOM_PAPER_COLOR_NAMES),
            stamp_position="bottom_right",
        )
        second = build_paper(second_options, random.Random(seed + 7777))
        second_angle = angle + rng.choice([-1, 1]) * rng.uniform(2, 10)
        side = rng.choice(["left", "right", "top", "bottom"])
        overlap_px = mm_to_px(rng.uniform(6, 40))
        shift = {
            "left": (-(paper_w - overlap_px), 0),
            "right": (paper_w - overlap_px, 0),
            "top": (0, -(paper_h - overlap_px)),
            "bottom": (0, paper_h - overlap_px),
        }[side]
        second_local = cv2.getRotationMatrix2D((paper_w / 2, paper_h / 2), second_angle - angle, 1.0)
        second_local[:, 2] += np.array(shift, dtype=np.float64)
        second_rotation = compose_affine(placement, second_local)
        second_image = cv2.warpAffine(second.image, second_rotation, (scan_w, scan_h), flags=cv2.INTER_LINEAR)
        second_alpha = cv2.warpAffine(second.alpha, second_rotation, (scan_w, scan_h), flags=cv2.INTER_LINEAR)
        scan = composite(scan, second_image, second_alpha)
        # 주 문서에 가려지지 않고 이미지에 보이는 두 번째 종이 넓이 (정답 기록용)
        main_alpha = cv2.warpAffine(layout.alpha, placement, (scan_w, scan_h), flags=cv2.INTER_LINEAR)
        overlap_visible_mm2 = float(((second_alpha > 128) & (main_alpha < 128)).sum()) / (PX_PER_MM * PX_PER_MM)

    # 그림자 (종이를 덮기 전에 바깥쪽 그림자를 그린다)
    shadow_polygon = None
    shadow_inside_mm = 0.0
    # CASE: 그림자가 있는 경우
    if options.shadow_side is not None:
        rect_corners = transform_points(placement, [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]])
        start, end = side_endpoints(rect_corners, options.shadow_side)
        width_start = rng.uniform(0.8, 4.0)
        width_end = rng.uniform(0.8, 4.0)
        strength = rng.uniform(0.3, 0.6)
        shadow_polygon = apply_shadow(scan, start.copy(), end.copy(), paper_center, width_start, width_end, strength, 0.0)
        shadow_params = (start, end, width_start, width_end, strength)

    # CASE: 네 변 모두 얇은 경계선(그림자) → 흰 종이를 흰 덮개 위에 놓아도 종이 끝이 선으로 보인다
    # (정답의 그림자 기록은 한 변만 담으므로 넣지 않는다. 경계선은 종이 바깥이라 정답 종이 외곽은 그대로)
    if options.outline_shadow:
        rect_corners = transform_points(placement, [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]])
        for side in ("top", "right", "bottom", "left"):
            start, end = side_endpoints(rect_corners, side)
            apply_shadow(scan, start.copy(), end.copy(), paper_center, rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2), rng.uniform(0.25, 0.4), 0.0)

    paper_image = cv2.warpAffine(layout.image, placement, (scan_w, scan_h), flags=cv2.INTER_LINEAR)
    paper_alpha = cv2.warpAffine(layout.alpha, placement, (scan_w, scan_h), flags=cv2.INTER_LINEAR)
    # CASE: 반투명 종이(미농지) → 종이를 통과한 빛이 덮개에 반사되어 덮개 색이 종이에 섞인다
    # (글자 잉크는 빛을 흡수하므로 진하게 남도록 곱하기로 섞는다)
    if options.paper_opacity < 1.0:
        paper_base = np.array(layout.paper_rgb, dtype=np.float32)
        see_through = options.paper_opacity + (1 - options.paper_opacity) * scan.astype(np.float32) / paper_base
        paper_image = np.clip(paper_image.astype(np.float32) * see_through, 0, 255).astype(np.uint8)
    scan = composite(scan, paper_image, paper_alpha)

    # 종이 안쪽까지 걸친 그림자
    if options.shadow_side is not None and options.shadow_on_paper:
        start, end, width_start, width_end, strength = shadow_params
        shadow_inside_mm = options.shadow_inside_mm
        shadow_polygon = apply_shadow(scan, start.copy(), end.copy(), paper_center, width_start, width_end, strength * 0.8, shadow_inside_mm, draw_outside=False)

    # 포스트잇 (종이 위에 붙어 바깥으로 튀어나옴)
    numbering_covered = False
    if options.postit:
        size = mm_to_px(rng.uniform(50, 76))
        side = rng.choice(["top", "right", "bottom", "left"])
        protrude = mm_to_px(rng.uniform(8, 30))
        along = rng.uniform(0.25, 0.75)
        postit_paper = {
            "top": (paper_w * along - size / 2, -protrude),
            "bottom": (paper_w * along - size / 2, paper_h + protrude - size),
            "left": (-protrude, paper_h * along - size / 2),
            "right": (paper_w + protrude - size, paper_h * along - size / 2),
        }[side]
        postit_corners = np.array([
            postit_paper,
            (postit_paper[0] + size, postit_paper[1]),
            (postit_paper[0] + size, postit_paper[1] + size),
            (postit_paper[0], postit_paper[1] + size),
        ])
        local_angle = rng.uniform(-6, 6)
        center = postit_corners.mean(axis=0)
        local_rotation = cv2.getRotationMatrix2D(tuple(center), local_angle, 1.0)
        postit_scan = transform_points(placement, transform_points(local_rotation, postit_corners))
        postit_color = jitter_color(rng.choice(POSTIT_COLORS), rng, 8)
        postit_layer = np.empty_like(scan)
        postit_layer[:] = postit_color
        postit_alpha = polygon_mask(postit_scan, scan_w, scan_h)
        scan = composite(scan, postit_layer, postit_alpha)
        # 포스트잇이 넘버링을 가리면 넘버링을 읽을 수 없으므로 정답에 표시한다
        numbering_scan = transform_points(placement, layout.numbering_box).astype(np.float32)
        covered_area, _ = cv2.intersectConvexConvex(numbering_scan, postit_scan.astype(np.float32))
        numbering_covered = covered_area > 0

    # 스캐너 효과: 약한 흐림과 잡음
    scan = cv2.GaussianBlur(scan, (0, 0), rng.uniform(0.5, 1.0))
    noise = np.random.default_rng(seed).normal(0, rng.uniform(1.5, 3.5), scan.shape).astype(np.float32)
    scan = np.clip(scan.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    # 정답 정보 정리
    word_boxes_scan = []
    for box in layout.word_boxes:
        corners = transform_points(placement, box)
        # 이미지 밖으로 나간 글자는 스캔되지 않았으므로 정답에서 뺀다
        if corners.min() >= 0 and corners[:, 0].max() < scan_w and corners[:, 1].max() < scan_h:
            word_boxes_scan.append(corners.round(2).tolist())

    numbering_box_scan = transform_points(placement, layout.numbering_box)
    truth = {
        "dpi": DPI,
        "paper_angle_deg": angle,
        "paper_polygon": paper_scan_polygon.round(2).tolist(),
        "words": word_boxes_scan,
        "numbering": {
            "text": layout.numbering_text,
            "box": numbering_box_scan.round(2).tolist(),
            "hard": bool(layout.numbering_hard or numbering_covered),
            "faint": options.stamp_faint,
        },
        "shadow": None if shadow_polygon is None else {
            "side": options.shadow_side,
            "polygon": shadow_polygon.round(2).tolist(),
            "inside_mm": shadow_inside_mm,
        },
        "overlap": options.overlap,
        "overlap_visible_mm2": round(overlap_visible_mm2, 1),
        "paper_background_delta_e": round(paper_background_delta_e(layout.paper_rgb, background_rgb, options.paper_opacity), 1),
        "options": {key: (list(value) if isinstance(value, tuple) else value) for key, value in options.__dict__.items()},
    }
    return scan, truth


def random_options(index: int, rng: random.Random) -> SampleOptions:
    """다양한 경우가 골고루 나오도록 합성 이미지 옵션을 무작위로 정한다."""
    options = SampleOptions()
    size_choice = rng.random()
    # CASE: 종이 크기 (A4 / B5 / 그 밖의 크기)
    if size_choice < 0.45:
        options.paper_size_mm = (210.0, 297.0)
    # B5
    elif size_choice < 0.8:
        options.paper_size_mm = (182.0, 257.0)
    # 그 밖의 크기
    else:
        options.paper_size_mm = (rng.uniform(150, 215), rng.uniform(200, 300))

    options.paper_color_name = rng.choice(RANDOM_PAPER_COLOR_NAMES)
    for _ in range(50):
        options.background_color_name = rng.choice(RANDOM_BACKGROUND_COLOR_NAMES)
        distance = color_distance_lab(PAPER_COLORS[options.paper_color_name], BACKGROUND_COLORS[options.background_color_name])
        # CASE: 종이와 여백 색이 충분히 다름 → 확정 (요구사항: 둘은 항상 다름)
        if distance >= 8:
            break
    options.low_contrast = distance < 20

    # 기울기: 대부분 작고, 일부는 최대 30도
    if rng.random() < 0.6:
        options.angle_deg = rng.uniform(-5, 5)
    # 40%: 5~30도로 크게 기울임
    else:
        options.angle_deg = rng.choice([-1, 1]) * rng.uniform(5, 30)

    # 주된 특징을 차례대로 돌려 골고루 만든다
    primary = index % 10
    # CASE 1: 사다리꼴
    if primary == 1:
        options.shape = rng.choice(["trapezoid_tb", "trapezoid_lr"])
        options.wing_text = rng.random() < 0.5
    # CASE 2: 찢어짐
    elif primary == 2:
        options.shape = "torn"
    # CASE 3: 그림자
    elif primary == 3:
        options.shadow_side = rng.choice(["top", "bottom", "left", "right"])
        options.shadow_on_paper = rng.random() < 0.3
        options.shadow_inside_mm = rng.uniform(1.8, 3.0) if options.shadow_on_paper else 0.0
    # CASE 4: 이미지 끝에 걸림
    elif primary == 4:
        first = rng.choice(["top", "bottom"])
        options.cut_sides = [first] if rng.random() < 0.5 else [first, rng.choice(["left", "right"])]
    # CASE 5: 포스트잇
    elif primary == 5:
        options.postit = True
    # CASE 6: 우측 하단 검정 영역
    elif primary == 6:
        options.dark_corner = True
    # CASE 7: 겹친 문서
    elif primary == 7:
        options.overlap = True
    # CASE 8: 종이 끝 1mm 이내 넘버링
    elif primary == 8:
        options.stamp_near_edge = True
    # CASE 9: 우측 하단이 아닌 넘버링
    elif primary == 9:
        options.stamp_position = rng.choice(["bottom_left", "top_right", "top_left", "bottom_center"])

    # 부가 특징은 확률적으로 섞는다
    options.edge_text = rng.random() < 0.35
    options.stamp_faint = rng.random() < 0.25
    # CASE: 직사각형 종이에 10% 확률로 그림자 추가
    if options.shadow_side is None and options.shape == "rect" and rng.random() < 0.1:
        options.shadow_side = rng.choice(["top", "bottom", "left", "right"])
    options.jpeg_quality = rng.randint(80, 95)
    return options


def make_mino(options: SampleOptions, rng: random.Random) -> SampleOptions:
    """무작위로 정한 옵션을 미농지 문서로 바꾼다 (반투명, 섬유 결, 비슷한 여백 색, 살짝 찢어짐 등)."""
    options.paper_color_name = "mino"
    options.background_color_name = rng.choice(MINO_BACKGROUND_COLOR_NAMES)
    options.low_contrast = True
    options.paper_opacity = rng.uniform(0.85, 0.92)
    options.fibers = True
    options.show_through = rng.random() < 0.4
    # CASE: 크게 찢어진 모양 대신 미농지에 흔한 살짝 찢어진 모양을 섞는다
    if options.shape in ("rect", "torn") and rng.random() < 0.3:
        options.shape = rng.choice(["torn_small", "nick"])
    return options


def save_sample(image_rgb: np.ndarray, truth: dict, path: Path, jpeg_quality: int) -> None:
    """합성 이미지를 JPG(300dpi)로, 정답을 같은 이름의 JSON으로 저장한다."""
    Image.fromarray(image_rgb).save(path, format="JPEG", quality=jpeg_quality, dpi=(DPI, DPI))
    path.with_suffix(".json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    """명령줄 인자를 받아 합성 이미지 세트를 만든다."""
    parser = argparse.ArgumentParser(description="합성 스캔 이미지 생성기")
    parser.add_argument("--out", required=True, help="출력 폴더")
    parser.add_argument("--count", type=int, default=100, help="만들 이미지 수")
    parser.add_argument("--seed", type=int, default=1, help="난수 시드 (같은 시드면 같은 이미지)")
    parser.add_argument("--start", type=int, default=0, help="시작 번호 (여러 번 나눠 만들 때)")
    parser.add_argument("--mino", action="store_true", help="모두 미농지 문서로 만든다")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.start, args.start + args.count):
        sample_seed = args.seed * 100000 + index
        rng = random.Random(sample_seed)
        options = random_options(index, rng)
        # CASE: 미농지 세트를 만드는 경우
        if args.mino:
            options = make_mino(options, rng)
        image, truth = generate_sample(options, sample_seed)
        save_sample(image, truth, out_dir / f"sample_{index:03d}.jpg", options.jpeg_quality)
        print(f"sample_{index:03d}.jpg", flush=True)


if __name__ == "__main__":
    main()
