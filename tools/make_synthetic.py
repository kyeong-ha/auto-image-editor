"""합성 스캔 이미지 생성기.

실제 스캔 파일(개인정보)을 쓰지 않고 알고리즘을 개발·검증하기 위해
가짜 문서를 스캔한 것처럼 보이는 이미지를 만든다.
이미지마다 정답 정보(기울기, 종이 외곽, 글자 위치, 넘버링 값과 위치)를 JSON으로 함께 저장한다.

사용법:
    python -m tools.make_synthetic --out 출력폴더 --count 120 --seed 1
    python -m tools.make_synthetic --out 출력폴더 --count 400 --seed 61 --hard   # 어려운 상황 2~4개씩 겹친 세트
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
FONT_FOLDERS = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/truetype/wqy"), Path("C:/Windows/Fonts")]
BODY_FONT_FILES = [("DejaVuSans.ttf", "arial.ttf"), ("DejaVuSerif.ttf", "times.ttf"), ("DejaVuSansMono.ttf", "cour.ttf")]
STAMP_FONT_FILES = [("DejaVuSansMono-Bold.ttf", "courbd.ttf"), ("DejaVuSans-Bold.ttf", "arialbd.ttf"), ("DejaVuSansMono.ttf", "cour.ttf")]
# 봉투에 인쇄된 한글·한자용 글꼴 (리눅스: 문천역 정흑체, Windows: 맑은 고딕, 없으면 굴림)
CJK_FONT_FILES = ("wqy-zenhei.ttc", "malgun.ttf", "gulim.ttc")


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

# 한글 문서용 낱말 (language="korean"). 가상의 사무 문서처럼 보이게 고른 흔한 낱말들
KOREAN_WORDS = (
    "회의 결과 보고서 다음과 같이 합니다 계약 서류 관리 담당자 확인 기록 보존 기간 부서 협조 요청 사항 "
    "제1조 제2조 목적 이 규정은 업무 처리 절차 정한다 신청서 접수 일자 2021년 3월 15일 금액 원정 "
    "위와 같이 증명합니다 첨부 별지 참조 검토 의견 승인 결재 대표이사 총무팀 인사 예산 집행 내역 "
    "주소 성명 연락처 비고 합계 수량 단가 품목 납품 기한 내 반드시 제출 바랍니다 감사합니다"
).split()
KOREAN_TITLES = ["회의 결과 보고서", "업무 협조 요청", "물품 납품 확인서", "예산 집행 내역", "자료 보존 기록부", "신청서"]
# 세로 붓글씨·목판본용 한자 (--real-like 세트). 뜻이 없는 가상의 글이 되도록 흔한 글자를 섞어 쓴다
HANJA_CHARS = "敎旨訓鍊院正武科第十五人及出身者萬曆二十七年八月初三日秋收記管理乙酉陰十二天地玄黃宇宙洪荒日月盈昃辰宿列張寒來暑往秋收冬藏"
# 빨간 네모 도장 안 글자 (네 글자씩)
SEAL_CHARS = ["官印信章", "文書之印", "記錄保存", "管理之章", "郡守之印"]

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
    # 서류봉투 (황색 크라프트지, --envelope 세트에서만 쓴다)
    "kraft": (199, 161, 111),
    # 흰 덮개와 거의 같은 흰 종이 (--white-shadow 세트에서만 쓴다. 색을 조금만 흔들어 덮개와 ΔE 0~2 차이)
    "white_plain": (244, 243, 238),
    # 옅은 색 종이 (--broad 세트에서만 쓴다)
    "pale_blue": (222, 234, 246),
    "pale_pink": (246, 226, 230),
    "pale_green": (226, 242, 226),
    "pale_yellow": (248, 244, 212),
    # 실제 스캔 같은 세트 (--real-like 세트에서만 쓴다): 한지(회갈색), 오래된 갈색 종이, 신문 용지
    "hanji": (196, 182, 168),
    "aged_brown": (180, 152, 122),
    "newsprint": (232, 206, 142),
}
PALE_PAPER_COLOR_NAMES = ["pale_blue", "pale_pink", "pale_green", "pale_yellow"]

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
    # 흰 종이와 거의 같은 흰 덮개 (--white-shadow 세트에서만 쓴다)
    "white_same": (244, 243, 238),
    # 푸른빛 도는 밝은 회색 덮개 (--real-like 세트에서만 쓴다. 박물관 촬영 바탕처럼)
    "cool_gray": (196, 198, 208),
}

# 봉투에 인쇄되는 글 (--envelope 세트, 가상의 이름·주소)
ENVELOPE_COMPANY_NAMES = ["주식회사 한빛상사", "대한문서관리", "새솔법률사무소", "푸른건설 주식회사", "국제기록연구원"]
ENVELOPE_ADDRESS_LINES = ["서울특별시 중구 세종대로 110", "부산광역시 해운대구 센텀로 25", "TEL 02-123-4567  FAX 02-123-4568", "www.example.co.kr"]
ENVELOPE_RECEIVER_LINES = ["경기도 성남시 분당구 판교로 235", "OO빌딩 7층 총무팀", "홍길동 귀하"]
MONEY_ENVELOPE_WORDS = ["祝結婚", "祝華婚", "賻儀", "謹弔", "祝壽宴", "感謝", "축결혼", "감사합니다"]
MONEY_ENVELOPE_SENDERS = ["김철수드림", "홍길동올림", "임직원일동"]

# 무작위 세트에서 고르는 색 (미농지 관련 색은 --mino 옵션으로만 쓴다.
# 이 목록을 바꾸면 같은 시드로 만든 기존 검증 세트가 달라지므로 그대로 둔다)
RANDOM_PAPER_COLOR_NAMES = ["white", "beige", "orange", "brown", "gray"]
RANDOM_BACKGROUND_COLOR_NAMES = ["white", "light_gray", "mid_gray", "dark_gray", "black", "blue_gray"]
MINO_BACKGROUND_COLOR_NAMES = ["mino_similar", "mino_very_similar", "white", "light_gray"]

# 색을 무작위로 조금 바꿀 때의 폭: 미농지 관련 색은 색 차이가 정해 둔 만큼 유지되도록 작게 바꾼다
# (흰 종이·흰 덮개 세트의 색도 같은 폭으로 작게 바꿔 둘의 차이를 ΔE 0~2로 둔다)
MINO_COLOR_JITTER = 2
SMALL_JITTER_COLOR_NAMES = ("white_plain", "white_same")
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
    # CASE 1: 미농지 또는 미농지와 비슷한 여백 색, 흰 종이·흰 덮개 세트의 색 → 정해 둔 색 차이가 유지되도록 조금만 바꾼다
    if color_name.startswith("mino") or color_name in SMALL_JITTER_COLOR_NAMES:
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
    content_style: str = "text"  # text(본문 글) / table(표만) / scenery(흑백 풍경 그림만) / chart(막대그래프) / sparse(거의 빈 문서) / form(제목+표+본문 서식) / photo(종이 전체가 사진) / columns(두 단 본문)
    ink: str = "print"  # print(인쇄 글자) / pencil(연필 글씨: 옅은 회색, 줄이 조금씩 흔들리고 결이 거침)
    aged: bool = False  # 빛바램: 가장자리부터 누렇게 변색, 갈색 반점
    content_bleed: bool = False  # 원본 자체가 글자·표가 종이 끝에서 잘려 있음 (내용에 여백이 없음)
    outline_shadow: bool = False  # 네 변 모두에 얇은 경계선(그림자)
    fold_line: bool = False  # 가운데 가로로 접힌 자국
    punch_holes: bool = False  # 왼쪽 펀치 구멍 2개 (구멍으로 덮개가 보임)
    stain: bool = False  # 커피 얼룩
    staple: bool = False  # 왼쪽 위 스테이플러 심
    stamp_ink: str = "black"  # 넘버링 도장 잉크 색: black / red / blue
    # 어려운 상황 (--hard 세트용). 기본값이면 아무것도 하지 않고 난수도 쓰지 않아 기존 세트가 그대로 만들어진다
    scan_dpi: int = 300  # 스캔 해상도 (300이 아니면 300dpi로 만든 뒤 크기를 바꾼다)
    dpi_metadata: str = "normal"  # 파일에 적는 해상도: normal(실제 해상도) / missing(정보 없음) / wrong72(72dpi로 잘못 적힘)
    lighting: float = 0.0  # 고르지 않은 조명 세기 (0이면 없음): 한쪽으로 갈수록, 가장자리로 갈수록 어두워진다
    color_cast: bool = False  # 스캐너 색 틀어짐 (전체가 조금 누렇거나 푸르게)
    extra_blur: float = 0.0  # 초점이 맞지 않은 스캔 (더하는 흐림 정도, 300dpi 픽셀)
    lid_dust: bool = False  # 덮개의 먼지 점·머리카락과 유리 위 머리카락 (종이 끝에 걸칠 수 있음)
    scanner_strip: str | None = None  # 이미지 한쪽 끝의 검은 띠 (스캐너 유리 바깥): top / bottom / left / right
    dog_ear: bool = False  # 모서리 하나가 앞으로 접힘 (모서리가 대각선으로 없어지고 접힌 뒷면 삼각형이 보임)
    wavy_edges: bool = False  # 종이가 평평하지 않아 변이 안쪽으로 살짝(0.3~1mm) 휘어 보임
    shadow_side2: str | None = None  # 두 번째 그림자가 생기는 변 (첫 번째 그림자 변과 이웃한 변)
    ruled_lines: bool = False  # 공책처럼 종이 끝 가까이(1.5~4mm)까지 이어지는 가는 가로줄
    handwriting: bool = False  # 손글씨 서명·메모 (일부는 종이 끝 가까이)
    photo_block: bool = False  # 사진·그림 같은 어두운 사각형 (종이 끝 가까이일 수 있음)
    distractor_number: bool = False  # 넘버링 찾는 영역 안, 모서리 구역 밖에 외따로 있는 넘버링 형식의 숫자
    stamp_scale: str = "normal"  # 넘버링 글자 크기: normal(3.2~5mm) / small(2.4~3.2mm) / large(5~6.5mm)
    stamp_extra_tilt: float = 0.0  # 넘버링 도장이 더 기울어 찍힌 각도 (도)
    stamp_smudge: bool = False  # 도장이 번지거나 살짝 두 번 찍힘
    tape: bool = False  # 투명 테이프가 종이 끝을 넘어 붙어 있음
    # 봉투 (--envelope 세트용). 기본값이면 아무것도 하지 않고 난수도 쓰지 않는다
    envelope: str | None = None  # document(서류봉투: 보내는 곳·받는 곳 인쇄) / money(돈봉투: 가운데 큰 세로 글씨)
    envelope_flap_open: bool = False  # 뒷면 덮개가 펼쳐진 채 스캔됨 (몸통 위로 튀어나오고, 끝이 비스듬하거나 뾰족함)
    cover_gradient: float = 1.0  # 덮개 밝기 기울기 세기 (1이 기본. 작을수록 덮개가 고르다)
    # 내용·모양을 정해서 만드는 상황 (사전 테스트용, 2026-11-01). 기본값이면 아무것도 하지 않고 난수 흐름도 그대로다
    language: str = "latin"  # 본문 글자: latin(영문 흉내 글) / korean(한글)
    dog_ear_corner: str | None = None  # 접힐 모서리를 정함: top_left / top_right / bottom_left (None이면 무작위)
    dog_ear_size_mm: float | None = None  # 접힌 삼각형 변 길이(mm, ±15% 흔듦). None이면 8~25mm 무작위
    top_rule_line: bool = False  # 위쪽 가로줄(문서에 인쇄된 선)을 반드시 넣음 (False면 40% 확률)
    # 흑백 풍경 그림이 종이 끝까지 닿는 변 (top / left / right 중에서. 아래는 넘버링 자리라 뺀다).
    # 그 변만 종이 끝 안쪽 띠가 그림 색이 되어, 변마다 띠 색이 다른 문서가 된다
    picture_bleed_sides: tuple = ()
    # 사진·테두리 문서 (그림·사진 진단 세트용, 2026-11-03). 기본값이면 아무것도 하지 않고 난수 흐름도 그대로다
    photo_tone: str = "normal"  # content_style "photo"(종이 전체가 흑백 풍경 사진)의 밝기: normal / dark(어두운 사진) / bright(밝은 사진)
    photo_border_mm: float = 0.0  # 사진 둘레 흰 테두리 폭 (0이면 사진이 네 변 모두 종이 끝까지 닿음)
    stamp_label: bool = False  # 넘버링 자리에 흰 라벨을 붙이고 그 위에 찍음 (사진 위에 바로 찍지 않음)
    printed_frame: bool = False  # 종이 끝 안쪽 2.5~10mm에 인쇄된 굵은 테두리 선 (상장·증서처럼, 종이 끝과 헷갈리기 쉬움)
    header_bar: bool = False  # 위쪽 종이 끝까지 닿는 어두운 머리글 띠 (위 변의 종이 끝 안쪽이 어두움)
    # 넓은 세트 (--broad, 2026-11-05). 기본값이면 아무것도 하지 않고 난수 흐름도 그대로다
    copy_edges: tuple = ()  # 복사본처럼 종이 끝 안쪽 1~6mm가 어두운 띠인 변들 (top / bottom / left / right)
    tight_margins: bool = False  # 본문 여백이 3~8mm로 좁음
    lid_open: bool = False  # 덮개를 열고 스캔해 종이 밖이 검고, 이미지 가장자리로 갈수록 더 어두움
    # 새 케이스 (--cover-gradient, --rough-edges, 2026-11-06). 기본값이면 아무것도 하지 않고 난수 흐름도 그대로다
    # 덮개 색이 크게 바뀌는 그라데이션: linear(한 방향으로 밝기가 크게 바뀜) / two_color(다른 덮개 색으로 바뀜)
    # / radial(한 곳이 밝거나 어둡고 둘레로 갈수록 바뀜) / toward_paper(한쪽으로 갈수록 종이 색에 가까워짐)
    cover_gradient_style: str = ""
    rough_sides: tuple = ()  # 심하게 울퉁불퉁한 변들 (top / right / bottom / left)
    rough_amplitude_mm: float = 0.0  # 울퉁불퉁한 깊이 (가장 튀어나온 곳과 가장 들어간 곳의 차이, mm)
    # 외부 이미지를 본뜬 특징 (--real-like, 2026-11-08: 외부 이미지(인터넷 공개 스캔) 20장에서 본 특징). 기본값이면 아무것도 하지 않고 난수 흐름도 그대로다
    real_like_kind: str = ""  # 어떤 외부 이미지를 본떴는지 (기록용)
    edge_rim: bool = False  # 종이 끝 0.6~2.5mm가 갈색으로 변색 (폭이 변을 따라 들쭉날쭉, 끝으로 갈수록 진함)
    crackle: bool = False  # 한지 균열 결 (4~10mm 칸 경계를 따라 가는 균열선이 그물처럼, 군데군데 끊김)
    lining_mm: float = 0.0  # 종이 둘레로 보이는 흰 배접지 띠 폭 (0이면 없음. 종이 밖이라 정답 외곽에 넣지 않는다)
    side_label: bool = False  # 배접지 오른쪽 위, 종이 밖에 붙은 소장 라벨 (작은 표와 글씨)
    column_rules: str = ""  # 세로 괘선: red(붉은 괘선 용지, 테두리가 왼쪽 종이 끝 1.5~3mm 안) / black(목판본 겹테두리와 세로줄)
    calligraphy_size_mm: float = 0.0  # content_style "calligraphy"(한자 세로줄)의 글자 크기 (0이면 12~22mm 무작위)
    red_marks: bool = False  # 빨간 채점 동그라미와 위쪽 종이 끝 가까이의 빨간 손글씨 숫자
    red_seals: int = 0  # 빨간 네모 도장 수 (첫 도장은 왼쪽 종이 끝 2~5mm 안)
    old_tape: bool = False  # 누렇게 바랜 테이프 자국 2~3개 (위쪽 종이 끝에 걸쳐 붙음, 종이 안쪽만 보임)
    thumbtack: bool = False  # 왼쪽 아래 모서리 가까이 꽂힌 압정
    photo_cards: int = 0  # content_style "photo_card"(증명 카드)의 사진 칸 수
    text_tint: str = ""  # 본문 글자 색: ""(검정·회색) / blue(파란 펜 원고)
    resolution_loss_dpi: int = 0  # 이 해상도로 줄였다가 다시 키워 흐리게 (인터넷 저해상도 이미지처럼. 0이면 없음, 정답 좌표는 그대로)
    postit_tab: bool = False  # 포스트잇을 작은 분류 표시 크기(15~30 × 30~40mm)로, 대부분 종이 밖으로 튀어나오게 붙임 (postit과 함께)
    postit_label: bool = False  # 포스트잇에 "Ab-7" 같은 분류 표시(지어낸 글자)를 펜으로 씀 (종이 밖으로 튀어나온 쪽에. 문서 내용이 아니다)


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
    numbering_hull: np.ndarray | None = None  # 넘버링 잉크의 볼록 껍질 점들 (종이 좌표)
    intact_polygon: np.ndarray | None = None  # 모서리가 접히거나 찢어진 종이의 원래 직사각형 외곽 (그런 종이가 아니면 None)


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

    # CASE 4-1: 심하게 울퉁불퉁한 변 (2026-11-06 새 케이스) → 그 변에 1mm마다 점을 놓고, 긴 물결(주기 25~90mm 세 개를 겹침)과
    # 잔 들쭉날쭉을 더해 안쪽으로 0~rough_amplitude_mm만큼 들어가게 한다 (바깥으로 나가면 종이 이미지 밖으로 나가므로 안쪽으로만).
    # 모서리 4mm 안에서는 깊이를 줄여 꼭짓점은 직사각형 꼭짓점에 둔다
    if options.rough_sides:
        side_names = ("top", "right", "bottom", "left")
        amplitude = mm_to_px(options.rough_amplitude_mm)
        points = []
        for index in range(4):
            start = np.array(corners[index], dtype=np.float64)
            end = np.array(corners[(index + 1) % 4], dtype=np.float64)
            # CASE: 울퉁불퉁하지 않은 변 → 꼭짓점만 넣는다 (곧은 변)
            if side_names[index] not in options.rough_sides:
                points.append(start.tolist())
                continue
            along = end - start
            length = float(np.linalg.norm(along))
            unit = along / length
            inward = np.array([-unit[1], unit[0]])  # 시계 방향으로 도는 변의 안쪽 방향
            positions = np.linspace(0.0, length, max(int(length / mm_to_px(1.0)), 20), endpoint=False)
            profile = np.zeros_like(positions)
            for _ in range(3):
                wavelength = mm_to_px(rng.uniform(25, 90))
                profile += rng.uniform(0.4, 1.0) * np.sin(2 * np.pi * positions / wavelength + rng.uniform(0, 2 * np.pi))
            profile = (profile - profile.min()) / max(float(profile.max() - profile.min()), 1e-9)
            jag_px = mm_to_px(rng.uniform(0.2, 1.5))
            jag = np.array([rng.uniform(0, 1) for _ in range(len(positions))]) * jag_px
            taper = np.clip(np.minimum(positions, length - positions) / mm_to_px(4.0), 0.0, 1.0)
            depth = (amplitude * profile + jag) * taper
            for position, inset in zip(positions, depth):
                points.append((start + unit * position + inward * inset).tolist())
        return np.array(points, dtype=np.float64)

    # CASE 5: 종이가 평평하지 않아 변이 살짝 휜 직사각형 → 변마다 점을 촘촘히 놓고 가운데가 안쪽으로 0.3~1mm 휘게 한다
    # (바깥으로 휘면 종이 이미지 밖으로 나가므로 안쪽으로만 휜다)
    if options.wavy_edges:
        points = []
        for index in range(4):
            start = np.array(corners[index])
            end = np.array(corners[(index + 1) % 4])
            along = end - start
            unit = along / np.linalg.norm(along)
            inward = np.array([-unit[1], unit[0]])  # 시계 방향으로 도는 변의 안쪽 방향
            bow = mm_to_px(rng.uniform(0.3, 1.0))
            steps = 40
            for step in range(steps):
                ratio = step / steps
                points.append((start + along * ratio + inward * bow * np.sin(np.pi * ratio)).tolist())
        return np.array(points, dtype=np.float64)

    # CASE 6: 일반 직사각형
    return np.array(corners, dtype=np.float64)


def fold_corner(polygon: np.ndarray, options: SampleOptions, rng: random.Random) -> tuple:
    """직사각형 종이의 모서리 하나(넘버링 모서리가 아닌 곳)를 앞으로 접는다.

    돌려주는 값: (모서리가 대각선으로 없어진 종이 다각형, 접혀 올라온 뒷면 삼각형 3점)
    """
    corner_numbers = {"top_left": 0, "top_right": 1, "bottom_right": 2, "bottom_left": 3}
    # CASE 1: 접힐 모서리를 정해 둠 (사전 테스트)
    if options.dog_ear_corner is not None:
        corner_index = corner_numbers[options.dog_ear_corner]
    # CASE 2: 넘버링 모서리가 아닌 곳 중 무작위
    else:
        stamp_corner = corner_numbers.get(options.stamp_position)
        corner_index = rng.choice([index for index in range(4) if index != stamp_corner])
    corner = polygon[corner_index]
    previous_corner = polygon[corner_index - 1]
    next_corner = polygon[(corner_index + 1) % 4]
    # CASE 1: 접힌 크기를 정해 둠 → 그 크기에서 ±15%만 흔든다
    if options.dog_ear_size_mm is not None:
        leg_a_mm = options.dog_ear_size_mm * rng.uniform(0.85, 1.15)
        leg_b_mm = options.dog_ear_size_mm * rng.uniform(0.85, 1.15)
    # CASE 2: 8~25mm 무작위
    else:
        leg_a_mm = rng.uniform(8, 25)
        leg_b_mm = rng.uniform(8, 25)
    leg_a = corner + (previous_corner - corner) / np.linalg.norm(previous_corner - corner) * mm_to_px(leg_a_mm)
    leg_b = corner + (next_corner - corner) / np.linalg.norm(next_corner - corner) * mm_to_px(leg_b_mm)
    # 접힌 모서리 끝 = 접는 선(leg_a ~ leg_b)에 대해 원래 모서리를 뒤집은 점
    fold_unit = (leg_b - leg_a) / np.linalg.norm(leg_b - leg_a)
    projected = leg_a + fold_unit * np.dot(corner - leg_a, fold_unit)
    folded_tip = 2 * projected - corner
    points = []
    for index in range(4):
        # CASE: 접힌 모서리 → 모서리 대신 접는 선의 두 끝점
        if index == corner_index:
            points.extend([leg_a, leg_b])
        # CASE: 그대로인 모서리
        else:
            points.append(polygon[index])
    return np.array(points, dtype=np.float64), np.array([leg_a, leg_b, folded_tip], dtype=np.float64)


def draw_folded_flap(paper: np.ndarray, flap: np.ndarray, paper_rgb: tuple, rng: random.Random) -> np.ndarray:
    """접혀 올라온 뒷면 삼각형을 그린다: 조금 어두운 뒷면 색, 접힌 선, 삼각형 둘레의 옅은 그림자."""
    height, width = paper.shape[:2]
    flap_mask = polygon_mask(flap, width, height).astype(np.float32) / 255.0
    # 삼각형 둘레의 옅은 그림자 (접힌 종이가 살짝 떠 있어 생김)
    shadow = cv2.GaussianBlur(flap_mask, (0, 0), mm_to_px(0.5)) * (1 - flap_mask)
    result = paper.astype(np.float32) * (1 - shadow[..., None] * rng.uniform(0.25, 0.4))
    back_color = np.array(paper_rgb, dtype=np.float32) * rng.uniform(0.88, 0.95)
    result = result * (1 - flap_mask[..., None]) + back_color * flap_mask[..., None]
    crease_color = tuple(int(value * 0.75) for value in paper_rgb)
    cv2.line(result, tuple(int(v) for v in flap[0]), tuple(int(v) for v in flap[1]), crease_color, 2, cv2.LINE_AA)
    return np.clip(result, 0, 255).astype(np.uint8)


def smooth_curve(points: np.ndarray, rounds: int = 3) -> np.ndarray:
    """꺾은선을 부드러운 곡선으로 만든다 (Chaikin 방식: 꺾인 곳을 깎아 내기를 되풀이)."""
    for _ in range(rounds):
        first = points[:-1] * 0.75 + points[1:] * 0.25
        second = points[:-1] * 0.25 + points[1:] * 0.75
        points = np.vstack([points[:1], np.stack([first, second], axis=1).reshape(-1, 2), points[-1:]])
    return points


def make_photo_block(block_w: int, block_h: int, rng: random.Random) -> np.ndarray:
    """사진·그림처럼 밝기가 고르지 않은 어두운 사각형 이미지(RGB)를 만든다."""
    cell = max(4, int(mm_to_px(rng.uniform(3, 8))))
    grid = np.array([[rng.random() for _ in range(block_w // cell + 2)] for _ in range(block_h // cell + 2)], dtype=np.float32)
    pattern = cv2.resize(grid, (block_w, block_h), interpolation=cv2.INTER_CUBIC)
    low, high = rng.uniform(15, 60), rng.uniform(120, 215)
    gray = low + np.clip(pattern, 0, 1) * (high - low)
    tint = np.array([rng.uniform(0.9, 1.1) for _ in range(3)], dtype=np.float32)
    return np.clip(gray[..., None] * tint, 0, 255).astype(np.uint8)


def make_landscape_picture(picture_w: int, picture_h: int, rng: random.Random) -> np.ndarray:
    """흑백 풍경 그림(하늘·구름·해·먼 산·가까운 산·나무·들판)을 만든다 (RGB, 회색조)."""
    rows = np.linspace(0.0, 1.0, picture_h, dtype=np.float32)[:, None]
    sky_top, sky_bottom = rng.uniform(110, 160), rng.uniform(185, 220)
    image = np.repeat(sky_top + (sky_bottom - sky_top) * rows, picture_w, axis=1)
    # 구름: 낮은 주파수 무늬를 하늘 위쪽에만
    cloud_grid = np.array([[rng.random() for _ in range(9)] for _ in range(6)], dtype=np.float32)
    clouds = cv2.resize(cloud_grid, (picture_w, picture_h), interpolation=cv2.INTER_CUBIC)
    image += np.clip(clouds - 0.55, 0, 1) * 70 * np.clip(1.0 - rows * 1.6, 0, 1)
    # 해
    radius = int(min(picture_w, picture_h) * rng.uniform(0.05, 0.09))
    cv2.circle(image, (int(picture_w * rng.uniform(0.15, 0.85)), int(picture_h * rng.uniform(0.12, 0.3))), radius, 245, -1, cv2.LINE_AA)
    # 산: 먼 산(밝게) → 가까운 산(어둡게) 순서로 겹쳐 그린다
    for level, value in ((rng.uniform(0.35, 0.45), rng.uniform(140, 165)), (rng.uniform(0.5, 0.6), rng.uniform(90, 115)), (rng.uniform(0.68, 0.78), rng.uniform(45, 70))):
        step = max(4, picture_w // rng.randint(8, 16))
        ridge_x = np.arange(0, picture_w + step, step, dtype=np.float32)
        ridge_y = np.array([picture_h * (level + rng.uniform(-0.12, 0.08)) for _ in ridge_x], dtype=np.float32)
        ridge = smooth_curve(np.stack([ridge_x, ridge_y], axis=1), rounds=3)
        outline = np.vstack([ridge, [[picture_w, picture_h], [0, picture_h]]])
        cv2.fillPoly(image, [np.round(outline).astype(np.int32)], float(value), cv2.LINE_AA)
    # 가까운 들판의 나무: 어두운 세모 모양
    for _ in range(rng.randint(4, 10)):
        tree_x = rng.uniform(0.03, 0.97) * picture_w
        tree_bottom = picture_h * rng.uniform(0.82, 0.97)
        tree_h = picture_h * rng.uniform(0.08, 0.18)
        tree_w = tree_h * rng.uniform(0.35, 0.5)
        tree = np.array([[tree_x, tree_bottom - tree_h], [tree_x + tree_w / 2, tree_bottom], [tree_x - tree_w / 2, tree_bottom]])
        cv2.fillPoly(image, [np.round(tree).astype(np.int32)], float(rng.uniform(15, 35)), cv2.LINE_AA)
    # 인쇄된 사진 같은 고운 알갱이
    grain = np.random.default_rng(rng.randrange(2 ** 32)).normal(0.0, 4.0, size=(picture_h, picture_w)).astype(np.float32)
    image += cv2.GaussianBlur(grain, (0, 0), 1.0)
    gray = np.clip(image, 0, 255).astype(np.uint8)
    return np.repeat(gray[..., None], 3, axis=2)


def adjust_photo_tone(picture: np.ndarray, tone: str) -> np.ndarray:
    """흑백 풍경 그림의 밝기를 바꾼다 (normal: 그대로 / dark: 어둡게 / bright: 밝게)."""
    gray = picture.astype(np.float32)
    # CASE 1: 어두운 사진 → 전체를 어둡게 (밝은 하늘도 회색이 된다)
    if tone == "dark":
        gray = gray * 0.55
    # CASE 2: 밝은 사진 → 어두운 곳을 밝게 끌어올린다 (산·나무도 옅은 회색)
    elif tone == "bright":
        gray = 255 - (255 - gray) * 0.5
    # CASE 3: 보통 → 그대로
    return np.clip(gray, 0, 255).astype(np.uint8)


def add_copy_edge(paper: np.ndarray, side: str, rng: random.Random) -> np.ndarray:
    """복사본처럼 종이 끝 안쪽에 어두운 띠를 그린다 (깊이 1~6mm, 밝기 20~70, 안쪽 끝은 ±0.6mm 들쭉날쭉, 종이 결은 조금 남김)."""
    height, width = paper.shape[:2]
    depth = mm_to_px(rng.uniform(1.0, 6.0))
    value = rng.uniform(20, 70)
    length = width if side in ("top", "bottom") else height
    wobble = cv2.resize(np.array([[rng.uniform(-0.6, 0.6) for _ in range(12)]], dtype=np.float32), (length, 1), interpolation=cv2.INTER_CUBIC)[0]
    limit = np.maximum(depth + wobble * mm_to_px(1.0), mm_to_px(0.5))
    # CASE: 변마다 종이 끝에서 안쪽으로의 거리로 띠를 정한다
    if side == "top":
        band = np.arange(height)[:, None] < limit[None, :]
    elif side == "bottom":
        band = (height - 1 - np.arange(height))[:, None] < limit[None, :]
    elif side == "left":
        band = np.arange(width)[None, :] < limit[:, None]
    else:
        band = (width - 1 - np.arange(width))[None, :] < limit[:, None]
    darkened = paper.astype(np.float32)
    darkened[band] = darkened[band] * 0.25 + value * 0.75
    return np.clip(darkened, 0, 255).astype(np.uint8)


def stamp_hidden_by_picture(paper: np.ndarray, ink: np.ndarray, ink_color: np.ndarray, origin: tuple) -> bool:
    """도장을 찍기 전 종이(사진)에서, 도장 자리의 바탕이 어둡거나 얼룩덜룩해 넘버링이 거의 안 보이는지 본다.

    도장 잉크 둘레(잉크가 없는 곳)의 밝기 평균과 잉크 밝기 차이가 100보다 작거나, 바탕 밝기가 고르지 않으면(표준편차 25 초과) 안 보인다고 본다.
    """
    paper_h, paper_w = paper.shape[:2]
    layer_h, layer_w = ink.shape
    x0, y0 = origin
    paper_x0, paper_y0 = max(x0, 0), max(y0, 0)
    paper_x1, paper_y1 = min(x0 + layer_w, paper_w), min(y0 + layer_h, paper_h)
    # CASE: 도장이 종이와 겹치지 않음 → 판단할 것이 없다
    if paper_x1 <= paper_x0 or paper_y1 <= paper_y0:
        return False
    region = paper[paper_y0:paper_y1, paper_x0:paper_x1].astype(np.float32).mean(axis=2)
    ink_part = ink[paper_y0 - y0:paper_y1 - y0, paper_x0 - x0:paper_x1 - x0]
    surrounding = region[ink_part < 0.05]
    # CASE: 잉크 둘레가 거의 없음 → 판단할 수 없으니 보인다고 본다
    if surrounding.size < 50:
        return False
    ink_gray = float(np.mean(ink_color))
    return bool(surrounding.mean() - ink_gray < 100 or surrounding.std() > 25)


def draw_bar_chart(draw, box: tuple, text_color: tuple, font, korean: bool, place_word, word_boxes: list, allowed_mask, rng: random.Random) -> None:
    """막대그래프(세로축·가로축, 회색 막대, 눈금 숫자, 막대 이름)를 box 안에 그리고 정답 내용에 넣는다."""
    x0, y0, x1, y1 = box
    # CASE: 그래프를 그릴 높이가 30mm도 안 됨 (작은 종이에서 제목 아래 넘버링 자리까지가 좁음) → 그래프를 그리지 않는다
    if y1 - y0 < mm_to_px(30):
        return
    axis_left = x0 + mm_to_px(14)
    axis_bottom = y1 - mm_to_px(8)
    line_width = max(2, int(round(mm_to_px(0.3))))
    # 축 (정답 내용에도 넣는다)
    draw.line((axis_left, y0, axis_left, axis_bottom), fill=text_color, width=line_width)
    draw.line((axis_left, axis_bottom, x1, axis_bottom), fill=text_color, width=line_width)
    word_boxes.append(box_corners((axis_left - line_width, y0, x1, axis_bottom + line_width)))
    # 세로축 눈금 숫자
    for tick in range(5):
        tick_y = axis_bottom - (axis_bottom - y0) * tick / 4
        place_word(x0, tick_y - mm_to_px(2), str(tick * 25), font, allowed_mask)
    # 막대와 막대 이름 (한글: 1월, 2월 … / 영문: Q1, Q2 …)
    bar_count = rng.randint(4, 8)
    slot = (x1 - axis_left) / bar_count
    for index in range(bar_count):
        bar_left = axis_left + slot * (index + 0.2)
        bar_right = axis_left + slot * (index + 0.8)
        bar_top = axis_bottom - (axis_bottom - y0) * rng.uniform(0.2, 0.95)
        shade = rng.randint(70, 170)
        draw.rectangle((bar_left, bar_top, bar_right, axis_bottom), fill=(shade, shade, shade), outline=text_color, width=line_width)
        word_boxes.append(box_corners((bar_left, bar_top, bar_right, axis_bottom)))
        label = f"{index + 1}월" if korean else f"Q{index + 1}"
        place_word(bar_left, axis_bottom + mm_to_px(1.5), label, font, allowed_mask)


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


def low_frequency_noise(width: int, height: int, cell_px: float, rng: random.Random) -> np.ndarray:
    """cell_px 크기로 천천히 바뀌는 0~1 무늬를 만든다 (변색 폭·끊김처럼 고르지 않은 변화용)."""
    columns = max(2, int(width / cell_px) + 2)
    rows = max(2, int(height / cell_px) + 2)
    grid = np.array([[rng.random() for _ in range(columns)] for _ in range(rows)], dtype=np.float32)
    return np.clip(cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC), 0, 1)


def add_edge_rim(paper: np.ndarray, alpha: np.ndarray, rng: random.Random) -> np.ndarray:
    """종이 끝을 갈색으로 변색시킨다 (실제 오래된 종이: 끝에서 0.6~2.5mm, 폭이 변을 따라 들쭉날쭉하고 끝으로 갈수록 진함).

    alpha: 종이 모양 (255 = 종이). 종이 이미지 테두리 밖도 종이 끝으로 보도록 한 칸 둘레를 0으로 둘러 거리를 잰다
    """
    height, width = paper.shape[:2]
    padded = cv2.copyMakeBorder((alpha > 0).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    rim_width = mm_to_px(0.6) + low_frequency_noise(width, height, mm_to_px(rng.uniform(12, 30)), rng) * mm_to_px(rng.uniform(1.0, 1.9))
    rim = np.clip(1 - distance / rim_width, 0, 1) ** 1.4
    # 변색이 고르지 않게 잔 무늬를 곱한다
    rim *= 0.65 + 0.35 * low_frequency_noise(width, height, mm_to_px(2.0), rng)
    strength = rng.uniform(0.2, 0.38)
    # RGB: 파랑이 가장 많이 빠져 갈색이 된다
    factor = 1 - rim[..., None] * strength * np.array([0.55, 0.8, 1.15], dtype=np.float32)
    return np.clip(paper.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def add_crackle(paper: np.ndarray, rng: random.Random) -> np.ndarray:
    """한지 균열 결: 4~10mm 크기 칸(보로노이 칸)의 경계를 따라 가는 균열선이 그물처럼 보이고, 군데군데 끊긴다."""
    height, width = paper.shape[:2]
    scale = 0.5  # 계산량을 줄이려고 절반 크기에서 칸을 나눈다
    small_w, small_h = max(2, int(width * scale)), max(2, int(height * scale))
    cell = mm_to_px(rng.uniform(4, 10)) * scale
    seeds = np.full((small_h, small_w), 255, dtype=np.uint8)
    for _ in range(max(4, int(small_w * small_h / (cell * cell)))):
        seeds[int(rng.uniform(0, small_h)), int(rng.uniform(0, small_w))] = 0
    _, labels = cv2.distanceTransformWithLabels(seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    boundary = np.zeros((small_h, small_w), dtype=np.uint8)
    boundary[:, 1:] |= (labels[:, 1:] != labels[:, :-1]).astype(np.uint8)
    boundary[1:, :] |= (labels[1:, :] != labels[:-1, :]).astype(np.uint8)
    cracks = cv2.resize(boundary.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)
    # 군데군데 끊긴 균열: 6mm 크기 무늬가 문턱보다 낮은 곳의 균열을 지운다
    cracks *= (low_frequency_noise(width, height, mm_to_px(6), rng) > rng.uniform(0.3, 0.45)).astype(np.float32)
    cracks = cv2.GaussianBlur(cracks, (0, 0), 0.7)
    darkness = rng.uniform(16, 30)
    return np.clip(paper.astype(np.float32) - cracks[..., None] * darkness * np.array([0.9, 1.0, 1.05], dtype=np.float32), 0, 255).astype(np.uint8)


def add_old_tape(paper: np.ndarray, rng: random.Random) -> np.ndarray:
    """누렇게 바랜 테이프 자국 2~3개를 위쪽 종이 끝에 걸쳐 붙인다 (종이 밖 부분은 종이 이미지 밖이라 보이지 않는다)."""
    height, width = paper.shape[:2]
    result = paper.astype(np.float32)
    amber = np.array([214, 180, 116], dtype=np.float32)
    for _ in range(rng.randint(2, 3)):
        tape_w = mm_to_px(rng.uniform(20, 45))
        tape_h = mm_to_px(rng.uniform(6, 12))
        x0 = int(rng.uniform(0.04, 0.96) * width - tape_w / 2)
        y0 = int(-mm_to_px(rng.uniform(0, 2)))
        x1, y1 = int(x0 + tape_w), int(y0 + tape_h)
        mask = np.zeros((height, width), dtype=np.float32)
        cv2.rectangle(mask, (x0, y0), (x1, y1), 1.0, -1)
        edge = np.zeros((height, width), dtype=np.float32)
        cv2.rectangle(edge, (x0, y0), (x1, y1), 1.0, max(2, int(mm_to_px(0.3))))
        weight = (mask * rng.uniform(0.4, 0.55) + edge * 0.2)[..., None]
        result = result * (1 - weight) + amber * weight
    return np.clip(result, 0, 255).astype(np.uint8)


def draw_thumbtack(paper: np.ndarray, rng: random.Random) -> tuple:
    """왼쪽 아래 모서리 가까이에 압정 머리(금속 원판과 그림자)를 그린다. 돌려주는 값: 압정과 그림자를 감싸는 상자."""
    height, width = paper.shape[:2]
    radius = mm_to_px(rng.uniform(2.8, 4.0))
    center_x = mm_to_px(rng.uniform(7, 13))
    center_y = height - mm_to_px(rng.uniform(7, 13))
    offset = mm_to_px(0.9)
    shadow = np.zeros((height, width), dtype=np.float32)
    cv2.circle(shadow, (int(center_x + offset), int(center_y + offset)), int(radius * 1.05), 1.0, -1, cv2.LINE_AA)
    shadow = cv2.GaussianBlur(shadow, (0, 0), mm_to_px(0.5)) * 0.45
    result = paper.astype(np.float32) * (1 - shadow[..., None])
    rows = np.arange(height, dtype=np.float32)[:, None]
    columns = np.arange(width, dtype=np.float32)[None, :]
    distance = np.sqrt((columns - center_x) ** 2 + (rows - center_y) ** 2) / radius
    disk = np.clip((1.0 - distance) * radius / 1.5, 0, 1)
    # 금속 원판: 가장자리는 어둡고 왼쪽 위가 밝게 빛난다
    highlight = np.exp(-(((columns - (center_x - radius * 0.35)) ** 2 + (rows - (center_y - radius * 0.35)) ** 2) / (radius * 0.45) ** 2))
    metal = 95 + 70 * (1 - distance.clip(0, 1)) + 80 * highlight
    result = result * (1 - disk[..., None]) + (metal[..., None] * np.array([1.0, 1.0, 1.03], dtype=np.float32)) * disk[..., None]
    paper[:] = np.clip(result, 0, 255).astype(np.uint8)
    return (center_x - radius, center_y - radius, center_x + radius + offset, center_y + radius + offset)


def make_red_seal(size_px: int, rng: random.Random) -> Image.Image:
    """빨간 네모 도장(테두리 + 네 글자, 인주가 고르지 않음)을 투명 바탕 RGBA 그림으로 만든다."""
    layer = Image.new("RGBA", (size_px, size_px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    color = (rng.randint(185, 215), rng.randint(30, 60), rng.randint(35, 60), rng.randint(170, 215))
    border = max(2, int(size_px * rng.uniform(0.06, 0.09)))
    draw.rectangle((0, 0, size_px - 1, size_px - 1), outline=color, width=border)
    characters = rng.choice(SEAL_CHARS)
    seal_font = ImageFont.truetype(font_path(CJK_FONT_FILES), int(size_px * 0.36))
    cell = (size_px - 2 * border) / 2
    # 도장 글자는 오른쪽 위부터 세로로 읽는다
    for index, character in enumerate(characters):
        column = 1 - index // 2
        row = index % 2
        box = draw.textbbox((0, 0), character, font=seal_font)
        x = border + column * cell + (cell - (box[2] - box[0])) / 2 - box[0]
        y = border + row * cell + (cell - (box[3] - box[1])) / 2 - box[1]
        draw.text((x, y), character, font=seal_font, fill=color)
    # 인주가 고르지 않게 군데군데 옅게
    pixels = np.array(layer)
    pixels[..., 3] = (pixels[..., 3].astype(np.float32) * (0.55 + 0.45 * low_frequency_noise(size_px, size_px, max(4.0, size_px / 6), rng))).astype(np.uint8)
    return Image.fromarray(pixels).rotate(rng.uniform(-6, 6), resample=Image.Resampling.BICUBIC, expand=True)


def make_side_label(rng: random.Random) -> np.ndarray:
    """배접지에 붙은 소장 라벨 그림(RGB): 흰 종이에 가는 칸 선과 작은 글씨."""
    label_w = int(mm_to_px(rng.uniform(18, 24)))
    label_h = int(mm_to_px(rng.uniform(28, 38)))
    value = rng.randint(240, 250)
    label = Image.new("RGB", (label_w, label_h), (value, value, value - 3))
    draw = ImageDraw.Draw(label)
    line_color = (rng.randint(60, 100),) * 3
    line_px = max(1, int(mm_to_px(0.15)))
    draw.rectangle((0, 0, label_w - 1, label_h - 1), outline=line_color, width=line_px)
    small_font = ImageFont.truetype(font_path(CJK_FONT_FILES), int(mm_to_px(1.8)))
    rows = rng.randint(4, 5)
    for index in range(1, rows):
        y = label_h * index / rows
        draw.line((0, y, label_w, y), fill=line_color, width=line_px)
    for index in range(rows):
        y = label_h * index / rows + mm_to_px(1.0)
        draw.text((mm_to_px(1.2), y), rng.choice(["소장번호", "名稱", "1", "20.0 × 40.4 cm", "敎旨", "등록"]), font=small_font, fill=line_color)
    return np.array(label)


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


def visible_word_boxes(word_boxes: list, alpha: np.ndarray) -> list:
    """글자 상자를 종이 모양(alpha) 안에 보이는 부분을 감싸는 상자로 줄인다. 보이는 부분이 없는 상자는 뺀다 (울퉁불퉁한 변용, 2026-11-07).

    글자는 종이 이미지에 그린 뒤 종이 모양으로 잘라 내므로, 종이 끝이 들어간 곳에 걸린 글자의 종이 밖 부분은 스캔에 없다.
    """
    height, width = alpha.shape[:2]
    visible = []
    for box in word_boxes:
        corners = np.asarray(box, dtype=np.float64)
        x0, y0 = np.floor(corners.min(axis=0)).astype(int)
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, width), min(y1, height)
        # CASE: 상자가 종이 이미지 밖 → 뺀다
        if x1 <= x0 or y1 <= y0:
            continue
        inside = alpha[y0:y1, x0:x1] > 0
        # CASE: 상자 전체가 종이 안 → 그대로
        if inside.all():
            visible.append(box)
            continue
        rows = np.where(inside.any(axis=1))[0]
        columns = np.where(inside.any(axis=0))[0]
        # CASE: 보이는 부분이 있음 → 그 부분을 감싸는 상자 (없으면 뺀다)
        if len(rows) and len(columns):
            visible.append(box_corners((x0 + columns[0], y0 + rows[0], x0 + columns[-1] + 1, y0 + rows[-1] + 1)))
    return visible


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

    돌려주는 값: (잉크 농도 배열 0~1, 잉크 영역 네 꼭짓점(레이어 좌표), 잉크 색, 잉크 볼록 껍질 점들(레이어 좌표))
    잉크 영역 네 꼭짓점은 기울어진 직사각형이라 모서리가 실제 잉크보다 튀어나온다. 1mm 여백 검사에는 볼록 껍질을 쓴다.
    """
    font_file = rng.choice(STAMP_FONT_FILES)
    digit_height_px = mm_to_px(rng.uniform(3.2, 5.0))
    # CASE: 작은 도장 숫자
    if options.stamp_scale == "small":
        digit_height_px = mm_to_px(rng.uniform(2.4, 3.2))
    # CASE: 큰 도장 숫자
    elif options.stamp_scale == "large":
        digit_height_px = mm_to_px(rng.uniform(5.0, 6.5))
    font = ImageFont.truetype(font_path(font_file), int(digit_height_px * 1.35))

    probe = Image.new("L", (10, 10))
    left, top, right, bottom = ImageDraw.Draw(probe).textbbox((0, 0), text, font=font)
    pad = 20
    # CASE: 도장이 더 기울어 찍힘 → 돌렸을 때 글자 끝이 레이어 밖으로 나가지 않도록 둘레를 넓힌다
    if options.stamp_extra_tilt:
        pad += int((right - left) * np.sin(np.radians(abs(options.stamp_extra_tilt) + 2.5)) / 2) + 10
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
    stamp_angle = rng.uniform(-2.5, 2.5) + options.stamp_extra_tilt
    layer_h, layer_w = ink.shape
    rotation = cv2.getRotationMatrix2D((layer_w / 2, layer_h / 2), stamp_angle, 1.0)
    ink = cv2.warpAffine(ink, rotation, (layer_w, layer_h), flags=cv2.INTER_LINEAR)
    ink = cv2.GaussianBlur(ink, (0, 0), 0.8)
    # CASE: 번진 도장 → 살짝 비켜 두 번 찍힌 옅은 자국과 한 방향 번짐
    if options.stamp_smudge:
        shift = np.float32([[1, 0, mm_to_px(rng.uniform(-0.4, 0.4))], [0, 1, mm_to_px(rng.uniform(-0.4, 0.4))]])
        ghost = cv2.warpAffine(ink, shift, (layer_w, layer_h), flags=cv2.INTER_LINEAR)
        ink = np.maximum(ink, ghost * rng.uniform(0.35, 0.6))
        smear_length = max(3, int(mm_to_px(rng.uniform(0.2, 0.5))))
        smear = np.zeros((smear_length, smear_length), dtype=np.float32)
        smear[smear_length // 2, :] = 1.0 / smear_length
        smear = cv2.warpAffine(smear, cv2.getRotationMatrix2D((smear_length / 2 - 0.5, smear_length / 2 - 0.5), rng.uniform(0, 180), 1.0), (smear_length, smear_length))
        ink = cv2.filter2D(ink, -1, smear / max(float(smear.sum()), 1e-6))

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
    # 픽셀 칸 전체를 덮도록 점마다 오른쪽·아래 모서리도 넣어 볼록 껍질을 만든다
    pixel_corners = np.concatenate([ink_points, ink_points + [1, 0], ink_points + [0, 1], ink_points + [1, 1]]).astype(np.float32)
    ink_hull = cv2.convexHull(pixel_corners).reshape(-1, 2).astype(np.float64)
    return ink, ink_corners, ink_color, ink_hull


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
    # CASE: 도장 쪽 변이 울퉁불퉁함 → 들어간 깊이만큼 더 안쪽에 찍는다 (도장이 덮개에 걸치지 않게. 난수는 쓰지 않는다)
    if options.rough_sides:
        extra = mm_to_px(options.rough_amplitude_mm + 1.5)
        horizontal_side = "left" if options.stamp_position.endswith("left") else "right"
        vertical_side = "top" if options.stamp_position.startswith("top") else "bottom"
        margin_x += extra if horizontal_side in options.rough_sides and options.stamp_position != "bottom_center" else 0.0
        margin_y += extra if vertical_side in options.rough_sides else 0.0
    positions = {
        "bottom_right": (width - margin_x, height - margin_y),
        "bottom_left": (margin_x, height - margin_y),
        "top_right": (width - margin_x, margin_y),
        "top_left": (margin_x, margin_y),
        "bottom_center": (width / 2, height - margin_y),
    }
    return positions[options.stamp_position]


def place_photo_block(pil_paper, allowed_mask, reserved_boxes: list, word_boxes: list, width: int, height: int, rng: random.Random) -> None:
    """사진·그림 같은 어두운 사각형을 놓는다 (절반은 종이 끝에서 1.5~4mm 가까이). 놓은 자리는 정답 내용과 비워 둘 자리에 넣는다."""
    block_w = int(mm_to_px(rng.uniform(25, 60)))
    block_h = int(mm_to_px(rng.uniform(25, 45)))
    near_edge = rng.random() < 0.5
    for _ in range(50):
        # CASE 1: 종이 끝 가까이 → 왼쪽·위·오른쪽 변 중 하나에 붙인다 (아래쪽은 넘버링 자리와 겹치기 쉬워 뺀다)
        if near_edge:
            side = rng.choice(["left", "top", "right"])
            gap = mm_to_px(rng.uniform(1.5, 4.0))
            # CASE: 왼쪽 변
            if side == "left":
                x0, y0 = gap, rng.uniform(0.15, 0.6) * height
            # CASE: 위쪽 변
            elif side == "top":
                x0, y0 = rng.uniform(0.1, 0.6) * width, gap
            # CASE: 오른쪽 변
            else:
                x0, y0 = width - gap - block_w, rng.uniform(0.15, 0.6) * height
        # CASE 2: 본문 안쪽
        else:
            x0, y0 = rng.uniform(0.1, 0.6) * width, rng.uniform(0.1, 0.6) * height
        x0, y0 = int(x0), int(y0)
        box = (x0, y0, x0 + block_w, y0 + block_h)
        # CASE: 종이 안에 들어가고 다른 자리와 겹치지 않으면 놓는다
        if box_inside_mask(box, allowed_mask) and not box_overlaps(box, reserved_boxes):
            pil_paper.paste(Image.fromarray(make_photo_block(block_w, block_h, rng)), (x0, y0))
            word_boxes.append(box_corners(box))
            reserved_boxes.append((x0 - mm_to_px(2), y0 - mm_to_px(2), x0 + block_w + mm_to_px(2), y0 + block_h + mm_to_px(2)))
            return


def place_distractor_number(draw, allowed_mask, reserved_boxes: list, word_boxes: list, width: int, height: int, rng: random.Random) -> None:
    """넘버링 찾는 영역(오른쪽 40% × 아래 25%) 안이지만 모서리 구역(오른쪽 25% × 아래 15%) 밖에 넘버링 형식의 숫자를 외따로 놓는다.

    본문 글자는 둘레(옆 6mm, 위아래 4mm)를 비워, 프로그램이 보기에 도장처럼 외따로 찍힌 숫자가 된다.
    """
    font = ImageFont.truetype(font_path(rng.choice(BODY_FONT_FILES)), int(mm_to_px(rng.uniform(2.8, 4.0))))
    text = make_stamp_text(rng)
    for _ in range(50):
        x = rng.uniform(0.63, 0.70) * width
        y = rng.uniform(0.77, 0.82) * height
        box = draw.textbbox((x, y), text, font=font)
        clearance = (box[0] - mm_to_px(6), box[1] - mm_to_px(4), box[2] + mm_to_px(6), box[3] + mm_to_px(4))
        # CASE: 종이 안이고 넘버링·다른 자리와 겹치지 않으면 놓는다
        if box_inside_mask(box, allowed_mask) and not box_overlaps(clearance, reserved_boxes):
            value = rng.randint(20, 60)
            draw.text((x, y), text, font=font, fill=(value, value, value))
            word_boxes.append(box_corners(box))
            reserved_boxes.append(clearance)
            return


def draw_ruled_lines(draw, allowed_mask, reserved_boxes: list, word_boxes: list, height: int, rng: random.Random) -> None:
    """공책처럼 종이 끝에서 1.5~4mm까지 이어지는 가는 가로줄을 긋는다. 비워 둔 자리(넘버링·사진 등)에서는 끊는다."""
    line_width = rng.choice([2, 3])
    line_color = rng.choice([(150, 172, 212), (140, 140, 145), (120, 150, 200)])
    spacing = mm_to_px(rng.uniform(7, 9))
    gap_left, gap_right = mm_to_px(rng.uniform(1.5, 4.0)), mm_to_px(rng.uniform(1.5, 4.0))
    y = mm_to_px(rng.uniform(12, 25))
    while y < height - mm_to_px(12):
        top = int(y)
        bottom = top + line_width - 1
        inside = np.where(allowed_mask[top:bottom + 1].min(axis=0) > 0)[0]
        # CASE: 이 높이에 종이가 있음 → 종이 끝에서 조금 떨어진 곳까지 긋는다
        if len(inside) > 0:
            segments = [(inside[0] + gap_left, inside[-1] - gap_right)]
            for box_x0, box_y0, box_x1, box_y1 in reserved_boxes:
                # CASE: 비워 둔 자리와 높이가 겹치지 않음 → 그대로
                if box_y1 < top or box_y0 > bottom:
                    continue
                split = []
                for start, end in segments:
                    # CASE: 이 줄 조각은 비워 둔 자리와 겹치지 않음
                    if box_x1 <= start or box_x0 >= end:
                        split.append((start, end))
                        continue
                    # CASE: 비워 둔 자리 왼쪽에 남는 부분
                    if box_x0 > start:
                        split.append((start, box_x0))
                    # CASE: 비워 둔 자리 오른쪽에 남는 부분
                    if box_x1 < end:
                        split.append((box_x1, end))
                segments = split
            for start, end in segments:
                box = (int(np.ceil(start)), top, int(np.floor(end)), bottom + 1)
                # CASE: 5mm보다 긴 조각이고 종이 안에 있을 때만 긋는다
                if box[2] - box[0] > mm_to_px(5) and box_inside_mask(box, allowed_mask):
                    draw.rectangle((box[0], top, box[2] - 1, bottom), fill=line_color)
                    word_boxes.append(box_corners(box))
        y += spacing


def draw_handwriting(draw, allowed_mask, reserved_boxes: list, word_boxes: list, width: int, height: int, rng: random.Random) -> None:
    """손글씨 서명·메모 같은 부드러운 곡선 1~3개를 그린다 (절반은 종이 끝에서 1.5~3mm 가까이)."""
    pen_color = rng.choice([(30, 50, 150), (25, 25, 30), (20, 60, 120)])
    pen_width = max(3, int(round(mm_to_px(rng.uniform(0.3, 0.5)))))
    half = pen_width / 2 + 1
    for _ in range(rng.randint(1, 3)):
        scribble_w, scribble_h = mm_to_px(rng.uniform(15, 40)), mm_to_px(rng.uniform(5, 12))
        near_edge = rng.random() < 0.5
        for _ in range(30):
            # CASE 1: 종이 끝 가까이 → 네 변 중 하나에서 1.5~3mm 떨어진 곳
            if near_edge:
                side = rng.choice(["top", "bottom", "left", "right"])
                gap = mm_to_px(rng.uniform(1.5, 3.0)) + half
                # CASE: 위쪽 변
                if side == "top":
                    x0, y0 = rng.uniform(0.1, 0.7) * width, gap
                # CASE: 아래쪽 변
                elif side == "bottom":
                    x0, y0 = rng.uniform(0.1, 0.5) * width, height - gap - scribble_h
                # CASE: 왼쪽 변
                elif side == "left":
                    x0, y0 = gap, rng.uniform(0.1, 0.8) * height
                # CASE: 오른쪽 변
                else:
                    x0, y0 = width - gap - scribble_w, rng.uniform(0.1, 0.6) * height
            # CASE 2: 본문 위 아무 곳
            else:
                x0, y0 = rng.uniform(0.1, 0.7) * width, rng.uniform(0.1, 0.8) * height
            count = rng.randint(7, 13)
            control = np.array([[x0 + scribble_w * index / (count - 1), y0 + rng.uniform(0, 1) * scribble_h] for index in range(count)])
            curve = smooth_curve(control)
            box = (curve[:, 0].min() - half, curve[:, 1].min() - half, curve[:, 0].max() + half, curve[:, 1].max() + half)
            # CASE: 종이 안이고 넘버링 등 비워 둔 자리와 겹치지 않으면 그린다
            if box_inside_mask(box, allowed_mask) and not box_overlaps(box, reserved_boxes):
                draw.line([tuple(point) for point in curve], fill=pen_color, width=pen_width, joint="curve")
                word_boxes.append(box_corners(box))
                break


def make_envelope_polygon(width: float, body_top: float, height: float, options: SampleOptions, rng: random.Random) -> np.ndarray:
    """덮개가 펼쳐진 봉투 모양 다각형을 만든다 (몸통 직사각형 위로 덮개가 튀어나옴, body_top: 몸통이 시작되는 높이).

    서류봉투: 덮개 양 끝이 비스듬히 깎인 사다리꼴. 돈봉투: 가운데가 뾰족하고 끝이 둥근 덮개.
    """
    # CASE 1: 서류봉투 → 양 끝을 8~20mm 비스듬히 깎은 사다리꼴 덮개
    if options.envelope == "document":
        chamfer = mm_to_px(rng.uniform(8, 20))
        flap = [[0.0, body_top], [chamfer, 0.0], [width - chamfer, 0.0], [width, body_top]]
    # CASE 2: 돈봉투 → 가운데가 뾰족한 덮개 (꼭짓점을 둥글게 다듬는다)
    else:
        tip = mm_to_px(rng.uniform(3, 8))
        outline = np.array([[0.0, body_top], [width / 2 - tip, tip * 0.5], [width / 2, 0.0], [width / 2 + tip, tip * 0.5], [width, body_top]])
        flap = smooth_curve(outline, rounds=2).tolist()
        flap[0], flap[-1] = [0.0, body_top], [width, body_top]
    return np.array(flap + [[width, height], [0.0, height]], dtype=np.float64)


def add_kraft_specks(paper: np.ndarray, rng: random.Random) -> np.ndarray:
    """크라프트지(재생지)의 작은 어두운 티와 짧은 섬유를 그린다."""
    height, width = paper.shape[:2]
    result = paper.copy()
    for _ in range(int(width * height / mm_to_px(12) ** 2)):
        center = (rng.randrange(width), rng.randrange(height))
        darker = tuple(max(0, int(value) - rng.randint(18, 45)) for value in paper[center[1], center[0]])
        # CASE: 짧은 섬유 (대부분은 작은 점)
        if rng.random() < 0.3:
            angle = rng.uniform(0, np.pi)
            length = mm_to_px(rng.uniform(0.6, 2.0))
            end = (int(center[0] + np.cos(angle) * length), int(center[1] + np.sin(angle) * length))
            cv2.line(result, center, end, darker, 1, cv2.LINE_AA)
        # 작은 점
        else:
            cv2.circle(result, center, rng.randint(1, 2), darker, -1, cv2.LINE_AA)
    return result


def draw_envelope_flap(paper: np.ndarray, body_top: int, options: SampleOptions, rng: random.Random) -> np.ndarray:
    """펼쳐진 덮개를 그린다: 몸통과 덮개 사이 접힌 선, 덮개 안쪽의 조금 다른 색, 풀칠 띠(서류봉투는 흰 양면테이프 띠)."""
    result = paper.astype(np.float32)
    width = paper.shape[1]
    result[:body_top] *= rng.uniform(0.95, 0.99)
    crease = max(1, int(round(mm_to_px(rng.uniform(0.3, 0.6)))))
    result[max(0, body_top - crease):body_top + crease] *= rng.uniform(0.82, 0.9)
    # CASE 1: 서류봉투 → 덮개 끝 가까이 흰 양면테이프(떼는 종이) 띠
    if options.envelope == "document":
        strip_top = int(mm_to_px(rng.uniform(4, 8)))
        strip_bottom = min(body_top - int(mm_to_px(4)), strip_top + int(mm_to_px(rng.uniform(10, 16))))
        inset = int(mm_to_px(rng.uniform(22, 30)))
        # CASE: 덮개가 띠를 넣을 만큼 높을 때만
        if strip_bottom > strip_top:
            result[strip_top:strip_bottom, inset:width - inset] = rng.uniform(232, 242)
    # CASE 2: 돈봉투 → 덮개 끝을 따라 조금 어두운 풀칠 띠
    else:
        glue_bottom = int(body_top * rng.uniform(0.3, 0.45))
        result[:glue_bottom] *= rng.uniform(0.93, 0.97)
    return np.clip(result, 0, 255).astype(np.uint8)


def draw_envelope_text(draw, text: str, position: tuple, font, color: tuple, allowed_mask, reserved_boxes: list, word_boxes: list) -> tuple | None:
    """봉투 글 한 덩어리를 놓을 수 있으면 그리고 잉크 상자를 정답에 넣는다. 놓지 못하면 None."""
    box = draw.textbbox(position, text, font=font)
    # CASE: 허용 영역 밖이거나 넘버링 자리와 겹침 → 놓지 않음
    if not box_inside_mask(box, allowed_mask) or box_overlaps(box, reserved_boxes):
        return None
    draw.text(position, text, font=font, fill=color)
    word_boxes.append(box_corners(box))
    return box


def draw_envelope_box(draw, box: tuple, color: tuple, line_width: int, allowed_mask, reserved_boxes: list, word_boxes: list, fill: bool = False) -> bool:
    """봉투에 인쇄된 네모(로고·요금 별납 칸·우편번호 칸)를 놓을 수 있으면 그리고 정답에 넣는다."""
    # CASE: 허용 영역 밖이거나 넘버링 자리와 겹침 → 놓지 않음
    if not box_inside_mask(box, allowed_mask) or box_overlaps(box, reserved_boxes):
        return False
    # CASE: 칠한 네모 (로고) / 테두리만 있는 네모
    if fill:
        draw.rectangle(box, fill=color)
    else:
        draw.rectangle(box, outline=color, width=line_width)
    word_boxes.append(box_corners(box))
    return True


def draw_envelope_content(draw, allowed_mask, reserved_boxes: list, word_boxes: list, width: int, body_top: int, height: int, options: SampleOptions, rng: random.Random) -> None:
    """봉투 앞면에 인쇄된 글을 그린다 (body_top: 펼쳐진 덮개 아래 몸통이 시작되는 높이, 덮개가 없으면 0).

    서류봉투: 왼쪽 위 로고와 보내는 곳, 오른쪽 위 요금 별납 칸, 가운데 받는 곳과 우편번호 칸.
    돈봉투: 가운데 큰 세로 글씨(축하·조의), 위쪽 무늬 띠, 왼쪽 아래 작은 세로 글씨(보내는 사람).
    """
    cjk_font = font_path(CJK_FONT_FILES)
    body_height = height - body_top
    line_width = max(2, int(round(mm_to_px(0.3))))
    # CASE 1: 서류봉투
    if options.envelope == "document":
        ink = rng.choice([(30, 30, 34), (28, 40, 90)])
        brand = rng.choice([(28, 52, 120), (20, 110, 70), (170, 30, 40), (45, 45, 45)])
        left = mm_to_px(rng.uniform(10, 16))
        top = body_top + mm_to_px(rng.uniform(8, 14))
        logo = mm_to_px(rng.uniform(8, 13))
        draw_envelope_box(draw, (left, top, left + logo, top + logo), brand, line_width, allowed_mask, reserved_boxes, word_boxes, fill=True)
        name_font = ImageFont.truetype(cjk_font, int(mm_to_px(rng.uniform(4.0, 5.5))))
        small_font = ImageFont.truetype(cjk_font, int(mm_to_px(rng.uniform(2.6, 3.2))))
        x = left + logo + mm_to_px(3)
        box = draw_envelope_text(draw, rng.choice(ENVELOPE_COMPANY_NAMES), (x, top), name_font, brand, allowed_mask, reserved_boxes, word_boxes)
        y = (box[3] if box else top + mm_to_px(6)) + mm_to_px(1.5)
        for line in rng.sample(ENVELOPE_ADDRESS_LINES, 2):
            box = draw_envelope_text(draw, line, (x, y), small_font, ink, allowed_mask, reserved_boxes, word_boxes)
            y = (box[3] if box else y + mm_to_px(3)) + mm_to_px(1.2)
        # CASE: 오른쪽 위 요금 별납 칸 (네모 테두리 안에 두 줄)
        if rng.random() < 0.7:
            frame_w, frame_h = mm_to_px(rng.uniform(17, 22)), mm_to_px(rng.uniform(12, 15))
            frame_right = width - mm_to_px(rng.uniform(10, 16))
            frame_top = body_top + mm_to_px(rng.uniform(8, 14))
            frame = (frame_right - frame_w, frame_top, frame_right, frame_top + frame_h)
            # CASE: 칸을 그렸을 때만 안에 글을 넣는다
            if draw_envelope_box(draw, frame, ink, line_width, allowed_mask, reserved_boxes, word_boxes):
                label_font = ImageFont.truetype(cjk_font, int(mm_to_px(2.8)))
                for row, label in enumerate(("우편요금", "별납")):
                    label_box = draw.textbbox((0, 0), label, font=label_font)
                    position = ((frame[0] + frame[2] - label_box[2] - label_box[0]) / 2, frame[1] + frame_h * (0.18 + 0.42 * row) - label_box[1])
                    draw_envelope_text(draw, label, position, label_font, ink, allowed_mask, reserved_boxes, word_boxes)
        # 가운데 받는 곳 (받는 사람 + 주소 두 줄 + 이름)
        label_font = ImageFont.truetype(cjk_font, int(mm_to_px(3.0)))
        line_font = ImageFont.truetype(cjk_font, int(mm_to_px(rng.uniform(3.6, 4.8))))
        x = width * rng.uniform(0.25, 0.4)
        y = body_top + body_height * rng.uniform(0.4, 0.5)
        box = draw_envelope_text(draw, "받는 사람", (x, y), label_font, ink, allowed_mask, reserved_boxes, word_boxes)
        y = (box[3] if box else y + mm_to_px(4)) + mm_to_px(2.5)
        for line in ENVELOPE_RECEIVER_LINES:
            box = draw_envelope_text(draw, line, (x, y), line_font, ink, allowed_mask, reserved_boxes, word_boxes)
            y = (box[3] if box else y + mm_to_px(5)) + mm_to_px(2.5)
        # CASE: 받는 곳 아래 우편번호 다섯 칸 (붉은 테두리)
        if rng.random() < 0.6:
            cell_w, cell_h, gap = mm_to_px(5.5), mm_to_px(7.0), mm_to_px(1.0)
            for index in range(5):
                cell_left = x + index * (cell_w + gap)
                draw_envelope_box(draw, (cell_left, y + mm_to_px(2), cell_left + cell_w, y + mm_to_px(2) + cell_h), (200, 55, 50), line_width, allowed_mask, reserved_boxes, word_boxes)
    # CASE 2: 돈봉투
    else:
        color = rng.choice([(178, 28, 32), (28, 28, 28), (150, 112, 36)])
        word = rng.choice(MONEY_ENVELOPE_WORDS)
        char_size = int(mm_to_px(rng.uniform(10, min(17, width / PX_PER_MM * 0.22))))
        font = ImageFont.truetype(cjk_font, char_size)
        y = body_top + mm_to_px(rng.uniform(20, 32))
        # 세로 쓰기: 한 글자씩 아래로 내려 가며 가운데에 쓴다
        for character in word:
            character_box = draw.textbbox((0, 0), character, font=font)
            x = width / 2 - (character_box[0] + character_box[2]) / 2
            draw_envelope_text(draw, character, (x, y), font, color, allowed_mask, reserved_boxes, word_boxes)
            y += char_size * 1.12
        # CASE: 위쪽 무늬 띠 (작은 마름모가 늘어선 띠)
        if rng.random() < 0.5:
            band_top = body_top + mm_to_px(rng.uniform(5, 9))
            band_height = mm_to_px(rng.uniform(3, 4.5))
            band = (mm_to_px(7), band_top, width - mm_to_px(7), band_top + band_height)
            # CASE: 띠 자리가 비어 있을 때만
            if box_inside_mask(band, allowed_mask) and not box_overlaps(band, reserved_boxes):
                step = band_height * 1.3
                middle = band_top + band_height / 2
                center_x = band[0] + band_height / 2
                while center_x + band_height / 2 <= band[2]:
                    half = band_height / 2
                    draw.polygon([(center_x, middle - half), (center_x + half, middle), (center_x, middle + half), (center_x - half, middle)], fill=color)
                    center_x += step
                word_boxes.append(box_corners(band))
        # CASE: 왼쪽 아래 작은 세로 글씨 (보내는 사람)
        if rng.random() < 0.6:
            small_size = int(mm_to_px(rng.uniform(4.0, 5.0)))
            small_font = ImageFont.truetype(cjk_font, small_size)
            x = mm_to_px(rng.uniform(9, 14))
            y = height - mm_to_px(rng.uniform(48, 60))
            for character in rng.choice(MONEY_ENVELOPE_SENDERS):
                draw_envelope_text(draw, character, (x, y), small_font, (40, 40, 40), allowed_mask, reserved_boxes, word_boxes)
                y += small_size * 1.1


def draw_column_rules(draw, options: SampleOptions, width: int, height: int, stamp_reserved: tuple, add_box, rng: random.Random) -> tuple:
    """세로 괘선(테두리 + 세로줄)을 그리고 정답 내용에 넣는다. 테두리 아래쪽은 넘버링 자리 위에서 끝난다.

    - red: 붉은 괘선 용지. 테두리 왼쪽이 종이 끝 1.5~3mm 안에 있고, 테두리 밖 왼쪽 종이 끝에 걸려 잘린 붉은 글자가 있다
    - black: 목판본. 사방 6~12mm 안쪽에 굵은 겉 테두리와 가는 속 테두리
    add_box: 종이 밖으로 나간 부분을 잘라 정답 상자에 넣는 함수
    돌려주는 값: (세로줄 간격 px, 테두리 안쪽 상자)
    """
    # CASE 1: 붉은 괘선 용지
    if options.column_rules == "red":
        color = jitter_color((222, 92, 84), rng, 10)
        left = mm_to_px(rng.uniform(1.5, 3.0))
        top = mm_to_px(rng.uniform(15, 30))
        right = width - mm_to_px(rng.uniform(8, 16))
        frame_px = max(2, int(round(mm_to_px(rng.uniform(0.35, 0.6)))))
        rule_px = max(1, int(round(mm_to_px(rng.uniform(0.12, 0.2)))))
        pitch = mm_to_px(rng.uniform(11, 15))
        double_frame = False
    # CASE 2: 목판본
    else:
        value = rng.randint(25, 55)
        color = (value, value, value)
        inset = mm_to_px(rng.uniform(6, 12))
        left, top, right = inset, inset, width - inset
        frame_px = max(3, int(round(mm_to_px(rng.uniform(0.8, 1.2)))))
        rule_px = max(2, int(round(mm_to_px(rng.uniform(0.2, 0.35)))))
        pitch = mm_to_px(rng.uniform(9, 13))
        double_frame = True
    bottom = min(height - mm_to_px(rng.uniform(8, 14)), stamp_reserved[1] - mm_to_px(2))
    draw.rectangle((left, top, right, bottom), outline=color, width=frame_px)
    add_box((left, top, right, top + frame_px))
    add_box((left, bottom - frame_px, right, bottom))
    add_box((left, top, left + frame_px, bottom))
    add_box((right - frame_px, top, right, bottom))
    inner = frame_px
    # CASE: 목판본 → 겉 테두리 안쪽 1mm에 가는 속 테두리
    if double_frame:
        gap = frame_px + mm_to_px(1.0)
        draw.rectangle((left + gap, top + gap, right - gap, bottom - gap), outline=color, width=rule_px)
        inner = gap + rule_px
    x = right - pitch
    while x > left + pitch * 0.5:
        draw.line((x, top, x, bottom), fill=color, width=rule_px)
        add_box((x - rule_px / 2, top, x + rule_px / 2, bottom))
        x -= pitch
    # CASE: 붉은 괘선 용지 → 테두리 밖 왼쪽 종이 끝에 걸려 잘린 붉은 글자 1~2개 (원본이 종이 끝에서 잘린 내용)
    if options.column_rules == "red":
        edge_font = ImageFont.truetype(font_path(CJK_FONT_FILES), int(mm_to_px(rng.uniform(6, 8))))
        for _ in range(rng.randint(1, 2)):
            character = rng.choice(HANJA_CHARS)
            box = draw.textbbox((0, 0), character, font=edge_font)
            x = -(box[2] - box[0]) * rng.uniform(0.25, 0.45) - box[0]
            y = rng.uniform(0.5, 0.85) * height - box[1]
            drawn = draw.textbbox((x, y), character, font=edge_font)
            # CASE: 넘버링 자리와 겹치지 않을 때만 그린다
            if not box_overlaps(drawn, [stamp_reserved]):
                draw.text((x, y), character, font=edge_font, fill=color)
                add_box(drawn)
    return pitch, (left + inner, top + inner, right - inner, bottom - inner)


def draw_red_marks(draw, word_boxes: list, allowed_mask: np.ndarray, stamp_reserved: tuple, width: int, rng: random.Random) -> None:
    """빨간 채점 표시를 그리고 정답 내용에 넣는다: 글자 둘레 손그림 동그라미 3~7개와 위쪽 종이 끝 2~5mm 안의 빨간 손글씨 숫자."""
    color = (rng.randint(200, 225), rng.randint(35, 70), rng.randint(40, 70))
    line_px = max(2, int(round(mm_to_px(rng.uniform(0.45, 0.8)))))
    # 동그라미는 낱말 크기 상자에만 (표 선·괘선처럼 길고 가는 상자는 뺀다: 너비 2~35mm, 높이 1.5~15mm)
    candidates = [
        box for box in word_boxes
        if mm_to_px(2) < np.ptp(np.asarray(box)[:, 0]) < mm_to_px(35) and mm_to_px(1.5) < np.ptp(np.asarray(box)[:, 1]) < mm_to_px(15)
    ]
    rng.shuffle(candidates)
    drawn = 0
    for corners in candidates:
        # CASE: 동그라미를 다 그림 → 끝
        if drawn >= rng.randint(3, 7):
            break
        corners = np.asarray(corners, dtype=np.float64)
        center = corners.mean(axis=0)
        radius_x = np.ptp(corners[:, 0]) / 2 + mm_to_px(rng.uniform(1.5, 3.5))
        radius_y = np.ptp(corners[:, 1]) / 2 + mm_to_px(rng.uniform(1.5, 3.5))
        box = (center[0] - radius_x - line_px, center[1] - radius_y - line_px, center[0] + radius_x + line_px, center[1] + radius_y + line_px)
        # CASE: 종이 밖으로 나가거나 넘버링 자리와 겹침 → 이 글자는 건너뜀
        if not box_inside_mask(box, allowed_mask) or box_overlaps(box, [stamp_reserved]):
            continue
        # 손으로 그린 동그라미: 반지름이 조금씩 흔들리고, 끝이 시작점을 지나 조금 겹친다
        start = rng.uniform(0, 2 * np.pi)
        angles = np.linspace(start, start + 2 * np.pi * rng.uniform(1.03, 1.12), 90)
        wobble = 1 + 0.06 * np.sin(angles * rng.uniform(2, 4) + rng.uniform(0, 6))
        points = [(float(center[0] + radius_x * w * np.cos(a)), float(center[1] + radius_y * w * np.sin(a))) for a, w in zip(angles, wobble)]
        draw.line(points, fill=color, width=line_px, joint="curve")
        word_boxes.append(box_corners(box))
        drawn += 1
    # 위쪽 종이 끝 가까이의 빨간 손글씨 숫자 (증명 카드·시험지 위 번호처럼)
    number_font = ImageFont.truetype(font_path(CJK_FONT_FILES), int(mm_to_px(rng.uniform(5, 8))))
    number = str(rng.randint(100, 99999))
    for _ in range(50):
        box = draw.textbbox((0, 0), number, font=number_font)
        x = rng.uniform(0.08, 0.6) * width - box[0]
        y = mm_to_px(rng.uniform(2, 5)) - box[1]
        placed = draw.textbbox((x, y), number, font=number_font)
        # CASE: 종이 안이고 넘버링 자리와 겹치지 않음 → 쓴다
        if box_inside_mask(placed, allowed_mask) and not box_overlaps(placed, [stamp_reserved]):
            draw.text((x, y), number, font=number_font, fill=color)
            word_boxes.append(box_corners(placed))
            break


def build_paper(options: SampleOptions, rng: random.Random) -> PaperLayout:
    """기울기 0인 종이 좌표계에서 종이 이미지(배경색, 글자, 넘버링)를 만든다."""
    width_mm, height_mm = options.paper_size_mm
    width = int(round(mm_to_px(width_mm)))
    height = int(round(mm_to_px(height_mm)))
    body_top = 0
    # CASE: 덮개가 펼쳐진 봉투 → 몸통 위로 덮개 높이만큼 종이 이미지를 늘린다 (종이 크기는 몸통 크기)
    if options.envelope is not None and options.envelope_flap_open:
        body_top = int(round(mm_to_px(rng.uniform(28, 42) if options.envelope == "document" else rng.uniform(30, 50))))
        height += body_top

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
    # CASE: 크라프트지 봉투 → 재생지의 어두운 티
    if options.paper_color_name == "kraft":
        paper = add_kraft_specks(paper, rng)

    # CASE 1: 덮개가 펼쳐진 봉투 → 몸통 + 덮개 모양, 덮개 그림 (접힌 선·풀칠 띠)
    if body_top > 0:
        polygon = make_envelope_polygon(width, body_top, height, options, rng)
        paper = draw_envelope_flap(paper, body_top, options, rng)
    # CASE 2: 보통 종이
    else:
        polygon = make_paper_polygon(width, height, options, rng)
    flap = None
    intact_polygon = None
    # CASE: 모서리가 크게·살짝 찢어짐 → 찢어지기 전 직사각형을 기억한다 (채점기는 이 직사각형 전체를 정답 자르기 기준으로 쓴다)
    if options.shape in ("torn", "torn_small") and body_top == 0:
        intact_polygon = np.array([[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]], dtype=np.float64)
    # CASE: 모서리가 앞으로 접힘 → 종이 모양에서 모서리 삼각형을 빼고, 접힌 뒷면 삼각형 자리와 접히기 전 외곽을 기억한다
    if options.dog_ear and options.shape == "rect" and not options.wavy_edges and not options.rough_sides:
        intact_polygon = polygon
        polygon, flap = fold_corner(polygon, options, rng)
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
    # CASE: 접힌 뒷면 삼각형 아래에는 글자를 놓지 않는다 (가려져 정답에 넣을 수 없음)
    if flap is not None:
        flap_size = int(mm_to_px(1.5)) * 2 + 1
        flap_blocked = cv2.dilate(polygon_mask(flap, width, height), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (flap_size, flap_size)))
        safe_mask = cv2.bitwise_and(safe_mask, cv2.bitwise_not(flap_blocked))
        near_edge_mask = cv2.bitwise_and(near_edge_mask, cv2.bitwise_not(flap_blocked))

    # CASE: 한지 균열 결
    if options.crackle:
        paper = add_crackle(paper, rng)
    # CASE: 종이 끝이 갈색으로 변색
    if options.edge_rim:
        paper = add_edge_rim(paper, alpha, rng)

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
    stamp_ink, stamp_ink_corners, stamp_ink_color, stamp_ink_hull = render_stamp_layer(stamp_text, options, rng)
    ink_min = stamp_ink_corners.min(axis=0)
    ink_max = stamp_ink_corners.max(axis=0)
    stamp_size = tuple(ink_max - ink_min)
    stamp_center = choose_stamp_center(width, height, stamp_size, options, rng)
    stamp_origin = (
        int(round(stamp_center[0] - (ink_min[0] + ink_max[0]) / 2)),
        int(round(stamp_center[1] - (ink_min[1] + ink_max[1]) / 2)),
    )
    stamp_box = stamp_ink_corners + np.array(stamp_origin, dtype=np.float64)
    stamp_hull = stamp_ink_hull + np.array(stamp_origin, dtype=np.float64)
    stamp_reserved = (
        stamp_box[:, 0].min() - mm_to_px(3),
        stamp_box[:, 1].min() - mm_to_px(3),
        stamp_box[:, 0].max() + mm_to_px(3),
        stamp_box[:, 1].max() + mm_to_px(3),
    )
    reserved_boxes.append(stamp_reserved)

    # CASE: 사진·그림 같은 어두운 사각형 (본문 글자는 이 자리를 피한다)
    if options.photo_block:
        place_photo_block(pil_paper, near_edge_mask, reserved_boxes, word_boxes, width, height, rng)
    # CASE: 넘버링 찾는 영역 안, 모서리 구역 밖에 외따로 있는 넘버링 형식의 숫자 (둘레는 본문 글자를 비워 외따로 보이게)
    if options.distractor_number:
        place_distractor_number(draw, safe_mask, reserved_boxes, word_boxes, width, height, rng)

    text_value = rng.randint(15, 60)
    text_color = (text_value, text_value, text_value + rng.randint(0, 25))
    # CASE: 연필 글씨 → 흑연처럼 옅은 회색
    if options.ink == "pencil":
        pencil_value = rng.randint(105, 135)
        text_color = (pencil_value, pencil_value, pencil_value + 6)
    # CASE: 파란 펜 원고 → 푸른 잉크
    if options.text_tint == "blue":
        text_color = (rng.randint(30, 60), rng.randint(55, 85), rng.randint(130, 170))
    font_file = rng.choice(BODY_FONT_FILES)
    words = FAKE_WORDS
    # CASE: 한글 문서 → 한글 글꼴과 한글 낱말 (영문 글꼴 고르기용 난수는 위에서 그대로 뽑아 난수 흐름을 맞춘다)
    if options.language == "korean":
        font_file = CJK_FONT_FILES
        words = KOREAN_WORDS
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
                    word = rng.choice(words)
                    place_word(left + mm_to_px(1.5), top + (bottom - top) * 0.25, word, cell_font, safe_mask)

    def write_paragraphs(y_start: float, y_end: float) -> None:
        """y_start ~ y_end 사이를 본문 글줄로 채운다 (문단 사이 빈 줄, 짧게 끝나는 줄 포함)."""
        y = y_start
        while y < y_end - line_height:
            # CASE: 문단 사이 빈 줄
            if rng.random() < 0.12:
                y += line_height
                continue
            x = margin_left
            line_end = width - margin_right - (0 if rng.random() < 0.6 else rng.uniform(0, width * 0.4))
            while x < line_end:
                word = rng.choice(words)
                place_word(x, y, word, font, safe_mask)
                x += draw.textlength(word + " ", font=font)
            y += line_height

    def write_title(y: float, scale: float) -> float:
        """가운데 정렬 제목 한 줄을 쓰고, 제목 아래 y 위치를 돌려준다."""
        title_font = ImageFont.truetype(font_path(font_file), int(font_px * scale))
        title = rng.choice(KOREAN_TITLES) if options.language == "korean" else " ".join(rng.choice(words) for _ in range(3)).upper()
        box = draw.textbbox((0, 0), title, font=title_font)
        place_word((width - (box[2] - box[0])) / 2 - box[0], y, title, title_font, safe_mask)
        return y + (box[3] - box[1]) + line_height

    # 본문
    margin_left = mm_to_px(rng.uniform(12, 25))
    margin_right = mm_to_px(rng.uniform(12, 25))
    margin_top = mm_to_px(rng.uniform(15, 30))
    margin_bottom = mm_to_px(rng.uniform(20, 35))
    # CASE: 본문 여백이 좁은 문서 → 네 여백을 3~8mm로 다시 정한다
    if options.tight_margins:
        margin_left, margin_right = mm_to_px(rng.uniform(3, 8)), mm_to_px(rng.uniform(3, 8))
        margin_top, margin_bottom = mm_to_px(rng.uniform(3, 8)), mm_to_px(rng.uniform(3, 8))
    # 넘버링 자리 바로 위까지 (그림·표·그래프가 넘버링을 덮지 않게)
    content_bottom = min(height - margin_bottom, stamp_reserved[1] - mm_to_px(2))
    # CASE: 위쪽 종이 끝까지 닿는 어두운 머리글 띠 → 종이 밖까지 늘려 그리고, 본문은 띠 아래에서 시작한다
    if options.header_bar:
        bar_bottom = mm_to_px(rng.uniform(12, 30))
        bar_value = rng.randint(25, 90)
        bar_box = (-mm_to_px(3), -mm_to_px(3), width + mm_to_px(3), bar_bottom)
        draw.rectangle(bar_box, fill=(bar_value, bar_value, bar_value + 3))
        add_clipped_box(bar_box)
        reserved_boxes.append(bar_box)
        margin_top = max(margin_top, bar_bottom + mm_to_px(6))
    # CASE: 세로 괘선 (붉은 괘선 용지 / 목판본) → 한자 세로줄은 괘선 칸에 맞춰 쓴다
    column_pitch = None
    script_area = (margin_left, margin_top, width - margin_right, content_bottom)
    if options.column_rules:
        column_pitch, script_area = draw_column_rules(draw, options, width, height, stamp_reserved, add_clipped_box, rng)

    def write_vertical_script(area: tuple, pitch: float | None) -> None:
        """한자 세로줄을 오른쪽에서 왼쪽으로 쓴다 (괘선이 있으면 칸 가운데에 맞추고 칸마다 쓴다)."""
        x0, y0, x1, y1 = area
        char_px = int(mm_to_px(options.calligraphy_size_mm or rng.uniform(12, 22)))
        # CASE: 괘선 칸이 있음 → 칸 폭에 맞게 글자를 줄이고 칸 간격으로 쓴다
        if pitch is not None:
            char_px = min(char_px, int(pitch * 0.78))
            step = pitch
            column_x = x1 - pitch / 2
        # CASE: 괘선 없음 (붓글씨) → 글자 크기의 1.4~1.9배 간격
        else:
            step = char_px * rng.uniform(1.4, 1.9)
            column_x = x1 - char_px * rng.uniform(0.6, 1.2)
        script_font = ImageFont.truetype(font_path(CJK_FONT_FILES), max(12, char_px))
        while column_x - char_px / 2 > x0:
            # CASE: 붓글씨는 가끔 한 줄을 비운다
            if pitch is None and rng.random() < 0.2:
                column_x -= step
                continue
            y = y0 + rng.uniform(0, char_px * 1.5)
            line_end = y1 - rng.uniform(0, (y1 - y0) * 0.4)
            while y + char_px < line_end:
                place_word(column_x - char_px / 2, y, rng.choice(HANJA_CHARS), script_font, safe_mask)
                y += char_px * rng.uniform(1.08, 1.3)
            column_x -= step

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
    # CASE 1-1: 흑백 풍경 그림만 있는 문서 → 종이 대부분을 차지하는 그림 1장
    elif options.content_style == "scenery":
        picture_w = int(width - margin_left - margin_right)
        picture_h = int(min(content_bottom - margin_top, picture_w * rng.uniform(0.6, 1.3)))
        x0, y0 = int(margin_left), int(margin_top)
        x1, y1 = x0 + picture_w, y0 + picture_h
        bleed = int(mm_to_px(3))
        # CASE: 그림이 종이 끝까지 닿는 변 → 그 변 쪽으로 종이 밖까지 그림을 늘린다 (종이 끝에서 잘린 그림)
        if "top" in options.picture_bleed_sides:
            y0 = -bleed
        if "left" in options.picture_bleed_sides:
            x0 = -bleed
        if "right" in options.picture_bleed_sides:
            x1 = width + bleed
        pil_paper.paste(Image.fromarray(make_landscape_picture(x1 - x0, y1 - y0, rng)), (x0, y0))
        add_clipped_box((x0, y0, x1, y1))
    # CASE 1-1-1: 종이 전체가 흑백 풍경 사진 → 흰 테두리가 없으면 네 변 모두 종이 끝까지 닿는다
    elif options.content_style == "photo":
        border = int(round(mm_to_px(options.photo_border_mm)))
        bleed = int(mm_to_px(3))
        # CASE: 흰 테두리 없음 → 종이 밖까지 늘려 종이 끝에서 잘린 사진
        if border <= 0:
            x0, y0, x1, y1 = -bleed, -bleed, width + bleed, height + bleed
        # CASE: 흰 테두리 있음 → 테두리 안쪽만 사진
        else:
            x0, y0, x1, y1 = border, border, width - border, height - border
        picture = adjust_photo_tone(make_landscape_picture(x1 - x0, y1 - y0, rng), options.photo_tone)
        pil_paper.paste(Image.fromarray(picture), (x0, y0))
        add_clipped_box((x0, y0, x1, y1))
    # CASE 1-1-2: 두 단 본문 → 단마다 글줄을 채운다 (단 폭을 넘는 낱말에서 그 줄을 끝낸다)
    elif options.content_style == "columns":
        gap = mm_to_px(rng.uniform(6, 12))
        column_w = (width - margin_left - margin_right - gap) / 2
        for column_index in range(2):
            x_start = margin_left + column_index * (column_w + gap)
            y = margin_top
            while y < height - margin_bottom - line_height:
                # CASE: 문단 사이 빈 줄
                if rng.random() < 0.12:
                    y += line_height
                    continue
                x = x_start
                line_end = x_start + column_w - (0 if rng.random() < 0.7 else rng.uniform(0, column_w * 0.4))
                while x < line_end:
                    word = rng.choice(words)
                    # CASE: 낱말이 단 폭을 넘음 → 이 줄을 끝낸다
                    if x + draw.textlength(word, font=font) > x_start + column_w:
                        break
                    place_word(x, y, word, font, safe_mask)
                    x += draw.textlength(word + " ", font=font)
                y += line_height
    # CASE 1-2: 막대그래프만 있는 문서 → 제목 + 축 + 막대 + 눈금 글
    elif options.content_style == "chart":
        chart_top = write_title(margin_top, 1.4)
        draw_bar_chart(draw, (margin_left, chart_top, width - margin_right, min(content_bottom, chart_top + mm_to_px(rng.uniform(110, 170)))),
                       text_color, font, options.language == "korean", place_word, word_boxes, safe_mask, rng)
    # CASE 1-3: 거의 빈 문서 → 제목 한 줄 + 짧은 글 2~4줄
    elif options.content_style == "sparse":
        y = write_title(margin_top, 1.5)
        for _ in range(rng.randint(2, 4)):
            x = margin_left
            line_end = margin_left + (width - margin_left - margin_right) * rng.uniform(0.3, 0.8)
            while x < line_end:
                word = rng.choice(words)
                place_word(x, y, word, font, safe_mask)
                x += draw.textlength(word + " ", font=font)
            y += line_height
    # CASE 1-4: 서식 문서 → 제목 + 칸이 있는 표 + 본문 몇 줄
    elif options.content_style == "form":
        table_top = write_title(margin_top, 1.6)
        table_height = mm_to_px(rng.uniform(50, 90))
        draw_table(margin_left, table_top, width - margin_right, table_top + table_height, rng.randint(5, 8), rng.randint(2, 4))
        write_paragraphs(table_top + table_height + mm_to_px(8), content_bottom)
    # CASE 1-5: 한자 세로줄 (교지·괘선 편지·목판본)
    elif options.content_style == "calligraphy":
        write_vertical_script(script_area, column_pitch)
    # CASE 1-6: 증명 카드 → 위에 두 줄 칸 표, 아래에 사진 칸 (넘버링 자리 위까지)
    elif options.content_style == "photo_card":
        table_bottom = margin_top + (content_bottom - margin_top) * rng.uniform(0.2, 0.28)
        draw_table(margin_left, margin_top, width - margin_right, table_bottom, 2, rng.randint(4, 6))
        photo_top = table_bottom + mm_to_px(rng.uniform(2, 4))
        photo_count = max(1, options.photo_cards)
        total_w = width - margin_left - margin_right
        photo_w = total_w * rng.uniform(0.3, 0.36)
        gap = (total_w - photo_count * photo_w) / max(photo_count - 1, 1)
        for index in range(photo_count):
            x0 = int(margin_left + index * (photo_w + gap))
            y0 = int(photo_top)
            photo = make_photo_block(int(photo_w), max(4, int(content_bottom - photo_top)), rng).astype(np.float32)
            photo = np.clip(photo * np.array([1.0, 0.93, 0.8], dtype=np.float32) + 15, 0, 255).astype(np.uint8)  # 바랜 갈색 사진
            pil_paper.paste(Image.fromarray(photo), (x0, y0))
            add_clipped_box((x0, y0, x0 + photo.shape[1], y0 + photo.shape[0]))
    # CASE 2: 원본 자체가 내용이 종이 끝에서 잘린 문서 → 본문은 아래에서 종이 끝에서 잘린 글줄로 채운다
    elif options.content_bleed:
        pass
    # CASE 3: 봉투 → 봉투에 인쇄된 글 (몸통에만, 펼쳐진 덮개에는 넣지 않는다)
    elif options.envelope is not None:
        body_mask = safe_mask.copy()
        body_mask[:int(body_top + mm_to_px(2.0))] = 0
        draw_envelope_content(draw, body_mask, reserved_boxes, word_boxes, width, body_top, height, options, rng)
    # CASE 4: 보통 본문 글
    else:
        write_paragraphs(margin_top, height - margin_bottom)

    # 원본 자체가 내용이 종이 끝에서 잘린 문서: 위·왼쪽·오른쪽 밖으로 이어지는 표와 좌우 끝에서 잘린 글줄
    if options.content_bleed:
        bleed_bottom = mm_to_px(rng.uniform(35, 50))
        draw_table(-mm_to_px(rng.uniform(4, 10)), -mm_to_px(rng.uniform(3, 7)), width + mm_to_px(rng.uniform(4, 10)), bleed_bottom, rng.randint(4, 6), rng.randint(4, 6))
        y = bleed_bottom + mm_to_px(6)
        while y < height - margin_bottom - line_height:
            x = -mm_to_px(rng.uniform(3, 15))
            while x < width + mm_to_px(5):
                word = rng.choice(words)
                box = draw.textbbox((x, y), word, font=font)
                # CASE: 넘버링 자리와 겹치지 않을 때만 그린다
                if not box_overlaps(box, reserved_boxes):
                    draw.text((x, y), word, font=font, fill=text_color)
                    add_clipped_box(box)
                x += draw.textlength(word + " ", font=font)
            y += line_height

    # 위쪽 가로줄 (문서 안에 인쇄된 선: 그림자와 헷갈리지 않아야 함). 봉투에는 넣지 않는다
    # (봉투가 아니면 난수를 먼저 뽑아 기존 세트가 그대로 만들어지게 한다)
    if options.envelope is None and (rng.random() < 0.4 or options.top_rule_line) and options.content_style != "photo" and not options.header_bar:
        rule_y = mm_to_px(rng.uniform(8, 14))
        rule_line = (margin_left, rule_y, width - margin_right, rule_y)
        rule_width = max(2, int(mm_to_px(0.3)))
        draw.line(rule_line, fill=text_color, width=rule_width)
        # 정답 내용에도 넣는다: 실제로 그려진 픽셀 중 종이 위에 보이는 부분 (찢어진 곳·접혀 가려진 곳 제외)
        rule_mask = Image.new("L", (width, height), 0)
        ImageDraw.Draw(rule_mask).line(rule_line, fill=255, width=rule_width)
        visible = (np.array(rule_mask) > 0) & (alpha > 128)
        # CASE: 접힌 모서리가 있음 → 접혀 올라온 뒷면에 가려진 부분은 보이지 않는다
        if flap is not None:
            visible &= polygon_mask(flap, width, height) == 0
        rows = np.where(visible.any(axis=1))[0]
        columns = np.where(visible.any(axis=0))[0]
        # CASE: 종이 위에 보이는 부분이 있음
        if len(rows) and len(columns):
            word_boxes.append(box_corners((columns[0], rows[0], columns[-1] + 1, rows[-1] + 1)))

    # 종이 끝 가까이에 있는 글자
    if options.edge_text:
        for _ in range(rng.randint(1, 3)):
            side = rng.choice(["top", "bottom", "left", "right"])
            gap = mm_to_px(rng.uniform(1.0, 3.0))
            word = rng.choice(words)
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
            word = rng.choice(words)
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
        word = rng.choice(words)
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

    # CASE: 공책처럼 종이 끝 가까이까지 이어지는 가는 가로줄 (넘버링·사진 등 비워 둔 자리는 피한다)
    if options.ruled_lines:
        draw_ruled_lines(draw, near_edge_mask, reserved_boxes, word_boxes, height, rng)
    # CASE: 손글씨 서명·메모
    if options.handwriting:
        draw_handwriting(draw, near_edge_mask, reserved_boxes, word_boxes, width, height, rng)

    # CASE: 종이 끝 안쪽의 인쇄된 굵은 테두리 선 (넘버링 도장 바깥쪽에 오도록 안쪽 거리를 정한다)
    if options.printed_frame:
        stamp_gap_mm = min(width - stamp_box[:, 0].max(), height - stamp_box[:, 1].max()) / mm_to_px(1)
        frame_width = max(2, int(round(mm_to_px(rng.uniform(0.4, 2.0)))))
        inset = mm_to_px(rng.uniform(2.5, max(2.6, min(10.0, stamp_gap_mm - 3.0))))
        frame_box = (inset, inset, width - inset, height - inset)
        draw.rectangle(frame_box, outline=text_color, width=frame_width)
        add_clipped_box((inset, inset, width - inset, inset + frame_width))
        add_clipped_box((inset, height - inset - frame_width, width - inset, height - inset))
        add_clipped_box((inset, inset, inset + frame_width, height - inset))
        add_clipped_box((width - inset - frame_width, inset, width - inset, height - inset))

    # CASE: 빨간 네모 도장 (넘버링 자리는 피한다. 첫 도장은 왼쪽 종이 끝 가까이)
    for seal_index in range(options.red_seals):
        seal = make_red_seal(int(mm_to_px(rng.uniform(12, 18))), rng)
        for _ in range(100):
            # CASE: 첫 도장 → 왼쪽 종이 끝에서 2~5mm 안, 아래쪽 절반
            if seal_index == 0:
                x = mm_to_px(rng.uniform(2, 5))
                y = rng.uniform(0.45, 0.85) * height - seal.height / 2
            # CASE: 나머지 도장 → 종이 안 아무 곳
            else:
                x = rng.uniform(0.1, 0.8) * width
                y = rng.uniform(0.1, 0.8) * height
            box = (x, y, x + seal.width, y + seal.height)
            # CASE: 종이 안이고 넘버링 자리와 겹치지 않음 → 찍는다
            if box_inside_mask(box, near_edge_mask) and not box_overlaps(box, [stamp_reserved]):
                pil_paper.paste(seal, (int(x), int(y)), seal)
                word_boxes.append(box_corners(box))
                break
    # CASE: 빨간 채점 동그라미와 빨간 손글씨 숫자
    if options.red_marks:
        draw_red_marks(draw, word_boxes, near_edge_mask, stamp_reserved, width, rng)

    # CASE: 넘버링 자리에 흰 라벨을 붙임 (사진·그림 위에 바로 찍지 않음)
    if options.stamp_label:
        label_value = rng.randint(238, 248)
        draw.rectangle(stamp_reserved, fill=(label_value, label_value, label_value - 4))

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
    # CASE: 접힌 모서리 → 접혀 올라온 뒷면 삼각형
    if flap is not None:
        paper = draw_folded_flap(paper, flap, paper_rgb, rng)
    # CASE: 복사본처럼 종이 끝 안쪽이 어두운 띠 (변마다 1~6mm, 안쪽 끝은 조금 들쭉날쭉)
    for side in options.copy_edges:
        paper = add_copy_edge(paper, side, rng)
    # CASE: 누렇게 바랜 테이프 자국
    if options.old_tape:
        paper = add_old_tape(paper, rng)
    # CASE: 압정 → 종이 위 물체라 정답 내용에 넣는다 (잘리면 안 된다)
    if options.thumbtack:
        word_boxes.append(box_corners(draw_thumbtack(paper, rng)))
    # CASE: 종이 전체가 사진이고 라벨 없이 사진 위에 찍음 → 도장 자리 바탕이 어두우면 넘버링이 거의 안 보인다
    stamp_hidden = options.content_style == "photo" and not options.stamp_label and stamp_hidden_by_picture(paper, stamp_ink, stamp_ink_color, stamp_origin)
    stamp_on_paper(paper, stamp_ink, stamp_ink_color, stamp_origin)
    numbering_hard = stamp_hidden
    # CASE: 검정 영역이 있으면 도장이 그 안에 있는지 기록
    if dark_box is not None:
        x0, y0, x1, y1 = dark_box
        center_x, center_y = stamp_box.mean(axis=0)
        numbering_hard = stamp_hidden or bool(x0 <= center_x <= x1 and y0 <= center_y <= y1)

    # CASE: 울퉁불퉁한 변이 있음 → 들어간 곳에 걸린 글자는 종이 밖 부분이 보이지 않으므로, 정답 글자 상자를 보이는 부분으로 줄인다
    if options.rough_sides:
        word_boxes = visible_word_boxes(word_boxes, alpha)
    return PaperLayout(
        image=paper,
        alpha=fuzzy_alpha,
        polygon=polygon,
        word_boxes=word_boxes,
        numbering_text=stamp_text,
        numbering_box=stamp_box,
        numbering_hard=numbering_hard,
        paper_rgb=paper_rgb,
        numbering_hull=stamp_hull,
        intact_polygon=intact_polygon,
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
    gradient_x = np.linspace(-1, 1, width, dtype=np.float32)[None, :] * rng.uniform(-6, 6) * options.cover_gradient
    gradient_y = np.linspace(-1, 1, height, dtype=np.float32)[:, None] * rng.uniform(-6, 6) * options.cover_gradient
    background = base[None, None, :] + (gradient_x + gradient_y)[..., None]
    # CASE: 덮개를 열고 스캔함 → 종이 밖은 검고, 이미지 가운데서 가장자리로 갈수록 더 어두워진다 (위 난수를 먼저 뽑아 다른 세트의 난수 흐름은 그대로)
    if options.lid_open:
        rows = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
        columns = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
        radius = np.sqrt(rows * rows + columns * columns) / np.sqrt(2.0)
        center_value, edge_value = rng.uniform(40, 80), rng.uniform(5, 20)
        lid = center_value + (edge_value - center_value) * radius ** rng.uniform(0.8, 1.6)
        background = np.repeat(lid[..., None], 3, axis=2) + np.array([0.0, 0.0, rng.uniform(0, 4)], dtype=np.float32)
        base = np.median(background.reshape(-1, 3), axis=0)
    # CASE: 덮개 색이 크게 바뀌는 그라데이션 (2026-11-06 새 케이스. 위 난수를 먼저 뽑아 다른 세트의 난수 흐름은 그대로)
    if options.cover_gradient_style:
        background = apply_cover_gradient(background, options, rng)
        base = np.median(background.reshape(-1, 3), axis=0)
    return np.clip(background, 0, 255).astype(np.uint8), tuple(int(value) for value in base)


def apply_cover_gradient(background: np.ndarray, options: SampleOptions, rng: random.Random) -> np.ndarray:
    """덮개(여백) 이미지에 큰 색 그라데이션을 입힌다 (options.cover_gradient_style). background는 float RGB, 돌려주는 값도 float RGB.

    toward_paper는 한쪽으로 갈수록 종이 색에 가까워지지만, 가장 가까운 곳도 종이와 ΔE 10 안팎은 다르게 둔다 (요구사항: 둘은 항상 다름).
    """
    height, width = background.shape[:2]
    scale = float(max(height, width))
    rows = (np.arange(height, dtype=np.float32)[:, None] - height / 2) / scale
    columns = (np.arange(width, dtype=np.float32)[None, :] - width / 2) / scale
    direction = rng.uniform(0, 2 * np.pi)
    ramp = columns * np.float32(np.cos(direction)) + rows * np.float32(np.sin(direction))
    ramp = (ramp - ramp.min()) / max(float(ramp.max() - ramp.min()), 1e-6)  # 0(한쪽 끝) ~ 1(반대쪽 끝)
    mean_color = background.reshape(-1, 3).mean(axis=0)
    style = options.cover_gradient_style
    # CASE 1: 한 방향으로 밝기가 크게 바뀜 (어두운 쪽 ↔ 밝은 쪽 차이 30~70)
    if style == "linear":
        amount = rng.uniform(30, 70) * rng.choice([-1, 1])
        return background + ((ramp - 0.5) * amount)[..., None]
    # CASE 2: 다른 덮개 색으로 바뀜
    if style == "two_color":
        other_name = rng.choice([name for name in BACKGROUND_COLORS if name != options.background_color_name])
        other = np.array(jitter_color(BACKGROUND_COLORS[other_name], rng, color_jitter_amount(other_name)), dtype=np.float32)
        weight = ramp[..., None]
        return background * (1 - weight) + (other + (background - mean_color)) * weight
    # CASE 3: 한 곳이 밝거나 어둡고 둘레로 갈수록 바뀜
    if style == "radial":
        center_row, center_column = rng.uniform(-0.3, 0.3), rng.uniform(-0.3, 0.3)
        radius = np.sqrt((rows - center_row) ** 2 + (columns - center_column) ** 2)
        radius = radius / max(float(radius.max()), 1e-6)
        amount = rng.uniform(30, 60) * rng.choice([-1, 1])
        return background + ((0.5 - radius) * amount)[..., None]
    # CASE 4: 한쪽으로 갈수록 종이 색에 가까워짐 (가장 가까운 곳도 ΔE 10 안팎은 다름)
    paper = np.array(PAPER_COLORS[options.paper_color_name], dtype=np.float32)
    original_distance = color_distance_lab(np.round(mean_color), PAPER_COLORS[options.paper_color_name])
    mix = min(rng.uniform(0.5, 0.8), max(0.0, 1.0 - 10.0 / max(original_distance, 1e-6)))
    target = mean_color * (1 - mix) + paper * mix
    weight = (ramp ** rng.uniform(1.0, 2.0))[..., None]
    return background + (target - mean_color) * weight


def paper_background_delta_e(paper_rgb, background_rgb, paper_opacity: float) -> float:
    """스캔에 보이는 종이 색(반투명이면 여백 색이 섞인 색)과 여백 색의 차이(ΔE)를 구한다."""
    seen_paper = [paper * (paper_opacity + (1 - paper_opacity) * background / paper) for paper, background in zip(paper_rgb, background_rgb)]
    return color_distance_lab(np.clip(np.round(seen_paper), 0, 255), background_rgb)


# 이미지 끝에 걸려 일부만 보이는 내용(글자·그림)은 보이는 부분이 이 폭(mm)보다 넓을 때만 정답 내용(words_partial)에 넣는다
PARTIAL_CONTENT_MIN_MM = 0.5

# 종이 끝 안팎 색 차이로 변이 보이는지 볼 때의 기준 (그림·사진이 종이 끝까지 닿는 문서의 정답 기록용)
EDGE_PROBE_MM = 1.0  # 종이 끝에서 안쪽·바깥쪽으로 이만큼 떨어진 곳의 색을 견준다
EDGE_VISIBLE_DELTA_E = 3.0  # 안팎 색 차이가 이보다 크면 그 자리의 종이 끝은 보인다
EDGE_HIDDEN_VISIBLE_RATIO = 0.15  # 변에서 보이는 자리가 이 비율보다 적으면 사람 눈에도 그 변이 안 보인다


def hidden_paper_sides(scan: np.ndarray, paper_corners: np.ndarray) -> list:
    """종이 끝 안쪽과 바깥쪽 색이 변 거의 전체에서 같아, 사람 눈에도 안 보이는 변 이름 목록을 돌려준다.

    paper_corners는 스캔 좌표의 종이 네 꼭짓점(왼쪽 위부터 시계 방향). 이미지 밖으로 나간(잘린) 변은 넣지 않는다.
    변을 따라 60곳에서 종이 끝 1mm 안쪽·바깥쪽 색(5×5 픽셀 평균)을 견주고, 색 차이가 ΔE 3 넘는 곳이 15%보다 적으면 안 보이는 변이다.
    """
    scan_h, scan_w = scan.shape[:2]
    lab = cv2.cvtColor(scan, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1:] -= 128.0
    center = paper_corners.mean(axis=0)
    probe = mm_to_px(EDGE_PROBE_MM)
    hidden = []
    for name, start, end in zip(("top", "right", "bottom", "left"), paper_corners, np.roll(paper_corners, -1, axis=0)):
        direction = (end - start) / max(np.linalg.norm(end - start), 1e-6)
        normal = np.array([direction[1], -direction[0]])
        # CASE: 법선이 종이 안쪽을 향함 → 바깥쪽을 향하게 뒤집는다
        if np.dot((start + end) / 2 - center, normal) < 0:
            normal = -normal
        visible = 0
        measured = 0
        for ratio in np.linspace(0.03, 0.97, 60):
            point = start + (end - start) * ratio
            inner, outer = point - normal * probe, point + normal * probe
            # CASE: 바깥쪽이 이미지 밖 (잘린 변) → 이 자리는 견주지 않는다
            if not (2 <= outer[0] < scan_w - 3 and 2 <= outer[1] < scan_h - 3 and 2 <= inner[0] < scan_w - 3 and 2 <= inner[1] < scan_h - 3):
                continue
            inner_color = lab[int(inner[1]) - 2:int(inner[1]) + 3, int(inner[0]) - 2:int(inner[0]) + 3].reshape(-1, 3).mean(axis=0)
            outer_color = lab[int(outer[1]) - 2:int(outer[1]) + 3, int(outer[0]) - 2:int(outer[0]) + 3].reshape(-1, 3).mean(axis=0)
            measured += 1
            visible += float(np.linalg.norm(inner_color - outer_color)) > EDGE_VISIBLE_DELTA_E
        # CASE: 변의 1/4 넘게 이미지 안에 있고, 보이는 자리가 기준보다 적음 → 안 보이는 변
        if measured >= 15 and visible < measured * EDGE_HIDDEN_VISIBLE_RATIO:
            hidden.append(name)
    return hidden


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


def draw_hair(scan: np.ndarray, start: tuple, color: tuple, rng: random.Random) -> None:
    """머리카락·보풀 같은 가늘고 휜 선(길이 4~20mm)을 그린다."""
    direction = rng.uniform(0, 2 * np.pi)
    segment = mm_to_px(rng.uniform(4, 20)) / 6
    points = [np.array(start, dtype=np.float64)]
    for _ in range(6):
        direction += rng.uniform(-0.5, 0.5)
        points.append(points[-1] + np.array([np.cos(direction), np.sin(direction)]) * segment)
    curve = smooth_curve(np.array(points))
    cv2.polylines(scan, [np.round(curve * 16).astype(np.int32)], False, color, rng.choice([1, 2]), cv2.LINE_AA, shift=4)


def add_lid_dust(scan: np.ndarray, background_rgb: tuple, rng: random.Random) -> None:
    """스캐너 덮개의 먼지 점과 머리카락·보풀을 그린다 (종이를 덮기 전에 그려 여백에만 보인다).

    밝은 덮개에는 어두운 먼지, 어두운 덮개에는 밝은 먼지가 보인다.
    """
    height, width = scan.shape[:2]
    bright_lid = float(np.mean(background_rgb)) > 128

    def dust_color() -> tuple:
        """덮개 밝기에 맞는 먼지 색."""
        value = rng.randint(40, 110) if bright_lid else rng.randint(150, 220)
        return (value, value, value)

    area_ratio = width * height / mm_to_px(250) ** 2  # A4가 들어가는 스캔이면 1 안팎
    for _ in range(int(rng.randint(20, 80) * area_ratio) + 1):
        center = (int(rng.uniform(0, width)), int(rng.uniform(0, height)))
        cv2.circle(scan, center, max(1, int(mm_to_px(rng.uniform(0.08, 0.4)))), dust_color(), -1, cv2.LINE_AA)
    for _ in range(rng.randint(1, 4)):
        draw_hair(scan, (rng.uniform(0, width), rng.uniform(0, height)), dust_color(), rng)


def add_glass_specks(scan: np.ndarray, rng: random.Random) -> None:
    """스캐너 유리 위의 아주 작은 먼지 점(지름 0.1~0.3mm)을 종이·여백 가리지 않고 찍는다."""
    height, width = scan.shape[:2]
    for _ in range(rng.randint(10, 40)):
        center = (int(rng.uniform(0, width)), int(rng.uniform(0, height)))
        value = rng.randint(30, 90)
        cv2.circle(scan, center, max(1, int(mm_to_px(rng.uniform(0.05, 0.15)))), (value, value, value), -1, cv2.LINE_AA)


def draw_postit_label(scan: np.ndarray, postit_alpha: np.ndarray, center: np.ndarray, turn_deg: float, rng: random.Random) -> np.ndarray:
    """포스트잇 위에 "Ab-7" 같은 분류 표시(지어낸 글자)를 펜으로 쓴다 (글씨는 포스트잇 밖으로 나가지 않는다).

    center: 글씨 가운데 (스캔 좌표), turn_deg: 글씨를 돌릴 각도 (변 옆 포스트잇은 세로로 쓴다)
    """
    label_font = ImageFont.truetype(font_path(BODY_FONT_FILES[0]), int(mm_to_px(rng.uniform(4, 6))))
    label = f"Ab-{rng.randint(1, 20)}"
    box = label_font.getbbox(label)
    text_layer = Image.new("L", (box[2] - box[0] + 8, box[3] - box[1] + 8), 0)
    ImageDraw.Draw(text_layer).text((4 - box[0], 4 - box[1]), label, font=label_font, fill=255)
    text_layer = np.array(text_layer.rotate(turn_deg, expand=True, resample=Image.Resampling.BICUBIC))
    height, width = postit_alpha.shape
    text_alpha = np.zeros((height, width), dtype=np.uint8)
    x0 = int(round(center[0] - text_layer.shape[1] / 2))
    y0 = int(round(center[1] - text_layer.shape[0] / 2))
    # 이미지 밖으로 나간 부분은 잘라 붙인다
    left, top = max(0, x0), max(0, y0)
    right, bottom = min(width, x0 + text_layer.shape[1]), min(height, y0 + text_layer.shape[0])
    # CASE: 글씨가 이미지 안에 있을 때만
    if right > left and bottom > top:
        text_alpha[top:bottom, left:right] = text_layer[top - y0:bottom - y0, left - x0:right - x0]
    text_alpha = np.minimum(text_alpha, postit_alpha)
    pen = np.empty_like(scan)
    pen[:] = jitter_color((50, 52, 70), rng, 10)
    return composite(scan, pen, text_alpha)


def add_tape(scan: np.ndarray, placement: np.ndarray, paper_w: int, paper_h: int, rng: random.Random) -> tuple:
    """투명 테이프를 종이 한 변에 걸쳐 붙인다 (종이 밖으로 8~25mm 튀어나옴). 테이프 아래가 옅게 비친다.

    돌려주는 값: (테이프를 붙인 스캔 이미지, 테이프 다각형(스캔 좌표))
    """
    side = rng.choice(["top", "right", "bottom", "left"])
    tape_w = mm_to_px(rng.uniform(15, 20))
    length = mm_to_px(rng.uniform(35, 60))
    protrude = mm_to_px(rng.uniform(8, 25))
    along = rng.uniform(0.2, 0.8)
    # CASE: 테이프를 붙인 변에 따라 종이 좌표의 테이프 사각형 (변에 수직으로 붙인다)
    if side == "top":
        x0, y0 = paper_w * along - tape_w / 2, -protrude
        x1, y1 = x0 + tape_w, length - protrude
    # 아래쪽 변
    elif side == "bottom":
        x0, y0 = paper_w * along - tape_w / 2, paper_h + protrude - length
        x1, y1 = x0 + tape_w, paper_h + protrude
    # 왼쪽 변
    elif side == "left":
        x0, y0 = -protrude, paper_h * along - tape_w / 2
        x1, y1 = length - protrude, y0 + tape_w
    # 오른쪽 변
    else:
        x0, y0 = paper_w + protrude - length, paper_h * along - tape_w / 2
        x1, y1 = paper_w + protrude, y0 + tape_w
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    local_rotation = cv2.getRotationMatrix2D(tuple(corners.mean(axis=0)), rng.uniform(-15, 15), 1.0)
    tape_scan = transform_points(placement, transform_points(local_rotation, corners))
    height, width = scan.shape[:2]
    weight = polygon_mask(tape_scan, width, height).astype(np.float32)[..., None] / 255.0 * rng.uniform(0.18, 0.3)
    gloss = np.array([252, 250, 236], dtype=np.float32)
    scan = np.clip(scan.astype(np.float32) * (1 - weight) + gloss * weight, 0, 255).astype(np.uint8)
    return scan, tape_scan


def apply_uneven_lighting(scan: np.ndarray, strength: float, color_cast: bool, rng: random.Random) -> np.ndarray:
    """고르지 않은 조명: 한 방향으로 갈수록 어두워지고(램프에서 먼 쪽) 가장자리가 조금 더 어둡다. 색 틀어짐을 함께 넣을 수 있다."""
    height, width = scan.shape[:2]
    columns = np.linspace(-1, 1, width, dtype=np.float32)[None, :]
    rows = np.linspace(-1, 1, height, dtype=np.float32)[:, None]
    direction = rng.uniform(0, 2 * np.pi)
    slope = (columns * np.cos(direction) + rows * np.sin(direction)) / np.sqrt(2)  # -1 ~ 1
    gain = 1 - strength * 0.5 * (1 + slope) - strength * 0.2 * (columns ** 2 + rows ** 2)
    tint = np.ones(3, dtype=np.float32)
    # CASE: 색 틀어짐 → 채널마다 조금씩 다르게 (RGB)
    if color_cast:
        tint = np.array([rng.uniform(0.95, 1.04), rng.uniform(0.96, 1.03), rng.uniform(0.9, 1.05)], dtype=np.float32)
    return np.clip(scan.astype(np.float32) * gain[..., None] * tint, 0, 255).astype(np.uint8)


def add_scanner_strip(scan: np.ndarray, side: str, margin_px: float, rng: random.Random) -> np.ndarray:
    """이미지 한쪽 끝에 스캐너 유리 바깥이 찍힌 검은 띠를 그린다 (여백 안에서만, 종이에 1.5mm 넘게 떨어지게)."""
    margin_mm = margin_px / PX_PER_MM
    # CASE: 여백이 좁아 띠를 넣을 수 없음
    if margin_mm < 3.0:
        return scan
    strip = max(2, int(mm_to_px(rng.uniform(1.5, min(8.0, margin_mm - 1.5)))))
    value = rng.randint(10, 45)
    result = scan.copy()
    # CASE: 띠가 생기는 이미지 끝
    if side == "top":
        result[:strip] = value
    # 아래쪽 끝
    elif side == "bottom":
        result[-strip:] = value
    # 왼쪽 끝
    elif side == "left":
        result[:, :strip] = value
    # 오른쪽 끝
    else:
        result[:, -strip:] = value
    return result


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

    # CASE: 종이 둘레의 흰 배접지 띠 → 여백이 띠보다 3mm 이상 넓어야 한다 (난수는 쓰지 않는다)
    lining_px = mm_to_px(options.lining_mm)
    if lining_px > 0:
        for side in margins:
            # CASE: 이미지 끝에 걸리지 않은 변만
            if side not in options.cut_sides:
                margins[side] = max(margins[side], lining_px + mm_to_px(3))
    # CASE: 배접지 오른쪽 위에 붙은 소장 라벨 (종이 밖) → 라벨 그림과 종이 좌표의 위치를 정하고, 오른쪽 여백을 라벨보다 넓힌다
    side_label = None
    if options.side_label:
        label_image = make_side_label(rng)
        label_x = paper_w + mm_to_px(rng.uniform(0.6, 1.5))
        label_y = mm_to_px(rng.uniform(0, 15))
        side_label = (label_image, label_x, label_y)
        margins["right"] = max(margins["right"], label_image.shape[1] + mm_to_px(1.5) + mm_to_px(rng.uniform(4, 15)))

    scan_w = int(round(max_corner[0] - min_corner[0] + margins["left"] + margins["right"]))
    scan_h = int(round(max_corner[1] - min_corner[1] + margins["top"] + margins["bottom"]))
    placement = rotation.copy()
    placement[0, 2] += margins["left"] - min_corner[0]
    placement[1, 2] += margins["top"] - min_corner[1]

    scan, background_rgb = make_background(scan_w, scan_h, options, rng)
    # CASE: 덮개 먼지 (종이를 덮기 전에 그려 여백에만 보인다)
    if options.lid_dust:
        add_lid_dust(scan, background_rgb, rng)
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

    # CASE: 두 번째 그림자 (첫 번째 그림자 변과 이웃한 변, 종이 바깥쪽에만)
    extra_shadow_polygons = []
    if options.shadow_side2 is not None:
        rect_corners = transform_points(placement, [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]])
        start, end = side_endpoints(rect_corners, options.shadow_side2)
        extra_shadow_polygons.append(
            apply_shadow(scan, start.copy(), end.copy(), paper_center, rng.uniform(0.8, 3.0), rng.uniform(0.8, 3.0), rng.uniform(0.3, 0.55), 0.0)
        )

    # CASE: 네 변 모두 얇은 경계선(그림자) → 흰 종이를 흰 덮개 위에 놓아도 종이 끝이 선으로 보인다
    # (정답의 그림자 기록은 한 변만 담으므로 넣지 않는다. 경계선은 종이 바깥이라 정답 종이 외곽은 그대로)
    if options.outline_shadow:
        rect_corners = transform_points(placement, [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]])
        for side in ("top", "right", "bottom", "left"):
            start, end = side_endpoints(rect_corners, side)
            apply_shadow(scan, start.copy(), end.copy(), paper_center, rng.uniform(0.6, 1.2), rng.uniform(0.6, 1.2), rng.uniform(0.25, 0.4), 0.0)

    # CASE: 흰 배접지 띠 (종이보다 조금 큰 흰 종이가 종이 아래에 깔림)
    if lining_px > 0:
        lining_scan = transform_points(placement, [[-lining_px, -lining_px], [paper_w + lining_px, -lining_px],
                                                   [paper_w + lining_px, paper_h + lining_px], [-lining_px, paper_h + lining_px]])
        lining_layer = np.empty_like(scan)
        lining_layer[:] = jitter_color((242, 241, 236), rng, 4)
        scan = composite(scan, lining_layer, polygon_mask(lining_scan, scan_w, scan_h))
    # CASE: 소장 라벨 (종이 밖, 종이와 같은 기울기)
    if side_label is not None:
        label_image, label_x, label_y = side_label
        label_matrix = compose_affine(placement, np.array([[1.0, 0.0, label_x], [0.0, 1.0, label_y]]))
        label_layer = cv2.warpAffine(label_image, label_matrix, (scan_w, scan_h), flags=cv2.INTER_LINEAR)
        label_alpha = cv2.warpAffine(np.full(label_image.shape[:2], 255, dtype=np.uint8), label_matrix, (scan_w, scan_h), flags=cv2.INTER_LINEAR)
        scan = composite(scan, label_layer, label_alpha)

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
        # CASE 1: 작은 분류 표시 포스트잇 → 변에 수직으로 긴 직사각형, 대부분 종이 밖으로 튀어나옴
        if options.postit_tab:
            side = rng.choice(["top", "right", "bottom", "left"])
            short_px, long_px = mm_to_px(rng.uniform(15, 30)), mm_to_px(rng.uniform(30, 40))
            protrude = short_px * rng.uniform(0.4, 0.95)
            along = rng.uniform(0.25, 0.75)
            tab_w, tab_h = (short_px, long_px) if side in ("left", "right") else (long_px, short_px)
        # CASE 2: 보통 포스트잇 (정사각형 50~76mm)
        else:
            size = mm_to_px(rng.uniform(50, 76))
            side = rng.choice(["top", "right", "bottom", "left"])
            protrude = mm_to_px(rng.uniform(8, 30))
            along = rng.uniform(0.25, 0.75)
            tab_w = tab_h = size
        postit_paper = {
            "top": (paper_w * along - tab_w / 2, -protrude),
            "bottom": (paper_w * along - tab_w / 2, paper_h + protrude - tab_h),
            "left": (-protrude, paper_h * along - tab_h / 2),
            "right": (paper_w + protrude - tab_w, paper_h * along - tab_h / 2),
        }[side]
        postit_corners = np.array([
            postit_paper,
            (postit_paper[0] + tab_w, postit_paper[1]),
            (postit_paper[0] + tab_w, postit_paper[1] + tab_h),
            (postit_paper[0], postit_paper[1] + tab_h),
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
        # CASE: 포스트잇에 분류 표시를 씀 → 종이 밖으로 튀어나온 부분의 종이 끝 가까이에 (실제 스캔처럼 글씨가 종이 끝 몇 mm 안까지 온다.
        # 정답 내용에는 넣지 않는다)
        if options.postit_label:
            gap = protrude * rng.uniform(0.15, 0.5)
            outside_center = {
                "top": (paper_w * along, -gap),
                "bottom": (paper_w * along, paper_h + gap),
                "left": (-gap, paper_h * along),
                "right": (paper_w + gap, paper_h * along),
            }[side]
            center_scan = transform_points(placement, transform_points(local_rotation, [outside_center]))[0]
            turn = (90.0 if side in ("left", "right") else 0.0) - local_angle - angle + rng.uniform(-8, 8)
            scan = draw_postit_label(scan, postit_alpha, center_scan, turn, rng)
        # 포스트잇이 넘버링을 가리면 넘버링을 읽을 수 없으므로 정답에 표시한다
        numbering_scan = transform_points(placement, layout.numbering_box).astype(np.float32)
        covered_area, _ = cv2.intersectConvexConvex(numbering_scan, postit_scan.astype(np.float32))
        numbering_covered = covered_area > 0

    # CASE: 투명 테이프 (종이 끝을 넘어 붙음). 넘버링을 덮으면 넘버링 주변 색이 달라지므로 정답에 표시한다
    if options.tape:
        scan, tape_scan = add_tape(scan, placement, paper_w, paper_h, rng)
        numbering_scan = transform_points(placement, layout.numbering_box).astype(np.float32)
        covered_area, _ = cv2.intersectConvexConvex(numbering_scan, tape_scan.astype(np.float32))
        numbering_covered = numbering_covered or covered_area > 0
    # CASE: 덮개 먼지 → 유리 위의 아주 작은 먼지 점은 종이 위에도 찍힌다
    if options.lid_dust:
        add_glass_specks(scan, rng)
    # CASE: 고르지 않은 조명 (색 틀어짐 포함)
    if options.lighting > 0:
        scan = apply_uneven_lighting(scan, options.lighting, options.color_cast, rng)
    # CASE: 이미지 한쪽 끝의 검은 띠 (스캐너 유리 바깥)
    if options.scanner_strip is not None:
        scan = add_scanner_strip(scan, options.scanner_strip, margins[options.scanner_strip], rng)

    # CASE: 그림·사진·머리글 띠가 종이 끝까지 닿는 문서 → 종이 끝 안팎 색이 같아 안 보이는 변을 정답에 기록한다
    # (종이 바탕색으로 재는 색 차이(ΔE)만으로는 이런 변을 알 수 없다. 난수를 쓰지 않는다)
    edge_hidden_sides = None
    if options.content_style == "photo" or options.header_bar or options.picture_bleed_sides:
        edge_hidden_sides = hidden_paper_sides(scan, transform_points(placement, [[0, 0], [paper_w, 0], [paper_w, paper_h], [0, paper_h]]))

    # 스캐너 효과: 약한 흐림과 잡음
    scan = cv2.GaussianBlur(scan, (0, 0), rng.uniform(0.5, 1.0))
    # CASE: 초점이 맞지 않은 스캔 → 더 흐리게
    if options.extra_blur > 0:
        scan = cv2.GaussianBlur(scan, (0, 0), options.extra_blur)
    noise = np.random.default_rng(seed).normal(0, rng.uniform(1.5, 3.5), scan.shape).astype(np.float32)
    scan = np.clip(scan.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # CASE: 인터넷 저해상도 이미지처럼 → 낮은 해상도로 줄였다가 같은 크기로 다시 키운다 (정답 좌표는 그대로)
    if options.resolution_loss_dpi > 0:
        factor = options.resolution_loss_dpi / DPI
        small = cv2.resize(scan, (max(1, int(round(scan_w * factor))), max(1, int(round(scan_h * factor)))), interpolation=cv2.INTER_AREA)
        scan = cv2.resize(small, (scan_w, scan_h), interpolation=cv2.INTER_CUBIC)

    # CASE: 300dpi가 아닌 스캔 → 300dpi로 만든 이미지의 크기를 바꾸고, 정답 좌표도 같은 비율로 옮긴다
    output_matrix = None
    if options.scan_dpi != DPI:
        scale = options.scan_dpi / DPI
        output_w, output_h = max(1, int(round(scan_w * scale))), max(1, int(round(scan_h * scale)))
        scan = cv2.resize(scan, (output_w, output_h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        scale_x, scale_y = output_w / scan_w, output_h / scan_h
        # 픽셀 중심 기준 변환: 새 좌표 = (원래 좌표 + 0.5) × 비율 - 0.5
        output_matrix = np.array([[scale_x, 0, 0.5 * scale_x - 0.5], [0, scale_y, 0.5 * scale_y - 0.5]])

    def to_output(points) -> np.ndarray:
        """300dpi로 만든 이미지 좌표를 저장할 이미지 좌표로 옮긴다."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        # CASE: 300dpi 그대로 → 옮기지 않는다
        if output_matrix is None:
            return points
        return transform_points(output_matrix, points)

    # 정답 정보 정리
    word_boxes_scan = []
    partial_boxes_scan = []
    image_rect = np.array([[0, 0], [scan_w - 1, 0], [scan_w - 1, scan_h - 1], [0, scan_h - 1]], dtype=np.float32)
    min_visible_px = mm_to_px(PARTIAL_CONTENT_MIN_MM)
    for box in layout.word_boxes:
        corners = transform_points(placement, box)
        # CASE 1: 이미지 안에 다 있음
        if corners.min() >= 0 and corners[:, 0].max() < scan_w and corners[:, 1].max() < scan_h:
            word_boxes_scan.append(to_output(corners).round(2).tolist())
            continue
        # CASE 2: 일부만 이미지 안 (이미지 끝에 걸린 글자·그림) → 보이는 부분만 따로 남긴다 (2026-11-05: 이미지 끝까지 보이는 내용은 지키고,
        # 원본 밖은 채운 쐐기 여백으로 남기는 것이 정답). 보이는 부분이 0.5mm보다 좁으면 스캔에 거의 안 보여 뺀다
        _, visible = cv2.intersectConvexConvex(cv2.convexHull(corners.astype(np.float32)), image_rect)
        if visible is not None and len(visible) >= 3:
            visible = visible.reshape(-1, 2).astype(np.float64)
            (_, _), (side_a, side_b), _ = cv2.minAreaRect(visible.astype(np.float32))
            # CASE: 보이는 부분이 충분히 큼
            if min(side_a, side_b) >= min_visible_px:
                partial_boxes_scan.append(to_output(visible).round(2).tolist())

    numbering_box_scan = to_output(transform_points(placement, layout.numbering_box))
    truth = {
        "dpi": options.scan_dpi,
        "paper_angle_deg": angle,
        "paper_polygon": to_output(paper_scan_polygon).round(2).tolist(),
        "words": word_boxes_scan,
        "words_partial": partial_boxes_scan,
        "numbering": {
            "text": layout.numbering_text,
            "box": numbering_box_scan.round(2).tolist(),
            "hull": to_output(transform_points(placement, layout.numbering_hull)).round(2).tolist(),
            "hard": bool(layout.numbering_hard or numbering_covered),
            "faint": options.stamp_faint,
        },
        "shadow": None if shadow_polygon is None else {
            "side": options.shadow_side,
            "polygon": to_output(shadow_polygon).round(2).tolist(),
            "inside_mm": shadow_inside_mm,
        },
        "extra_shadows": [to_output(polygon).round(2).tolist() for polygon in extra_shadow_polygons if len(polygon)],
        "overlap": options.overlap,
        "overlap_visible_mm2": round(overlap_visible_mm2, 1),
        "paper_background_delta_e": round(paper_background_delta_e(layout.paper_rgb, background_rgb, options.paper_opacity), 1),
        "options": {key: (list(value) if isinstance(value, tuple) else value) for key, value in options.__dict__.items()},
    }
    # CASE: 종이 끝 안팎 색을 견준 문서 → 안 보이는 변 목록을 남긴다 (채점기는 이 목록으로 외곽이 보이는지 판단한다)
    if edge_hidden_sides is not None:
        truth["edge_hidden_sides"] = edge_hidden_sides
    # CASE: 모서리가 접히거나 찢어진 종이 → 원래 직사각형 외곽도 남긴다 (채점기는 이 직사각형을 정답 자르기 기준으로 쓴다)
    if layout.intact_polygon is not None:
        truth["paper_polygon_intact"] = to_output(transform_points(placement, layout.intact_polygon)).round(2).tolist()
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


# ── 어려운 상황 세트 (--hard) ─────────────────────────────────────
# 상황마다 옵션을 바꾸는 함수. 한 장에 2~4개를 겹쳐 넣는다 (random_hard_options).

def hard_scan_dpi(options: SampleOptions, rng: random.Random) -> None:
    """스캔 해상도가 300dpi가 아님 (200·250·400·600dpi)."""
    options.scan_dpi = rng.choice([200, 200, 250, 400, 400, 600])


def hard_dpi_metadata(options: SampleOptions, rng: random.Random) -> None:
    """파일에 해상도 정보가 없거나 72dpi로 잘못 적힘 (실제는 300dpi인 경우만)."""
    # CASE: 실제 해상도가 300dpi일 때만 (아니면 프로그램이 해상도를 알 방법이 없음)
    if options.scan_dpi == DPI:
        options.dpi_metadata = rng.choice(["missing", "wrong72"])


def hard_lighting(options: SampleOptions, rng: random.Random) -> None:
    """고르지 않은 조명, 절반은 색 틀어짐도."""
    options.lighting = rng.uniform(0.1, 0.28)
    options.color_cast = rng.random() < 0.5


def hard_compression(options: SampleOptions, rng: random.Random) -> None:
    """JPG 압축이 심함 (품질 50~72)."""
    options.jpeg_quality = rng.randint(50, 72)


def hard_blur(options: SampleOptions, rng: random.Random) -> None:
    """초점이 맞지 않은 흐린 스캔."""
    options.extra_blur = rng.uniform(1.0, 2.2)


def hard_dust(options: SampleOptions, rng: random.Random) -> None:
    """덮개 먼지·머리카락, 유리 위 작은 먼지 점."""
    options.lid_dust = True


def hard_scanner_strip(options: SampleOptions, rng: random.Random) -> None:
    """이미지 한쪽 끝의 검은 띠 (이미지 끝에 걸리지 않은 변 쪽)."""
    options.scanner_strip = rng.choice([side for side in ("top", "bottom", "left", "right") if side not in options.cut_sides])


def plain_rectangle(options: SampleOptions) -> bool:
    """찢어지거나 접히거나 휘지 않은 직사각형 종이인지 (곧은 그림자·경계선은 이런 종이에만 그린다)."""
    return options.shape == "rect" and not options.dog_ear and not options.wavy_edges and not options.rough_sides


def hard_dog_ear(options: SampleOptions, rng: random.Random) -> None:
    """모서리가 앞으로 접힘 (그림자가 없는 직사각형 종이만)."""
    # CASE: 그림자가 없는 직사각형 종이일 때만 (그림자는 곧은 변을 따라 그리므로)
    if options.shape == "rect" and options.shadow_side is None:
        options.dog_ear = True


def hard_wavy_edges(options: SampleOptions, rng: random.Random) -> None:
    """변이 살짝 휘어 보임 (모서리가 접히지 않고 그림자가 없는 직사각형 종이만)."""
    # CASE: 직사각형 종이이고 모서리가 접히지 않았고 그림자가 없을 때만
    if options.shape == "rect" and not options.dog_ear and options.shadow_side is None:
        options.wavy_edges = True


def hard_two_shadows(options: SampleOptions, rng: random.Random) -> None:
    """이웃한 두 변에 그림자 (찢어지거나 접히거나 휘지 않은 직사각형 종이만)."""
    # CASE: 곧은 변이 아닌 종이 → 그림자를 넣지 않는다
    if not plain_rectangle(options):
        return
    # CASE: 아직 그림자가 없음 → 첫 번째 그림자 변부터 정한다
    if options.shadow_side is None:
        options.shadow_side = rng.choice(["top", "bottom", "left", "right"])
    neighbors = {"top": ["left", "right"], "bottom": ["left", "right"], "left": ["top", "bottom"], "right": ["top", "bottom"]}
    options.shadow_side2 = rng.choice(neighbors[options.shadow_side])


def hard_ruled_lines(options: SampleOptions, rng: random.Random) -> None:
    """종이 끝 가까이까지 이어지는 가는 가로줄."""
    options.ruled_lines = True


def hard_handwriting(options: SampleOptions, rng: random.Random) -> None:
    """손글씨 서명·메모."""
    options.handwriting = True


def hard_photo_block(options: SampleOptions, rng: random.Random) -> None:
    """사진·그림 같은 어두운 사각형."""
    options.photo_block = True


def hard_distractor_number(options: SampleOptions, rng: random.Random) -> None:
    """넘버링 찾는 영역 안의 외따로 있는 본문 숫자."""
    options.distractor_number = True


def hard_stamp(options: SampleOptions, rng: random.Random) -> None:
    """넘버링 도장의 크기·기울기·번짐이 다름."""
    options.stamp_scale = rng.choice(["small", "large", "normal"])
    options.stamp_extra_tilt = rng.choice([-1, 1]) * rng.uniform(2, 6)
    options.stamp_smudge = rng.random() < 0.5


def hard_tape(options: SampleOptions, rng: random.Random) -> None:
    """투명 테이프가 종이 끝을 넘어 붙어 있음."""
    options.tape = True


def hard_paper_size(options: SampleOptions, rng: random.Random) -> None:
    """A5·레터·가로 A4·영수증 크기 문서."""
    sizes = [(148.0, 210.0), (215.9, 279.4), (297.0, 210.0), (rng.uniform(80, 110), rng.uniform(150, 220))]
    options.paper_size_mm = rng.choice(sizes)


def hard_document_extras(options: SampleOptions, rng: random.Random) -> None:
    """사전 테스트에만 쓰던 상황 중 하나 (표, 내용 끝 잘림, 연필, 빛바램, 접힌 자국, 펀치 구멍, 얼룩, 스테이플러, 색 도장, 네 변 경계선)."""
    extra = rng.choice(["table", "bleed", "pencil", "aged", "fold", "punch", "stain", "staple", "red", "blue", "outline"])
    # CASE: 네 변 경계선·표·끝이 잘린 내용은 곧은 직사각형 종이에만 → 아니면 접힌 자국으로 바꾼다
    # (찢어진 곳에 곧은 경계선이 생기거나, 종이가 없는 곳까지 그린 표 선이 정답에 들어가지 않도록)
    if extra in ("outline", "table", "bleed") and not plain_rectangle(options):
        extra = "fold"
    # CASE: 표만 있는 문서
    if extra == "table":
        options.content_style = "table"
    # CASE: 내용이 종이 끝에서 잘린 문서
    elif extra == "bleed":
        options.content_bleed = True
    # CASE: 연필 글씨
    elif extra == "pencil":
        options.ink = "pencil"
    # CASE: 빛바랜 종이
    elif extra == "aged":
        options.aged = True
    # CASE: 접힌 자국
    elif extra == "fold":
        options.fold_line = True
    # CASE: 펀치 구멍
    elif extra == "punch":
        options.punch_holes = True
    # CASE: 커피 얼룩
    elif extra == "stain":
        options.stain = True
    # CASE: 스테이플러 심
    elif extra == "staple":
        options.staple = True
    # CASE: 빨간·파란 넘버링
    elif extra in ("red", "blue"):
        options.stamp_ink = extra
    # CASE: 네 변 경계선
    else:
        options.outline_shadow = True


def hard_low_contrast(options: SampleOptions, rng: random.Random) -> None:
    """종이와 여백 색 차이가 작은 조합 (ΔE 8~16)."""
    pairs = [
        (paper, background)
        for paper in RANDOM_PAPER_COLOR_NAMES
        for background in RANDOM_BACKGROUND_COLOR_NAMES
        if 8 <= color_distance_lab(PAPER_COLORS[paper], BACKGROUND_COLORS[background]) < 16
    ]
    options.paper_color_name, options.background_color_name = rng.choice(pairs)
    options.low_contrast = True


# 적용 순서도 이 순서다 (해상도를 먼저 정해야 해상도 정보 상황을 정할 수 있고, 접힌 모서리를 먼저 정해야 휜 변을 정할 수 있다)
HARD_FEATURES = [
    hard_scan_dpi, hard_dpi_metadata, hard_lighting, hard_compression, hard_blur, hard_dust, hard_scanner_strip,
    hard_dog_ear, hard_wavy_edges, hard_two_shadows, hard_ruled_lines, hard_handwriting, hard_photo_block,
    hard_distractor_number, hard_stamp, hard_tape, hard_paper_size, hard_document_extras, hard_low_contrast,
]


def random_hard_options(index: int, rng: random.Random) -> SampleOptions:
    """기본 무작위 옵션에 어려운 상황을 2~4개 겹쳐 넣는다 (--hard 세트).

    주된 어려운 상황 하나는 번호 순서대로 돌려 골고루 나오게 하고, 나머지 1~3개는 무작위로 고른다.
    """
    options = random_options(index, rng)
    chosen = {HARD_FEATURES[index % len(HARD_FEATURES)]}
    others = [feature for feature in HARD_FEATURES if feature not in chosen]
    chosen.update(rng.sample(others, rng.choice([1, 1, 2, 2, 3])))
    for feature in HARD_FEATURES:
        # CASE: 고른 상황만 정해 둔 순서대로 적용한다
        if feature in chosen:
            feature(options, rng)
    return options


# ── 새 상황을 섞은 세트 (--varied, 2026-11-01) ─────────────────────
# 사전 테스트에 1장씩만 있던 상황(한글, 표·그림·그래프·서식, 접힐 위치·크기를 정한 모서리, 찢어진 모서리)을 무작위 세트에 섞는다
VARIED_FEATURES = ("korean", "table", "scenery", "chart", "sparse", "form", "dog_ear", "torn")


def random_varied_options(index: int, rng: random.Random) -> SampleOptions:
    """기본 무작위 옵션에 새 상황 하나를 번호 순서대로 돌려 넣는다 (--varied 세트).

    표·그림·그래프·서식은 곧은 직사각형 종이에만 넣는다 (찢어지거나 접혀 없어진 곳까지 그린 선·그림이 정답에 들어가지 않도록).
    그런 종이가 아니면 한글 본문으로 바꾼다.
    """
    options = random_options(index, rng)
    feature = VARIED_FEATURES[index % len(VARIED_FEATURES)]
    # CASE: 그림·선이 종이 전체에 걸리는 내용인데 곧은 직사각형 종이가 아님 → 한글 본문으로 바꾼다
    if feature in ("table", "scenery", "chart", "form") and not plain_rectangle(options):
        feature = "korean"
    # CASE 1: 한글 본문
    if feature == "korean":
        options.language = "korean"
    # CASE 2: 표만 있는 문서 (절반은 한글)
    elif feature == "table":
        options.content_style = "table"
        options.language = "korean" if rng.random() < 0.5 else "latin"
    # CASE 3: 흑백 풍경 그림 (30%는 위·왼쪽·오른쪽 중 1~2개 변의 종이 끝까지 닿음)
    elif feature == "scenery":
        options.content_style = "scenery"
        # CASE: 그림이 종이 끝까지 닿는 경우
        if rng.random() < 0.3:
            options.picture_bleed_sides = tuple(rng.sample(["top", "left", "right"], rng.choice([1, 2])))
    # CASE 4: 막대그래프 (절반은 한글)
    elif feature == "chart":
        options.content_style = "chart"
        options.language = "korean" if rng.random() < 0.5 else "latin"
    # CASE 5: 거의 빈 문서
    elif feature == "sparse":
        options.content_style = "sparse"
    # CASE 6: 서식 문서 (70%는 한글)
    elif feature == "form":
        options.content_style = "form"
        options.language = "korean" if rng.random() < 0.7 else "latin"
    # CASE 7: 접힌 모서리 (그림자 없는 곧은 직사각형 종이만, 위치·크기 무작위)
    elif feature == "dog_ear":
        # CASE: 접을 수 있는 종이 → 넘버링 모서리가 아닌 곳을 3~30mm로 접는다
        if options.shape == "rect" and options.shadow_side is None:
            options.dog_ear = True
            options.dog_ear_corner = rng.choice(["top_left", "top_right", "bottom_left"])
            options.dog_ear_size_mm = rng.uniform(3, 30)
        # CASE: 접을 수 없는 종이 → 한글 본문으로 바꾼다
        else:
            options.language = "korean"
    # CASE 8: 찢어진 모서리 (크게 또는 살짝, 절반은 한글)
    else:
        options.shape = rng.choice(["torn", "torn_small"])
        options.language = "korean" if rng.random() < 0.5 else "latin"
    # 맨 위 가로줄은 30% 더 넣는다 (기본 40%와 별개로)
    options.top_rule_line = rng.random() < 0.3
    return options


# ── 봉투 세트 (--envelope) ─────────────────────────────────────
# 봉투 몸통 크기 (mm): 서류봉투는 각대봉투·C4·C5·규격 소봉투(가로), 돈봉투는 세로로 긴 작은 봉투
ENVELOPE_SIZES = {
    "document": [(240.0, 330.0), (229.0, 324.0), (162.0, 229.0), (220.0, 105.0)],
    "money": [(95.0, 178.0), (100.0, 190.0)],
}


def random_envelope_options(index: int, rng: random.Random) -> SampleOptions:
    """서류봉투와 돈봉투를 번갈아 만들고, 세 번에 한 번은 뒷면 덮개가 펼쳐진 채 스캔된 것으로 한다 (--envelope 세트)."""
    options = SampleOptions()
    options.envelope = "document" if index % 2 == 0 else "money"
    options.envelope_flap_open = (index // 2) % 3 == 2
    options.paper_size_mm = rng.choice(ENVELOPE_SIZES[options.envelope])
    # CASE 1: 서류봉투 → 대부분 황색 크라프트지, 가끔 흰 봉투
    if options.envelope == "document":
        options.paper_color_name = "kraft" if rng.random() < 0.75 else "white"
    # CASE 2: 돈봉투 → 흰 봉투
    else:
        options.paper_color_name = "white"
    for _ in range(50):
        options.background_color_name = rng.choice(RANDOM_BACKGROUND_COLOR_NAMES)
        distance = color_distance_lab(PAPER_COLORS[options.paper_color_name], BACKGROUND_COLORS[options.background_color_name])
        # CASE: 종이와 여백 색이 충분히 다름 → 확정 (요구사항: 둘은 항상 다름)
        if distance >= 8:
            break
    options.low_contrast = distance < 20
    # 기울기: 대부분 작고, 일부는 크게
    if rng.random() < 0.7:
        options.angle_deg = rng.uniform(-5, 5)
    # 30%: 5~20도
    else:
        options.angle_deg = rng.choice([-1, 1]) * rng.uniform(5, 20)
    # CASE: 봉투는 두꺼워 그림자가 잘 생긴다 (덮개가 펼쳐졌으면 덮개 모양을 따라 그리지 못하므로 아래 변에만)
    if rng.random() < 0.5:
        options.shadow_side = rng.choice(["bottom"] if options.envelope_flap_open else ["bottom", "left", "right"])
    options.stamp_faint = rng.random() < 0.2
    options.jpeg_quality = rng.randint(85, 95)
    return options


# ── 흰 종이 + 흰 덮개 세트 (--white-shadow) ───────────────────────────
def random_white_shadow_options(index: int, rng: random.Random) -> SampleOptions:
    """흰 덮개와 거의 같은 흰 종이(ΔE 0~2)에 한 변 그림자(경계선)가 있는 스캔을 만든다 (--white-shadow 세트).

    덮개 밝기 기울기를 약하게 해 그림자가 없는 세 변은 눈으로 거의 보이지 않게 한다.
    대부분 A4이고 가끔 다른 크기, 일곱 장에 한 장은 그림자가 없다 (검수필요로 가야 함).
    """
    options = SampleOptions(paper_color_name="white_plain", background_color_name="white_same", low_contrast=True)
    options.cover_gradient = 0.25
    size_choice = rng.random()
    # CASE 1: A4 (세로)
    if size_choice < 0.7:
        options.paper_size_mm = (210.0, 297.0)
    # CASE 2: 다른 크기 (B5, 레터, 그 밖의 크기)
    else:
        options.paper_size_mm = rng.choice([(182.0, 257.0), (216.0, 279.0), (rng.uniform(150, 215), rng.uniform(200, 300))])
    # 기울기: 대부분 작고, 일부는 크게
    if rng.random() < 0.75:
        options.angle_deg = rng.uniform(-5, 5)
    # 25%: 5~20도
    else:
        options.angle_deg = rng.choice([-1, 1]) * rng.uniform(5, 20)
    # CASE: 일곱 장에 여섯 장은 한 변에 그림자 (변을 번갈아)
    if index % 7 != 6:
        options.shadow_side = ("top", "bottom", "left", "right")[index % 4]
    options.edge_text = rng.random() < 0.3
    options.stamp_faint = rng.random() < 0.15
    options.jpeg_quality = rng.randint(85, 95)
    return options


# ── 넓은 세트 (--broad, 2026-11-05) ─────────────────────────────
# 지금까지의 세트에 없던 상황(옅은 색 종이, 복사본 어두운 띠, 좁은 여백, 두 단, 덮개를 연 스캔, 150dpi)과 사진·테두리·머리글 띠·
# 종이 끝까지 닿은 그림·가로 문서·어려운 상황 섞기를 번호 순서대로 돌려 넣고, 네 장에 한 장은 어려운 상황을 하나 더 넣는다
BROAD_FEATURES = ("pale_paper", "copy_edges", "tight_margins", "columns", "lid_open", "dpi150",
                  "photo", "printed_frame", "header_bar", "picture_bleed", "landscape", "hard_mix")


def pick_background_for(options: SampleOptions, rng: random.Random, names: list) -> None:
    """종이 색과 충분히 다른(ΔE 8 이상) 덮개 색을 고르고, 색 차이가 작은지 표시한다."""
    for _ in range(50):
        options.background_color_name = rng.choice(names)
        distance = color_distance_lab(PAPER_COLORS[options.paper_color_name], BACKGROUND_COLORS[options.background_color_name])
        # CASE: 종이와 덮개 색이 충분히 다름 → 확정
        if distance >= 8:
            break
    options.low_contrast = distance < 20


def random_broad_options(index: int, rng: random.Random) -> SampleOptions:
    """기본 무작위 옵션에 새 상황 하나를 번호 순서대로 돌려 넣는다 (--broad 세트).

    그림·사진·표처럼 종이 전체에 걸리는 내용은 곧은 직사각형 종이에만 넣고, 그런 종이가 아니면 두 단 본문으로 바꾼다.
    """
    options = random_options(index, rng)
    feature = BROAD_FEATURES[index % len(BROAD_FEATURES)]
    full_page = feature in ("photo", "printed_frame", "header_bar", "picture_bleed", "copy_edges", "columns", "tight_margins")
    # CASE: 종이 전체에 걸리는 내용인데 곧은 직사각형 종이가 아님(찢어짐·사다리꼴) 또는 종이 끝 1mm 넘버링 → 옅은 색 종이로 바꾼다
    if full_page and (not plain_rectangle(options) or options.stamp_near_edge):
        feature = "pale_paper"
    # CASE: 그림은 넘버링 자리 위까지 그리므로, 넘버링이 위쪽이면 그림을 넣을 자리가 없다 → 옅은 색 종이로 바꾼다
    if feature == "picture_bleed" and options.stamp_position.startswith("top"):
        feature = "pale_paper"
    # CASE 1: 옅은 색 종이 (하늘색·분홍·연두·연노랑)
    if feature == "pale_paper":
        options.paper_color_name = rng.choice(PALE_PAPER_COLOR_NAMES)
        pick_background_for(options, rng, RANDOM_BACKGROUND_COLOR_NAMES)
    # CASE 2: 복사본 어두운 띠 (1~4개 변, 종이 끝 가까운 글자는 넣지 않는다)
    elif feature == "copy_edges":
        options.copy_edges = tuple(rng.sample(["top", "bottom", "left", "right"], rng.randint(1, 4)))
        options.edge_text = False
    # CASE 3: 좁은 여백 (3~8mm)
    elif feature == "tight_margins":
        options.tight_margins = True
        options.language = "korean" if rng.random() < 0.5 else "latin"
    # CASE 4: 두 단 본문 (절반은 한글)
    elif feature == "columns":
        options.content_style = "columns"
        options.language = "korean" if rng.random() < 0.5 else "latin"
    # CASE 5: 덮개를 연 스캔
    elif feature == "lid_open":
        options.lid_open = True
    # CASE 6: 150dpi 스캔
    elif feature == "dpi150":
        options.scan_dpi = 150
    # CASE 7: 종이 전체가 흑백 사진 (밝기 3가지, 30% 흰 테두리, 40% 넘버링 라벨)
    elif feature == "photo":
        options.content_style = "photo"
        options.paper_color_name = "white"
        options.photo_tone = rng.choice(["normal", "dark", "bright"])
        options.photo_border_mm = rng.uniform(3, 10) if rng.random() < 0.3 else 0.0
        options.stamp_label = rng.random() < 0.4
    # CASE 8: 인쇄된 테두리 선 (상장·증서)
    elif feature == "printed_frame":
        options.printed_frame = True
        options.edge_text = False
    # CASE 9: 위쪽 종이 끝까지 닿는 머리글 띠
    elif feature == "header_bar":
        options.header_bar = True
    # CASE 10: 흑백 풍경 그림이 1~2개 변의 종이 끝까지 닿음
    elif feature == "picture_bleed":
        options.content_style = "scenery"
        options.picture_bleed_sides = tuple(rng.sample(["top", "left", "right"], rng.choice([1, 2])))
    # CASE 11: 가로로 긴 문서
    elif feature == "landscape":
        width_mm, height_mm = options.paper_size_mm
        options.paper_size_mm = (max(width_mm, height_mm), min(width_mm, height_mm))
    # CASE 12: 어려운 상황 2개
    else:
        for hard_feature in rng.sample(HARD_FEATURES, 2):
            hard_feature(options, rng)
    # 네 장에 한 장은 어려운 상황을 하나 더 넣는다 (해상도·조명·흐림·압축·먼지·스캐너 띠 중에서)
    if rng.random() < 0.25:
        rng.choice([hard_scan_dpi, hard_lighting, hard_blur, hard_compression, hard_dust, hard_scanner_strip])(options, rng)
    return options


# 외부 이미지를 본뜬 세트의 장면 (번호 순서대로 돌린다). 괄호는 본뜬 외부 이미지(인터넷 공개 스캔) (2026-11-08)
REAL_LIKE_KINDS = (
    "blue_manuscript",     # 파란 펜 원고: 종이 끝 변색, 접힌 모서리, 압정 (원고지 사진). 아래 다섯 장면에는 분류 표시 포스트잇도 붙인다
    "hanji_calligraphy",   # 한지 교지: 균열 결, 흰 배접지 띠, 종이 밖 소장 라벨, 큰 붓글씨
    "red_ruled_letter",    # 붉은 괘선 편지: 테두리가 왼쪽 종이 끝 가까이, 종이 끝에서 잘린 붉은 글자, 흰 덮개
    "woodblock_page",      # 목판본: 갈색 종이, 겹테두리와 세로줄, 찢어진 모서리
    "torn_newspaper",      # 찢긴 신문 호외: 네 변이 크게 울퉁불퉁, 두 단 본문
    "dark_certificate",    # 어두운 바닥 위 크게 기울어진 상장, 저해상도
    "worn_ticket",         # 작고 닳은 표: 닳은 변, 접힌 자국, 왼쪽 끝 빨간 도장
    "photo_id_card",       # 사진 붙은 증명 카드: 사진 두 칸, 빨간 손글씨 번호, 찢어진 모서리, 저해상도
    "exam_sheet",          # 채점한 시험지: 흰 덮개 위 흰 종이 + 그림자, 빨간 동그라미, 접힌 자국
    "taped_certificate",   # 테이프 자국 증서: 바랜 테이프, 빨간 도장 두 개, 손글씨, 흰 덮개, 저해상도
)


def random_real_like_options(index: int, rng: random.Random) -> SampleOptions:
    """외부 이미지(인터넷 공개 스캔)에서 본 특징(종이 끝 변색·한지 균열·배접지·괘선·빨간 도장 등)을 장면별로 담은 옵션을 정한다 (--real-like).

    요구사항의 기본 조건은 그대로 둔다: 문서 둘레에 덮개(여백)가 있고, 넘버링 도장은 우측 하단에 찍힌다.
    """
    options = SampleOptions()
    kind = REAL_LIKE_KINDS[index % len(REAL_LIKE_KINDS)]
    options.real_like_kind = kind
    options.angle_deg = rng.uniform(-2.0, 2.0)
    options.jpeg_quality = rng.randint(82, 95)
    options.language = "korean"
    # CASE 1: 파란 펜 원고
    if kind == "blue_manuscript":
        options.paper_size_mm = (rng.uniform(180, 200), rng.uniform(250, 270))
        options.paper_color_name, options.background_color_name = "beige", "blue_gray"
        options.aged, options.edge_rim, options.text_tint, options.handwriting = True, True, "blue", True
        options.dog_ear, options.dog_ear_corner, options.thumbtack = True, "top_left", True
    # CASE 2: 한지 교지
    elif kind == "hanji_calligraphy":
        options.paper_size_mm = (rng.uniform(190, 220), rng.uniform(300, 340))
        options.paper_color_name, options.background_color_name = "hanji", "cool_gray"
        options.crackle, options.edge_rim = True, True
        options.lining_mm, options.side_label = rng.uniform(1.5, 3.0), True
        options.content_style, options.calligraphy_size_mm = "calligraphy", rng.uniform(16, 24)
        options.angle_deg = rng.uniform(-1.0, 1.0)
    # CASE 3: 붉은 괘선 편지
    elif kind == "red_ruled_letter":
        options.paper_size_mm = (rng.uniform(185, 200), rng.uniform(260, 280))
        options.paper_color_name, options.background_color_name = "white", "white"
        options.aged, options.edge_rim = True, True
        options.column_rules, options.content_style, options.calligraphy_size_mm = "red", "calligraphy", rng.uniform(8, 11)
        options.angle_deg = rng.uniform(-1.0, 1.0)
    # CASE 4: 목판본
    elif kind == "woodblock_page":
        options.paper_size_mm = (rng.uniform(160, 180), rng.uniform(280, 300))
        options.paper_color_name, options.background_color_name = "aged_brown", "white"
        options.aged, options.edge_rim, options.shape = True, True, "torn_small"
        options.column_rules, options.content_style, options.calligraphy_size_mm = "black", "calligraphy", rng.uniform(5, 7)
        options.angle_deg = rng.uniform(-1.0, 1.0)
    # CASE 5: 찢긴 신문 호외 (가로)
    elif kind == "torn_newspaper":
        options.paper_size_mm = (rng.uniform(280, 310), rng.uniform(200, 220))
        options.paper_color_name, options.background_color_name = "newsprint", "white"
        options.aged, options.edge_rim, options.content_style = True, True, "columns"
        options.rough_sides, options.rough_amplitude_mm = ("top", "right", "bottom", "left"), rng.uniform(2.5, 5.0)
    # CASE 6: 어두운 바닥 위 크게 기울어진 상장 (가로, 저해상도)
    elif kind == "dark_certificate":
        options.paper_size_mm = (rng.uniform(250, 280), rng.uniform(190, 210))
        options.paper_color_name, options.background_color_name = "white", "black"
        options.language, options.content_style, options.printed_frame = "latin", "sparse", True
        options.angle_deg = rng.choice([-1, 1]) * rng.uniform(5, 10)
        options.resolution_loss_dpi = rng.randint(85, 110)
    # CASE 7: 작고 닳은 표 (가로)
    elif kind == "worn_ticket":
        options.paper_size_mm = (rng.uniform(110, 130), rng.uniform(78, 90))
        options.paper_color_name, options.background_color_name = "beige", "mid_gray"
        options.aged, options.edge_rim, options.fold_line, options.content_style = True, True, True, "sparse"
        options.rough_sides, options.rough_amplitude_mm = tuple(rng.sample(["top", "right", "bottom", "left"], rng.randint(2, 3))), rng.uniform(0.6, 1.5)
        options.red_seals, options.stamp_scale = 1, "small"
    # CASE 8: 사진 붙은 증명 카드 (가로, 저해상도)
    elif kind == "photo_id_card":
        options.paper_size_mm = (rng.uniform(130, 150), rng.uniform(95, 105))
        options.paper_color_name, options.background_color_name = "aged_brown", "white"
        options.aged, options.edge_rim, options.shape = True, True, "torn_small"
        options.content_style, options.photo_cards, options.tight_margins, options.red_marks = "photo_card", 2, True, True
        options.stamp_scale, options.resolution_loss_dpi = "small", rng.randint(110, 140)
    # CASE 9: 채점한 시험지 (흰 덮개 위 흰 종이 → 그림자로 종이 끝이 보임)
    elif kind == "exam_sheet":
        options.paper_size_mm = (rng.uniform(180, 190), rng.uniform(250, 265))
        options.paper_color_name, options.background_color_name = "white", "white"
        options.aged, options.content_style, options.red_marks, options.fold_line = True, "form", True, True
        options.outline_shadow, options.shadow_side = True, rng.choice(["right", "bottom"])
        options.angle_deg = rng.uniform(-3.0, 3.0)
    # CASE 10: 테이프 자국 증서 (가로, 흰 덮개, 저해상도)
    else:
        options.paper_size_mm = (rng.uniform(160, 180), rng.uniform(100, 115))
        options.paper_color_name, options.background_color_name = "beige", "white"
        options.aged, options.edge_rim, options.old_tape, options.handwriting = True, True, True, True
        options.content_style, options.red_seals, options.stamp_scale = "sparse", 2, "small"
        options.resolution_loss_dpi = rng.randint(100, 130)
    options.stamp_ink = rng.choice(["black", "black", "red", "blue"])
    # CASE: 외부 이미지처럼 분류 표시를 쓴 작은 포스트잇을 종이 끝에 붙인 장면 (2026-11-08 외부 이미지 2차 묶음 11장 중 10장)
    if kind in ("blue_manuscript", "hanji_calligraphy", "red_ruled_letter", "torn_newspaper", "exam_sheet"):
        options.postit, options.postit_tab, options.postit_label = True, True, True
    options.low_contrast = color_distance_lab(PAPER_COLORS[options.paper_color_name], BACKGROUND_COLORS[options.background_color_name]) < 20
    return options


def save_sample(image_rgb: np.ndarray, truth: dict, path: Path, jpeg_quality: int) -> None:
    """합성 이미지를 JPG(정답의 해상도, 기본 300dpi)로, 정답을 같은 이름의 JSON으로 저장한다."""
    dpi = truth.get("dpi", DPI)
    metadata = truth.get("options", {}).get("dpi_metadata", "normal")
    save_options = {}
    # CASE 1: 파일에 해상도 정보를 적지 않음 (프로그램은 기본값 300dpi로 본다)
    if metadata == "missing":
        pass
    # CASE 2: 72dpi로 잘못 적힘 (프로그램은 믿지 않고 기본값 300dpi로 본다)
    elif metadata == "wrong72":
        save_options["dpi"] = (72, 72)
    # CASE 3: 실제 해상도
    else:
        save_options["dpi"] = (dpi, dpi)
    Image.fromarray(image_rgb).save(path, format="JPEG", quality=jpeg_quality, **save_options)
    path.with_suffix(".json").write_text(json.dumps(truth, ensure_ascii=False, indent=1), encoding="utf-8")


COVER_GRADIENT_STYLES = ("linear", "two_color", "radial", "toward_paper")


def add_cover_gradient(index: int, options: SampleOptions, rng: random.Random) -> None:
    """덮개 색이 크게 바뀌는 그라데이션을 넣는다 (--cover-gradient). 네 가지를 번호 순서대로 돌린다.

    덮개를 연 스캔(lid_open)은 덮개가 검게 바뀌므로 끈다.
    """
    options.cover_gradient_style = COVER_GRADIENT_STYLES[index % len(COVER_GRADIENT_STYLES)]
    options.lid_open = False


def add_rough_edges(options: SampleOptions, rng: random.Random) -> None:
    """두 변 이상을 심하게 울퉁불퉁하게 한다 (--rough-edges, 깊이 1.5~5mm + 잔 들쭉날쭉 0.2~1.5mm).

    종이를 직사각형으로 바꾸고, 곧은 변을 가정해 그리는 특징(그림자·접힌 모서리·휜 변·사다리꼴·찢어짐)과
    종이 끝 1~3mm 글자·넘버링은 끈다. 이미지 끝에 걸린 변은 고르지 않는다.
    """
    options.shape = "rect"
    options.wing_text = False
    options.dog_ear = False
    options.wavy_edges = False
    options.shadow_side = None
    options.shadow_side2 = None
    options.shadow_on_paper = False
    options.shadow_inside_mm = 0.0
    options.outline_shadow = False
    options.edge_text = False
    options.stamp_near_edge = False
    candidates = [side for side in ("top", "right", "bottom", "left") if side not in options.cut_sides]
    count = rng.randint(2, len(candidates))
    options.rough_sides = tuple(rng.sample(candidates, count))
    options.rough_amplitude_mm = rng.uniform(1.5, 5.0)


def main() -> None:
    """명령줄 인자를 받아 합성 이미지 세트를 만든다."""
    parser = argparse.ArgumentParser(description="합성 스캔 이미지 생성기")
    parser.add_argument("--out", required=True, help="출력 폴더")
    parser.add_argument("--count", type=int, default=100, help="만들 이미지 수")
    parser.add_argument("--seed", type=int, default=1, help="난수 시드 (같은 시드면 같은 이미지)")
    parser.add_argument("--start", type=int, default=0, help="시작 번호 (여러 번 나눠 만들 때)")
    parser.add_argument("--mino", action="store_true", help="모두 미농지 문서로 만든다")
    parser.add_argument("--hard", action="store_true", help="어려운 상황을 한 장에 2~4개씩 겹쳐 넣는다")
    parser.add_argument("--envelope", action="store_true", help="서류봉투·돈봉투를 만든다 (--hard·--mino와 함께 쓰지 않음)")
    parser.add_argument("--white-shadow", action="store_true", help="흰 덮개 위 흰 종이 + 한 변 그림자 (다른 세트 옵션과 함께 쓰지 않음)")
    parser.add_argument("--varied", action="store_true", help="한글·표·그림·그래프·서식·접히거나 찢어진 모서리를 섞는다 (다른 세트 옵션과 함께 쓰지 않음)")
    parser.add_argument("--broad", action="store_true", help="옅은 색 종이·복사본 띠·좁은 여백·두 단·덮개 연 스캔·150dpi·사진 등 넓은 상황을 섞는다 (다른 세트 옵션과 함께 쓰지 않음)")
    parser.add_argument("--cover-gradient", action="store_true", help="덮개 색이 크게 바뀌는 그라데이션을 넣는다 (다른 세트 옵션에 더함)")
    parser.add_argument("--rough-edges", action="store_true", help="두 변 이상을 심하게 울퉁불퉁하게 한다 (다른 세트 옵션에 더함)")
    parser.add_argument("--real-like", action="store_true",
                        help="외부 이미지(인터넷 공개 스캔)에서 본 특징(종이 끝 변색·한지 균열·배접지·괘선·빨간 도장 등) 10가지 장면을 돌린다 (다른 세트 옵션과 함께 쓰지 않음)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.start, args.start + args.count):
        sample_seed = args.seed * 100000 + index
        rng = random.Random(sample_seed)
        # CASE 1: 봉투 세트
        if args.envelope:
            options = random_envelope_options(index, rng)
        # CASE 1-1: 흰 종이 + 흰 덮개 세트
        elif args.white_shadow:
            options = random_white_shadow_options(index, rng)
        # CASE 1-2: 새 상황을 섞은 세트
        elif args.varied:
            options = random_varied_options(index, rng)
        # CASE 1-3: 넓은 상황을 섞은 세트
        elif args.broad:
            options = random_broad_options(index, rng)
        # CASE 1-4: 실제 스캔 같은 세트
        elif args.real_like:
            options = random_real_like_options(index, rng)
        # CASE 2: 어려운 상황 세트
        elif args.hard:
            options = random_hard_options(index, rng)
        # CASE 3: 보통 세트
        else:
            options = random_options(index, rng)
        # CASE: 미농지 세트를 만드는 경우
        if args.mino:
            options = make_mino(options, rng)
        # CASE: 덮개 색 그라데이션을 더함
        if args.cover_gradient:
            add_cover_gradient(index, options, rng)
        # CASE: 울퉁불퉁한 변을 더함
        if args.rough_edges:
            add_rough_edges(options, rng)
        image, truth = generate_sample(options, sample_seed)
        save_sample(image, truth, out_dir / f"sample_{index:03d}.jpg", options.jpeg_quality)
        print(f"sample_{index:03d}.jpg", flush=True)


if __name__ == "__main__":
    main()
