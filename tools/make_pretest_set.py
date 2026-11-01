"""사전 테스트용 합성 이미지 만들기 (상황별 1장씩, 89장).

실제 파일로 돌려 보기 전에 다른 Windows PC에서 프로그램을 시험해 볼 수 있도록
서로 다른 상황을 한 장씩 만든다. 미농지(얇고 반투명한 종이) 상황을 중심으로 넣었고,
2026-10-31에 어려운 상황(해상도·조명·먼지·접힌 모서리 등), 봉투, 흰 종이 + 흰 덮개 상황을 더했다.
2026-11-01에 접힌 모서리 변형 8가지와 내용이 다양한 문서(표만·흑백 풍경 그림·그래프·거의 빈 문서·한글) 12가지,
찢어진 모서리 3가지, 그림이 종이 끝까지 닿아 종이 끝 안쪽 색이 변마다 다른 문서 3가지를 더했다.

만들어지는 것:
    출력폴더/01_mino_similar_margin.jpg ...   ← 이 폴더를 프로그램에서 고르면 된다
    출력폴더/정답표.csv                       ← 장마다 상황, 넘버링 정답, 예상 결과 (엑셀에서 열림)
    출력폴더/읽어주세요.txt                    ← 사용 방법
    출력폴더/truth_json/*.json                ← 자동 채점용 정답 (tools.evaluate에서 사용)

사용법:
    python -m tools.make_pretest_set --out 사전테스트
"""

from __future__ import annotations

import argparse
import csv
import shutil
from dataclasses import dataclass
from pathlib import Path

from tools.make_synthetic import SampleOptions, generate_sample, save_sample

A4 = (210.0, 297.0)
B5 = (182.0, 257.0)

STATUS_DONE = "완료"
STATUS_REVIEW = "검수필요"


@dataclass
class PretestCase:
    """사전 테스트 한 장의 설정."""

    file_stem: str  # 파일 이름 (확장자 제외, 압축을 풀 때 깨지지 않도록 영문)
    title: str  # 상황 이름
    check_point: str  # 결과에서 확인할 점
    options: SampleOptions
    seed: int
    expected_status: str = STATUS_DONE
    expected_reason: str = ""
    # 종이·여백 색 차이(ΔE)를 이 범위로 맞춰야 하는 상황 (None이면 시드를 그대로 쓴다).
    # 흰 종이 + 흰 덮개는 글꼴(운영체제)에 따라 난수 흐름이 달라져 덮개 색이 바뀌므로, 범위에 들 때까지 시드를 넘긴다
    delta_e_range: tuple | None = None


def mino(**changes) -> SampleOptions:
    """미농지 문서의 기본 설정(반투명, 섬유 결, 미농지와 비슷한 여백)에 바꿀 값을 덮어쓴 설정을 만든다."""
    options = SampleOptions(
        paper_color_name="mino",
        background_color_name="mino_similar",
        paper_opacity=0.88,
        fibers=True,
        low_contrast=True,
        jpeg_quality=90,
    )
    for key, value in changes.items():
        setattr(options, key, value)
    return options


def plain(**changes) -> SampleOptions:
    """일반 종이 설정에 바꿀 값을 덮어쓴 설정을 만든다."""
    options = SampleOptions(jpeg_quality=90)
    for key, value in changes.items():
        setattr(options, key, value)
    return options


def white_on_white(**changes) -> SampleOptions:
    """흰 덮개와 거의 같은 흰 종이(그림자 없는 변은 눈으로 거의 안 보임) 설정에 바꿀 값을 덮어쓴 설정을 만든다."""
    options = SampleOptions(
        paper_color_name="white_plain",
        background_color_name="white_same",
        cover_gradient=0.25,
        low_contrast=True,
        jpeg_quality=90,
    )
    for key, value in changes.items():
        setattr(options, key, value)
    return options


# 흰 종이 + 흰 덮개 상황의 색 차이 범위 (실제 스캔에서 추정한 ΔE 1.1 전후)
WHITE_ON_WHITE_DELTA_E = (0.8, 2.0)


PRETEST_CASES = [
    # ── 미농지 ──────────────────────────────────────────────
    PretestCase(
        "01_mino_similar_margin", "미농지 + 여백 색이 미농지와 비슷함",
        "종이 끝에 딱 맞게 잘렸는지, 종이 끝 가까운 글자가 잘리지 않았는지",
        mino(angle_deg=1.5, edge_text=True), 1001,
    ),
    PretestCase(
        "02_mino_very_similar_margin", "미농지 + 여백 색이 미농지와 아주 비슷함 (B5)",
        "색 차이가 아주 작아도 종이 외곽을 찾는지",
        mino(paper_size_mm=B5, background_color_name="mino_very_similar", paper_opacity=0.9, angle_deg=-3.0), 1002,
    ),
    PretestCase(
        "03_mino_torn_corner", "미농지 모서리가 살짝 찢어짐 (보풀 있음)",
        "찢어진 모서리 때문에 기울기나 자르기가 틀어지지 않았는지. 찢어진 자리는 여백으로 남기고 완료 (문서 모양 때문에 남는 여백)",
        mino(shape="torn_small", angle_deg=2.5), 1003,
    ),
    PretestCase(
        "04_mino_edge_nick", "미농지 변 가운데가 살짝 찢겨 파임 (보풀 있음)",
        "파인 홈 때문에 변이 안쪽으로 잘리지 않았는지",
        mino(shape="nick", angle_deg=-1.2, edge_text=True), 1004,
    ),
    PretestCase(
        "05_mino_tilt_25", "미농지가 25° 기울어짐 (B5)",
        "기울기가 바로잡혔는지 (오차 1° 이내)",
        mino(paper_size_mm=B5, background_color_name="light_gray", angle_deg=25.0), 1005,
    ),
    PretestCase(
        "06_mino_show_through_white_cover", "미농지 뒷면 글자가 비침 + 흰 덮개",
        "비친 뒷면 글자 때문에 넘버링을 잘못 읽거나 검수로 가지 않는지",
        mino(background_color_name="white", show_through=True, angle_deg=-0.8), 1006,
    ),
    PretestCase(
        "07_mino_dark_cover", "미농지 + 어두운 덮개 (덮개 색이 비쳐 종이가 회색빛)",
        "종이가 칙칙하게 보여도 외곽과 넘버링을 찾는지",
        mino(background_color_name="dark_gray", paper_opacity=0.86, angle_deg=4.0), 1007,
    ),
    PretestCase(
        "08_mino_shadow", "미농지 + 한쪽 경계선(그림자)",
        "경계선(그림자)이 결과에서 빠졌는지",
        mino(shadow_side="left", angle_deg=1.0), 1008,
    ),
    PretestCase(
        "09_mino_faint_stamp", "미농지 + 연하게 찍힌 넘버링",
        "연한 넘버링을 정확히 읽는지",
        mino(paper_size_mm=B5, stamp_faint=True, angle_deg=-2.0), 1009,
    ),
    # ── 일반 종이 ────────────────────────────────────────────
    PretestCase(
        "10_white_basic", "흰 종이 기본 (A4)",
        "가장 기본 상황: 기울기, 자르기, 넘버링",
        plain(paper_color_name="white", background_color_name="mid_gray", angle_deg=0.4), 1010,
    ),
    PretestCase(
        "11_orange_tilt_30", "주황 종이가 30° 기울어짐 + 검정 덮개",
        "최대 기울기(30°)도 바로잡는지",
        plain(paper_color_name="orange", background_color_name="black", angle_deg=-30.0), 1011,
    ),
    PretestCase(
        "12_brown_trapezoid_wing", "갈색 사다리꼴 종이, 비스듬한 날개 부분에 글자 있음",
        "날개 부분의 글자가 잘리지 않았는지 (글자가 있으면 여백을 남김)",
        plain(paper_color_name="brown", background_color_name="light_gray", shape="trapezoid_tb", wing_text=True, angle_deg=3.0), 1012,
    ),
    PretestCase(
        "13_beige_torn_corner", "베이지 종이 모서리가 크게 찢어짐 (B5)",
        "찢어진 모서리 때문에 기울기가 틀어지지 않았는지. 찢어진 자리는 여백으로 남기고 완료 (문서 모양 때문에 남는 여백)",
        plain(paper_size_mm=B5, paper_color_name="beige", background_color_name="dark_gray", shape="torn", angle_deg=-6.0), 1013,
    ),
    PretestCase(
        "14_gray_shadow_on_paper", "회색 종이, 그림자가 종이 안쪽까지 걸치고 그 아래 글자 있음",
        "그림자 아래 글자가 잘리지 않았는지 (이때는 그림자를 남김)",
        plain(paper_color_name="gray", background_color_name="white", shadow_side="top", shadow_on_paper=True,
              shadow_inside_mm=2.6, angle_deg=2.0), 1014,
    ),
    PretestCase(
        "15_cut_sides", "문서가 이미지 아래·왼쪽 끝에 걸림 (여백 없는 변)",
        "여백이 없는 변 쪽도 정상 처리되는지",
        plain(paper_color_name="white", background_color_name="blue_gray", cut_sides=["bottom", "left"], angle_deg=-1.5), 1015,
    ),
    PretestCase(
        "16_postit", "포스트잇이 종이 밖으로 튀어나옴 (B5)",
        "포스트잇의 튀어나온 부분이 결과에서 빠졌는지",
        plain(paper_size_mm=B5, paper_color_name="white", background_color_name="mid_gray", postit=True, angle_deg=7.0), 1016,
    ),
    PretestCase(
        "17_dark_corner_stamp", "우측 하단 검정 영역 위에 넘버링",
        "검수필요로 분류되는지 (검정 영역 위 넘버링은 안전을 위해 검수로 보냄)",
        plain(paper_color_name="beige", background_color_name="mid_gray", dark_corner=True, angle_deg=1.0), 1017,
        STATUS_REVIEW, "넘버링 주변이 종이 색이 아님",
    ),
    PretestCase(
        "18_two_pages_overlap", "2장이 겹쳐 스캔됨",
        "검수필요로 분류되는지",
        plain(paper_color_name="white", background_color_name="dark_gray", overlap=True, angle_deg=2.0), 1018,
        STATUS_REVIEW, "겹친 문서 의심",
    ),
    PretestCase(
        "19_stamp_near_edge", "넘버링이 종이 끝에서 1mm보다 가까움",
        "넘버링 바깥으로 1mm 여백이 남았는지 (종이 밖까지 조금 넓게 자름)",
        plain(paper_color_name="beige", background_color_name="mid_gray", stamp_near_edge=True, angle_deg=-0.6), 1019,
    ),
    PretestCase(
        "20_stamp_top_left_low_contrast", "넘버링이 좌측 상단 + 종이와 여백 색이 비슷한 회색",
        "넘버링은 우측 하단만 찾으므로 '넘버링 미인식'으로 검수필요에 가는지, 색 차이가 작은 외곽을 찾는지",
        plain(paper_color_name="gray", background_color_name="light_gray", low_contrast=True, stamp_position="top_left",
              angle_deg=-3.5), 1020,
        STATUS_REVIEW, "넘버링 미인식",
    ),
    # ── 추가 상황 (2026-10-25) ───────────────────────────────
    PretestCase(
        "21_mino_table_only", "미농지 + 글 없이 표만 있는 문서",
        "표의 가는 선이 잘리지 않았는지, 표 선을 종이 끝·그림자로 착각하지 않는지",
        mino(content_style="table", angle_deg=1.8), 1021,
    ),
    PretestCase(
        "22_mino_faded", "누렇게 빛바랜 미농지 (가장자리 변색·갈색 반점) + 흰 덮개",
        "변색된 가장자리를 여백으로 보고 잘라 내지 않는지",
        mino(paper_color_name="mino_faded", aged=True, background_color_name="white", angle_deg=-2.2), 1022,
    ),
    PretestCase(
        "23_wide_landscape", "가로로 긴 문서 (297×120mm)",
        "가로로 긴 문서도 기울기·자르기·우측 하단 넘버링을 찾는지",
        plain(paper_size_mm=(297.0, 120.0), paper_color_name="beige", background_color_name="dark_gray", angle_deg=2.5), 1023,
    ),
    PretestCase(
        "24_margin_left_right_only", "스캔 여백이 왼쪽·오른쪽에만 있음 (위·아래는 이미지 끝에 걸림)",
        "위·아래 변이 안 보여도 좌·우 변으로 기울기를 정하고 자르는지",
        plain(cut_sides=["top", "bottom"], paper_color_name="white", background_color_name="mid_gray", angle_deg=-1.0), 1024,
    ),
    PretestCase(
        "25_pencil_edge_shadow", "연필 글씨 + 종이 끝 그림자 (그림자가 종이 위까지 걸치고 그 아래 연필 글씨)",
        "옅은 연필 글씨가 잘리지 않았는지, 글씨가 없는 쪽 그림자는 빠졌는지",
        plain(ink="pencil", shadow_side="right", shadow_on_paper=True, shadow_inside_mm=2.4, edge_text=True,
              paper_color_name="white", background_color_name="light_gray", angle_deg=1.5), 1025,
    ),
    PretestCase(
        "26_content_bleed", "원본 자체가 글자·표가 종이 끝에서 잘린 문서 (내용에 여백 없음)",
        "종이 끝까지 있는 글자·표 선이 더 잘리지 않고 종이 끝에 맞춰 잘렸는지",
        plain(content_bleed=True, paper_color_name="white", background_color_name="dark_gray", angle_deg=-1.8), 1026,
    ),
    PretestCase(
        "27_white_on_white_outline", "흰 종이 + 흰 덮개, 네 변에 얇은 경계선",
        "색 차이가 거의 없어도 경계선으로 종이 외곽을 찾는지",
        plain(paper_color_name="white", background_color_name="white", outline_shadow=True, angle_deg=1.2), 1027,
    ),
    PretestCase(
        "28_margin_right_bottom_only", "스캔 여백이 오른쪽·아래에만 있음 (위·왼쪽은 이미지 끝에 걸림)",
        "두 변만 보여도 기울기를 정하고 자르는지",
        plain(cut_sides=["top", "left"], paper_color_name="white", background_color_name="blue_gray", angle_deg=0.8), 1028,
    ),
    PretestCase(
        "29_fold_line", "가운데가 접혔던 자국이 있는 문서",
        "접힌 선을 종이 끝이나 그림자로 착각하지 않는지",
        plain(fold_line=True, paper_color_name="beige", background_color_name="mid_gray", angle_deg=-0.7), 1029,
    ),
    PretestCase(
        "30_punch_holes", "왼쪽에 펀치 구멍 2개 (구멍으로 덮개가 보임)",
        "구멍 때문에 왼쪽 변이 안쪽으로 잘리지 않는지",
        plain(punch_holes=True, paper_color_name="white", background_color_name="dark_gray", angle_deg=2.0), 1030,
    ),
    PretestCase(
        "31_coffee_stain", "커피 얼룩이 있는 문서",
        "얼룩을 종이 밖이나 다른 종이로 착각하지 않는지",
        plain(stain=True, paper_color_name="white", background_color_name="mid_gray", angle_deg=-1.2), 1031,
    ),
    PretestCase(
        "32_staple", "왼쪽 위에 스테이플러 심",
        "스테이플러 심 때문에 기울기·자르기가 틀어지지 않는지",
        plain(staple=True, paper_color_name="white", background_color_name="light_gray", angle_deg=0.9), 1032,
    ),
    PretestCase(
        "33_receipt_small", "작은 문서 (영수증 크기 80×160mm), 넘버링이 오른쪽 끝에서 18mm",
        "작은 문서도 외곽과 넘버링을 찾는지. 작은 문서는 모서리 구역(오른쪽 25% = 20mm)도 작아져 "
        "모서리에서 조금 떨어진 도장은 '모서리 구역 밖'으로 검수필요 (현재 기준)",
        plain(paper_size_mm=(80.0, 160.0), paper_color_name="white", background_color_name="dark_gray", angle_deg=3.0), 1033,
        STATUS_REVIEW, "넘버링이 모서리 구역 밖",
    ),
    PretestCase(
        "34_red_stamp", "빨간 인주로 찍힌 넘버링",
        "빨간 넘버링도 정확히 읽는지",
        plain(stamp_ink="red", paper_color_name="white", background_color_name="mid_gray", angle_deg=-0.5), 1034,
    ),
    PretestCase(
        "35_mino_pencil", "미농지 + 연필 글씨",
        "미농지 위 옅은 연필 글씨가 종이 끝에서 잘리지 않았는지",
        mino(ink="pencil", edge_text=True, angle_deg=-1.5), 1035,
    ),
    # ── 어려운 상황 (2026-10-28 --hard 세트의 상황을 하나씩) ───────────
    PretestCase(
        "36_scan_200dpi", "스캔 해상도 200dpi (300dpi가 아님)",
        "해상도가 달라도 넘버링 1mm 여백과 자르기가 mm 기준으로 맞는지",
        plain(scan_dpi=200, paper_color_name="white", background_color_name="mid_gray", angle_deg=1.2), 1036,
    ),
    PretestCase(
        "37_dpi_missing", "파일에 해상도 정보가 없음 (실제는 300dpi)",
        "해상도 정보가 없으면 300dpi로 보고 정상 처리하는지",
        plain(dpi_metadata="missing", paper_color_name="beige", background_color_name="dark_gray", angle_deg=-0.9), 1037,
    ),
    PretestCase(
        "38_dpi_wrong72", "파일에 해상도가 72dpi로 잘못 적힘 (실제는 300dpi)",
        "스캐너 해상도로 볼 수 없는 값(72dpi)이면 300dpi로 보고 정상 처리하는지",
        plain(dpi_metadata="wrong72", paper_color_name="white", background_color_name="blue_gray", angle_deg=2.2), 1038,
    ),
    PretestCase(
        "39_uneven_lighting", "고르지 않은 조명 + 스캐너 색 틀어짐",
        "한쪽이 어둡고 색이 틀어져도 종이 외곽을 찾고 기울기를 바로잡는지",
        plain(lighting=0.25, color_cast=True, paper_color_name="beige", background_color_name="light_gray", angle_deg=-2.4), 1039,
    ),
    PretestCase(
        "40_blur_heavy_jpeg", "초점이 맞지 않은 흐린 스캔 + JPG 압축이 심함",
        "흐리고 뭉개진 넘버링을 정확히 읽는지 (읽기 어려우면 검수필요로 가는 것도 정상)",
        plain(extra_blur=1.8, jpeg_quality=55, paper_color_name="white", background_color_name="mid_gray", angle_deg=0.7), 1040,
    ),
    PretestCase(
        "41_lid_dust_hair", "덮개 먼지·머리카락 (종이 끝에 걸치기도 함)",
        "먼지·머리카락을 문서 내용으로 보고 여백을 남기지 않는지",
        plain(lid_dust=True, paper_color_name="white", background_color_name="dark_gray", angle_deg=1.6), 1041,
    ),
    PretestCase(
        "42_scanner_strip", "이미지 오른쪽 끝의 검은 띠 (스캐너 유리 바깥)",
        "검은 띠를 다른 종이나 문서 내용으로 착각하지 않는지",
        plain(scanner_strip="right", paper_color_name="white", background_color_name="light_gray", angle_deg=-1.3), 1042,
    ),
    PretestCase(
        "43_dog_ear", "모서리 하나가 앞으로 접힘",
        "접힌 모서리 때문에 기울기가 틀어지지 않았는지. 접혀 없어진 모서리 자리는 여백으로 남기고 완료",
        plain(dog_ear=True, paper_color_name="white", background_color_name="mid_gray", angle_deg=2.8), 1043,
    ),
    PretestCase(
        "44_wavy_edges", "종이가 평평하지 않아 변이 살짝 휘어 보임",
        "휜 변 때문에 종이를 많이 잘라 내거나 여백을 남기지 않았는지",
        plain(wavy_edges=True, paper_color_name="beige", background_color_name="dark_gray", angle_deg=-1.7), 1044,
    ),
    PretestCase(
        "45_two_shadows", "이웃한 두 변(위·왼쪽)에 그림자",
        "두 변의 그림자가 모두 결과에서 빠졌는지",
        plain(shadow_side="top", shadow_side2="left", paper_color_name="white", background_color_name="light_gray", angle_deg=1.1), 1045,
    ),
    PretestCase(
        "46_ruled_lines", "공책처럼 종이 끝 가까이까지 이어지는 가는 가로줄",
        "줄을 종이 끝이나 그림자로 착각하지 않고, 줄 끝이 잘리지 않았는지",
        plain(ruled_lines=True, paper_color_name="white", background_color_name="mid_gray", angle_deg=-0.8), 1046,
    ),
    PretestCase(
        "47_handwriting", "손글씨 서명·메모 (일부는 종이 끝 가까이)",
        "손글씨가 잘리지 않았는지",
        plain(handwriting=True, paper_color_name="white", background_color_name="dark_gray", angle_deg=2.0), 1047,
    ),
    PretestCase(
        "48_photo_block", "사진·그림 같은 어두운 사각형",
        "어두운 사각형을 덮개나 다른 종이로 착각하지 않는지",
        plain(photo_block=True, paper_color_name="white", background_color_name="mid_gray", angle_deg=-1.4), 1048,
    ),
    PretestCase(
        "49_distractor_number", "우측 하단 근처에 넘버링처럼 생긴 본문 숫자가 외따로 있음",
        "본문 숫자가 아니라 진짜 넘버링을 읽는지",
        plain(distractor_number=True, paper_color_name="beige", background_color_name="mid_gray", angle_deg=0.6), 1049,
    ),
    PretestCase(
        "50_stamp_small_tilted", "작은 넘버링(2.4~3.2mm) + 도장이 5° 더 기울어 찍힘",
        "작고 기울어진 넘버링도 정확히 읽는지",
        plain(stamp_scale="small", stamp_extra_tilt=5.0, paper_color_name="white", background_color_name="dark_gray", angle_deg=-2.1), 1050,
    ),
    PretestCase(
        "51_stamp_large_smudge", "큰 넘버링(5~6.5mm) + 도장이 번지거나 살짝 두 번 찍힘",
        "번진 넘버링을 정확히 읽는지. 넘버링이 종이 끝에서 1mm 넘게 떨어져 있으면 종이 기준으로 자름 (번진 옅은 자국 때문에 종이를 자르지 않음)",
        plain(stamp_scale="large", stamp_extra_tilt=-3.0, stamp_smudge=True, paper_color_name="white", background_color_name="mid_gray",
              angle_deg=1.3), 1051,
    ),
    PretestCase(
        "52_tape", "투명 테이프가 종이 끝을 넘어 붙어 있음",
        "종이 밖으로 나온 테이프가 결과에서 빠졌는지",
        plain(tape=True, paper_color_name="white", background_color_name="dark_gray", angle_deg=-1.0), 1052,
    ),
    PretestCase(
        "53_a5_size", "A5 크기 문서 (148×210mm)",
        "작은 크기 문서도 외곽과 우측 하단 넘버링을 찾는지",
        plain(paper_size_mm=(148.0, 210.0), paper_color_name="orange", background_color_name="light_gray", angle_deg=3.4), 1053,
    ),
    PretestCase(
        "54_mino_lighting_dust", "미농지 + 고르지 않은 조명 + 덮개 먼지·머리카락",
        "어두운 쪽에서도 미농지 외곽을 찾는지, 먼지를 내용으로 보지 않는지",
        mino(lighting=0.2, lid_dust=True, angle_deg=-1.1), 1054,
    ),
    PretestCase(
        "55_mino_blur_jpeg", "미농지 + 흐린 스캔 + JPG 압축이 심함",
        "흐려도 미농지 외곽과 넘버링을 찾는지 (읽기 어려우면 검수필요로 가는 것도 정상)",
        mino(extra_blur=1.5, jpeg_quality=60, angle_deg=1.9), 1055,
    ),
    # ── 봉투 (2026-10-29) ──────────────────────────────────────
    PretestCase(
        "56_document_envelope", "서류봉투 (황색 크라프트지, 보내는 곳·받는 곳 인쇄)",
        "봉투 외곽에 맞게 잘렸는지, 인쇄된 글자와 넘버링을 찾는지",
        plain(envelope="document", paper_size_mm=(240.0, 330.0), paper_color_name="kraft", background_color_name="white",
              angle_deg=2.0), 1056,
    ),
    PretestCase(
        "57_money_envelope", "돈봉투 (흰 봉투, 가운데 큰 세로 글씨)",
        "작고 긴 봉투도 외곽과 넘버링을 찾는지",
        plain(envelope="money", paper_size_mm=(95.0, 178.0), paper_color_name="white", background_color_name="dark_gray",
              angle_deg=-1.5), 1057,
    ),
    PretestCase(
        "58_document_envelope_flap_open", "서류봉투 뒷면 덮개가 펼쳐진 채 스캔됨",
        "펼친 덮개를 겹친 문서로 보지 않는지. 덮개 끝이 비스듬해 남는 여백은 남기고 완료 (문서 모양 때문에 남는 여백)",
        plain(envelope="document", envelope_flap_open=True, paper_size_mm=(229.0, 324.0), paper_color_name="kraft",
              background_color_name="light_gray", angle_deg=1.0), 1058,
    ),
    PretestCase(
        "59_money_envelope_flap_open", "돈봉투 뒷면 덮개가 펼쳐진 채 스캔됨 (덮개 끝이 뾰족함)",
        "펼친 덮개가 잘리지 않았는지. 뾰족한 덮개 양옆 여백은 남기고 완료 (문서 모양 때문에 남는 여백)",
        plain(envelope="money", envelope_flap_open=True, paper_size_mm=(100.0, 190.0), paper_color_name="white",
              background_color_name="mid_gray", angle_deg=-2.0), 1059,
    ),
    # ── 흰 종이 + 흰 덮개 (2026-10-31): 그림자 없는 세 변은 눈으로 거의 안 보임 ──
    PretestCase(
        "60_white_on_white_shadow_left", "흰 종이 + 흰 덮개 (색 차이 ΔE 0.8~2), 왼쪽 변에만 그림자 (A4)",
        "한 변 그림자(경계선)를 기준으로 종이를 찾아 A4 크기(210×297mm)로 잘렸는지",
        white_on_white(shadow_side="left", angle_deg=2.5), 1060,
        delta_e_range=WHITE_ON_WHITE_DELTA_E,
    ),
    PretestCase(
        "61_white_on_white_shadow_bottom_odd_size", "흰 종이 + 흰 덮개, 아래 변에만 그림자, 비표준 크기 (196×268mm)",
        "크기가 A4가 아니어도 그림자를 기준으로 종이 크기(196×268mm)에 맞게 잘렸는지",
        white_on_white(shadow_side="bottom", paper_size_mm=(196.0, 268.0), angle_deg=-4.0), 1061,
        delta_e_range=WHITE_ON_WHITE_DELTA_E,
    ),
    PretestCase(
        "62_white_on_white_shadow_right_edge_text", "흰 종이 + 흰 덮개, 오른쪽 변에만 그림자, 종이 끝 가까이 글자 (A4, 12° 기울어짐)",
        "크게 기울어도 그림자를 기준으로 바로잡는지, 종이 끝 가까운 글자가 잘리지 않았는지",
        white_on_white(shadow_side="right", edge_text=True, angle_deg=12.0), 1062,
        delta_e_range=WHITE_ON_WHITE_DELTA_E,
    ),
    PretestCase(
        "63_white_on_white_no_shadow", "흰 종이 + 흰 덮개, 그림자 없음",
        "외곽을 알 수 없어 검수필요로 가는지 (덮개를 넓게 남긴 채 완료로 가면 안 됨)",
        white_on_white(angle_deg=1.5), 1063,
        STATUS_REVIEW, "문서 외곽을 찾지 못함 (문서 모양 인식 불확실, 문서 영역이 너무 작음 등)",
        delta_e_range=WHITE_ON_WHITE_DELTA_E,
    ),
    # 2026-11-01 추가: 접힌 모서리 변형 (접혀 없어진 귀퉁이 여백은 남기고, 빈 종이를 잘라 내지 않은 채 완료가 정답)
    PretestCase(
        "64_dog_ear_top_right_small", "오른쪽 위 모서리가 작게(약 8mm) 접힘 + 어두운 덮개",
        "작게 접힌 모서리 때문에 종이를 잘라 내지 않았는지 (접힌 귀퉁이 여백은 남기고 완료)",
        plain(dog_ear=True, dog_ear_corner="top_right", dog_ear_size_mm=8, paper_color_name="white", background_color_name="dark_gray", angle_deg=-1.2), 1064,
    ),
    PretestCase(
        "65_dog_ear_bottom_left_large", "왼쪽 아래 모서리가 크게(약 25mm) 접힘",
        "크게 접힌 모서리 때문에 기울기가 틀어지거나 아래쪽 종이를 잘라 내지 않았는지",
        plain(dog_ear=True, dog_ear_corner="bottom_left", dog_ear_size_mm=25, paper_color_name="beige", background_color_name="mid_gray", angle_deg=1.6), 1065,
    ),
    PretestCase(
        "66_dog_ear_top_left_rule_line", "왼쪽 위 모서리가 접힘 + 맨 위 가로줄이 접힌 부분 바로 옆까지 옴",
        "위쪽 빈 종이를 잘라 내지 않고 종이 위 끝까지 남겼는지 (Windows 43번에서 본 상황)",
        plain(dog_ear=True, dog_ear_corner="top_left", dog_ear_size_mm=20, top_rule_line=True, paper_color_name="white", background_color_name="mid_gray", angle_deg=2.8), 1066,
    ),
    PretestCase(
        "67_dog_ear_black_cover", "오른쪽 위 모서리가 접힘 + 검정 덮개",
        "접힌 뒷면 삼각형 둘레의 그림자를 종이 끝이나 글자로 착각하지 않는지",
        plain(dog_ear=True, dog_ear_corner="top_right", dog_ear_size_mm=18, paper_color_name="white", background_color_name="black", angle_deg=-2.2), 1067,
    ),
    PretestCase(
        "68_dog_ear_light_cover", "왼쪽 위 모서리가 접힘 + 밝은 회색 덮개 (접힌 테두리가 잘 안 보임)",
        "접힌 곳을 찢어진 곳이나 다른 종이로 착각하지 않는지",
        plain(dog_ear=True, dog_ear_corner="top_left", dog_ear_size_mm=15, paper_color_name="white", background_color_name="light_gray", angle_deg=0.9), 1068,
    ),
    PretestCase(
        "69_dog_ear_tilt_5", "왼쪽 아래 모서리가 접힘 + 5.5° 기울어짐 (회색 종이)",
        "기울어진 상태에서도 접힌 변이 아니라 곧은 변으로 기울기를 바로잡는지",
        plain(dog_ear=True, dog_ear_corner="bottom_left", dog_ear_size_mm=20, paper_color_name="gray", background_color_name="dark_gray", angle_deg=5.5), 1069,
    ),
    PretestCase(
        "70_dog_ear_table_only", "오른쪽 위 모서리가 접힘 + 표만 있는 문서",
        "표 선과 접힌 곳이 겹쳐 보여도 표가 잘리지 않았는지",
        plain(dog_ear=True, dog_ear_corner="top_right", dog_ear_size_mm=15, content_style="table", paper_color_name="white", background_color_name="mid_gray", angle_deg=-0.7), 1070,
    ),
    PretestCase(
        "71_dog_ear_korean", "왼쪽 위 모서리가 접힘 + 한글 문서",
        "접힌 모서리 여백은 남기고 한글 본문이 잘리지 않았는지",
        plain(dog_ear=True, dog_ear_corner="top_left", dog_ear_size_mm=18, language="korean", paper_color_name="white", background_color_name="blue_gray", angle_deg=1.9), 1071,
    ),
    # 2026-11-01 추가: 내용이 다양한 문서 (표만·흑백 풍경 그림·그래프·거의 빈 문서·한글)
    PretestCase(
        "72_table_only", "글 없이 표만 있는 문서 (흰 종이)",
        "표 바깥 선이 잘리지 않았는지, 표 선을 종이 끝으로 착각하지 않는지",
        plain(content_style="table", paper_color_name="white", background_color_name="dark_gray", angle_deg=1.3), 1072,
    ),
    PretestCase(
        "73_scenery_bw", "흑백 풍경 그림만 있는 문서",
        "그림 테두리를 종이 끝으로 착각하지 않고, 그림이 잘리지 않았는지",
        plain(content_style="scenery", paper_color_name="white", background_color_name="mid_gray", angle_deg=-1.8), 1073,
    ),
    PretestCase(
        "74_scenery_bw_black_cover", "흑백 풍경 그림만 있는 문서 + 검정 덮개 + 3.5° 기울어짐 (B5)",
        "어두운 그림과 검정 덮개를 헷갈리지 않는지",
        plain(content_style="scenery", paper_size_mm=B5, paper_color_name="white", background_color_name="black", angle_deg=3.5), 1074,
    ),
    PretestCase(
        "75_bar_chart", "막대그래프만 있는 문서",
        "그래프 축·막대가 잘리지 않았는지",
        plain(content_style="chart", paper_color_name="white", background_color_name="light_gray", angle_deg=-0.6), 1075,
    ),
    PretestCase(
        "76_sparse_page", "제목과 짧은 글 몇 줄만 있는 거의 빈 문서",
        "글이 적어도 종이 전체를 남기고, 빈 곳을 잘라 내지 않았는지",
        plain(content_style="sparse", paper_color_name="beige", background_color_name="mid_gray", angle_deg=2.4), 1076,
    ),
    PretestCase(
        "77_korean_text", "한글 본문 문서",
        "한글 글자가 잘리지 않았는지",
        plain(language="korean", paper_color_name="white", background_color_name="mid_gray", angle_deg=-1.1), 1077,
    ),
    PretestCase(
        "78_korean_table", "한글 표만 있는 문서",
        "표와 칸 안의 한글이 잘리지 않았는지",
        plain(language="korean", content_style="table", paper_color_name="white", background_color_name="dark_gray", angle_deg=0.8), 1078,
    ),
    PretestCase(
        "79_korean_form", "한글 서식 문서 (제목 + 표 + 본문)",
        "제목·표·본문이 모두 남았는지",
        plain(language="korean", content_style="form", paper_color_name="white", background_color_name="blue_gray", angle_deg=-2.6), 1079,
    ),
    PretestCase(
        "80_korean_chart", "한글 막대그래프 문서",
        "그래프 축·막대·한글 이름이 잘리지 않았는지",
        plain(language="korean", content_style="chart", paper_color_name="beige", background_color_name="dark_gray", angle_deg=1.5), 1080,
    ),
    PretestCase(
        "81_korean_mino", "미농지 + 한글 본문",
        "미농지에서도 한글 본문이 잘리지 않았는지",
        mino(language="korean", angle_deg=-1.4), 1081,
    ),
    PretestCase(
        "82_korean_pencil", "한글 연필 글씨",
        "옅은 연필 한글이 잘리지 않았는지",
        plain(language="korean", ink="pencil", paper_color_name="white", background_color_name="mid_gray", angle_deg=0.5), 1082,
    ),
    PretestCase(
        "83_korean_tilt_20", "한글 본문 + 20° 기울어짐 (갈색 종이, B5)",
        "크게 기울어진 한글 문서를 바로잡는지",
        plain(language="korean", paper_size_mm=B5, paper_color_name="brown", background_color_name="black", angle_deg=20.0), 1083,
    ),
    # 2026-11-01 추가: 찢어진 모서리 (찢어진 귀퉁이 여백은 남기고, 빈 종이를 잘라 내지 않은 채 완료가 정답)
    PretestCase(
        "84_torn_corner_rule_line", "모서리가 크게 찢어짐 + 맨 위 가로줄",
        "찢어진 귀퉁이 여백을 줄이려고 빈 종이를 잘라 내지 않았는지, 가로줄이 잘리지 않았는지",
        plain(shape="torn", top_rule_line=True, paper_color_name="white", background_color_name="mid_gray", angle_deg=1.2), 1084,
    ),
    PretestCase(
        "85_torn_corner_black_cover", "모서리가 크게 찢어짐 + 검정 덮개",
        "찢어진 들쭉날쭉한 끝을 글자로 착각하지 않고 종이 전체를 남겼는지",
        plain(shape="torn", paper_color_name="white", background_color_name="black", angle_deg=-2.0), 1085,
    ),
    PretestCase(
        "86_torn_small_korean", "모서리가 살짝 찢어짐 + 한글 문서",
        "살짝 찢어진 모서리 여백은 남기고 한글 본문이 잘리지 않았는지",
        plain(shape="torn_small", language="korean", paper_color_name="beige", background_color_name="dark_gray", angle_deg=0.7), 1086,
    ),
    # 2026-11-01 추가: 종이 끝 안쪽 띠의 색이 변마다 다른 문서 (그림이 일부 변의 종이 끝까지 닿음)
    PretestCase(
        "87_scenery_bleed_top", "흑백 풍경 그림이 위 변 종이 끝까지 닿음 + 검정 덮개",
        "그림이 닿은 변을 종이 끝이나 여백으로 착각하지 않고, 종이 색을 제대로 재는지 (검수필요로 가지 않는지)",
        plain(content_style="scenery", picture_bleed_sides=("top",), paper_color_name="white", background_color_name="black", angle_deg=1.0), 1087,
    ),
    PretestCase(
        "88_scenery_bleed_top_left", "흑백 풍경 그림이 위·왼쪽 두 변 종이 끝까지 닿음",
        "종이 끝 안쪽 색이 두 변은 그림, 두 변은 종이일 때도 종이 색을 제대로 재는지",
        plain(content_style="scenery", picture_bleed_sides=("top", "left"), paper_color_name="white", background_color_name="dark_gray", angle_deg=-1.5), 1088,
    ),
    PretestCase(
        "89_scenery_bleed_three_sides", "흑백 풍경 그림이 위·왼쪽·오른쪽 세 변 종이 끝까지 닿음 + 짙은 회색 덮개",
        "종이 끝 안쪽 색이 변마다 다를 때(위는 그림, 왼쪽·오른쪽은 위쪽만 그림, 아래는 종이) 종이 색을 제대로 재고 그림이 잘리지 않는지",
        plain(content_style="scenery", picture_bleed_sides=("top", "left", "right"), paper_color_name="white", background_color_name="dark_gray", angle_deg=0.8), 1089,
    ),
]

README_TEXT = """사전 테스트용 합성 이미지 {count}장
================================

실제 문서가 아니라 프로그램으로 만든 가짜 스캔 이미지입니다. 개인정보가 없습니다.
(300dpi JPG, 장마다 다른 상황)

[시험 방법]
1. 이 폴더(이미지 {count}장이 있는 폴더)를 Windows PC의 아무 곳에 둡니다.
   예: C:\\스캔시험\\사전테스트
2. ScanCropper.exe를 실행하고 [폴더 선택]으로 이 폴더를 고른 뒤 [시작]을 누릅니다.
3. 이 폴더 안에 "결과_날짜_시간" 폴더가 생깁니다.
4. 정답표.csv(엑셀에서 열림)와 비교합니다.
   - 넘버링 정답: 결과 화면·처리결과.csv의 넘버링과 같은지
   - 예상 결과: 완료 / 검수필요 중 어디로 갔는지
   - 확인할 점: 결과 이미지를 열어 눈으로 볼 부분

[참고]
- truth_json 폴더는 자동 채점용 정답 파일입니다. 프로그램은 하위 폴더를 읽지 않으므로 그대로 두어도 됩니다.
- 실제 기울기는 정답표의 "실제 기울기(°)"이고, 결과표의 보정 각도와 1° 이내로 같아야 합니다.
  (부호는 서로 반대로 표시될 수 있습니다)
- 기대와 다른 결과가 있으면 파일 이름과 처리결과.csv의 해당 줄을 알려 주세요.
"""


def generate_case(case: PretestCase) -> tuple:
    """사전 테스트 한 장을 만든다. 색 차이 범위가 정해진 상황은 범위에 들 때까지 시드를 넘긴다.

    돌려주는 값: (이미지, 정답, 실제로 쓴 시드)
    """
    seed = case.seed
    for _ in range(200):
        image, truth = generate_sample(case.options, seed)
        # CASE 1: 색 차이 범위가 없음 → 정해 둔 시드 그대로
        if case.delta_e_range is None:
            return image, truth, seed
        low, high = case.delta_e_range
        # CASE 2: 색 차이가 범위 안 → 이 이미지로 정한다
        if low <= truth["paper_background_delta_e"] <= high:
            return image, truth, seed
        # CASE 3: 범위 밖 → 다음 시드로 다시 만든다
        seed += 1
    raise RuntimeError(f"{case.file_stem}: 색 차이 {case.delta_e_range} 범위에 드는 이미지를 만들지 못함")


def build_pretest_set(out_dir: Path) -> list:
    """사전 테스트 이미지(상황별 1장씩)와 정답표·안내문을 만들고, 정답표 줄 목록을 돌려준다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_dir = out_dir / "truth_json"
    truth_dir.mkdir(exist_ok=True)
    rows = []
    for number, case in enumerate(PRETEST_CASES, start=1):
        image, truth, seed = generate_case(case)
        image_path = out_dir / f"{case.file_stem}.jpg"
        save_sample(image, truth, image_path, case.options.jpeg_quality)
        # 정답 JSON은 이미지 폴더가 깔끔하도록 하위 폴더로 옮긴다
        shutil.move(str(image_path.with_suffix(".json")), str(truth_dir / f"{case.file_stem}.json"))
        rows.append({
            "번호": number,
            "파일명": image_path.name,
            "상황": case.title,
            "확인할 점": case.check_point,
            "넘버링 정답": truth["numbering"]["text"],
            "실제 기울기(°)": round(truth["paper_angle_deg"], 1),
            "종이·여백 색 차이(ΔE)": truth["paper_background_delta_e"],
            "예상 결과": case.expected_status,
            "예상 사유": case.expected_reason,
        })
        # CASE: 색 차이를 맞추느라 시드를 넘김 → 어떤 시드로 만들었는지 함께 보여 준다
        if seed != case.seed:
            print(f"{image_path.name} (시드 {seed}, ΔE {truth['paper_background_delta_e']})", flush=True)
        # CASE: 정해 둔 시드 그대로
        else:
            print(image_path.name, flush=True)

    with open(out_dir / "정답표.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "읽어주세요.txt").write_text(README_TEXT.format(count=len(PRETEST_CASES)), encoding="utf-8-sig")
    return rows


def main() -> None:
    """명령줄 인자를 받아 사전 테스트 세트를 만든다."""
    parser = argparse.ArgumentParser(description="사전 테스트용 합성 이미지 만들기 (상황별 1장씩)")
    parser.add_argument("--out", required=True, help="출력 폴더")
    args = parser.parse_args()
    build_pretest_set(Path(args.out))


if __name__ == "__main__":
    main()
