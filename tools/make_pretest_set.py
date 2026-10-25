"""사전 테스트용 합성 이미지 20장 만들기.

실제 파일로 돌려 보기 전에 다른 Windows PC에서 프로그램을 시험해 볼 수 있도록
서로 다른 상황 20가지를 한 장씩 만든다. 미농지(얇고 반투명한 종이) 상황을 중심으로 넣었다.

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
        "찢어진 모서리 때문에 기울기나 자르기가 틀어지지 않았는지. 글자 때문에 찢어진 자리가 여백으로 남아 검수필요",
        mino(shape="torn_small", angle_deg=2.5), 1003,
        STATUS_REVIEW, "결과에 여백이 1.5mm 이상 남음",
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
        "찢어진 모서리 때문에 기울기가 틀어지지 않았는지. 글자 때문에 찢어진 자리가 여백으로 남아 검수필요",
        plain(paper_size_mm=B5, paper_color_name="beige", background_color_name="dark_gray", shape="torn", angle_deg=-6.0), 1013,
        STATUS_REVIEW, "결과에 여백이 1.5mm 이상 남음",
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
]

README_TEXT = """사전 테스트용 합성 이미지 20장
================================

실제 문서가 아니라 프로그램으로 만든 가짜 스캔 이미지입니다. 개인정보가 없습니다.
(300dpi JPG, 장마다 다른 상황)

[시험 방법]
1. 이 폴더(이미지 20장이 있는 폴더)를 Windows PC의 아무 곳에 둡니다.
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

[알려진 한계]
- 14번: 그림자 아래 글자를 살리느라 그림자를 남기는 것은 정상입니다. 다만 지금은 종이 바깥쪽 그림자도
  약 4~5mm 함께 남습니다 (회색 종이처럼 종이가 여백보다 어두울 때, 옅어지는 그림자를 종이로 보는 한계. 내용은 잘리지 않음).
"""


def build_pretest_set(out_dir: Path) -> list:
    """사전 테스트 이미지 20장과 정답표·안내문을 만들고, 정답표 줄 목록을 돌려준다."""
    out_dir.mkdir(parents=True, exist_ok=True)
    truth_dir = out_dir / "truth_json"
    truth_dir.mkdir(exist_ok=True)
    rows = []
    for number, case in enumerate(PRETEST_CASES, start=1):
        image, truth = generate_sample(case.options, case.seed)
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
        print(image_path.name, flush=True)

    with open(out_dir / "정답표.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "읽어주세요.txt").write_text(README_TEXT, encoding="utf-8-sig")
    return rows


def main() -> None:
    """명령줄 인자를 받아 사전 테스트 세트를 만든다."""
    parser = argparse.ArgumentParser(description="사전 테스트용 합성 이미지 20장 만들기")
    parser.add_argument("--out", required=True, help="출력 폴더")
    args = parser.parse_args()
    build_pretest_set(Path(args.out))


if __name__ == "__main__":
    main()
