"""정확도 보고서(docs/accuracy-report.md)에 넣는 그래프 만들기.

수치는 모두 보고서와 기록(docs/history/accuracy-log.md)에 적힌 측정값이다 (합성 이미지 기준). 측정을 새로 하면 아래 표를 고친 뒤 다시 만든다.
그래프를 다시 만들 때만 matplotlib이 필요하다 (프로그램 실행·빌드에는 필요 없음): pip install matplotlib

사용법:
    python -m tools.make_doc_charts --out docs/images
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

# 세트 묶음별 최근 통과율: (이름, 통과 장수, 전체 장수, 측정일)
# 통과 = 모든 검사 통과 (완료로 맞게 처리했거나, 검수필요가 정답인 파일을 검수필요로 보냄)
RECENT_PASS = [
    ("사전 테스트 (상황별 1장씩)", 89, 89, "11-01"),
    ("흰 덮개 위 흰 종이", 338, 340, "11-02"),
    ("보통·새 상황", 1763, 1800, "11-03"),
    ("어려운 상황", 1646, 1700, "11-07"),
    ("미농지", 939, 1000, "11-02"),
    ("새 합성 세트 2,850장", 2639, 2850, "11-07"),
    ("봉투", 146, 160, "11-05"),
    ("덮개 색 그라데이션 (새 케이스)", 516, 600, "11-07"),
    ("울퉁불퉁한 변 (새 케이스)", 459, 600, "11-07"),
    ("그림·사진 문서 진단", 160, 262, "11-03"),
]

# 개선할 때마다 같은 이미지를 고치기 전·후 코드로 잰 통과율 (%): (날짜, 무엇을 고쳤나, 세트·장수, 전, 후)
IMPROVEMENTS = [
    ("10-27", "어려운 상황 보강", "어려운 상황 400장", 86.8, 95.2),
    ("10-27", "어려운 상황 보강", "어려운 미농지 200장", 65.0, 86.5),
    ("10-31", "흰 종이: 그림자 기준", "흰 덮개 위 흰 종이 140장", 11.4, 82.1),
    ("11-02", "2차 탐색 모델 추가", "전체 22개 세트 5,089장", 93.4, 96.4),
    ("11-03", "그림·사진 문서 보완", "그림·사진 진단 262장", 59.9, 61.1),
    ("11-05", "복사본 띠·봉투 덮개", "새 합성 세트 2,850장", 91.2, 92.6),
    ("11-07", "그라데이션·울퉁불퉁", "새 케이스 1,200장", 60.9, 81.3),
]

# 새 케이스 1,200장의 '완료 중 틀림'(사람이 보지 않는 조용한 오류) 장수: (세트, 고치기 전, 고친 뒤)
NEW_CASE_SILENT_ERRORS = [
    ("그라데이션 + 보통", 3, 1),
    ("그라데이션 + 어려운", 10, 6),
    ("그라데이션 + 미농지", 8, 6),
    ("울퉁불퉁 + 보통", 95, 17),
    ("울퉁불퉁 + 어려운", 47, 8),
    ("그라데이션 + 울퉁불퉁", 30, 4),
]

# 같은 채점 기준으로 파일마다 결과가 남은 최근 세트의 결과 구성: (묶음, 세트, 전체, 통과, 완료 중 틀림)
# 2,850장 세트는 2026-11-05 코드 결과에 2026-11-07 고침이 걸린 15장을 다시 채점한 결과를 합친 것, 새 케이스는 2026-11-07 코드
OUTCOMES = [
    ("새 합성 세트", "보통 300", 300, 291, 2),
    ("새 합성 세트", "다양한 상황 300", 300, 297, 0),
    ("새 합성 세트", "어려운 상황 400", 400, 381, 3),
    ("새 합성 세트", "미농지 200", 200, 193, 0),
    ("새 합성 세트", "어려운 미농지 200", 200, 189, 0),
    ("새 합성 세트", "흰 덮개 위 흰 종이 150", 150, 146, 0),
    ("새 합성 세트", "봉투 100", 100, 89, 9),
    ("새 합성 세트", "넓은 세트 1,200", 1200, 1053, 19),
    ("새 케이스", "그라데이션 + 보통 300", 300, 276, 1),
    ("새 케이스", "그라데이션 + 어려운 200", 200, 177, 6),
    ("새 케이스", "그라데이션 + 미농지 100", 100, 63, 6),
    ("새 케이스", "울퉁불퉁 + 보통 300", 300, 237, 17),
    ("새 케이스", "울퉁불퉁 + 어려운 200", 200, 152, 8),
    ("새 케이스", "그라데이션 + 울퉁불퉁 100", 100, 70, 4),
]

# 색: 같은 뜻에 같은 색 (검증한 기본 팔레트: 1번 파랑 = 지금·고친 뒤·통과, 2번 주황 = 고치기 전,
# 4번 노랑 = 검수필요로 감, 8번 빨강 = 완료 중 틀림. 노랑은 밝은 바탕 대비가 낮아 값 글자와 표를 함께 둔다)
COLOR_MAIN = "#2a78d6"
COLOR_BEFORE = "#eb6834"
COLOR_REVIEW = "#eda100"
COLOR_SILENT = "#e34948"
COLOR_TEXT = "#0b0b0b"
COLOR_TEXT_MUTED = "#52514e"
COLOR_GRID = "#e4e3df"
FONT_NAMES = ["NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "WenQuanYi Zen Hei"]


def percent_text(value: float) -> str:
    """백분율을 소수 첫째 자리까지 반올림(0.05는 올림)한 글자로 바꾼다."""
    return f"{math.floor(value * 10 + 0.5) / 10:.1f}%"


def setup_matplotlib():
    """matplotlib을 불러와 한글 글꼴·기본 모양을 맞춘다. 돌려주는 값: pyplot 모듈"""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot

    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in FONT_NAMES if name in installed), None)
    # CASE: 한글 글꼴이 없음 → 글자가 네모로 나오므로 알린다
    if family is None:
        raise RuntimeError("한글 글꼴을 찾을 수 없습니다 (나눔고딕·맑은 고딕 중 하나를 설치하세요)")
    pyplot.rcParams.update({
        "font.family": family, "font.size": 11, "axes.unicode_minus": False,
        "axes.edgecolor": COLOR_GRID, "axes.labelcolor": COLOR_TEXT_MUTED,
        "xtick.color": COLOR_TEXT_MUTED, "ytick.color": COLOR_TEXT, "figure.facecolor": "white",
    })
    return pyplot


def style_axes(axes) -> None:
    """축을 조용하게 정리한다: 위·오른쪽 테두리 없음, 옅은 세로 격자."""
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.xaxis.grid(True, color=COLOR_GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(axis="y", length=0)


def chart_recent_pass(pyplot, path: Path) -> None:
    """세트 묶음별 최근 통과율 가로 막대 그래프."""
    rows = list(reversed(RECENT_PASS))
    figure, axes = pyplot.subplots(figsize=(9.5, 5.4))
    rates = [passed / total * 100 for _, passed, total, _ in rows]
    labels = [f"{name}" for name, _, _, _ in rows]
    axes.barh(labels, rates, height=0.55, color=COLOR_MAIN)
    for index, (_, passed, total, date) in enumerate(rows):
        axes.text(rates[index] + 0.8, index, f"{percent_text(rates[index])}  ({passed:,}/{total:,}장, {date})", va="center",
                  fontsize=9.5, color=COLOR_TEXT_MUTED)
    axes.set_xlim(0, 140)
    axes.set_xticks(range(0, 101, 20))
    axes.set_xticklabels([f"{tick}%" for tick in range(0, 101, 20)])
    style_axes(axes)
    axes.set_title("세트 묶음별 통과율 (가장 최근 측정, 합성 이미지)", loc="left", fontsize=13, color=COLOR_TEXT, pad=12)
    figure.text(0.01, 0.01, "통과 = 모든 검사 통과. 아래쪽 세트일수록 일부러 어렵게 만든 상황이 많다.", fontsize=9, color=COLOR_TEXT_MUTED)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    figure.savefig(path, dpi=200)
    pyplot.close(figure)


def chart_improvements(pyplot, path: Path) -> None:
    """개선할 때마다 고치기 전 → 고친 뒤 통과율 (점 두 개를 잇는 그래프)."""
    rows = list(reversed(IMPROVEMENTS))
    figure, axes = pyplot.subplots(figsize=(9.5, 5.0))
    for index, (_, _, _, before, after) in enumerate(rows):
        axes.plot([before, after], [index, index], color=COLOR_GRID, linewidth=3, zorder=1)
        axes.scatter([before], [index], s=70, color=COLOR_BEFORE, zorder=2, edgecolors="white", linewidths=1.5)
        axes.scatter([after], [index], s=70, color=COLOR_MAIN, zorder=3, edgecolors="white", linewidths=1.5)
        axes.text(max(before, after) + 2, index, f"{before:.1f}% → {after:.1f}%", va="center", fontsize=9.5, color=COLOR_TEXT)
    axes.set_yticks(range(len(rows)))
    axes.set_yticklabels([f"{date} {what}\n{dataset}" for date, what, dataset, _, _ in rows], fontsize=9.5)
    axes.set_xlim(0, 125)
    axes.set_xticks(range(0, 101, 20))
    axes.set_xticklabels([f"{tick}%" for tick in range(0, 101, 20)])
    style_axes(axes)
    axes.scatter([], [], s=70, color=COLOR_BEFORE, label="고치기 전")
    axes.scatter([], [], s=70, color=COLOR_MAIN, label="고친 뒤")
    axes.legend(loc="lower right", frameon=False, fontsize=10)
    axes.set_title("개선할 때마다 같은 이미지로 잰 통과율 (고치기 전 → 고친 뒤)", loc="left", fontsize=13, color=COLOR_TEXT, pad=12)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    pyplot.close(figure)


def chart_new_case_silent_errors(pyplot, path: Path) -> None:
    """새 케이스 세트별 '완료 중 틀림' 장수, 고치기 전과 고친 뒤 (나란한 막대)."""
    rows = list(reversed(NEW_CASE_SILENT_ERRORS))
    figure, axes = pyplot.subplots(figsize=(9.5, 4.4))
    positions = range(len(rows))
    height = 0.36
    axes.barh([position + height / 2 + 0.02 for position in positions], [before for _, before, _ in rows], height=height,
              color=COLOR_BEFORE, label="고치기 전")
    axes.barh([position - height / 2 - 0.02 for position in positions], [after for _, _, after in rows], height=height,
              color=COLOR_MAIN, label="고친 뒤")
    for position, (_, before, after) in zip(positions, rows):
        axes.text(before + 1, position + height / 2 + 0.02, f"{before}", va="center", fontsize=9, color=COLOR_TEXT_MUTED)
        axes.text(after + 1, position - height / 2 - 0.02, f"{after}", va="center", fontsize=9, color=COLOR_TEXT)
    axes.set_yticks(list(positions))
    axes.set_yticklabels([name for name, _, _ in rows])
    axes.set_xlabel("장수")
    style_axes(axes)
    axes.legend(loc="lower right", frameon=False, fontsize=10)
    total_before = sum(before for _, before, _ in NEW_CASE_SILENT_ERRORS)
    total_after = sum(after for _, _, after in NEW_CASE_SILENT_ERRORS)
    axes.set_title(f"새 케이스 1,200장의 조용한 오류(완료 중 틀림): {total_before}장 → {total_after}장", loc="left",
                   fontsize=13, color=COLOR_TEXT, pad=12)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    pyplot.close(figure)


def chart_outcomes(pyplot, path: Path) -> None:
    """최근 세트의 결과 구성 (통과 / 통과 못 하고 검수필요로 감 / 완료 중 틀림) 100% 누적 가로 막대. 묶음마다 제목 줄을 둔다."""
    from matplotlib.patches import Patch

    # 위에서 아래로 그릴 줄: 묶음 제목 줄(None) 다음에 그 묶음의 세트들
    lines = []
    for group in ("새 합성 세트 2,850장", "새 케이스 1,200장"):
        lines.append((group, None))
        lines += [(name, (total, passed, silent)) for group_name, name, total, passed, silent in OUTCOMES if group.startswith(group_name)]
    figure, axes = pyplot.subplots(figsize=(9.5, 6.8))
    positions = list(range(len(lines) - 1, -1, -1))
    for position, (name, counts) in zip(positions, lines):
        # CASE: 묶음 제목 줄 → 막대 없음
        if counts is None:
            continue
        total, passed, silent = counts
        left = 0.0
        for count, color in ((passed, COLOR_MAIN), (total - passed - silent, COLOR_REVIEW), (silent, COLOR_SILENT)):
            width = count / total * 100
            # CASE: 0장인 부분은 그리지 않는다
            if width > 0:
                axes.barh(position, width, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.5)
            left += width
        axes.text(101.5, position, f"통과 {percent_text(passed / total * 100)} · 완료 중 틀림 {silent}장", va="center", fontsize=9,
                  color=COLOR_TEXT_MUTED)
    axes.set_yticks(positions)
    axes.set_yticklabels([name for name, _ in lines], fontsize=9.5)
    for label, (_, counts) in zip(axes.get_yticklabels(), lines):
        # CASE: 묶음 제목 줄 → 굵게
        if counts is None:
            label.set_fontweight("bold")
            label.set_fontsize(10.5)
    axes.set_xlim(0, 150)
    axes.set_xticks(range(0, 101, 20))
    axes.set_xticklabels([f"{tick}%" for tick in range(0, 101, 20)])
    style_axes(axes)
    handles = [Patch(color=color, label=label) for label, color in (
        ("통과", COLOR_MAIN), ("통과 못 하고 검수필요로 감 (사람이 확인)", COLOR_REVIEW), ("완료 중 틀림 (조용한 오류)", COLOR_SILENT))]
    axes.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.42, -0.06), ncol=3, frameon=False, fontsize=9.5)
    axes.set_title("최근 세트의 결과 구성 (같은 채점 기준, 2026-11-07 코드)", loc="left", fontsize=13, color=COLOR_TEXT, pad=12)
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    pyplot.close(figure)


def main() -> None:
    """명령줄 인자를 읽어 그래프를 만든다."""
    parser = argparse.ArgumentParser(description="정확도 보고서 그래프 만들기")
    parser.add_argument("--out", default="docs/images", help="그래프를 저장할 폴더")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pyplot = setup_matplotlib()
    chart_recent_pass(pyplot, out / "chart_pass_rate.png")
    chart_improvements(pyplot, out / "chart_improvements.png")
    chart_new_case_silent_errors(pyplot, out / "chart_new_case_errors.png")
    chart_outcomes(pyplot, out / "chart_outcomes.png")
    print(f"저장: {out}/chart_pass_rate.png, chart_improvements.png, chart_new_case_errors.png, chart_outcomes.png")


if __name__ == "__main__":
    main()
