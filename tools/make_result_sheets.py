"""실제 스캔 처리 결과(run_real_folder.py 출력)를 세 열(문서 외곽선 | 자르기선 | 잘라낸 결과) + 결과표 글로 모은다.

배경은 회색으로 해 흰·크림색 종이가 얼마나 잘렸는지 보이게 한다. 결과 그림은 채팅에만 첨부하고 저장소에 넣지 않는다.
사용: python -m tools.make_result_sheets 입력폴더 출력폴더 그림폴더 [시트이름접두어] [제목]
파일 이름이 r1_01.jpg처럼 "접두어_번호"이면 접두어로 묶음 이름(실제 1차 등)을 붙이고, 아니면 파일 이름을 그대로 쓴다.
"""
import json, sys, textwrap
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

in_dir, out_dir, fig_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PREFIX = sys.argv[4] if len(sys.argv) > 4 else "sheet"
TITLE = sys.argv[5] if len(sys.argv) > 5 else "이번 코드"
fig_dir.mkdir(parents=True, exist_ok=True)
def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    """한글 글꼴을 찾아 연다 (리눅스 나눔, Windows 맑은 고딕 순서). 없으면 기본 글꼴"""
    candidates = ["/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf" if bold else "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
                  "C:/Windows/Fonts/malgunbd.ttf" if bold else "C:/Windows/Fonts/malgun.ttf"]
    for candidate in candidates:
        # CASE: 글꼴 파일이 있음
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


FONT = load_font(26, bold=True)
SMALL = load_font(20)
TINY = load_font(18)
STATUS_COLOR = {"완료": (42, 120, 214), "검수필요": (237, 161, 0), "오류": (200, 40, 40), "예외": (200, 40, 40)}
LABEL = {"r1": "실제 1차", "r2": "실제 2차", "r3": "실제 3차", "r4": "추가 세트", "n1": "신규 세트"}
BACKGROUND = (176, 176, 176)          # 회색 바탕 (RGB). 흰·크림색 종이와 구별되게
BACKGROUND_BGR = BACKGROUND[::-1]
BORDER_BGR = (60, 60, 60)             # 이미지 테두리 (실제 크기를 알아보게)
GREEN, BLUE, ORANGE = (0, 170, 0), (255, 80, 0), (0, 140, 255)   # BGR: 종이 외곽, 자르기, 넘버링

rows = json.load(open(out_dir / "summary.json", encoding="utf-8"))


def title_of(name: str) -> str:
    """파일 이름 → '실제 1차 08번'. 접두어를 모르면 파일 이름 그대로"""
    stem = name.rsplit(".", 1)[0]
    # CASE: '접두어_번호' 꼴이고 아는 접두어
    if "_" in stem and stem.split("_")[0] in LABEL:
        prefix, number = stem.split("_", 1)
        return f"{LABEL[prefix]} {number}번"
    # CASE: 그 밖에는 파일 이름
    return stem


def fit(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """비율을 지켜 칸 안에 맞추고 회색 바탕 가운데에 놓는다. 이미지 둘레에 테두리를 그린다"""
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    resized = cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), BACKGROUND_BGR, np.uint8)
    top, left = (height - resized.shape[0]) // 2, (width - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    cv2.rectangle(canvas, (left, top), (left + resized.shape[1] - 1, top + resized.shape[0] - 1), BORDER_BGR, 1)
    return canvas


def draw_polygon(image: np.ndarray, polygon, color, thickness: int) -> None:
    """다각형을 그린다 (없으면 건너뜀)"""
    # CASE: 다각형이 없음
    if polygon is None:
        return
    cv2.polylines(image, [np.asarray(polygon, dtype=np.int32).reshape(-1, 1, 2)], True, color, thickness)


def read_bgr(path: Path) -> np.ndarray:
    """이미지 파일을 BGR로 읽는다. 바이트로 읽어 풀기 때문에 Windows의 한글 경로에서도 읽힌다 (cv2.imread는 못 읽는다)."""
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def outline_panel(row: dict, width: int, height: int) -> np.ndarray:
    """1열: 원본 위에 찾은 문서 외곽(초록)"""
    image = read_bgr(in_dir / row["file"])
    thickness = max(3, round(2.6 * max(image.shape[:2]) / 470))  # 칸에 줄였을 때 약 2.6픽셀로 보이게
    draw_polygon(image, row.get("paper_quad"), GREEN, thickness)
    return fit(image, width, height)


def crop_line_panel(row: dict, width: int, height: int) -> np.ndarray:
    """2열: 원본 위에 자르기선(파랑)과 넘버링 상자(주황)"""
    image = read_bgr(in_dir / row["file"])
    thickness = max(3, round(2.6 * max(image.shape[:2]) / 470))  # 칸에 줄였을 때 약 2.6픽셀로 보이게
    draw_polygon(image, row.get("crop_polygon"), BLUE, thickness)
    draw_polygon(image, row.get("numbering_polygon"), ORANGE, thickness)
    return fit(image, width, height)


def result_panel(row: dict, width: int, height: int) -> np.ndarray:
    """3열: 실제 잘라낸 결과 (없으면 빈 칸)"""
    path = out_dir / "결과" / row["file"]
    # CASE: 결과 파일이 없음 (오류)
    if not path.exists():
        return np.full((height, width, 3), BACKGROUND_BGR, np.uint8)
    return fit(read_bgr(path), width, height)


def to_pil(image: np.ndarray) -> Image.Image:
    """BGR → PIL"""
    return Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))


def table_lines(row: dict, width_chars: int) -> list:
    """결과표(처리결과.csv) 내용을 줄 목록으로"""
    angle = row.get("paper_angle_deg")
    lines = [f"넘버링: {row.get('numbering') or '못 읽음'} (확신도 {row.get('numbering_score', 0)})    "
             f"기울기: {'—' if angle is None else f'{angle:+.2f}°'} (기준: {row.get('angle_basis') or '—'})    처리 {row.get('elapsed_sec', 0)}초"]
    # CASE: 검수·오류 사유가 있음
    if row.get("reasons"):
        lines.append("사유: " + " / ".join(row["reasons"]))
    # CASE: 참고가 있음
    if row.get("notes"):
        lines.append("참고: " + " / ".join(row["notes"]))
    wrapped = []
    for line in lines:
        parts = textwrap.wrap(line, width_chars) or [""]
        wrapped.append(parts[0])
        wrapped += ["      " + p for p in parts[1:]]
    return wrapped


panel, gap, text_h, header_h, per_sheet = 470, 14, 150, 40, 3
sheet_w = panel * 3 + gap * 4
row_h = header_h + panel + text_h + gap
for start in range(0, len(rows), per_sheet):
    chunk = rows[start:start + per_sheet]
    sheet = Image.new("RGB", (sheet_w, 56 + len(chunk) * row_h), BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 10), f"{TITLE}   1열: 찾은 문서 외곽선(초록)   2열: 자르기선(파랑)·넘버링(주황)   3열: 실제 잘라낸 결과   아래: 결과표 내용",
              font=SMALL, fill=(25, 25, 25))
    for i, row in enumerate(chunk):
        top = 56 + i * row_h
        color = STATUS_COLOR.get(row["status"], (120, 120, 120))
        draw.rectangle([gap, top, sheet_w - gap, top + header_h - 6], fill=color)
        draw.text((gap + 10, top + 3), f"{title_of(row['file'])}    {row['status']}", font=FONT, fill="white")
        y = top + header_h
        sheet.paste(to_pil(outline_panel(row, panel, panel)), (gap, y))
        sheet.paste(to_pil(crop_line_panel(row, panel, panel)), (gap * 2 + panel, y))
        sheet.paste(to_pil(result_panel(row, panel, panel)), (gap * 3 + panel * 2, y))
        ty = y + panel + 6
        for line in table_lines(row, 92)[:6]:
            draw.text((gap + 4, ty), line, font=TINY, fill=(15, 15, 15))
            ty += 23
    sheet.save(fig_dir / f"{PREFIX}_{start // per_sheet + 1:02d}.jpg", quality=88)
print("sheets", (len(rows) + per_sheet - 1) // per_sheet)
