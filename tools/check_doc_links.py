"""문서(README.md, docs/**/*.md)의 내부 링크가 가리키는 파일과 제목이 있는지 확인한다.

사용: python -m tools.check_doc_links [저장소폴더]
문서의 제목을 바꾸면 다른 문서의 '#제목' 링크가 깨진다. 문서를 고친 뒤 이 검사로 깨진 링크를 찾는다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path


def heading_slug(heading: str) -> str:
    """GitHub이 제목으로 만드는 앵커 이름: 소문자, 글자·숫자·한글·밑줄·붙임표·빈칸만 남기고 빈칸은 붙임표로."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading.strip().lower())  # 제목 안의 링크는 글자만 남긴다
    text = "".join(character for character in text if character.isalnum() or character in "_- ")
    return text.replace(" ", "-")


def anchors_of(path: Path) -> set:
    """문서의 모든 제목 앵커 (같은 제목이 또 나오면 -1, -2가 붙는다)."""
    anchors, seen, in_code = set(), {}, False
    for line in path.read_text(encoding="utf-8").splitlines():
        # CASE: 코드 블록 경계 → 안팎을 바꾼다
        if line.startswith("```"):
            in_code = not in_code
            continue
        match = re.match(r"^(#{1,6})\s+(.*)$", line)
        # CASE: 제목 줄이 아니거나 코드 블록 안 → 건너뜀
        if in_code or not match:
            continue
        slug = heading_slug(match.group(2))
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


def broken_links(root: Path) -> tuple:
    """저장소의 문서를 모두 읽어 (확인한 링크 수, 깨진 링크 설명 목록)을 돌려준다."""
    documents = [root / "README.md"] + sorted((root / "docs").rglob("*.md"))
    problems, checked = [], 0
    for document in documents:
        # CASE: 문서가 없음 (README가 없는 등) → 건너뜀
        if not document.exists():
            continue
        for number, line in enumerate(document.read_text(encoding="utf-8").splitlines(), 1):
            for target in re.findall(r"\]\(([^)\s]+)\)", line):
                # CASE: 바깥 주소 → 확인하지 않음
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                checked += 1
                file_part, _, anchor = target.partition("#")
                target_path = document if not file_part else (document.parent / file_part).resolve()
                location = f"{document.relative_to(root)}:{number}"
                # CASE 1: 가리키는 파일이 없음
                if not target_path.exists():
                    problems.append(f"{location} 파일 없음 {target}")
                # CASE 2: 문서 안 제목을 가리키는데 그 제목이 없음
                elif anchor and target_path.suffix == ".md" and anchor not in anchors_of(target_path):
                    problems.append(f"{location} 제목 없음 {target}")
    return checked, problems


def main() -> None:
    """명령줄에서 저장소 폴더를 받아 깨진 링크를 출력한다. 깨진 링크가 있으면 종료 코드 1."""
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent
    checked, problems = broken_links(root)
    for problem in problems:
        print(problem)
    print(f"링크 {checked}개 확인, 문제 {len(problems)}개")
    # CASE: 깨진 링크가 있음 → 실패로 끝낸다
    if problems:
        sys.exit(1)


if __name__ == "__main__":
    main()
