"""문서 링크 검사 도구(tools/check_doc_links.py) 시험."""
from tools.check_doc_links import broken_links, heading_slug


def test_heading_slug_follows_github_rules():
    """GitHub 앵커 규칙: 소문자, 기호는 빼고 빈칸은 붙임표. 한글과 밑줄은 남는다."""
    assert heading_slug("4-7. 바깥 여백이 끝나는 곳에서 자르기 (`whole_image.find_margin_frame`, 2026-11-12 ~ 13)") == \
        "4-7-바깥-여백이-끝나는-곳에서-자르기-whole_imagefind_margin_frame-2026-11-12--13"
    assert heading_slug("2-4. 완료·검수필요·오류는 어떻게 나뉘나") == "2-4-완료검수필요오류는-어떻게-나뉘나"


def test_broken_links_finds_missing_file_and_heading(tmp_path):
    """없는 파일, 없는 제목을 가리키는 링크를 찾고, 맞는 링크와 바깥 주소는 넘긴다."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# 안내\n\n## 1. 시작하기\n\n```\n## 코드 안 제목은 앵커가 아님\n```\n", encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "[맞음](docs/guide.md#1-시작하기)\n"
        "[제목 없음](docs/guide.md#2-끝내기)\n"
        "[코드 안 제목](docs/guide.md#코드-안-제목은-앵커가-아님)\n"
        "[파일 없음](docs/none.md)\n"
        "[바깥](https://example.com/a#b)\n",
        encoding="utf-8",
    )
    checked, problems = broken_links(tmp_path)
    assert checked == 4  # 바깥 주소는 세지 않는다
    assert len(problems) == 3
    assert any("제목 없음 docs/guide.md#2-끝내기" in problem for problem in problems)
    assert any("파일 없음 docs/none.md" in problem for problem in problems)
