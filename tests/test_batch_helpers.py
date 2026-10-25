"""일괄 처리 도우미 테스트."""

from pathlib import Path

from auto_image_editor.batch_runner import FileOutcome, find_missing_numbers, label_duplicates, natural_key, unique_path
from auto_image_editor.settings import STATUS_DONE


def make_outcome(index: int, numbering: str | None) -> FileOutcome:
    """테스트용 결과 요약."""
    return FileOutcome(index=index, file_name=f"{index}.jpg", status=STATUS_DONE, numbering=numbering)


def test_duplicates_get_numbered_labels():
    """같은 번호는 두 번째부터 (2), (3)이 붙는다."""
    outcomes = [make_outcome(1, "0003"), make_outcome(2, "0004"), make_outcome(3, "0003"), make_outcome(4, "0003")]
    duplicates = label_duplicates(outcomes)
    assert [outcome.numbering_label for outcome in outcomes] == ["0003", "0004", "0003 (2)", "0003 (3)"]
    assert duplicates == {"0003": ["1.jpg", "3.jpg", "4.jpg"]}


def test_missing_numbers_in_sequence():
    """연속 번호 사이에 빠진 번호를 찾는다 (하이픈 번호는 같은 번호로 본다)."""
    outcomes = [make_outcome(1, "0001"), make_outcome(2, "0002"), make_outcome(3, "0002-1"), make_outcome(4, "0005")]
    assert find_missing_numbers(outcomes) == ["0003", "0004"]


def test_missing_numbers_skipped_for_unrelated_numbers():
    """번호가 띄엄띄엄이면 빠진 번호 검사를 하지 않는다."""
    outcomes = [make_outcome(1, "0001"), make_outcome(2, "0500"), make_outcome(3, "0900")]
    assert find_missing_numbers(outcomes) == []


def test_natural_sort():
    """파일명 안의 숫자는 숫자 크기로 정렬한다."""
    names = ["scan10.jpg", "scan2.jpg", "scan1.jpg"]
    assert sorted(names, key=natural_key) == ["scan1.jpg", "scan2.jpg", "scan10.jpg"]


def test_unique_path(tmp_path: Path):
    """같은 이름이 있으면 (2)를 붙인다."""
    first = tmp_path / "a.jpg"
    first.write_bytes(b"x")
    assert unique_path(first).name == "a (2).jpg"
