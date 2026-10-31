"""사전 테스트 세트 설정(tools/make_pretest_set.py)을 검사한다 (이미지는 만들지 않음)."""

from tools.make_pretest_set import PRETEST_CASES, STATUS_DONE, STATUS_REVIEW


def test_pretest_file_names_are_numbered_in_order_and_unique():
    """파일 이름이 01, 02, ... 순서로 번호가 붙고 서로 겹치지 않는다 (정답표 번호와 파일 이름이 맞도록)."""
    stems = [case.file_stem for case in PRETEST_CASES]
    assert len(set(stems)) == len(stems)
    for number, stem in enumerate(stems, start=1):
        assert stem.startswith(f"{number:02d}_"), stem
        # 압축을 풀 때 깨지지 않도록 파일 이름은 영문·숫자·밑줄만 쓴다
        assert stem.isascii(), stem


def test_pretest_expected_results_are_valid():
    """예상 결과는 완료/검수필요 중 하나이고, 검수필요에는 예상 사유가 적혀 있다."""
    for case in PRETEST_CASES:
        assert case.expected_status in (STATUS_DONE, STATUS_REVIEW), case.file_stem
        # CASE: 검수필요가 정답인 상황 → 어떤 사유로 가야 하는지 적혀 있어야 한다
        if case.expected_status == STATUS_REVIEW:
            assert case.expected_reason, case.file_stem


def test_pretest_seeds_are_unique():
    """상황마다 다른 시드를 써서 같은 배치가 반복되지 않는다."""
    seeds = [case.seed for case in PRETEST_CASES]
    assert len(set(seeds)) == len(seeds)
