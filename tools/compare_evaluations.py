"""같은 이미지 세트를 두 가지 설정으로 채점한 결과표(tools.evaluate의 CSV)를 파일마다 견준다 (2026-11-02 2차 탐색 모델 그림자 평가에서 만듦).

기준(before)과 바꾼 설정(after)의 결과를 비교해 아래를 찍는다.
- 통과(모든 검사 통과) 수, 완료 수(자동 처리율), 완료 파일 중 문제 수 (틀린 넘버링·글자 잘림·넘버링 1mm 부족·기울기 1° 초과)
- 나빠진 파일: 기준에서 통과했는데 바꾼 설정에서 통과하지 못함 (완료 → 검수필요도 포함)
- 바꾼 설정에서 완료인데 문제가 있는 파일 (가장 중요: 0이어야 함)
- 좋아진 파일

사용법:
    python -m tools.compare_evaluations 기준.csv 바꾼설정.csv [--name 세트이름]
    python -m tools.compare_evaluations --folder 결과표폴더   (폴더 안의 "세트_before.csv"와 "세트_after.csv"를 세트마다 견주고 합계)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tools.evaluate import load_records

STATUS_DONE = "완료"
PROBLEM_KEYS = ("numbering_ok", "words_ok", "numbering_margin_ok", "angle_ok")


def done_with_problem(record: dict) -> bool:
    """완료로 분류됐는데 넘버링·글자·넘버링 여백·기울기 중 하나라도 틀렸는지 (겹친 문서를 완료로 보낸 것도 포함)."""
    # CASE: 완료가 아님
    if record.get("status") != STATUS_DONE:
        return False
    # CASE: 겹친 문서 (세부 지표 없음) → 완료로 보낸 것 자체가 문제 (거의 안 보이는 겹침은 채점에서 통과로 본다)
    if "angle_error" not in record:
        return not record.get("pass", False)
    return not all(record.get(key, True) for key in PROBLEM_KEYS)


def describe(record: dict) -> str:
    """파일 하나의 결과를 한 줄로 (분류, 실패 항목, 자르기 차이, 검수 사유)."""
    failed = [key for key in ("angle_ok", "words_ok", "numbering_margin_ok", "numbering_ok", "tight_ok", "status_ok", "margin_ok")
              if key in record and not record[key]]
    return (f"{record.get('status')} 실패[{','.join(failed)}] 넘버링 {record.get('numbering_truth')}→{record.get('numbering_read', '')} "
            f"자르기 {record.get('tight_detail', '')} 사유 {record.get('reasons', '')}")


def summarize(records: list) -> dict:
    """결과표 하나의 요약 수치."""
    done = [record for record in records if record.get("status") == STATUS_DONE]
    return {
        "total": len(records),
        "passed": sum(bool(record.get("pass")) for record in records),
        "done": len(done),
        "done_problem": sum(done_with_problem(record) for record in records),
    }


def compare(before_path: Path, after_path: Path, name: str, totals: dict | None = None, show_better: bool = False) -> int:
    """두 결과표를 견주어 찍고, 나빠진 파일 수 + 완료 중 문제가 새로 생긴 파일 수를 돌려준다.

    totals: 받으면 세트들의 합계를 더해 두고, 나빠진 파일 이름도 모아 둔다 (키 "worse_files")
    show_better: 좋아진 파일도 하나씩 찍는다 (아니면 장수만)
    """
    before = {record["file"]: record for record in load_records(before_path)}
    after = {record["file"]: record for record in load_records(after_path)}
    files = sorted(set(before) & set(after))
    before_summary = summarize([before[file] for file in files])
    after_summary = summarize([after[file] for file in files])
    print(f"[{name}] {len(files)}장 | 통과 {before_summary['passed']} → {after_summary['passed']} | "
          f"완료 {before_summary['done']} → {after_summary['done']} | 완료 중 문제 {before_summary['done_problem']} → {after_summary['done_problem']}")
    worse, better, new_problems = [], [], []
    for file in files:
        old, new = before[file], after[file]
        # CASE: 바꾼 설정에서 완료인데 문제가 있고, 기준에서는 그렇지 않았음 (가장 중요)
        if done_with_problem(new) and not done_with_problem(old):
            new_problems.append(file)
        # CASE: 기준에서 통과 → 바꾼 설정에서 통과하지 못함
        if old.get("pass") and not new.get("pass"):
            worse.append(file)
        # CASE: 기준에서 통과하지 못함 → 바꾼 설정에서 통과
        elif not old.get("pass") and new.get("pass"):
            better.append(file)
    # CASE: 합계를 달라고 함 → 이 세트의 수를 더한다
    if totals is not None:
        for key, value in (("files", len(files)), ("passed_before", before_summary["passed"]), ("passed_after", after_summary["passed"]),
                           ("done_before", before_summary["done"]), ("done_after", after_summary["done"]),
                           ("problem_before", before_summary["done_problem"]), ("problem_after", after_summary["done_problem"]),
                           ("worse", len(worse)), ("better", len(better)), ("new_problems", len(new_problems))):
            totals[key] = totals.get(key, 0) + value
        totals.setdefault("worse_files", []).extend(f"{name}/{file}" for file in dict.fromkeys(new_problems + worse))
    for title, items in (("완료 중 문제 새로 생김", new_problems), ("나빠짐", worse), ("좋아짐", better)):
        print(f"  {title}: {len(items)}장")
        # CASE: 좋아진 파일은 따로 달라고 했을 때만 하나씩 찍는다
        if items is better and not show_better:
            continue
        for file in items:
            print(f"    {file} [{after[file].get('features', '')}]")
            print(f"      기준: {describe(before[file])}")
            print(f"      바꿈: {describe(after[file])}")
    return len(worse) + len(new_problems)


def compare_folder(folder: Path, show_better: bool = False) -> int:
    """폴더 안(하위 폴더 포함)의 "세트_before.csv"와 "세트_after.csv"를 세트마다 견주고 합계를 찍는다. 나빠진 수 합을 돌려준다."""
    totals = {}
    regressions = 0
    for before_path in sorted(folder.rglob("*_before.csv")):
        after_path = before_path.with_name(before_path.name.replace("_before.csv", "_after.csv"))
        # CASE: 짝이 되는 결과표가 없음 (작업이 중간에 실패함)
        if not after_path.exists():
            print(f"[{before_path.stem}] 짝이 되는 바꾼 설정(after) 결과표 없음")
            continue
        regressions += compare(before_path, after_path, before_path.name.replace("_before.csv", ""), totals, show_better)
    # CASE: 견준 세트가 있음 → 합계
    if totals:
        print(f"[합계] {totals['files']}장 | 통과 {totals['passed_before']} → {totals['passed_after']} | "
              f"완료 {totals['done_before']} → {totals['done_after']} | 완료 중 문제 {totals['problem_before']} → {totals['problem_after']} | "
              f"나빠짐 {totals['worse']} / 완료 중 문제 새로 생김 {totals['new_problems']} / 좋아짐 {totals['better']}")
        print("[나빠진 파일 모음] " + (", ".join(totals.get("worse_files", [])) or "없음"))
    return regressions


def main() -> None:
    """명령줄 인자를 받아 두 결과표(또는 폴더 안의 세트들)를 견준다. 나빠진 파일이 있으면 종료 코드 1."""
    parser = argparse.ArgumentParser(description="두 채점 결과표를 파일마다 견준다")
    parser.add_argument("before", nargs="?", help="기준 결과표 (CSV)")
    parser.add_argument("after", nargs="?", help="바꾼 설정의 결과표 (CSV)")
    parser.add_argument("--name", default="", help="세트 이름 (찍을 때 앞에 붙임)")
    parser.add_argument("--folder", default=None, help="세트_before.csv / 세트_after.csv 짝이 든 폴더")
    parser.add_argument("--show-better", action="store_true", help="좋아진 파일도 하나씩 찍는다")
    args = parser.parse_args()
    # CASE: 폴더를 받음 → 세트마다 견주고 합계
    if args.folder:
        regressions = compare_folder(Path(args.folder), args.show_better)
    # CASE: 결과표 두 개를 받음
    elif args.before and args.after:
        regressions = compare(Path(args.before), Path(args.after), args.name or Path(args.after).stem, show_better=args.show_better)
    else:
        parser.error("결과표 두 개 또는 --folder가 필요합니다")
    sys.exit(1 if regressions else 0)


if __name__ == "__main__":
    main()
