"""프로그램 시작 파일.

- 인자 없이 실행 (exe 더블클릭): 화면 프로그램
- 폴더를 인자로 주면: 화면 없이 명령줄에서 일괄 처리
    python app.py 폴더경로 [--workers 2]
"""

import os

# 문자 인식 계산기(ONNX Runtime)가 사용 통계를 Microsoft로 보내지 않도록 다른 모듈을 불러오기 전에 끈다.
# (작업 프로세스들도 이 설정을 물려받는다. 자세한 내용은 auto_image_editor/numbering_reader.py)
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

import argparse  # noqa: E402  (위 설정을 먼저 해야 하므로 import가 아래에 있다)
import multiprocessing  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402


def run_command_line(argv: list) -> int:
    """화면 없이 폴더를 처리하고 결과를 출력한다."""
    from auto_image_editor.batch_runner import run_batch
    from auto_image_editor.settings import STATUS_DONE, STATUS_ERROR, STATUS_REVIEW, load_settings

    parser = argparse.ArgumentParser(description="스캔 문서 자동 자르기 (명령줄)")
    parser.add_argument("folder", help="스캔 이미지 폴더")
    parser.add_argument("--workers", type=int, default=None, help="동시에 처리할 파일 수")
    args = parser.parse_args(argv)

    def show_progress(done: int, total: int, outcome) -> None:
        """한 장 끝날 때마다 출력한다."""
        numbering = outcome.numbering or "(넘버링 미인식)"
        print(f"[{done}/{total}] {outcome.file_name}: {outcome.status} {numbering} {' / '.join(outcome.reasons)}", flush=True)

    settings, settings_messages = load_settings()
    for message in settings_messages:
        print(message)
    summary = run_batch(Path(args.folder), settings, workers=args.workers, progress=show_progress, settings_messages=settings_messages)
    counts = summary.counts
    print(f"완료 {counts[STATUS_DONE]}장, 검수필요 {counts[STATUS_REVIEW]}장, 오류 {counts[STATUS_ERROR]}장")
    # CASE: 같은 넘버링이 있음
    if summary.duplicates:
        print("같은 넘버링:", "; ".join(f"{number}: {', '.join(names)}" for number, names in summary.duplicates.items()))
    # CASE: 빠진 번호가 있음
    if summary.missing_numbers:
        print("빠진 넘버링:", ", ".join(summary.missing_numbers))
    print(f"결과 폴더: {summary.result_dir}")
    return 0


def main() -> int:
    """인자에 따라 화면 또는 명령줄로 실행한다."""
    # CASE 1: 폴더 인자가 있음 → 명령줄 처리
    if len(sys.argv) > 1:
        return run_command_line(sys.argv[1:])
    # CASE 2: 인자 없음 → 화면 프로그램
    from auto_image_editor.gui import run_gui

    return run_gui()


if __name__ == "__main__":
    # exe로 묶었을 때 여러 파일 동시 처리(작업 프로세스)가 동작하려면 맨 먼저 호출해야 한다
    multiprocessing.freeze_support()
    sys.exit(main())
