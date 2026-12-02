"""폴더 일괄 처리와 저장.

결과 폴더 구조 (원본 폴더 안):
    결과_날짜_시간/
        완료/        정상 처리된 파일 (원래 파일명, 원본과 같은 압축 설정)
        검수필요/    자동 처리 결과 + 파일명_확인용.jpg
        오류/        파일명_확인용.jpg 또는 파일명_오류내용.txt
        처리결과.csv 파일별 결과표 (엑셀에서 열림)
        처리기록.txt 적용한 설정과 오류 상세 내용 (개발자 확인용)
원본 파일은 수정·이동하지 않는다.
"""

from __future__ import annotations

import csv
import multiprocessing
import os
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .image_io import save_image, save_jpeg_preview
from .numbering_reader import NumberingReader
from .pipeline import ProcessResult, process_file
from .review_image import make_review_image
from .settings import IMAGE_EXTENSIONS, STATUS_DONE, STATUS_ERROR, STATUS_REVIEW, Settings

STATUS_ORDER = (STATUS_DONE, STATUS_REVIEW, STATUS_ERROR)


@dataclass
class FileOutcome:
    """파일 1장의 처리 결과 요약 (화면 표시·결과표용)."""

    index: int  # 처리 순번 (1부터)
    file_name: str
    status: str
    numbering: str | None = None
    numbering_label: str = ""  # 중복이면 "0003 (2)"처럼 표시
    numbering_score: float = 0.0
    correction_deg: float | None = None
    angle_basis: str = ""
    reasons: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    output_path: str = ""
    review_image_path: str = ""
    elapsed_sec: float = 0.0
    error_detail: str = ""


@dataclass
class BatchSummary:
    """일괄 처리 전체 결과."""

    result_dir: Path
    outcomes: list
    counts: dict
    duplicates: dict  # 넘버링 → 같은 번호가 나온 파일명 목록
    missing_numbers: list  # 중간에 빠진 넘버링
    cancelled: bool = False
    settings_messages: list = field(default_factory=list)  # settings.txt로 바꾼 설정·잘못된 줄 안내

    @property
    def unrecognized(self) -> list:
        """넘버링을 인식하지 못한 파일들."""
        return [outcome for outcome in self.outcomes if outcome.status != STATUS_ERROR and not outcome.numbering]


def natural_key(name: str) -> list:
    """파일명 안의 숫자를 숫자로 비교하는 정렬 기준 (2.jpg < 10.jpg)."""
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", name)]


def list_images(folder: Path) -> list:
    """폴더 안의 이미지 파일 목록 (하위 폴더 제외, 이름순)."""
    files = [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda path: natural_key(path.name))


def create_result_dir(folder: Path) -> Path:
    """원본 폴더 안에 결과_날짜_시간 폴더와 분류 폴더들을 만든다."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = folder / f"결과_{stamp}"
    suffix = 2
    while result_dir.exists():
        result_dir = folder / f"결과_{stamp}_{suffix}"
        suffix += 1
    for status in STATUS_ORDER:
        (result_dir / status).mkdir(parents=True)
    return result_dir


def unique_path(path: Path) -> Path:
    """같은 이름의 파일이 이미 있으면 '이름 (2).확장자'처럼 번호를 붙인다."""
    # CASE: 같은 이름의 파일이 없음 → 그대로 사용
    if not path.exists():
        return path
    number = 2
    while True:
        candidate = path.with_name(f"{path.stem} ({number}){path.suffix}")
        # CASE: 이 번호를 붙인 이름이 비어 있음 → 사용
        if not candidate.exists():
            return candidate
        number += 1


def review_lines(result: ProcessResult) -> list:
    """확인용 이미지에 적을 설명 문장들."""
    lines = []
    for reason in result.reasons:
        lines.append(f"· {reason}")
    # CASE: 넘버링을 읽었을 때만 적는다
    if result.numbering:
        lines.append(f"넘버링: {result.numbering} (확신도 {result.numbering_score:.2f})")
    # CASE: 기울기를 보정했을 때만 적는다 (오류 파일은 없음)
    if result.correction_deg is not None:
        lines.append(f"보정 각도: {result.correction_deg:+.2f}° (기준: {result.angle_basis} - {result.angle_detail})")
    for note in result.notes:
        lines.append(f"· {note}")
    return lines


def save_outcome(result: ProcessResult, original_bgr, source_info, result_dir: Path, settings: Settings, index: int) -> FileOutcome:
    """처리 결과를 분류 폴더에 저장하고 요약을 돌려준다."""
    path = result.source_path
    outcome = FileOutcome(
        index=index,
        file_name=path.name,
        status=result.status,
        numbering=result.numbering,
        numbering_score=result.numbering_score,
        correction_deg=result.correction_deg,
        angle_basis=result.angle_basis,
        reasons=list(result.reasons),
        notes=list(result.notes),
        elapsed_sec=result.elapsed_sec,
        error_detail=result.error_detail,
    )
    folder = result_dir / result.status
    try:
        # CASE 1: 처리 결과 이미지가 있음 (완료·검수필요) → 원래 파일명으로 저장
        if result.output_bgr is not None:
            output_path = unique_path(folder / path.name)
            save_image(output_path, result.output_bgr, source_info)
            outcome.output_path = str(output_path)

        # CASE 2: 검수필요·오류 → 확인용 이미지(또는 오류 내용 글)도 남긴다
        if result.status != STATUS_DONE:
            # CASE 2-1: 원본을 읽었음 → 검출 결과를 그린 확인용 이미지
            if original_bgr is not None:
                review = make_review_image(original_bgr, result.geometry, f"[{result.status}] {path.name}", review_lines(result), settings.review_image_size)
                review_path = unique_path(folder / f"{path.stem}_확인용.jpg")
                save_jpeg_preview(review_path, review)
                outcome.review_image_path = str(review_path)
            # CASE 2-2: 원본조차 읽지 못함 → 오류 내용을 글 파일로
            else:
                text_path = unique_path(folder / f"{path.stem}_오류내용.txt")
                text_path.write_text("\n".join([path.name] + result.reasons), encoding="utf-8")
                outcome.review_image_path = str(text_path)
    except Exception as error:  # 저장 실패 (디스크 공간 부족, 권한 등)
        outcome.status = STATUS_ERROR
        outcome.reasons.append(f"저장 실패: {error}")
    return outcome


# ---- 여러 파일 동시 처리용 작업 프로세스 ----
_worker_reader = None


def _init_worker(ocr_threads: int) -> None:
    """작업 프로세스마다 OCR 엔진을 하나씩 준비한다."""
    global _worker_reader
    _worker_reader = NumberingReader(threads=ocr_threads)


def _work(path_text: str, result_dir_text: str, settings: Settings, index: int) -> FileOutcome:
    """작업 프로세스에서 파일 1장을 처리하고 저장한다 (큰 이미지를 주고받지 않도록 저장까지 여기서 한다)."""
    result, original_bgr, source_info = process_file(Path(path_text), settings, _worker_reader)
    return save_outcome(result, original_bgr, source_info, Path(result_dir_text), settings, index)


def label_duplicates(outcomes: list) -> dict:
    """같은 넘버링이 여러 파일에서 나오면 두 번째부터 (2), (3)… 을 붙이고, 중복 목록을 돌려준다."""
    seen = Counter()
    groups = defaultdict(list)
    for outcome in sorted(outcomes, key=lambda item: item.index):
        # CASE: 넘버링 미인식 → 표시 없음
        if not outcome.numbering:
            outcome.numbering_label = ""
            continue
        seen[outcome.numbering] += 1
        groups[outcome.numbering].append(outcome.file_name)
        count = seen[outcome.numbering]
        # CASE 1: 처음 나온 번호
        if count == 1:
            outcome.numbering_label = outcome.numbering
        # CASE 2: 이미 나온 번호 → (2), (3)…
        else:
            outcome.numbering_label = f"{outcome.numbering} ({count})"
    return {number: names for number, names in groups.items() if len(names) > 1}


def find_missing_numbers(outcomes: list, limit: int = 200) -> list:
    """인식된 넘버링(하이픈 앞 번호) 사이에서 빠진 번호를 찾는다."""
    numbers = {}
    for outcome in outcomes:
        # CASE: 넘버링 미인식 파일은 빼고 검사
        if not outcome.numbering:
            continue
        main = outcome.numbering.split("-")[0]
        numbers[int(main)] = len(main)
    # CASE: 번호가 2개 미만 → 비교할 수 없음
    if len(numbers) < 2:
        return []
    width = Counter(numbers.values()).most_common(1)[0][0]
    low, high = min(numbers), max(numbers)
    # CASE 1: 빠진 번호가 처리한 파일 수보다 훨씬 많음 → 연속된 번호 묶음이 아니라고 보고 검사하지 않는다
    if (high - low + 1) - len(numbers) > max(10, len(numbers)):
        return []
    # CASE 2: 연속된 번호 묶음 → 빠진 번호를 돌려준다
    missing = [str(number).zfill(width) for number in range(low, high + 1) if number not in numbers]
    return missing[:limit]


def relative_location(file_path: str, base: Path) -> str:
    """결과표에 적을 저장 위치 (결과 폴더 기준 상대 경로)."""
    # CASE: 저장된 파일이 없음
    if not file_path:
        return ""
    try:
        return str(Path(file_path).relative_to(base))
    except ValueError:
        return file_path


def write_csv(path: Path, outcomes: list) -> None:
    """파일별 결과표를 CSV(엑셀에서 열림)로 쓴다."""
    with open(path, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["순번", "파일명", "결과", "넘버링", "넘버링 확신도", "보정 각도(°)", "기울기 기준", "사유", "참고", "저장 위치"])
        for outcome in sorted(outcomes, key=lambda item: item.index):
            writer.writerow([
                outcome.index,
                outcome.file_name,
                outcome.status,
                outcome.numbering_label,
                f"{outcome.numbering_score:.2f}" if outcome.numbering else "",
                "" if outcome.correction_deg is None else f"{outcome.correction_deg:+.2f}",
                outcome.angle_basis,
                " / ".join(outcome.reasons),
                " / ".join(outcome.notes),
                relative_location(outcome.output_path or outcome.review_image_path, path.parent),
            ])


def write_log(path: Path, outcomes: list, settings_messages: list | None = None) -> None:
    """적용한 설정과 오류 상세 내용을 기록한다 (결과 폴더 안에만 저장)."""
    lines = ["[적용한 설정]"]
    # CASE 1: settings.txt로 바꾼 설정이나 잘못된 줄이 있음
    if settings_messages:
        lines += settings_messages
    # CASE 2: 기본 설정 그대로
    else:
        lines.append("기본 설정")
    lines += ["", "[오류 상세]"]
    errors = []
    for outcome in sorted(outcomes, key=lambda item: item.index):
        # CASE: 오류가 난 파일만 기록
        if outcome.error_detail:
            errors += [f"[{outcome.index}] {outcome.file_name}", outcome.error_detail, ""]
    lines += errors if errors else ["오류 없음"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def default_worker_count() -> int:
    """동시에 처리할 파일 수: CPU 코어 수보다 하나 적게 (화면이 멈추지 않도록), 최대 4."""
    return max(1, min(4, (os.cpu_count() or 2) - 1))


def run_batch(
    folder: Path,
    settings: Settings | None = None,
    workers: int | None = None,
    progress=None,
    cancel_event: threading.Event | None = None,
    settings_messages: list | None = None,
) -> BatchSummary:
    """폴더 안의 이미지를 모두 처리한다.

    progress(처리한 수, 전체 수, FileOutcome): 한 장 끝날 때마다 호출
    cancel_event: 설정되면 남은 파일 처리를 멈춘다
    settings_messages: settings.txt를 읽으며 나온 안내 문장 (처리기록.txt에 남긴다)
    """
    settings = settings or Settings()
    # 동시 처리 수: 직접 준 값 → 설정값(기본 1) → 설정값이 0이면 자동
    workers = workers or settings.worker_count or default_worker_count()
    images = list_images(folder)
    # CASE: 처리할 이미지가 없음 → 결과 폴더를 만들지 않고 알림
    if not images:
        raise ValueError("폴더에 이미지 파일(JPG, PNG, TIFF, BMP)이 없습니다")
    result_dir = create_result_dir(folder)
    outcomes = []
    cancelled = False
    total = len(images)

    # CASE 1: 한 번에 한 장씩 처리 (작업 프로세스 없이)
    if workers == 1:
        reader = NumberingReader()
        for index, path in enumerate(images, start=1):
            # CASE: 사용자가 취소함 → 남은 파일은 처리하지 않음
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            result, original_bgr, source_info = process_file(path, settings, reader)
            outcome = save_outcome(result, original_bgr, source_info, result_dir, settings, index)
            outcomes.append(outcome)
            # CASE: 진행률을 받을 곳이 있으면 알린다
            if progress:
                progress(len(outcomes), total, outcome)
    # CASE 2: 여러 장을 동시에 처리
    else:
        ocr_threads = max(1, (os.cpu_count() or 2) // workers)
        context = multiprocessing.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_init_worker, initargs=(ocr_threads,))
        futures = [executor.submit(_work, str(path), str(result_dir), settings, index) for index, path in enumerate(images, start=1)]
        collected = set()
        try:
            for future in as_completed(futures):
                outcome = future.result()
                collected.add(future)
                outcomes.append(outcome)
                # CASE: 진행률을 받을 곳이 있으면 알린다
                if progress:
                    progress(len(outcomes), total, outcome)
                # CASE: 사용자가 취소함 → 남은 파일은 처리하지 않음
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    break
        finally:
            # 취소했으면 아직 시작하지 않은 파일은 건너뛰고, 처리 중이던 파일은 끝까지 기다린다
            executor.shutdown(wait=True, cancel_futures=True)
        for future in futures:
            # CASE: 취소 직전에 처리를 마친 파일도 결과에 넣는다
            if future not in collected and future.done() and not future.cancelled():
                outcomes.append(future.result())

    duplicates = label_duplicates(outcomes)
    missing = find_missing_numbers(outcomes)
    counts = {status: sum(outcome.status == status for outcome in outcomes) for status in STATUS_ORDER}
    write_csv(result_dir / "처리결과.csv", outcomes)
    write_log(result_dir / "처리기록.txt", outcomes, settings_messages)
    outcomes.sort(key=lambda item: item.index)
    return BatchSummary(
        result_dir=result_dir,
        outcomes=outcomes,
        counts=counts,
        duplicates=duplicates,
        missing_numbers=missing,
        cancelled=cancelled,
        settings_messages=list(settings_messages or []),
    )
