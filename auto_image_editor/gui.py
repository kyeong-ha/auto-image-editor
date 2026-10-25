"""프로그램 화면.

- 폴더를 고르고 [시작]을 누르면 폴더 안 이미지를 모두 처리한다.
- 처리하는 동안 진행률과 파일별 결과를 표에 보여 준다.
- 끝나면 결과 요약을 보여 주고, 넘버링을 인식하지 못한 파일이 있으면 별도 안내창을 띄운다.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

from PySide6.QtCore import QThread, QUrl, Qt, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .batch_runner import BatchSummary, FileOutcome, run_batch
from .settings import STATUS_DONE, STATUS_ERROR, STATUS_REVIEW, load_settings

STATUS_COLORS = {
    STATUS_DONE: QColor(220, 245, 220),
    STATUS_REVIEW: QColor(255, 243, 200),
    STATUS_ERROR: QColor(255, 215, 215),
}
FILTER_ALL = "전체 보기"
FILTER_NO_NUMBERING = "넘버링 미인식만"
TABLE_COLUMNS = ["순번", "파일명", "결과", "넘버링", "보정 각도", "사유 / 참고"]


def open_path(path: str) -> None:
    """파일이나 폴더를 Windows 기본 프로그램으로 연다."""
    # CASE: 경로가 있을 때만 연다
    if path:
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))


class BatchWorker(QThread):
    """화면이 멈추지 않도록 일괄 처리를 별도 스레드에서 실행한다."""

    file_done = Signal(int, int, object)  # 처리한 수, 전체 수, FileOutcome
    finished_batch = Signal(object)  # BatchSummary
    failed = Signal(str)

    def __init__(self, folder: Path) -> None:
        super().__init__()
        self.folder = folder
        self.cancel_event = threading.Event()

    def run(self) -> None:
        """일괄 처리를 실행하고 결과를 신호로 알린다."""
        try:
            # 시작할 때마다 settings.txt를 다시 읽어, 프로그램을 다시 켜지 않아도 바꾼 설정이 적용되게 한다
            settings, settings_messages = load_settings()
            summary = run_batch(
                self.folder, settings, progress=self._report, cancel_event=self.cancel_event, settings_messages=settings_messages
            )
            self.finished_batch.emit(summary)
        except Exception as error:  # 폴더를 읽을 수 없거나 이미지가 없음 등
            self.failed.emit(str(error))

    def _report(self, done: int, total: int, outcome: FileOutcome) -> None:
        """한 장 끝날 때마다 화면에 알린다."""
        self.file_done.emit(done, total, outcome)


class OutcomeTable(QTableWidget):
    """파일별 결과 표. 행을 두 번 누르면 결과 이미지나 확인용 이미지를 연다."""

    def __init__(self) -> None:
        super().__init__(0, len(TABLE_COLUMNS))
        self.setHorizontalHeaderLabels(TABLE_COLUMNS)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeToContents)
        header.setSectionResizeMode(len(TABLE_COLUMNS) - 1, QHeaderView.Stretch)
        self.outcomes: list = []
        self.cellDoubleClicked.connect(self._open_row)

    def add_outcome(self, outcome: FileOutcome) -> None:
        """결과 한 줄을 추가한다."""
        self.outcomes.append(outcome)
        row = self.rowCount()
        self.insertRow(row)
        self._fill_row(row, outcome)

    def reload(self, outcomes: list, filter_name: str) -> None:
        """결과 목록 전체를 다시 그린다 (필터 적용)."""
        self.outcomes = list(outcomes)
        self.setRowCount(0)
        for outcome in self.outcomes:
            # CASE 1: 전체 보기
            if filter_name == FILTER_ALL:
                visible = True
            # CASE 2: 넘버링 미인식만
            elif filter_name == FILTER_NO_NUMBERING:
                visible = outcome.status != STATUS_ERROR and not outcome.numbering
            # CASE 3: 결과 분류별 보기
            else:
                visible = outcome.status == filter_name
            # CASE: 필터에 맞는 결과만 표에 넣는다
            if visible:
                row = self.rowCount()
                self.insertRow(row)
                self._fill_row(row, outcome)

    def _fill_row(self, row: int, outcome: FileOutcome) -> None:
        """표의 한 줄을 채운다."""
        numbering_text = outcome.numbering_label or outcome.numbering or "(미인식)"
        angle_text = "" if outcome.correction_deg is None else f"{outcome.correction_deg:+.2f}°"
        detail = " / ".join(outcome.reasons + outcome.notes)
        values = [str(outcome.index), outcome.file_name, outcome.status, numbering_text, angle_text, detail]
        color = STATUS_COLORS.get(outcome.status)
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setData(Qt.UserRole, outcome)
            # CASE: 분류별 배경색이 있으면 칠한다
            if color is not None:
                item.setBackground(QBrush(color))
            self.setItem(row, column, item)

    def _open_row(self, row: int, _column: int) -> None:
        """두 번 누른 행의 확인용 이미지(없으면 결과 이미지)를 연다."""
        item = self.item(row, 0)
        # CASE: 빈 줄
        if item is None:
            return
        outcome = item.data(Qt.UserRole)
        open_path(outcome.review_image_path or outcome.output_path)


class FileListDialog(QDialog):
    """파일 목록을 보여 주는 안내창 (넘버링 미인식 파일 등)."""

    def __init__(self, parent: QWidget, title: str, message: str, outcomes: list) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 420)
        layout = QVBoxLayout(self)
        label = QLabel(message)
        label.setWordWrap(True)
        layout.addWidget(label)
        table = OutcomeTable()
        for outcome in outcomes:
            table.add_outcome(outcome)
        layout.addWidget(table)
        hint = QLabel("파일을 두 번 누르면 확인용 이미지가 열립니다.")
        layout.addWidget(hint)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        buttons.accepted.connect(self.accept)
        layout.addWidget(buttons)


class MainWindow(QMainWindow):
    """프로그램 주 화면."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"스캔 문서 자동 자르기 {__version__}")
        self.resize(1000, 640)
        self.worker: BatchWorker | None = None
        self.summary: BatchSummary | None = None

        central = QWidget()
        layout = QVBoxLayout(central)

        folder_row = QHBoxLayout()
        folder_row.addWidget(QLabel("처리할 폴더"))
        self.folder_edit = QLineEdit()
        self.folder_edit.setReadOnly(True)
        self.folder_edit.setPlaceholderText("스캔 이미지가 들어 있는 폴더를 고르세요")
        folder_row.addWidget(self.folder_edit, stretch=1)
        self.choose_button = QPushButton("폴더 선택")
        self.choose_button.clicked.connect(self.choose_folder)
        folder_row.addWidget(self.choose_button)
        layout.addLayout(folder_row)

        guide = QLabel("원본 파일은 바뀌지 않습니다. 결과는 고른 폴더 안의 '결과_날짜_시간' 폴더에 "
                       "완료 / 검수필요 / 오류로 나뉘어 저장됩니다. 인터넷을 사용하지 않습니다.")
        guide.setWordWrap(True)
        layout.addWidget(guide)

        button_row = QHBoxLayout()
        self.start_button = QPushButton("시작")
        self.start_button.setEnabled(False)
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("취소")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancel)
        self.open_result_button = QPushButton("결과 폴더 열기")
        self.open_result_button.setEnabled(False)
        self.open_result_button.clicked.connect(self.open_result_folder)
        self.filter_combo = QComboBox()
        self.filter_combo.addItems([FILTER_ALL, STATUS_DONE, STATUS_REVIEW, STATUS_ERROR, FILTER_NO_NUMBERING])
        self.filter_combo.currentTextChanged.connect(self.apply_filter)
        for widget in (self.start_button, self.cancel_button, self.open_result_button):
            button_row.addWidget(widget)
        button_row.addStretch(1)
        button_row.addWidget(QLabel("보기"))
        button_row.addWidget(self.filter_combo)
        layout.addLayout(button_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        self.status_label = QLabel("폴더를 고른 뒤 [시작]을 누르세요.")
        layout.addWidget(self.status_label)

        self.table = OutcomeTable()
        layout.addWidget(self.table, stretch=1)
        layout.addWidget(QLabel("표의 줄을 두 번 누르면 확인용 이미지(검수필요·오류) 또는 결과 이미지가 열립니다."))
        self.setCentralWidget(central)

    def choose_folder(self) -> None:
        """처리할 폴더를 고른다."""
        folder = QFileDialog.getExistingDirectory(self, "스캔 이미지 폴더 선택")
        # CASE: 폴더를 골랐음 (취소하면 빈 문자열)
        if folder:
            self.folder_edit.setText(folder)
            self.start_button.setEnabled(True)

    def start(self) -> None:
        """일괄 처리를 시작한다."""
        folder = Path(self.folder_edit.text())
        # CASE: 폴더가 사라졌거나 잘못된 경로
        if not folder.is_dir():
            QMessageBox.warning(self, "폴더 오류", "폴더를 찾을 수 없습니다.")
            return
        self.table.setRowCount(0)
        self.table.outcomes = []
        self.summary = None
        self.progress_bar.setValue(0)
        self.status_label.setText("처리 준비 중… (처음에는 문자 인식 엔진을 준비하느라 조금 걸립니다)")
        self.set_running(True)
        self.worker = BatchWorker(folder)
        self.worker.file_done.connect(self.on_file_done)
        self.worker.finished_batch.connect(self.on_finished)
        self.worker.failed.connect(self.on_failed)
        self.worker.start()

    def cancel(self) -> None:
        """남은 파일 처리를 멈춘다 (처리 중인 파일은 끝까지 마친다)."""
        # CASE: 처리 중일 때만 취소
        if self.worker is not None:
            self.worker.cancel_event.set()
            self.cancel_button.setEnabled(False)
            self.status_label.setText("취소하는 중… 처리 중인 파일을 마무리하고 있습니다.")

    def set_running(self, running: bool) -> None:
        """처리 중 여부에 따라 버튼 상태를 바꾼다."""
        self.start_button.setEnabled(not running)
        self.choose_button.setEnabled(not running)
        self.cancel_button.setEnabled(running)
        self.open_result_button.setEnabled(not running and self.summary is not None)

    def on_file_done(self, done: int, total: int, outcome: FileOutcome) -> None:
        """한 장 처리가 끝났을 때 표와 진행률을 갱신한다."""
        self.progress_bar.setMaximum(total)
        self.progress_bar.setValue(done)
        self.status_label.setText(f"{done} / {total} 처리 중 — 방금 끝난 파일: {outcome.file_name} ({outcome.status})")
        self.table.add_outcome(outcome)

    def on_failed(self, message: str) -> None:
        """처리를 시작하지 못했을 때."""
        self.set_running(False)
        self.status_label.setText(message)
        QMessageBox.warning(self, "처리할 수 없음", message)

    def on_finished(self, summary: BatchSummary) -> None:
        """모든 처리가 끝났을 때 결과 요약과 안내창을 보여 준다."""
        self.summary = summary
        self.set_running(False)
        self.apply_filter(self.filter_combo.currentText())
        counts = summary.counts
        state = "취소됨" if summary.cancelled else "완료"
        self.status_label.setText(
            f"처리 {state}: 완료 {counts[STATUS_DONE]}장, 검수필요 {counts[STATUS_REVIEW]}장, 오류 {counts[STATUS_ERROR]}장 — 결과 폴더: {summary.result_dir}"
        )
        self.show_summary(summary)
        # CASE: 넘버링 미인식 파일이 있음 → 별도 안내창
        if summary.unrecognized:
            FileListDialog(
                self,
                "넘버링 미인식 파일",
                f"넘버링을 인식하지 못한 파일이 {len(summary.unrecognized)}장 있습니다. "
                "이 파일들은 '검수필요' 폴더에 확인용 이미지와 함께 저장되었습니다.",
                summary.unrecognized,
            ).exec()

    def show_summary(self, summary: BatchSummary) -> None:
        """처리 결과 요약창 (같은 번호, 빠진 번호 포함)."""
        counts = summary.counts
        lines = [
            f"완료: {counts[STATUS_DONE]}장",
            f"검수필요: {counts[STATUS_REVIEW]}장",
            f"오류: {counts[STATUS_ERROR]}장",
            f"넘버링 미인식: {len(summary.unrecognized)}장",
            "",
        ]
        # CASE: 같은 넘버링이 있음
        if summary.duplicates:
            lines.append("같은 넘버링이 여러 파일에서 나왔습니다 (표에는 두 번째부터 (2), (3)으로 표시):")
            for number, names in summary.duplicates.items():
                lines.append(f"  {number}: {', '.join(names)}")
            lines.append("")
        # CASE: 빠진 번호가 있음
        if summary.missing_numbers:
            shown = ", ".join(summary.missing_numbers[:50])
            more = " …" if len(summary.missing_numbers) > 50 else ""
            lines.append(f"중간에 빠진 넘버링 ({len(summary.missing_numbers)}개): {shown}{more}")
            lines.append("")
        # CASE: settings.txt로 바꾼 설정이나 잘못 적힌 줄이 있음
        if summary.settings_messages:
            lines.append("settings.txt 적용 내용:")
            lines += [f"  {message}" for message in summary.settings_messages]
            lines.append("")
        lines.append(f"결과 폴더: {summary.result_dir}")

        dialog = QDialog(self)
        dialog.setWindowTitle("처리 결과")
        dialog.resize(640, 420)
        layout = QVBoxLayout(dialog)
        text = QTextEdit()
        text.setReadOnly(True)
        text.setPlainText("\n".join(lines))
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok)
        open_button = buttons.addButton("결과 폴더 열기", QDialogButtonBox.ActionRole)
        open_button.clicked.connect(self.open_result_folder)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        dialog.exec()

    def apply_filter(self, filter_name: str) -> None:
        """표에 보여 줄 결과를 고른다."""
        outcomes = self.summary.outcomes if self.summary is not None else list(self.table.outcomes)
        self.table.reload(outcomes, filter_name)

    def open_result_folder(self) -> None:
        """결과 폴더를 탐색기로 연다."""
        # CASE: 처리를 마친 뒤에만 결과 폴더가 있음
        if self.summary is not None:
            open_path(str(self.summary.result_dir))

    def closeEvent(self, event) -> None:
        """처리 중에 창을 닫으면 먼저 확인한다."""
        # CASE: 처리 중에 닫으려 함 → 확인
        if self.worker is not None and self.worker.isRunning():
            answer = QMessageBox.question(self, "처리 중", "처리 중입니다. 취소하고 닫을까요?")
            # CASE: [아니요] → 닫지 않음
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.cancel_event.set()
            self.worker.wait()
        event.accept()


def run_gui() -> int:
    """화면 프로그램을 실행한다."""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return app.exec()
