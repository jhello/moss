"""Console view (bottom dock).

Shows application output (including ``print`` from any thread, e.g. the
solver), captures ``sys.stdout`` / ``sys.stderr`` when installed, and
offers a small input line that evaluates Python in a shared namespace.
"""

from __future__ import annotations

import sys
import traceback
from typing import Any, Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class QtStream(QObject):
    """File-like object forwarding writes to a Qt signal (thread-safe)."""

    text_written = Signal(str)

    def __init__(self, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self.encoding = "utf-8"
        self.errors = None

    # file-like API -----------------------------------------------------
    def write(self, text: str) -> int:
        s = str(text)
        if s:
            self.text_written.emit(s)
        return len(s)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:  # noqa: D401
        pass

    def isatty(self) -> bool:
        return False

    def writable(self) -> bool:
        return True

    def readable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return False


class ConsoleView(QWidget):
    """Console output + command input."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        mono = QFont("Monospace")
        mono.setStyleHint(QFont.StyleHint.TypeWriter)
        mono.setPointSize(9)

        self.output = QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setFont(mono)
        self.output.setMaximumBlockCount(10000)
        self.output.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)

        self.prompt_label = QLabel(">>>")
        self.prompt_label.setFont(mono)
        self.input = QLineEdit()
        self.input.setFont(mono)
        self.input.setPlaceholderText("输入 Python 命令 (Enter 执行)")
        self.input.returnPressed.connect(self._on_enter)
        self.clear_button = QPushButton("清空 (Clear)")
        self.clear_button.clicked.connect(self.clear_output)

        input_row = QHBoxLayout()
        input_row.setContentsMargins(0, 0, 0, 0)
        input_row.addWidget(self.prompt_label)
        input_row.addWidget(self.input, 1)
        input_row.addWidget(self.clear_button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self.output, 1)
        layout.addLayout(input_row)

        # Namespace for console commands; MainWindow injects app/window/case.
        self.namespace: dict[str, Any] = {"__name__": "__console__"}
        self.namespace["print"] = print

        # stdout/stderr redirection
        self.stdout_stream = QtStream()
        self.stderr_stream = QtStream()
        self.stdout_stream.text_written.connect(
            self.append_raw, Qt.ConnectionType.QueuedConnection)
        self.stderr_stream.text_written.connect(
            self.append_raw, Qt.ConnectionType.QueuedConnection)

        self._history: list[str] = []
        self._history_index = 0

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------
    def append_raw(self, text: str) -> None:
        """Append raw text exactly as received."""
        if not text:
            return
        cursor = self.output.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self.output.setTextCursor(cursor)
        self.output.ensureCursorVisible()

    def append_line(self, text: str, kind: str = "info") -> None:
        """Append a whole line. ``kind`` in {info, warning, error, input}."""
        prefix = {"warning": "警告: ", "error": "错误: "}.get(kind, "")
        self.append_raw(prefix + text + "\n")

    def clear_output(self) -> None:
        self.output.clear()

    # ------------------------------------------------------------------
    # stdout/stderr capture
    # ------------------------------------------------------------------
    def install_stream_capture(self) -> tuple[object, object]:
        """Redirect sys.stdout/sys.stderr to this console. Returns originals."""
        original_out, original_err = sys.stdout, sys.stderr
        sys.stdout = self.stdout_stream
        sys.stderr = self.stderr_stream
        return original_out, original_err

    def restore_stream_capture(self, originals: tuple[object, object]) -> None:
        sys.stdout, sys.stderr = originals

    # ------------------------------------------------------------------
    # Command input
    # ------------------------------------------------------------------
    def _on_enter(self) -> None:
        command = self.input.text()
        self.input.clear()
        if not command.strip():
            return
        self._history.append(command)
        self._history_index = len(self._history)
        self.append_raw(">>> " + command + "\n")
        self.execute(command)

    def execute(self, command: str) -> None:
        """Execute a Python command in the console namespace."""
        namespace = self.namespace
        namespace.setdefault("print", print)
        try:
            code = compile(command, "<console>", "exec")
            exec(code, namespace)
        except Exception:
            self.append_raw(traceback.format_exc())
