"""Application entry point for the moss GUI."""

from __future__ import annotations

import sys
from typing import Optional

from sources.data.Case import Case


def _import_qt():
    try:
        from PySide6.QtCore import Qt  # noqa: F401
        from PySide6.QtWidgets import QApplication  # noqa: F401
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "PySide6 is required for the moss GUI.\n"
            "Install it into your environment, e.g.:\n"
            "    pip install PySide6\n"
            f"(original error: {exc})"
        ) from exc


def create_app(argv: Optional[list[str]] = None, case: Optional[Case] = None):
    """Create (or reuse) a QApplication and a MossMainWindow.

    Returns ``(app, window)``. The window is not shown yet.
    """
    _import_qt()
    from PySide6.QtWidgets import QApplication

    from sources.gui.MainWindow import MossMainWindow

    app = QApplication.instance() or QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName("moss")
    app.setOrganizationName("moss")
    window = MossMainWindow(case=case)
    return app, window


def run(argv: Optional[list[str]] = None, case: Optional[Case] = None) -> int:
    """Create the application, show the main window and run the event loop."""
    app, window = create_app(argv, case=case)

    # Capture stdout/stderr into the console view.
    originals = window.console.install_stream_capture()
    try:
        window.show()
        window.console.append_line("moss GUI ready.")
        exit_code = app.exec()
    finally:
        window.console.restore_stream_capture(originals)
    return int(exit_code)
