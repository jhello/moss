"""Smoke tests for the Qt widgets (offscreen platform)."""

import os

import pytest

pytest.importorskip("PySide6", reason="PySide6 not installed")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication  # noqa: E402

from sources.data.Case import Case  # noqa: E402
from sources.data.topo.Solid import Solid  # noqa: E402
from sources.data.topo.Vertex import Vertex  # noqa: E402
from sources.geometry.Point import Point  # noqa: E402
from sources.gui.MainWindow import MossMainWindow  # noqa: E402


@pytest.fixture(scope="module")
def app():
    instance = QApplication.instance() or QApplication([])
    yield instance


def _demo_case() -> Case:
    case = Case(case_id="demo", description="smoke")
    solid = Solid()
    solid.add_vertex(Vertex(Point(0.0, 0.0, 0.0)))
    solid.add_vertex(Vertex(Point(1.0, 0.0, 0.0)))
    case.add_solid(solid)
    return case


def test_main_window_layout(app):
    window = MossMainWindow(case=_demo_case())
    try:
        # Central 3D viewport
        assert window.centralWidget() is window.viewport
        # Top menu bar
        assert window.menuBar() is not None
        assert len(window.menuBar().actions()) >= 4
        # Common toolbar
        assert window.toolbar is not None
        assert len(window.toolbar.actions()) > 0
        # Left model tree, right properties, bottom console docks
        from PySide6.QtCore import Qt
        assert window.tree_dock is not None
        assert window.model_tree.topLevelItemCount() >= 1
        assert window.property_dock is not None
        assert window.console_dock is not None
        assert window.dockWidgetArea(window.tree_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
        assert window.dockWidgetArea(window.property_dock) == Qt.DockWidgetArea.RightDockWidgetArea
        assert window.dockWidgetArea(window.console_dock) == Qt.DockWidgetArea.BottomDockWidgetArea
        # 3D scene populated
        assert len(window.viewport.scene.points) == 2
        # Console capture works
        window.console.append_raw("hello console\n")
        assert "hello console" in window.console.output.toPlainText()
    finally:
        window.close()


def test_viewport_render_smoke(app):
    window = MossMainWindow(case=_demo_case())
    try:
        window.show()
        app.processEvents()
        image = window.viewport.grab()  # force paintEvent
        assert image.width() > 0 and image.height() > 0
    finally:
        window.close()


def test_console_command_execution(app):
    window = MossMainWindow(case=_demo_case())
    try:
        window.console.execute("result_marker = 1 + 1")
        assert window.console.namespace["result_marker"] == 2
        assert "case" in window.console.namespace
    finally:
        window.close()
