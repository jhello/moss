"""Main window of the moss GUI."""

from __future__ import annotations

import pickle
from typing import Optional

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtGui import QAction, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (
    QDockWidget,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QToolBar,
)

from sources.data.Case import Case
from sources.gui.ConsoleView import ConsoleView
from sources.gui.ModelTree import ModelTree
from sources.gui.PropertyView import PropertyView
from sources.gui.SolveWorker import SolveWorker
from sources.gui.Viewport3D import Viewport3D

APP_NAME = "moss"


class MossMainWindow(QMainWindow):
    """Simple CAD-style main window.

    Central widget: 3D model viewport.
    Top: menu bar + common tool bar.
    Left dock: model structure tree.
    Right dock: object properties.
    Bottom dock: console.
    """

    def __init__(self, case: Optional[Case] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"{APP_NAME} - 图形用户界面 (GUI)")
        self.resize(1400, 900)

        self.case: Case = case or Case(case_id="untitled", description="")
        self.current_path: Optional[str] = None

        self._thread_pool = QThreadPool(self)
        self._solve_running = False

        self._build_central_viewport()
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._build_statusbar()
        self._connect_signals()

        self.set_case(self.case)
        self.console.append_line("moss GUI 已启动。输入命令或使用菜单/工具栏操作。")

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _build_central_viewport(self) -> None:
        self.viewport = Viewport3D(self)
        self.setCentralWidget(self.viewport)

    def _build_docks(self) -> None:
        # Left: model structure tree
        self.tree_dock = QDockWidget("模型结构 (Model Structure)", self)
        self.tree_dock.setObjectName("tree_dock")
        self.model_tree = ModelTree(self.tree_dock)
        self.tree_dock.setWidget(self.model_tree)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, self.tree_dock)
        self.model_tree.setMinimumWidth(220)

        # Right: object properties
        self.property_dock = QDockWidget("属性 (Properties)", self)
        self.property_dock.setObjectName("property_dock")
        self.property_view = PropertyView(self.property_dock)
        self.property_dock.setWidget(self.property_view)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.property_dock)
        self.property_view.setMinimumWidth(240)

        # Bottom: console
        self.console_dock = QDockWidget("控制台 (Console)", self)
        self.console_dock.setObjectName("console_dock")
        self.console = ConsoleView(self.console_dock)
        self.console_dock.setWidget(self.console)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.console_dock)

        # Corners: keep left/right full height; bottom spans under center.
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.setDockNestingEnabled(True)

    def _build_actions(self) -> None:
        self.action_new = QAction("新建 (&New)", self)
        self.action_new.setShortcut(QKeySequence.StandardKey.New)
        self.action_new.setStatusTip("新建空案例")
        self.action_new.triggered.connect(self.new_case)

        self.action_open = QAction("打开 (&Open)...", self)
        self.action_open.setShortcut(QKeySequence.StandardKey.Open)
        self.action_open.setStatusTip("打开已保存的案例")
        self.action_open.triggered.connect(self.open_case)

        self.action_save = QAction("保存 (&Save)", self)
        self.action_save.setShortcut(QKeySequence.StandardKey.Save)
        self.action_save.setStatusTip("保存当前案例")
        self.action_save.triggered.connect(self.save_case)

        self.action_save_as = QAction("另存为 (Save &As)...", self)
        self.action_save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.action_save_as.triggered.connect(lambda: self.save_case(save_as=True))

        self.action_exit = QAction("退出 (&Exit)", self)
        self.action_exit.setShortcut(QKeySequence.StandardKey.Quit)
        self.action_exit.triggered.connect(self.close)

        self.action_fit_all = QAction("适应全部 (Fit &All)", self)
        self.action_fit_all.setShortcut(QKeySequence("F"))
        self.action_fit_all.setStatusTip("缩放视图以显示整个模型")
        self.action_fit_all.triggered.connect(self.viewport_fit_all)

        self.action_reset_view = QAction("重置视图 (&Reset View)", self)
        self.action_reset_view.setShortcut(QKeySequence("Ctrl+0"))
        self.action_reset_view.triggered.connect(self.viewport_reset_view)

        self.action_toggle_grid = QAction("显示网格 (&Grid)", self, checkable=True)
        self.action_toggle_grid.setChecked(True)
        self.action_toggle_grid.toggled.connect(self._toggle_grid)

        self.action_toggle_axes = QAction("显示坐标轴 (&Axes)", self, checkable=True)
        self.action_toggle_axes.setChecked(True)
        self.action_toggle_axes.toggled.connect(self._toggle_axes)

        self.action_toggle_labels = QAction("显示标签 (&Labels)", self, checkable=True)
        self.action_toggle_labels.setChecked(True)
        self.action_toggle_labels.toggled.connect(self._toggle_labels)

        self.action_solve = QAction("运行求解 (&Solve)", self)
        self.action_solve.setShortcut(QKeySequence("Ctrl+R"))
        self.action_solve.setStatusTip("运行 DarwinSolver 求解当前案例")
        self.action_solve.triggered.connect(self.run_solver)

        self.action_clear_console = QAction("清空控制台 (Clear Console)", self)
        self.action_clear_console.triggered.connect(self.console.clear_output)

        self.action_about = QAction("关于 (&About)", self)
        self.action_about.triggered.connect(self.show_about)

    def _build_menus(self) -> None:
        bar = self.menuBar()

        file_menu = bar.addMenu("文件 (&File)")
        file_menu.addAction(self.action_new)
        file_menu.addAction(self.action_open)
        file_menu.addSeparator()
        file_menu.addAction(self.action_save)
        file_menu.addAction(self.action_save_as)
        file_menu.addSeparator()
        file_menu.addAction(self.action_exit)

        view_menu = bar.addMenu("视图 (&View)")
        view_menu.addAction(self.action_fit_all)
        view_menu.addAction(self.action_reset_view)
        view_menu.addSeparator()
        view_menu.addAction(self.action_toggle_grid)
        view_menu.addAction(self.action_toggle_axes)
        view_menu.addAction(self.action_toggle_labels)
        view_menu.addSeparator()
        # Dock toggle actions (created by QDockWidget).
        view_menu.addAction(self.tree_dock.toggleViewAction())
        view_menu.addAction(self.property_dock.toggleViewAction())
        view_menu.addAction(self.console_dock.toggleViewAction())
        view_menu.addSeparator()
        view_menu.addAction(self.action_clear_console)

        solve_menu = bar.addMenu("求解 (&Solve)")
        solve_menu.addAction(self.action_solve)

        help_menu = bar.addMenu("帮助 (&Help)")
        help_menu.addAction(self.action_about)

    def _build_toolbar(self) -> None:
        self.toolbar = QToolBar("常用工具栏 (Common)", self)
        self.toolbar.setObjectName("common_toolbar")
        self.toolbar.setMovable(True)
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar)

        self.toolbar.addAction(self.action_new)
        self.toolbar.addAction(self.action_open)
        self.toolbar.addAction(self.action_save)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.action_fit_all)
        self.toolbar.addAction(self.action_reset_view)
        self.toolbar.addAction(self.action_toggle_grid)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.action_solve)
        self.toolbar.addSeparator()
        self.toolbar.addAction(self.action_clear_console)

    def _build_statusbar(self) -> None:
        self.status = QStatusBar(self)
        self.setStatusBar(self.status)
        self.status.showMessage("就绪")

    def _connect_signals(self) -> None:
        self.model_tree.node_selected.connect(self._on_tree_selected)
        self.viewport.selection_changed.connect(self._on_viewport_selected)

    # ------------------------------------------------------------------
    # Case management
    # ------------------------------------------------------------------
    def set_case(self, case: Case) -> None:
        self.case = case
        self.model_tree.set_case(case)
        self.viewport.set_case(case)
        self.property_view.show_object(case, title=f"案例 (Case) {case.case_id}")
        self._update_console_namespace()
        self._update_title()

    def new_case(self) -> None:
        self.current_path = None
        self.set_case(Case(case_id="untitled", description=""))
        self.console.append_line("已新建空案例。")
        self.status.showMessage("新建案例", 3000)

    def open_case(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "打开案例", "", "moss 案例 (*.moss *.pkl);;所有文件 (*)")
        if not path:
            return
        try:
            with open(path, "rb") as fh:
                case = pickle.load(fh)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "打开失败", f"无法加载案例:\n{exc}")
            self.console.append_line(f"打开失败: {exc}", kind="error")
            return
        if not isinstance(case, Case):
            QMessageBox.critical(self, "打开失败", "文件不是有效的 moss Case。")
            return
        self.current_path = path
        self.set_case(case)
        self.console.append_line(f"已打开: {path}")
        self.status.showMessage(f"已打开 {path}", 3000)

    def save_case(self, save_as: bool = False) -> None:
        path = self.current_path
        if save_as or not path:
            path, _ = QFileDialog.getSaveFileName(
                self, "保存案例", "untitled.moss", "moss 案例 (*.moss);;所有文件 (*)")
            if not path:
                return
        try:
            with open(path, "wb") as fh:
                pickle.dump(self.case, fh)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "保存失败", f"无法保存案例:\n{exc}")
            self.console.append_line(f"保存失败: {exc}", kind="error")
            return
        self.current_path = path
        self._update_title()
        self.console.append_line(f"已保存: {path}")
        self.status.showMessage(f"已保存 {path}", 3000)

    def _update_title(self) -> None:
        name = self.current_path or (self.case.case_id if self.case else "untitled")
        self.setWindowTitle(f"{APP_NAME} - {name}")

    def _update_console_namespace(self) -> None:
        self.console.namespace.update({
            "app": self,
            "window": self,
            "case": self.case,
            "viewport": self.viewport,
            "model_tree": self.model_tree,
            "console": self.console,
        })

    # ------------------------------------------------------------------
    # Solving
    # ------------------------------------------------------------------
    def run_solver(self) -> None:
        if self._solve_running:
            self.console.append_line("求解正在进行中……", kind="warning")
            return
        if self.case is None:
            return
        self._solve_running = True
        self.action_solve.setEnabled(False)
        self.status.showMessage("求解中……")
        self.console.append_line("开始求解 (DarwinSolver)……")

        worker = SolveWorker(self.case, params={})
        worker.signals.finished.connect(self._on_solve_finished)
        worker.signals.failed.connect(self._on_solve_failed)
        self._thread_pool.start(worker)

    def _on_solve_finished(self, solver) -> None:
        self._solve_running = False
        self.action_solve.setEnabled(True)
        status = solver.get_status().name if solver is not None else "UNKNOWN"
        msg = (f"求解完成: {status}, 迭代 {getattr(solver, 'iterations', 0)}, "
               f"final_score={getattr(solver, 'final_score', None)}")
        self.console.append_line(msg)
        self.status.showMessage(msg, 5000)
        # Model may have been mutated by the solver; refresh views.
        self.model_tree.rebuild()
        self.viewport.rebuild_scene(self.case)
        self._update_console_namespace()

    def _on_solve_failed(self, traceback_text: str) -> None:
        self._solve_running = False
        self.action_solve.setEnabled(True)
        self.console.append_line("求解失败:\n" + traceback_text, kind="error")
        self.status.showMessage("求解失败", 5000)

    # ------------------------------------------------------------------
    # Selection sync
    # ------------------------------------------------------------------
    def _on_tree_selected(self, obj: object) -> None:
        if isinstance(obj, Case):
            self.property_view.show_object(obj, title=f"案例 (Case) {obj.case_id}")
        else:
            self.property_view.show_object(obj)
        self.viewport.set_selected(obj)

    def _on_viewport_selected(self, obj: object) -> None:
        self.property_view.show_object(obj)
        self.model_tree.select_object(obj)

    # ------------------------------------------------------------------
    # View toggles
    # ------------------------------------------------------------------
    def viewport_fit_all(self) -> None:
        self.viewport.fit_all()

    def viewport_reset_view(self) -> None:
        self.viewport.reset_view()

    def _toggle_grid(self, checked: bool) -> None:
        self.viewport.show_grid = checked
        self.viewport.update()

    def _toggle_axes(self, checked: bool) -> None:
        self.viewport.show_axes = checked
        self.viewport.update()

    def _toggle_labels(self, checked: bool) -> None:
        self.viewport.show_labels = checked
        self.viewport.update()

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------
    def show_about(self) -> None:
        QMessageBox.about(
            self, f"关于 {APP_NAME}",
            f"<h3>{APP_NAME}</h3>"
            "<p>Solving engineering problems with evolutionary biology principles.</p>"
            "<p>简单主窗口 GUI:3D 视图 + 模型结构树 + 属性视图 + 控制台。</p>"
            "<p>基于 PySide6 (Qt)。</p>",
        )

    # ------------------------------------------------------------------
    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        self._thread_pool.waitForDone(2000)
        super().closeEvent(event)
