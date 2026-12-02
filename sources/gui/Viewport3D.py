"""Software-rendered 3D model viewport.

A plain ``QWidget`` that renders the scene with ``QPainter``; no OpenGL
context is required, which keeps the GUI portable. Supports orbit / pan /
zoom with the mouse, click-picking of model points, and fit-to-view.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QWheelEvent,
)
from PySide6.QtWidgets import QSizePolicy, QWidget

from sources.gui.ModelAdapter import SceneData, ScenePoint, scene_from_case
from sources.gui.OrbitCamera import OrbitCamera

BG_COLOR = QColor(245, 246, 248)
GRID_COLOR = QColor(205, 208, 214)
GRID_AXIS_COLOR = QColor(170, 175, 185)
AXIS_X_COLOR = QColor(214, 69, 65)
AXIS_Y_COLOR = QColor(76, 175, 80)
AXIS_Z_COLOR = QColor(66, 133, 244)
POINT_COLOR = QColor(30, 120, 220)
SELECTED_COLOR = QColor(255, 193, 7)
TEXT_COLOR = QColor(60, 60, 66)

PICK_RADIUS_PX = 10.0


class Viewport3D(QWidget):
    """3D model display area."""

    selection_changed = Signal(object)   # selected source object or None
    camera_changed = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.camera = OrbitCamera()
        self.scene = SceneData()
        self.show_grid = True
        self.show_axes = True
        self.show_labels = True
        self.show_frames = True
        self._selected_obj: object = None
        self._projected: list[tuple[float, float, float, ScenePoint]] = []

        # Mouse interaction state
        self._press_pos: Optional[QPointF] = None
        self._last_pos: Optional[QPointF] = None
        self._dragging = False
        self._drag_button = Qt.MouseButton.NoButton
        self._drag_moved = False

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(200, 150)
        self.setAutoFillBackground(False)

    # ------------------------------------------------------------------
    # Scene management
    # ------------------------------------------------------------------
    def set_case(self, case) -> None:
        """Rebuild the scene from a moss Case and refit the camera."""
        self.scene = scene_from_case(case)
        self.fit_all()

    def set_scene(self, scene: SceneData) -> None:
        self.scene = scene
        self.update()

    def rebuild_scene(self, case) -> None:
        self.scene = scene_from_case(case)
        self.update()

    def set_selected(self, obj: object) -> None:
        if obj is not self._selected_obj:
            self._selected_obj = obj
            self.update()

    def selected_object(self) -> object:
        return self._selected_obj

    # ------------------------------------------------------------------
    # Camera controls
    # ------------------------------------------------------------------
    def fit_all(self) -> None:
        self.camera.fit(self.scene.all_points())
        self.update()
        self.camera_changed.emit()

    def reset_view(self) -> None:
        self.camera.reset()
        self.update()
        self.camera_changed.emit()

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), BG_COLOR)

        w = float(self.width())
        h = float(self.height())
        if w < 2 or h < 2:
            painter.end()
            return

        if self.show_grid:
            self._paint_grid(painter, w, h)
        if self.show_axes:
            self._paint_world_axes(painter, w, h)
        self._paint_scene(painter, w, h)
        self._paint_overlay_text(painter)
        painter.end()

    # -- grid -----------------------------------------------------------
    def _grid_extent(self) -> tuple[float, int]:
        """Grid half-size and divisions based on scene bounds."""
        pts = self.scene.all_points()
        if pts.shape[0] == 0:
            return 5.0, 10
        span = float(np.max(np.ptp(pts, axis=0))) if pts.shape[0] else 1.0
        center_dist = float(np.max(np.linalg.norm(pts, axis=1))) if pts.shape[0] else 1.0
        raw = max(span, center_dist, 1.0)
        # Round extent up to a power-of-ten-ish "nice" number.
        exponent = np.floor(np.log10(raw))
        nice = float(10.0 ** exponent)
        extent = max(nice * np.ceil(raw / nice), nice)
        divisions = 10
        return extent, divisions

    def _paint_grid(self, painter: QPainter, w: float, h: float) -> None:
        extent, divisions = self._grid_extent()
        step = 2.0 * extent / divisions
        pen = QPen(GRID_COLOR, 1.0)
        pen.setCosmetic(True)
        painter.setPen(pen)
        for i in range(divisions + 1):
            v = -extent + i * step
            # Lines parallel to X axis (varying Y)
            self._draw_world_segment(painter, np.array([-extent, v, 0.0]),
                                     np.array([extent, v, 0.0]), w, h)
            # Lines parallel to Y axis (varying X)
            self._draw_world_segment(painter, np.array([v, -extent, 0.0]),
                                     np.array([v, extent, 0.0]), w, h)

    def _paint_world_axes(self, painter: QPainter, w: float, h: float) -> None:
        extent, _ = self._grid_extent()
        origin = np.zeros(3)
        axes = [
            (np.array([extent, 0.0, 0.0]), AXIS_X_COLOR, "X"),
            (np.array([0.0, extent, 0.0]), AXIS_Y_COLOR, "Y"),
            (np.array([0.0, 0.0, extent]), AXIS_Z_COLOR, "Z"),
        ]
        font = QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        painter.setFont(font)
        for end, color, name in axes:
            pen = QPen(color, 1.6)
            pen.setCosmetic(True)
            painter.setPen(pen)
            projected = self.camera.project_segment(origin, end, w, h)
            if projected is not None:
                (x0, y0), (x1, y1) = projected
                painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))
                painter.setPen(QPen(color))
                painter.drawText(QPointF(x1 + 4.0, y1 - 4.0), name)

    def _draw_world_segment(self, painter: QPainter, a: np.ndarray,
                            b: np.ndarray, w: float, h: float) -> None:
        projected = self.camera.project_segment(a, b, w, h)
        if projected is not None:
            (x0, y0), (x1, y1) = projected
            painter.drawLine(QPointF(x0, y0), QPointF(x1, y1))

    # -- scene ----------------------------------------------------------
    def _paint_scene(self, painter: QPainter, w: float, h: float) -> None:
        # Segments (coordinate frames, constraints, ...)
        for seg in self.scene.segments:
            if seg.kind == "frame" and not self.show_frames:
                continue
            pen = QPen(QColor(*seg.color), seg.width)
            pen.setCosmetic(True)
            if seg.dashed:
                pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            self._draw_world_segment(painter, seg.a, seg.b, w, h)

        # Points, back-to-front.
        projected = self.camera.project(
            np.array([p.position for p in self.scene.points], dtype=float).reshape(-1, 3),
            w, h,
        ) if self.scene.points else []
        self._projected = []
        drawable: list[tuple[float, float, float, ScenePoint]] = []
        for point, proj in zip(self.scene.points, projected):
            if proj is None:
                continue
            sx, sy, depth = proj
            self._projected.append((sx, sy, depth, point))
            drawable.append((sx, sy, depth, point))
        drawable.sort(key=lambda item: -item[2])  # far first

        label_font = QFont(self.font())
        label_font.setPointSize(8)
        painter.setFont(label_font)
        radius = 4.0
        for sx, sy, _depth, point in drawable:
            selected = point.obj is not None and point.obj is self._selected_obj
            color = QColor(*point.color)
            if selected:
                # Selection ring + emphasis.
                painter.setPen(QPen(SELECTED_COLOR, 2.0))
                painter.setBrush(QBrush(Qt.BrushStyle.NoBrush))
                painter.drawEllipse(QPointF(sx, sy), radius + 4.0, radius + 4.0)
                painter.setPen(QPen(QColor(40, 40, 40), 1.0))
                painter.setBrush(QBrush(SELECTED_COLOR))
                painter.drawEllipse(QPointF(sx, sy), radius + 1.0, radius + 1.0)
            else:
                painter.setPen(QPen(color.darker(130), 1.0))
                painter.setBrush(QBrush(color))
                painter.drawEllipse(QPointF(sx, sy), radius, radius)
            if self.show_labels and point.label:
                painter.setPen(QPen(TEXT_COLOR))
                painter.drawText(QPointF(sx + radius + 3.0, sy - radius - 2.0), point.label)

    def _paint_overlay_text(self, painter: QPainter) -> None:
        painter.setPen(QPen(QColor(90, 90, 96)))
        font = QFont(self.font())
        font.setPointSize(8)
        painter.setFont(font)
        cam = self.camera
        text = (f"视图 (View)  方位 {cam.azimuth_deg:.0f}°  仰角 {cam.elevation_deg:.0f}°  "
                f"距离 {cam.distance:.3g}  |  {len(self.scene.points)} 点")
        painter.drawText(QRectF(8.0, 6.0, float(self.width()) - 16.0, 18.0),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)

    # ------------------------------------------------------------------
    # Mouse interaction
    # ------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._press_pos = event.position()
        self._last_pos = event.position()
        self._dragging = True
        self._drag_button = event.button()
        self._drag_moved = False

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._dragging or self._last_pos is None:
            return
        pos = event.position()
        dx = pos.x() - self._last_pos.x()
        dy = pos.y() - self._last_pos.y()
        self._last_pos = pos
        if abs(dx) > 0.0 or abs(dy) > 0.0:
            self._drag_moved = True

        buttons = event.buttons()
        pan_modifier = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        middle_or_right = bool(buttons & (Qt.MouseButton.MiddleButton | Qt.MouseButton.RightButton))
        left = bool(buttons & Qt.MouseButton.LeftButton)

        if middle_or_right or (left and pan_modifier):
            self.camera.pan(dx, dy, float(self.height()))
        elif left:
            self.camera.orbit(dx, dy)
        else:
            return
        self.update()
        self.camera_changed.emit()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if (self._dragging and event.button() == Qt.MouseButton.LeftButton
                and not self._drag_moved and self._press_pos is not None):
            self._pick(event.position())
        self._dragging = False
        self._drag_button = Qt.MouseButton.NoButton
        self._press_pos = None
        self._last_pos = None

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        delta = event.angleDelta().y()
        if delta == 0:
            return
        self.camera.zoom_wheel(float(delta))
        self.update()
        self.camera_changed.emit()

    # -- picking --------------------------------------------------------
    def _pick(self, pos: QPointF) -> None:
        best: Optional[ScenePoint] = None
        best_dist = PICK_RADIUS_PX
        for sx, sy, _depth, point in self._projected:
            dist = float(np.hypot(sx - pos.x(), sy - pos.y()))
            if dist <= best_dist:
                best_dist = dist
                best = point
        obj = best.obj if best is not None else None
        self._selected_obj = obj
        self.update()
        self.selection_changed.emit(obj)
