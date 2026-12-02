"""Model structure tree view (left dock)."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QTreeWidget,
    QTreeWidgetItem,
    QTreeWidgetItemIterator,
)

from sources.gui.ModelAdapter import TreeNode, node_for_case

OBJ_ROLE = Qt.ItemDataRole.UserRole
KIND_ROLE = Qt.ItemDataRole.UserRole + 1

KIND_COLORS = {
    "Case": QColor(40, 44, 52),
    "Solid": QColor(21, 101, 192),
    "Cartesian": QColor(94, 53, 177),
    "Vertex": QColor(2, 119, 189),
    "VertexVertexDistance": QColor(230, 126, 34),
    "VertexVertexCoincident": QColor(192, 57, 43),
    "Constraint": QColor(230, 126, 34),
}


class ModelTree(QTreeWidget):
    """Tree widget showing the structure of the current 3D model."""

    node_selected = Signal(object)   # emits the source object (or None)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setColumnCount(1)
        self.setHeaderLabels(["模型结构 (Model structure)"])
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setUniformRowHeights(True)
        self.setAnimated(False)
        self.itemSelectionChanged.connect(self._on_selection_changed)
        self._case = None

    # ------------------------------------------------------------------
    def set_case(self, case) -> None:
        self._case = case
        self.clear()
        if case is None:
            return
        root = self._add_node(None, node_for_case(case))
        root.setExpanded(True)
        for i in range(root.childCount()):
            root.child(i).setExpanded(True)

    def case(self):
        return self._case

    def rebuild(self) -> None:
        self.set_case(self._case)

    # ------------------------------------------------------------------
    def _add_node(self, parent: Optional[QTreeWidgetItem], node: TreeNode) -> QTreeWidgetItem:
        item = QTreeWidgetItem([node.label])
        item.setData(0, OBJ_ROLE, node.obj)
        item.setData(0, KIND_ROLE, node.kind)
        color = KIND_COLORS.get(node.kind)
        if color is not None:
            item.setForeground(0, color)
        if node.kind == "Case":
            font = QFont(item.font(0))
            font.setBold(True)
            item.setFont(0, font)
        if node.kind == "group":
            item.setForeground(0, QColor(110, 110, 118))
        for child in node.children:
            self._add_node(item, child)
        if parent is None:
            self.addTopLevelItem(item)
        else:
            parent.addChild(item)
        return item

    # ------------------------------------------------------------------
    def _on_selection_changed(self) -> None:
        items = self.selectedItems()
        obj = items[0].data(0, OBJ_ROLE) if items else None
        self.node_selected.emit(obj)

    def select_object(self, obj: object) -> None:
        """Highlight the tree item whose source object is ``obj``."""
        if obj is None:
            self.clearSelection()
            return
        it = QTreeWidgetItemIterator(self)
        while it.value():
            item = it.value()
            if item.data(0, OBJ_ROLE) is obj:
                self.blockSignals(True)
                self.setCurrentItem(item)
                self.blockSignals(False)
                return
            it += 1
