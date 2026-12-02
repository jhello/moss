"""3D object properties view (right dock)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from sources.gui.ModelAdapter import properties_for


class PropertyView(QWidget):
    """Shows key/value properties of the selected object."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._title = QLabel("未选择对象 (No selection)")
        self._title.setStyleSheet("font-weight: bold; padding: 4px;")
        self._title.setWordWrap(True)

        self._table = QTableWidget(0, 2)
        self._table.setHorizontalHeaderLabels(["属性 (Property)", "值 (Value)"])
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._table.setAlternatingRowColors(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(self._title)
        layout.addWidget(self._table)

    # ------------------------------------------------------------------
    def show_object(self, obj: object, title: str | None = None) -> None:
        if obj is None:
            self.clear()
            return
        props = properties_for(obj)
        if title is None:
            title = type(obj).__name__
        self._title.setText(title)
        self._set_rows(props)

    def show_node(self, node) -> None:
        """Show properties for a ModelAdapter.TreeNode."""
        if node is None:
            self.clear()
            return
        props = list(getattr(node, "properties", []) or [])
        obj = getattr(node, "obj", None)
        if not props and obj is not None:
            props = properties_for(obj)
        self._title.setText(getattr(node, "label", type(obj).__name__ if obj else ""))
        self._set_rows(props)

    def clear(self) -> None:
        self._title.setText("未选择对象 (No selection)")
        self._table.setRowCount(0)

    # ------------------------------------------------------------------
    def _set_rows(self, props: list[tuple[str, str]]) -> None:
        self._table.setRowCount(len(props))
        for row, (key, value) in enumerate(props):
            key_item = QTableWidgetItem(str(key))
            key_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            value_item = QTableWidgetItem(str(value))
            value_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self._table.setItem(row, 0, key_item)
            self._table.setItem(row, 1, value_item)
