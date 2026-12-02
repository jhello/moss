"""Graphical user interface for moss.

A Qt (PySide6) based main window with:

- a central 3D model viewport,
- a menu bar and a common tool bar,
- a model structure tree view on the left,
- an object properties view on the right,
- a console view at the bottom.

The GUI is intentionally a thin shell around the existing ``sources``
package; all modelling and solving logic stays in ``sources.data``,
``sources.geometry`` and ``sources.solver``.
"""

from sources.gui.App import create_app, run

__all__ = ["create_app", "run"]
