"""Background worker that runs the moss solver off the GUI thread."""

from __future__ import annotations

import traceback
from typing import Optional

from PySide6.QtCore import QObject, QRunnable, Signal

from sources.data.Case import Case
from sources.solver.Darwin.DarwinSolver import DarwinSolver


class SolveSignals(QObject):
    finished = Signal(object)   # DarwinSolver instance
    failed = Signal(str)        # traceback text


class SolveWorker(QRunnable):
    """Runs ``DarwinSolver.solve()`` on a QThreadPool."""

    def __init__(self, case: Case, params: Optional[dict] = None) -> None:
        super().__init__()
        self.case = case
        self.params = params or {}
        self.signals = SolveSignals()
        self.setAutoDelete(True)

    def run(self) -> None:  # noqa: D401 (Qt naming)
        try:
            solver = DarwinSolver(
                self.case,
                device=self.params.get("device"),
                max_population=self.params.get("max_population"),
                offspring_per_individual=self.params.get("offspring_per_individual"),
                max_deviation=self.params.get("max_deviation"),
                convergence_threshold=self.params.get("convergence_threshold"),
                max_iterations=self.params.get("max_iterations"),
                seed=self.params.get("seed"),
            )
            solver.solve()
            self.signals.finished.emit(solver)
        except Exception:
            self.signals.failed.emit(traceback.format_exc())
