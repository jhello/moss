"""moss entry point.

Running this module starts the graphical user interface (PySide6 Qt).
The original behaviour (``print('Hello moss.')``) is kept when ``--cli``
is passed or PySide6 is unavailable.
"""

from __future__ import annotations

import sys


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)

    if "--cli" in args or "-h" in args or "--help" in args:
        if "-h" in args or "--help" in args:
            print("moss - Solving engineering problems with evolutionary biology principles.\n"
                  "Usage:\n"
                  "  python -m sources.main            Start the GUI (default)\n"
                  "  python -m sources.main --cli      Plain CLI (no GUI)\n"
                  "  python -m sources.gui             Start the GUI")
            return 0
        print("Hello moss.")
        return 0

    try:
        import PySide6  # noqa: F401
    except ImportError:
        print("PySide6 is not installed; falling back to CLI.\n"
              "Install it with: pip install PySide6\n"
              "Hello moss.")
        return 0

    from sources.gui.App import run

    return run(argv)


if __name__ == "__main__":
    # Allow running as a plain script: `python sources/main.py`
    import os as _os
    import sys as _sys

    _root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    if _root not in _sys.path:
        _sys.path.insert(0, _root)
    raise SystemExit(main())
