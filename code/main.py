"""Official repository entry point for the scored marketing agent.

This wrapper keeps the implementation in :mod:`recommendation.run` while
making ``python code/main.py`` work from the repository root on Windows and
Linux.
"""
from __future__ import annotations

import sys
from pathlib import Path


CODE_ROOT = Path(__file__).resolve().parent
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from recommendation.run import main as _run_cli  # noqa: E402


def main() -> None:
    """Run the existing recommendation CLI with scored output as the default."""
    # recommendation.run remains the implementation and module-level CLI. This
    # thin entry point supplies only the official submission defaults.
    if "--source" not in sys.argv[1:]:
        sys.argv[1:1] = ["--source", "scored"]
    if "--output" not in sys.argv[1:]:
        sys.argv[1:1] = ["--output", str(CODE_ROOT.parent / "output.csv")]
    _run_cli()


if __name__ == "__main__":
    main()
