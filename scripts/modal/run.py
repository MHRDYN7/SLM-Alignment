"""Forwards to ``alignment.cli``. Does not import Modal.

Phase names become ``phase <name>``. Anything else is the data-prep CLI.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[1]
sys.path = [entry for entry in sys.path if Path(entry or ".").resolve() != _HERE]
sys.path.insert(0, str(_ROOT / "src"))
if str(_ROOT) not in sys.path:
    sys.path.insert(1, str(_ROOT))

from alignment.cli import main

_PHASES = {"sft", "dpo", "grpo", "eval"}

def _forward(argv: list[str]) -> list[str]:
    if argv and argv[0] in _PHASES:
        return ["phase", *argv]
    return argv

if __name__ == "__main__":
    raise SystemExit(main(_forward(sys.argv[1:])))
