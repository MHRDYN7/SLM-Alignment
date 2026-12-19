"""Forwards to ``alignment phase sft``. Does not import Modal or fit.

``--require-live`` exits 3 on the dry-run demo. ``--execute`` exits 4.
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

if __name__ == "__main__":
    raise SystemExit(main(["phase", "sft", *sys.argv[1:]]))
