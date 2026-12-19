"""Forwards to ``python -m alignment.cli``. Not a Modal app.
"""

from alignment.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
