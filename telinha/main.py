"""Checkout and Raspberry Pi entry point; see src/telinha/main.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from telinha.main import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
