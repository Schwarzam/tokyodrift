"""Load local Telinha settings without executing the .env file as shell code."""

import os
from pathlib import Path


def load_env(path: Path | None = None) -> Path | None:
    """Load TELINHA_* values; explicit process environment takes precedence."""
    if path is None:
        checkout = Path(__file__).resolve().parents[2] / ".env"
        working = Path.cwd() / ".env"
        path = working if working.is_file() else checkout
    if not path.is_file():
        return None

    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        name, separator, value = entry.partition("=")
        name = name.strip()
        if not separator or not name.startswith("TELINHA_") or not name.isidentifier():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(name, value)
    return path
