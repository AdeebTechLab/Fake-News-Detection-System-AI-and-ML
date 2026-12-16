"""Safe, dependency-free ``.env`` loading for local SignalLens runs.

The real ``.env`` file lives beside ``app.py`` in the project root
(for example ``F:\\Adeeb_lab_Technology\\fake-news-detector\\.env``).
It is git-ignored and must never be shared or put in the ZIP.

Rules that keep this safe and predictable:

* Values already present in the process environment win.  PowerShell
  ``$env:...`` values and hosting-dashboard variables (Render) are
  therefore never overridden by a local file.
* Nothing is printed or logged -- not values, not key names.
* A missing, unreadable, oversized or malformed file never stops the
  app; the optional features simply stay off, exactly as before.
* Only ``KEY=value`` lines are read.  ``export KEY=value``, blank
  lines, ``#`` comments, surrounding spaces and single/double quotes
  around the value are accepted.  Empty values are skipped.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MAX_ENV_BYTES = 256 * 1024


def _parse_value(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        inner = value[1:-1]
        if value[0] == '"':
            inner = (inner.replace("\\n", "\n").replace("\\r", "\r")
                     .replace("\\t", "\t").replace('\\"', '"')
                     .replace("\\\\", "\\"))
        return inner.strip()
    # Unquoted: an inline comment starts only after whitespace, so a
    # '#' inside a value (e.g. in a URI) is kept.
    value = re.split(r"\s+#", value, maxsplit=1)[0]
    return value.strip().strip("\"'")


def parse_env_text(text: str) -> dict[str, str]:
    """Parse ``.env`` text into a dict.  Later lines win."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip().lstrip("\ufeff").strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export "):].lstrip()
        key, _, raw_value = stripped.partition("=")
        key = key.strip()
        if not _KEY_RE.match(key):
            continue
        value = _parse_value(raw_value)
        if value:
            values[key] = value
    return values


def load_project_env(project_root: str | Path | None = None) -> tuple[str, ...]:
    """Load ``<project_root>/.env`` without overriding real env vars.

    Returns the names that were set (for tests/diagnostics only --
    callers must not log them with values).  Never raises.
    """
    root = (Path(project_root) if project_root is not None
            else Path(__file__).resolve().parent.parent)
    env_path = root / ".env"
    try:
        if not env_path.is_file() or env_path.stat().st_size > _MAX_ENV_BYTES:
            return ()
        text = env_path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return ()
    loaded = []
    for key, value in parse_env_text(text).items():
        if key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return tuple(loaded)
