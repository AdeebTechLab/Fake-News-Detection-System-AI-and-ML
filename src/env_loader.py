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
  around the value are accepted.  Empty values and obvious example
  placeholders copied from ``.env.example`` are skipped, so they
  count as unset instead of causing confusing provider errors.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MAX_ENV_BYTES = 256 * 1024

_PLACEHOLDER_VALUES = {
    "changeme", "placeholder", "none", "null", "your-api-key",
    "your_api_key", "your_private_key_here", "your-private-key-here",
    "paste-key-here", "paste-your-real-key-here",
    "paste-gemini-key-here", "paste-mongodb-uri-here",
    "paste-your-connection-string-here",
    "replace_with_your_gemini_key", "replace_with_your_groq_key",
    "replace_with_your_mongodb_uri",
    "replace_with_your_admin_token",
}
_PLACEHOLDER_PREFIXES = (
    "replace_with_your_", "replace-with-your-", "paste-your-",
    "paste_your_", "your_",
)


def is_placeholder_value(value: str) -> bool:
    """True for example text that must count as 'not set'.

    This is deliberately conservative: ordinary values that merely
    contain a word such as "your" are not rejected.  Angle-bracket
    template parts (``<username>`` etc.) anywhere in a value mark it
    as an unfinished example, which is exactly how copied MongoDB
    connection strings fail.
    """
    text = (value or "").strip().strip("\"'")
    low = text.lower()
    if not low or low in _PLACEHOLDER_VALUES:
        return True
    if low.startswith(_PLACEHOLDER_PREFIXES):
        return True
    return bool(re.search(r"<[a-z][a-z0-9_-]*>", low))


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
        if value and not is_placeholder_value(value):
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
