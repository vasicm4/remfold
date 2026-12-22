"""Tell people at a terminal that a newer Remfold is on PyPI.

It must never get in the way: the lookup runs in the background at most once a
day, any failure is silent, and the notice goes to stderr. PyPI is sent nothing
but the request for the package's public page.
"""

import json
import re
import sys
import threading
import time
from collections.abc import Callable
from importlib.metadata import distribution
from pathlib import Path

from remfold import __version__

PYPI_URL = "https://pypi.org/pypi/remfold/json"
STATE_FILE = "update-check.json"
CHECK_EVERY = 24 * 60 * 60
MAX_WAIT = 2.0
"""Most seconds a command is held up at its end, once a day, by a slow lookup."""


def start_check() -> Callable[[], None]:
    """Look for a newer version in the background. Call the result to print the
    notice, if there is one. Neither call raises."""
    try:
        return _start()
    except Exception:  # such as invalid settings, which the command itself reports
        return lambda: None


def _start() -> Callable[[], None]:
    from remfold.config import get_settings

    if not _at_terminal() or _release(__version__) is None:
        return lambda: None
    settings = get_settings()
    # With no cache folder there is nowhere to remember the last lookup, and
    # asking PyPI on every command would be too much.
    if not settings.update_check or settings.cache_dir is None:
        return lambda: None

    state = settings.cache_dir / STATE_FILE
    checked_at, latest = _read(state)
    found = [latest]
    thread = None
    if not 0 <= time.time() - checked_at < CHECK_EVERY:
        # Recorded before asking, so being offline costs one attempt a day too.
        _write(state, latest)

        def look_up() -> None:
            try:
                found[0] = fetch_latest()
                _write(state, found[0])
            except Exception:  # offline, a proxy, an unexpected reply: try tomorrow
                pass

        thread = threading.Thread(target=look_up, name="remfold-update-check", daemon=True)
        thread.start()

    def finish() -> None:
        try:
            if thread is not None:
                thread.join(MAX_WAIT)
            if text := notice(__version__, found[0], from_clone=_is_editable()):
                print(text, file=sys.stderr)
        except (Exception, KeyboardInterrupt):
            pass

    return finish


def notice(current: str, latest: str | None, *, from_clone: bool = False) -> str | None:
    """The line to show, or None if `current` is up to date or can't be compared."""
    have, newest = _release(current), _release(latest)
    if have is None or newest is None or newest <= have:
        return None
    how = (
        "git pull && uv sync --all-extras"
        if from_clone
        else "pip install --upgrade remfold (or, with uvx, uvx remfold@latest)"
    )
    return f"\nremfold {latest} is available; you have {current}. To upgrade: {how}"


def fetch_latest() -> str:
    """The newest release on PyPI, leaving out pre-releases and yanked ones."""
    from urllib.request import urlopen

    with urlopen(PYPI_URL, timeout=MAX_WAIT) as response:
        latest = json.load(response)["info"]["version"]
    if _release(latest) is None:
        raise ValueError(f"not a release version: {latest!r}")
    return latest


def _release(version: object) -> tuple[int, ...] | None:
    """`1.2.0` as (1, 2), to compare. None for anything but a plain release: a
    development build is not told to "upgrade"."""
    if not isinstance(version, str) or not re.fullmatch(r"[0-9]+(\.[0-9]+)*", version):
        return None
    parts = [int(p) for p in version.split(".")]
    while parts and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def _at_terminal() -> bool:
    return sys.stderr.isatty()


def _is_editable() -> bool:
    """Whether this runs from a source checkout (as `uv sync` in a clone sets up)."""
    raw = distribution("remfold").read_text("direct_url.json")
    return bool(raw and json.loads(raw).get("dir_info", {}).get("editable"))


def _read(state: Path) -> tuple[float, str | None]:
    """When PyPI was last asked, and the newest version known. A missing or
    damaged file counts as never."""
    try:
        data = json.loads(state.read_text(encoding="utf-8"))
        return float(data["checked_at"]), data["latest"]
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0, None


def _write(state: Path, latest: str | None) -> None:
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps({"checked_at": time.time(), "latest": latest}), encoding="utf-8")
