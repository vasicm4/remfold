"""The "a newer version is available" notice."""

import json
import sys
import time
from pathlib import Path

import pytest

from remfold import cli, update_check
from remfold.config import get_settings
from remfold.update_check import CHECK_EVERY, STATE_FILE, notice, start_check

real_at_terminal = update_check._at_terminal


class PyPI:
    """Stands in for the lookup, and counts how often it is asked."""

    def __init__(self) -> None:
        self.latest: str | Exception = "0.2.0"
        self.calls = 0

    def __call__(self) -> str:
        self.calls += 1
        if isinstance(self.latest, Exception):
            raise self.latest
        return self.latest


@pytest.fixture
def pypi(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """A terminal session of 0.1.3 with its own cache folder."""
    fake = PyPI()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REMFOLD_UPDATE_CHECK", "true")
    monkeypatch.setenv("REMFOLD_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(update_check, "fetch_latest", fake)
    monkeypatch.setattr(update_check, "__version__", "0.1.3")
    monkeypatch.setattr(update_check, "_is_editable", lambda: False)
    monkeypatch.setattr(update_check, "_at_terminal", lambda: True)
    get_settings.cache_clear()
    yield fake
    get_settings.cache_clear()


def shown(capsys: pytest.CaptureFixture[str]) -> str:
    start_check()()
    out, err = capsys.readouterr()
    assert out == ""  # stdout belongs to the command
    return err


@pytest.mark.parametrize(
    ("current", "latest", "expected"),
    [
        ("0.1.3", "0.1.4", True),
        ("0.1.9", "0.1.10", True),  # numbers, not text
        ("0.1.3", "0.1.3", False),
        ("0.2", "0.2.0", False),
        ("0.2.0", "0.1.3", False),  # a version bump that is not published yet
        ("0.1.4.dev1", "0.1.4", False),
        ("0.0.0+unknown", "0.1.3", False),
        ("0.1.3", "0.2.0rc1", False),
        ("0.1.3", "\x1b[31m9.9", False),  # never printed to the terminal
        ("0.1.3", None, False),
    ],
)
def test_notice_only_for_a_newer_release(current: str, latest: str | None, expected: bool) -> None:
    assert (notice(current, latest) is not None) is expected


def test_notice_says_how_to_upgrade() -> None:
    assert "pip install --upgrade remfold" in notice("0.1.3", "0.2.0")
    clone = notice("0.1.3", "0.2.0", from_clone=True)
    assert "git pull" in clone and "pip install" not in clone


def test_asks_once_a_day_and_keeps_telling(pypi: PyPI, capsys, tmp_path: Path) -> None:
    assert "remfold 0.2.0 is available; you have 0.1.3" in shown(capsys)
    assert "remfold 0.2.0 is available" in shown(capsys)
    assert pypi.calls == 1

    state = tmp_path / "cache" / STATE_FILE
    for checked_at in (time.time() - CHECK_EVERY - 1, time.time() + 10 * CHECK_EVERY):
        state.write_text(json.dumps({"checked_at": checked_at, "latest": "0.2.0"}))
        pypi.latest = "0.3.0"
        before = pypi.calls
        assert "remfold 0.3.0 is available" in shown(capsys)
        assert pypi.calls == before + 1


def test_silent_after_upgrading(pypi: PyPI, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    assert shown(capsys)
    monkeypatch.setattr(update_check, "__version__", "0.2.0")
    assert shown(capsys) == ""


def test_offline_is_silent_and_not_retried_at_once(pypi: PyPI, capsys, tmp_path: Path) -> None:
    pypi.latest = OSError("no network")
    assert shown(capsys) == ""
    assert shown(capsys) == ""
    assert pypi.calls == 1
    # A version seen before is still known.
    (tmp_path / "cache" / STATE_FILE).write_text('{"checked_at": 0, "latest": "0.2.0"}')
    assert "0.2.0 is available" in shown(capsys)


@pytest.mark.parametrize("damaged", ["", "{", "[]", "{}", '{"checked_at": null, "latest": 3}'])
def test_damaged_state_is_replaced(pypi: PyPI, capsys, tmp_path: Path, damaged: str) -> None:
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / STATE_FILE).write_text(damaged)
    assert "0.2.0 is available" in shown(capsys)


def test_a_slow_lookup_does_not_hold_the_command(
    pypi: PyPI, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(update_check, "MAX_WAIT", 0.05)
    monkeypatch.setattr(update_check, "fetch_latest", lambda: time.sleep(1) or "0.2.0")
    start = time.monotonic()
    assert shown(capsys) == ""
    assert time.monotonic() - start < 0.8


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("REMFOLD_UPDATE_CHECK", "false"),
        ("REMFOLD_CACHE_DIR", ""),
        ("REMFOLD_EMBEDDING_DIM", "not a number"),  # the command reports this, not the check
    ],
)
def test_no_lookup_when_off(
    pypi: PyPI, capsys, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    assert shown(capsys) == ""
    assert pypi.calls == 0


def test_no_lookup_outside_a_terminal(pypi: PyPI, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(update_check, "_at_terminal", real_at_terminal)  # captured stderr
    assert shown(capsys) == ""
    assert pypi.calls == 0


def test_an_unwritable_cache_is_silent(pypi: PyPI, capsys, tmp_path: Path) -> None:
    (tmp_path / "cache").write_text("a file where the folder should be")
    assert shown(capsys) == ""
    assert pypi.calls == 0


def test_cli_shows_it_after_the_command_and_keeps_the_exit_code(
    pypi: PyPI, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    def command(args) -> int:  # noqa: ANN001
        print("command ran", file=sys.stderr)
        return 1

    monkeypatch.setattr(cli, "_cmd_inspect", command)
    assert cli.main(["inspect"]) == 1
    err = capsys.readouterr().err
    assert err.index("command ran") < err.index("0.2.0 is available")

    # The worker runs until stopped, so it says so first.
    monkeypatch.setattr(cli, "_cmd_worker", command)
    assert cli.main(["worker"]) == 1
    err = capsys.readouterr().err
    assert err.index("0.2.0 is available") < err.index("command ran")


@pytest.mark.parametrize("argv", [["mcp"], ["hook", "session-start"]])
def test_cli_never_checks_for_other_programs(
    pypi: PyPI, capsys, monkeypatch: pytest.MonkeyPatch, argv: list[str]
) -> None:
    monkeypatch.setattr(cli, f"_cmd_{argv[0]}", lambda args: 0)
    assert cli.main(argv) == 0
    assert capsys.readouterr() == ("", "")
    assert pypi.calls == 0
