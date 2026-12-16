import subprocess
import sys

import pytest

import remfold
from remfold.cli import main


def test_version() -> None:
    assert remfold.__version__


def test_cli_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "remfold" in capsys.readouterr().out


def test_cli_entry_point() -> None:
    out = subprocess.run(
        [sys.executable, "-m", "remfold.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.startswith("remfold ")
