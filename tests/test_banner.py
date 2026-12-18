import io

import pytest

from remfold.banner import banner, print_banner, use_color
from remfold.cli import main


class Tty(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_banner_is_plain_text_without_colour() -> None:
    text = banner(color=False)
    assert "\033" not in text and "agent memory that dreams" in text
    assert "'.__.__.'" in text and "Z" in text  # the sleeping moon
    assert len(text.splitlines()) == 7 and all(line == line.rstrip() for line in text.splitlines())


def test_banner_colour_follows_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert use_color(Tty()) and not use_color(io.StringIO())
    monkeypatch.setenv("NO_COLOR", "1")
    assert not use_color(Tty())
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert use_color(io.StringIO())

    out = Tty()
    print_banner(out)
    assert "\033[38;5;" in out.getvalue()  # purple, xterm-256 colours
    assert banner(color=True).count("\033[0m") >= 7


def test_bare_command_prints_banner_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    out = capsys.readouterr().out
    assert "agent memory that dreams" in out and "usage: remfold" in out
