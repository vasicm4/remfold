"""The Remfold banner: a sleeping full moon and the name, in shades of purple."""

import os
from collections.abc import Callable
from typing import TextIO

MOON = (
    "      _..._     Z",
    "    .'o  . '. z  ",
    "   /  .  O   \\   ",
    "  |  O    .  o|  ",
    "   \\  . o  . /   ",
    "    '.__.__.'    ",
    "                 ",
)
WORDMARK = (
    "                         ____      __    __",
    "    ________  ____ ___  / __/___  / /___/ /",
    "   / ___/ _ \\/ __ `__ \\/ /_/ __ \\/ / __  / ",
    "  / /  /  __/ / / / / / __/ /_/ / / /_/ /  ",
    " /_/   \\___/_/ /_/ /_/_/  \\____/_/\\__,_/   ",
    "",
    "       agent memory that dreams",
)

# xterm-256 colours: a pale lavender moon with deeper craters and drifting z's,
# the name from lilac down to violet.
MOON_COLOR = 183
CRATER_COLOR = 141
SLEEP_COLOR = 177
WORDMARK_COLORS = (183, 177, 141, 135, 99, 99, 183)


def use_color(stream: TextIO) -> bool:
    """Colour for a terminal, unless NO_COLOR is set; FORCE_COLOR forces it."""
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty()) and os.environ.get("TERM") != "dumb"


def _paint(text: str, color: int) -> str:
    return f"\033[38;5;{color}m{text}\033[0m" if text.strip() else text


def moon_color(char: str) -> int:
    if char in "oO":
        return CRATER_COLOR
    if char in "zZ":
        return SLEEP_COLOR
    return MOON_COLOR


def runs(text: str, color_of: Callable[[str], int]) -> list[tuple[str, int]]:
    """Split `text` into runs of one colour (spaces join the run before them)."""
    out: list[tuple[str, int]] = []
    for char in text:
        color = out[-1][1] if char == " " and out else color_of(char)
        if out and out[-1][1] == color:
            out[-1] = (out[-1][0] + char, color)
        else:
            out.append((char, color))
    return out


def banner(color: bool = False) -> str:
    lines = []
    for moon, word, word_color in zip(MOON, WORDMARK, WORDMARK_COLORS, strict=True):
        if color:
            painted = "".join(_paint(text, c) for text, c in runs(moon, moon_color))
            line = painted + "  " + _paint(word.rstrip(), word_color)
        else:
            line = moon + "  " + word
        lines.append(line.rstrip())
    return "\n".join(lines)


def print_banner(stream: TextIO) -> None:
    print(banner(use_color(stream)), file=stream)
    print(file=stream)
