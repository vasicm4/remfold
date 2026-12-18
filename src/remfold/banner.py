"""The Remfold banner: a crescent moon and the name, in shades of purple."""

import os
from typing import TextIO

MOON = (
    "     _.._   ",
    "   .' .-'`  ",
    "  /  /    * ",
    "  |  |      ",
    "  \\  '.___.;",
    "   '._  _.' ",
    "      ``    ",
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

# xterm-256 colours: a pale lavender moon, the name from lilac down to violet.
MOON_COLOR = 183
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


def banner(color: bool = False) -> str:
    lines = []
    for moon, word, word_color in zip(MOON, WORDMARK, WORDMARK_COLORS, strict=True):
        if color:
            line = _paint(moon, MOON_COLOR) + "  " + _paint(word.rstrip(), word_color)
        else:
            line = moon + "  " + word
        lines.append(line.rstrip())
    return "\n".join(lines)


def print_banner(stream: TextIO) -> None:
    print(banner(use_color(stream)), file=stream)
    print(file=stream)
