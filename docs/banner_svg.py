"""Write docs/banner.svg, the README header, from the CLI banner.

uv run python docs/banner_svg.py
"""

from html import escape
from pathlib import Path

from remfold.banner import MOON, WORDMARK, WORDMARK_COLORS, moon_color, runs

# xterm-256 colour numbers used by the banner, as hex.
HEX = {183: "#d7afff", 177: "#d787ff", 141: "#af87ff", 135: "#af5fff", 99: "#875fff"}
FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'DejaVu Sans Mono', monospace"
SIZE, LINE, CHAR = 16, 21, 9.65  # font size, line height and character width, in px
PAD_X, PAD_Y = 28, 22


def _text(s: str) -> str:
    # Non-breaking spaces: renderers collapse ordinary ones, and xml:space is deprecated.
    return escape(s).replace(" ", "\u00a0")


def render() -> str:
    gap = "  "
    columns = max(len(m) + len(gap) + len(w.rstrip()) for m, w in zip(MOON, WORDMARK, strict=True))
    width = round(columns * CHAR + 2 * PAD_X)
    height = round(len(MOON) * LINE + 2 * PAD_Y)
    rows = []
    for i, (moon, word, color) in enumerate(zip(MOON, WORDMARK, WORDMARK_COLORS, strict=True)):
        y = PAD_Y + SIZE + i * LINE
        rows.append(
            f'  <text x="{PAD_X}" y="{y}">'
            + "".join(
                f'<tspan fill="{HEX[c]}">{_text(t)}</tspan>'
                for t, c in runs(moon + gap, moon_color)
            )
            + f'<tspan fill="{HEX[color]}">{_text(word.rstrip())}</tspan></text>'
        )
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" '
            'aria-label="Remfold: agent memory that dreams">',
            f'  <rect width="{width}" height="{height}" rx="12" fill="#1e1e2e"/>',
            f'  <g font-family="{escape(FONT)}" font-size="{SIZE}">',
            *rows,
            "  </g>",
            "</svg>",
            "",
        ]
    )


if __name__ == "__main__":
    out = Path(__file__).with_name("banner.svg")
    out.write_text(render())
    print(f"Wrote {out}")
