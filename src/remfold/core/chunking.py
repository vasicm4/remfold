"""Split a markdown memory file into searchable chunks, with line numbers.

Derived memory is mostly short facts, one per list item, so search should
return the line that matched rather than the whole file. The rules:

- a heading is a chunk of its own;
- each list item is a chunk, with any indented lines under it;
- other consecutive lines form a paragraph chunk;
- blank lines end a chunk, and a chunk with no word in it (a '---' rule) is dropped;
- a fenced code block stays together, whatever it contains, up to a closing
  fence of the same character that is at least as long as the opening one;
- a chunk longer than `max_chars` is cut at line boundaries (a single longer
  line stays whole; the embedding worker truncates it).
"""

import re
from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass

_HEADING = re.compile(r"^#{1,6}(\s|$)")
_HEADING_TEXT = re.compile(r"^(#{1,6})\s+(.*)")
_LIST_ITEM = re.compile(r"^\s{0,3}([-*+]|\d{1,9}[.)])\s")
LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d{1,9}[.)])\s+")  # at any depth
# As in CommonMark, text after a backtick fence has no backticks: a line such
# as "```uv sync```" is inline code, not a fence that never closes.
_FENCE = re.compile(r"^\s{0,3}(`{3,}(?=[^`]*$)|~{3,})")
_ITEM_FENCE = re.compile(r"^\s{0,3}(?:[-*+]|\d{1,9}[.)])\s+(`{3,}(?=[^`]*$)|~{3,})")
_WORD = re.compile(r"\w")

DEFAULT_MAX_CHARS = 1500
SNIPPET_CHARS = 400  # of each match in search results
PLACE_CHARS = 120  # of each heading or item that an entry stands under


@dataclass(frozen=True)
class Chunk:
    line_start: int  # 1-based, inclusive
    line_end: int  # inclusive
    text: str


def is_list_item(text: str) -> bool:
    return _LIST_ITEM.match(text) is not None


def _closes(line: str, fence: str) -> bool:
    line = line.strip()
    return len(line) >= len(fence) and not line.strip(fence[0])


def chunk_markdown(content: str, *, max_chars: int = DEFAULT_MAX_CHARS) -> list[Chunk]:
    lines = content.split("\n")
    blocks: list[tuple[int, list[str]]] = []  # (first line number, lines)
    current: list[str] = []
    start = 0
    in_fence: str | None = None

    def flush() -> None:
        nonlocal current
        if current:
            blocks.append((start, current))
        current = []

    for number, line in enumerate(lines, start=1):
        if in_fence is not None:
            current.append(line)
            if _closes(line, in_fence):
                in_fence = None
                flush()
            continue
        if fence := _FENCE.match(line) or _ITEM_FENCE.match(line):
            flush()
            start, current, in_fence = number, [line], fence.group(1)
            continue
        if not line.strip():
            flush()
            continue
        if _HEADING.match(line):
            flush()
            blocks.append((number, [line]))
            continue
        if _LIST_ITEM.match(line):
            flush()
            start, current = number, [line]
            continue
        if current:
            current.append(line)  # continuation of a list item or a paragraph
            continue
        start, current = number, [line]
    flush()

    chunks: list[Chunk] = []
    for first, block in blocks:
        chunks.extend(_split_long(first, block, max_chars))
    return [c for c in chunks if _WORD.search(c.text)]  # drops rules such as '---'


def _split_long(first: int, block: list[str], max_chars: int) -> list[Chunk]:
    out: list[Chunk] = []
    part: list[str] = []
    part_start = first
    size = 0
    for offset, line in enumerate(block):
        if part and size + len(line) + 1 > max_chars:
            out.append(Chunk(part_start, part_start + len(part) - 1, "\n".join(part)))
            part, size, part_start = [], 0, first + offset
        part.append(line)
        size += len(line) + 1
    if part:
        out.append(Chunk(part_start, part_start + len(part) - 1, "\n".join(part)))
    return out


def place_of(content: str, line_start: int) -> str:
    """What the entry at `line_start` of a file stands under: "tabs" is one thing
    under "Go", and "reset the database" another under "Never do this:". The
    title of the file is left out, as its path says the same."""
    return places_of(content, [line_start])[line_start]


def places_of(content: str, lines: Iterable[int]) -> dict[int, str]:
    """`place_of` for several entries of one file, which is read only once."""
    chunks = chunk_markdown(content)
    return {line: _place(chunks, line) for line in lines}


def _place(chunks: list[Chunk], line_start: int) -> str:
    under: list[str] = []
    indent, in_list = 0, False
    level = 7  # of the nearest heading so far; one above it has a lower one
    upto = bisect_right(chunks, line_start, key=lambda c: c.line_start)
    for chunk in reversed(chunks[:upto]):
        first = chunk.text.split("\n", 1)[0].expandtabs(4)
        depth = len(first) - len(first.lstrip())
        heading = _HEADING_TEXT.match(chunk.text)
        if chunk.line_start == line_start:
            indent, in_list = depth, is_list_item(first) or depth > 0
            level = len(heading[1]) if heading else level
            continue
        if heading:
            in_list = False
            if len(heading[1]) == 1:
                break
            if len(heading[1]) < level:
                level = len(heading[1])
                under.append(heading[2].strip(" #"))
            continue
        if not in_list:
            continue
        introduces = not is_list_item(first) and chunk.text.rstrip().endswith(":")
        if depth < indent or introduces:
            under.append(LIST_MARKER.sub("", chunk.text).strip())
            indent, in_list = depth, not introduces
    return " > ".join(one_line(text, PLACE_CHARS) for text in reversed(under))


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + f" [... {len(text) - limit} more]"


def one_line(text: str, limit: int = SNIPPET_CHARS) -> str:
    return clip(" ".join(text.split()), limit)
