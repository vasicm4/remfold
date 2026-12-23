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
from dataclasses import dataclass

_HEADING = re.compile(r"^#{1,6}(\s|$)")
_LIST_ITEM = re.compile(r"^\s{0,3}([-*+]|\d{1,9}[.)])\s")
# As in CommonMark, text after a backtick fence has no backticks: a line such
# as "```uv sync```" is inline code, not a fence that never closes.
_FENCE = re.compile(r"^\s{0,3}(`{3,}(?=[^`]*$)|~{3,})")
_ITEM_FENCE = re.compile(r"^\s{0,3}(?:[-*+]|\d{1,9}[.)])\s+(`{3,}(?=[^`]*$)|~{3,})")
_WORD = re.compile(r"\w")

DEFAULT_MAX_CHARS = 1500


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
