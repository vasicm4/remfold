"""The `memory.md` index: one line per memory file, loaded at session start.

The index is generated, never written by hand. Each file's one-line summary
is computed when the file is written and kept on its row, so regenerating
the index after a write reads only paths and summaries.

The text is deterministic (no timestamps), so an unchanged memory gives an
identical system prompt and keeps prompt caches warm.
"""

import re

from remfold.core.chunking import chunk_markdown

INDEX_PATH = "memory.md"
SUMMARY_MAX_CHARS = 160

_HEADING = re.compile(r"^#{1,6}\s*")
_LIST_MARKER = re.compile(r"^\s*([-*+]|\d{1,9}[.)])\s+(\[[ xX]\]\s+)?")

EMPTY_INDEX = "# Memory index\n\nNo memory files yet.\n"


def is_reserved(path: str) -> bool:
    """True for the index itself and anything that would sit under it."""
    return path == INDEX_PATH or path.startswith(INDEX_PATH + "/")


def _clip(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: max(limit - 1, 0)].rstrip() + "…"


def summarize(content: str, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    """'Title: first entry (+N more)', from the file's opening heading and entries."""
    chunks = chunk_markdown(content)
    if not chunks:
        return ""
    title = None
    if _HEADING.match(chunks[0].text):
        title = _HEADING.sub("", chunks[0].text).strip(" #")
    entries = [c.text for c in chunks if not _HEADING.match(c.text)]
    more = f" (+{len(entries) - 1} more)" if len(entries) > 1 else ""
    if not entries:
        return _clip(title or "", max_chars)
    first = _LIST_MARKER.sub("", entries[0].split("\n", 1)[0]).strip()
    prefix = f"{title}: " if title else ""
    room = max_chars - len(prefix) - len(more)
    if room < 20:  # a very long title: shorten it rather than the entry
        prefix = _clip(prefix, max(max_chars // 3, 2)).rstrip(":… ") + "…: "
        room = max_chars - len(prefix) - len(more)
    return prefix + _clip(first, room) + more


def render_index(files: list[tuple[str, str]]) -> str:
    """The index text for (path, summary) pairs, sorted by path."""
    if not files:
        return EMPTY_INDEX
    noun = "file" if len(files) == 1 else "files"
    lines = ["# Memory index", "", f"{len(files)} {noun}. Fetch one by path for its full text.", ""]
    for path, summary in sorted(files):
        lines.append(f"- {path}: {summary}" if summary else f"- {path}")
    return "\n".join(lines) + "\n"
