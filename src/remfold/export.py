"""Export a namespace's memory as plain markdown files."""

from pathlib import Path

from remfold.core.files import FileStore
from remfold.core.index import INDEX_PATH


class ExportError(Exception):
    pass


def write_tree(items: list[tuple[str, str]], out: Path, *, force: bool = False) -> int:
    """Write (path, content) pairs under `out`. Refuses a non-empty directory
    unless `force`, and any path that would land outside `out`."""
    out = out.resolve()
    if out.exists() and not out.is_dir():
        raise ExportError(f"{out} is not a directory")
    if out.exists() and any(out.iterdir()) and not force:
        raise ExportError(f"{out} is not empty (use --force to write into it anyway)")
    for path, content in items:
        target = (out / path).resolve()
        if not target.is_relative_to(out):  # paths are validated on write; belt and braces
            raise ExportError(f"refusing to write outside {out}: {path!r}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return len(items)


async def memory_items(files: FileStore, namespace: str) -> list[tuple[str, str]]:
    """memory.md and every live memory file, as (path, content)."""
    items = [(INDEX_PATH, await files.index(namespace))]
    return items + [(f.path, f.content) for f in await files.list_files(namespace)]
