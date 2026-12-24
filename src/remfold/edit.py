"""Change a memory file by hand: `remfold edit`.

The file is opened in the user's editor as a temporary copy, and written back
as a new version by `user`. Nothing is locked meanwhile, since an editor may
stay open for hours: if the file has changed by then, nothing is written. What
was typed is only thrown away once it is saved.
"""

import os
import shlex
import shutil
import signal
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from remfold.core.files import ChangedBy, FileStore, MemoryFile, normalize_content
from remfold.dream.write import target_path

DEFAULT_REASON = "edited by hand"
FALLBACK_EDITORS = ("nano", "vim", "vi")


class EditError(Exception):
    pass


def editor_command() -> list[str]:
    for name in ("VISUAL", "EDITOR"):
        if command := shlex.split(os.environ.get(name, "")):
            return command
    for name in FALLBACK_EDITORS:
        if found := shutil.which(name):
            return [found]
    raise EditError("no editor found; set EDITOR, for example EDITOR=nano")


@contextmanager
def _ctrl_c_is_the_editors() -> Iterator[None]:
    """Ctrl-C reaches every program of the terminal, and is a normal key in vi.
    A handler, not SIG_IGN, which the editor would inherit."""
    before = signal.signal(signal.SIGINT, lambda *_: None)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, before)


class Draft:
    """A temporary copy of a memory file, private to the user."""

    def __init__(self, path: str, text: str) -> None:
        self.folder = Path(tempfile.mkdtemp(prefix="remfold-edit-"))
        # The name tells the editor that it is markdown. A long one could be
        # more than a file system takes.
        self.file = self.folder / path.rsplit("/", 1)[-1][-60:]
        self.before = text
        self.file.write_text(text, encoding="utf-8", newline="")

    def edit(self) -> None:
        command = [*editor_command(), str(self.file)]
        with _ctrl_c_is_the_editors():
            status = subprocess.run(command, check=False).returncode
        if status:
            raise EditError(f"{command[0]} ended with status {status}; nothing was changed")

    def text(self) -> str:
        try:
            # Some editors on Windows put a byte order mark first.
            return self.file.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError:
            raise EditError("the text is not UTF-8; nothing was changed") from None

    def changed(self) -> bool:
        try:
            return normalize_content(self.text()) != normalize_content(self.before)
        except FileNotFoundError:
            return False
        except (EditError, ValueError, OSError):
            return True  # something is there, even if it can't be used

    def worth_keeping(self) -> bool:
        return self.changed() and bool(self.file.read_bytes().strip())

    def remove(self) -> None:
        shutil.rmtree(self.folder, ignore_errors=True)


async def open_file(files: FileStore, namespace: str, raw: str) -> tuple[str, str | None]:
    """The path that `raw` means ('.md' may be left out), and the file's text,
    or None if it would be a new one. Raises if it could not be created."""
    known = {f.path: f.content for f in await files.list_files(namespace)}
    path = target_path(raw, known)
    if path not in known:  # better told now than after the text is written
        async with files.batch(namespace, dry_run=True) as batch:
            await batch.write(path, "x", reason=DEFAULT_REASON)
    return path, known.get(path)


async def save(
    files: FileStore, namespace: str, path: str, before: str | None, after: str, reason: str
) -> MemoryFile:
    """Write `after`, if the file still reads `before` (None: does not exist)."""
    if not normalize_content(after):
        raise EditError("no text is left; to remove the file, use `remfold edit --delete`")
    async with files.batch(namespace) as batch:
        # The text, not the version: a file made again starts at version 1.
        live = {f.path: f.content for f in await batch.list_files()}.get(path)
        if live != before:
            what = "was removed" if live is None else "was changed" if before else "was created"
            raise EditError(f"{path} {what} in the meantime, by an agent or a dream; not saved")
        return await batch.write(path, after, reason=reason, changed_by=ChangedBy.USER)
