"""Bring markdown files into memory: `remfold import`, the way back from
`remfold export`, and a start from notes or rules that exist already.

A file that memory has with another text is left as it is, unless `replace`.
Files that only memory has are never touched. All of it is one transaction,
and a dry run does the same and rolls it back.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from remfold.core.episodes import storable
from remfold.core.files import (
    ChangedBy,
    FileStore,
    MemoryFileError,
    normalize_content,
    normalize_path,
)
from remfold.core.index import INDEX_PATH
from remfold.core.redact import SecretRedactor
from remfold.dream.review import one_line
from remfold.dream.write import target_path


class ImportSourceError(Exception):
    pass


@dataclass(frozen=True)
class Source:
    path: str  # in memory
    file: Path


@dataclass
class ImportReport:
    dry_run: bool
    new: list[tuple[str, int]] = field(default_factory=list)  # path, characters
    replaced: list[tuple[str, int]] = field(default_factory=list)
    differs: list[str] = field(default_factory=list)
    same: list[str] = field(default_factory=list)
    refused: list[tuple[str, str]] = field(default_factory=list)  # path, why
    skipped: list[str] = field(default_factory=list)  # files that are not memory
    secrets: Counter[str] = field(default_factory=Counter)

    @property
    def written(self) -> int:
        return len(self.new) + len(self.replaced)


def find_sources(source: Path, to: str | None = None) -> tuple[list[Source], list[str]]:
    """What to import from a file or a folder, and what was skipped in it. `to`
    is the path in memory for a file, and the folder to put a folder's files in."""
    folder = to.strip().strip("/") + "/" if to and to.strip().strip("/") else ""
    if source.is_file():
        if not folder:
            raise ImportSourceError(
                "say where in memory it goes, for example --to preferences/coding.md"
            )
        inside = to is not None and to.strip().endswith("/")
        return [Source(folder + source.name if inside else target_path(folder[:-1]), source)], []
    if not source.is_dir():
        raise ImportSourceError(f"no such file or folder: {source}")
    found, skipped = [], []
    for file in sorted(source.rglob("*")):
        name = file.relative_to(source)
        if any(part.startswith(".") for part in name.parts) or not file.is_file():
            continue
        if file.suffix.lower() != ".md" or name == Path(INDEX_PATH):  # memory.md is generated
            skipped.append(name.as_posix())
        else:
            found.append(Source(folder + name.as_posix(), file))
    return found, skipped


async def import_files(
    files: FileStore,
    namespace: str,
    sources: Sequence[Source],
    *,
    replace: bool = False,
    dry_run: bool = True,
) -> ImportReport:
    report = ImportReport(dry_run)
    secrets = SecretRedactor()
    async with files.batch(namespace, dry_run=dry_run) as batch:
        live = {f.path: f.content for f in await batch.list_files()}
        for source in sources:
            try:
                path = normalize_path(source.path)
                content = normalize_content(source.file.read_bytes().decode("utf-8-sig"))
                if not content:
                    report.refused.append((path, "it is empty"))
                elif live.get(path) == content:
                    report.same.append(path)
                elif path in live and not replace:
                    report.differs.append(path)
                else:
                    async with batch.conn.transaction():  # a savepoint for each file
                        await batch.write(
                            path,
                            content,
                            reason=storable(f"imported from {source.file}"),
                            changed_by=ChangedBy.USER,
                        )
                    written = report.replaced if path in live else report.new
                    written.append((path, len(content)))
                    secrets.text(content)
            except UnicodeDecodeError:
                report.refused.append((source.path, "it is not UTF-8 text"))
            except (MemoryFileError, ValueError, OSError) as exc:
                report.refused.append((source.path, str(exc)))
    report.secrets = secrets.found
    return report


def _name(text: str) -> str:
    return one_line(storable(text))  # a file's name may be no valid text


def report_text(report: ImportReport) -> str:
    lines = []
    for label, items in (("new", report.new), ("replace", report.replaced)):
        lines += [f"  {label:<8} {_name(path)} ({size} characters)" for path, size in items]
    lines += [
        f"  differs  {_name(path)}: memory has another text, which stays (--replace overwrites it)"
        for path in report.differs
    ]
    lines += [f"  refused  {_name(path)}: {_name(why)}" for path, why in report.refused]
    if report.same:
        lines.append(f"  {len(report.same)} file(s) are in memory already, with the same text")
    if report.skipped:
        names = ", ".join(map(_name, report.skipped[:5]))
        more = ", ..." if len(report.skipped) > 5 else ""
        lines.append(f"  {len(report.skipped)} file(s) skipped, not memory files: {names}{more}")
    if not lines:
        return "No markdown files there."
    if report.secrets:
        kinds = ", ".join(sorted(map(_name, report.secrets)))
        lines.append(f"Careful: these look like they hold secrets, which are not masked: {kinds}")
    if not report.dry_run:
        lines.append(f"Imported {report.written} file(s).")
    elif report.written:
        lines.append("Nothing has changed yet. Add --yes to import.")
    return "\n".join(lines)
