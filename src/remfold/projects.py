"""Which project a folder belongs to: its git repository.

Sessions move between the folders of a repository, and agents work in
worktrees of it, so the folder a session ran in says too little.
"""

import os
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from psycopg import AsyncConnection


def _repository(folder: Path, git: Path) -> Path | None:
    """The repository that `folder`, which holds `git`, is the top of."""
    try:
        if git.is_dir():
            return folder
        if not git.is_file():
            return None
        link = git.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    # A worktree: "gitdir: <repository>/.git/worktrees/<name>", or below a bare
    # repository. Anything else, such as a submodule, is one of its own.
    target = Path(os.path.normpath(folder / link.removeprefix("gitdir:").strip()))
    if target.parent.name == "worktrees":
        repository = target.parent.parent
        return repository.parent if repository.name == ".git" else repository
    return folder


def _home() -> Path | None:
    try:
        return Path.home().resolve()
    except (OSError, RuntimeError):
        return None


@lru_cache(maxsize=4096)
def project_of(folder: str) -> tuple[Path, bool]:
    """The top folder of the project, and whether it is a repository. A folder
    that is gone, such as an old worktree, still counts for the one around it."""
    try:
        path = Path(folder).resolve()
    except (OSError, RuntimeError, ValueError):
        return Path(folder), False
    home = _home()
    for parent in (path, *path.parents):
        if parent == home and path != home:
            break  # dotfiles kept in git don't make one project of everything
        if found := _repository(parent, parent / ".git"):
            return found, True
    return path, False


def same_project(a: str, b: str) -> bool:
    (one, in_git), (other, also_in_git) = project_of(a), project_of(b)
    if one == other:
        return True
    if in_git or also_in_git:
        return False
    # Without git, a folder and those below it. But everything is below the
    # home folder, or the root.
    top, below = sorted((one, other), key=lambda p: len(p.parts))
    home = _home()
    return below.is_relative_to(top) and not (home and home.is_relative_to(top))


def project_name(folder: str) -> str:
    top, _ = project_of(folder)
    return top.name or str(top)


# ---------------------------------------------------------------- memory files

# What memory holds for one project only is in projects/<name>.md, and in the
# folder projects/<name>/. The path says it all, so the user, an agent and a
# dream can move an entry from one project to all of them by moving its text,
# and it survives an export.
FOLDER = "projects"


def _slug(name: str) -> str:
    return re.sub(r"[\W_]+", "-", name.lower()).strip("-")[:100]


def project_slug(folder: object) -> str | None:
    """How memory files call the project of `folder`. None if it is not in a git
    repository: a home or downloads folder is no project."""
    if not isinstance(folder, str) or not folder:
        return None
    top, in_git = project_of(folder)
    return (_slug(top.name.removesuffix(".git")) or None) if in_git else None


def slug_of_path(path: str) -> str | None:
    """The name of the project that a memory file would belong to. There may be
    no such repository: projects/falcon.md can be about anything called that."""
    folder, _, rest = path.partition("/")
    if folder.lower() != FOLDER or not rest:
        return None
    return _slug(rest.split("/", 1)[0].removesuffix(".md")) or None


def file_name(path: str) -> str:
    return path.rsplit("/", 1)[-1].removesuffix(".md")


def owner(path: str, projects: Collection[str]) -> str | None:
    """Which of `projects` the memory file at `path` belongs to, if any."""
    slug = slug_of_path(path)
    return slug if slug in projects else None


def main_file(slug: str, paths: Iterable[str]) -> str:
    """The project's file: the one in `paths`, however it is spelled, or a new one."""
    for path in paths:
        if path.count("/") == 1 and slug_of_path(path) == slug:
            return path
    return f"{FOLDER}/{slug}.md"


@dataclass(frozen=True)
class InProject:
    """What a memory has of one project."""

    folders: list[str]  # that its sessions ran in
    files: list[int]  # the IDs of its memory files


NAMED = 30  # how many projects a message lists


class UnknownProject(ValueError):
    def __init__(self, name: str, known: Collection[str]) -> None:
        names = sorted(known)
        more = f" and {len(names) - NAMED} more" if len(names) > NAMED else ""
        there = f"it has {', '.join(names[:NAMED])}{more}" if names else "it has none"
        super().__init__(f"memory has no project {name!r}; {there}")


def folder_slug(folder: str) -> str:
    """Like `project_slug`, but a folder without a repository has a name too."""
    return project_slug(folder) or _slug(project_name(folder))


async def in_project(conn: "AsyncConnection", namespace: str, name: str) -> InProject:
    """The sessions and memory files of the project called `name`. Raises
    `UnknownProject` if there is neither."""
    wanted = _slug(name.strip().removesuffix(".git"))
    cwds = await conn.execute(
        "SELECT DISTINCT metadata->>'cwd' FROM episodes "
        "WHERE namespace = %s AND metadata->>'cwd' <> ''",
        (namespace,),
    )
    folders = {cwd: folder_slug(cwd) for (cwd,) in await cwds.fetchall()}
    paths = await conn.execute(
        "SELECT id, path FROM memory_files WHERE namespace = %s AND deleted_at IS NULL",
        (namespace,),
    )
    files = {file: slug_of_path(path) for file, path in await paths.fetchall()}
    known = {slug for slug in (*folders.values(), *files.values()) if slug}
    if wanted not in known:
        raise UnknownProject(name, known)
    return InProject(
        [cwd for cwd, slug in folders.items() if slug == wanted],
        [file for file, slug in files.items() if slug == wanted],
    )


async def known_projects(conn: "AsyncConnection", namespace: str) -> frozenset[str]:
    """The projects that this memory's sessions ran in."""
    rows = await conn.execute(
        "SELECT DISTINCT metadata->>'cwd' FROM episodes "
        "WHERE namespace = %s AND metadata->>'cwd' <> ''",
        (namespace,),
    )
    return frozenset(slug for (cwd,) in await rows.fetchall() if (slug := project_slug(cwd)))
