"""Which project a folder belongs to: its git repository.

Sessions move between the folders of a repository, and agents work in
worktrees of it, so the folder a session ran in says too little.
"""

import os
from functools import lru_cache
from pathlib import Path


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
