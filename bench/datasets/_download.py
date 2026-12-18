"""Download a dataset file once and pin it by checksum."""

import hashlib
import shutil
import urllib.request
from pathlib import Path


class ChecksumError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, path: Path, expected_sha256: str, *, timeout: float = 60) -> Path:
    """Return `path`, downloading it from `url` first if missing.

    A file that does not match the checksum is refused, whether it was
    already there or just downloaded, so every run uses the same data.
    """
    if path.exists():
        if sha256(path) != expected_sha256:
            raise ChecksumError(f"{path} does not match the pinned checksum; delete it to refetch")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=timeout) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)
    if (got := sha256(tmp)) != expected_sha256:
        tmp.unlink()
        raise ChecksumError(
            f"downloaded {path.name} has checksum {got}, expected {expected_sha256}"
        )
    tmp.rename(path)
    return path
