"""`remfold edit` and `remfold import`: changing memory by hand."""

import os
import re
import shlex
import signal
import sys
import tempfile
from pathlib import Path

import pytest

from remfold.cli import main
from remfold.core.files import ChangedBy, FileStore, Op
from remfold.edit import EditError, editor_command
from tests.test_dream_cli import NS, cli_env, seed  # noqa: F401  (cli_env is a fixture)

# ruff: noqa: F811

CODING = "preferences/coding.md"


@pytest.fixture
def url(cli_env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    drafts = tmp_path / "drafts"
    drafts.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(drafts))
    monkeypatch.delenv("VISUAL", raising=False)
    seed(cli_env[0], lambda pool: FileStore(pool).add(NS, CODING, "- Use ruf", reason="seed"))
    return cli_env[0]


@pytest.fixture
def editor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Sets an editor that runs `code`, with the draft as the Path `f`."""

    def use(code: str) -> None:
        script = tmp_path / "an editor.py"
        script.write_text(
            f"import os, sys\nfrom pathlib import Path\nf = Path(sys.argv[1])\n{code}"
        )
        monkeypatch.setenv("EDITOR", shlex.join([sys.executable, str(script)]))

    return use


def text_of(url: str, path: str = CODING) -> str | None:
    async def go(pool):  # noqa: ANN001, ANN202
        return {f.path: f.content for f in await FileStore(pool).list_files(NS)}.get(path)

    return seed(url, go)


def drafts_left() -> list[Path]:
    return list(Path(tempfile.gettempdir()).glob("*/*"))


# ---------------------------------------------------------------- edit


def test_edit_saves_a_version_by_the_user(url, editor, capsys) -> None:
    editor("assert f.name == 'coding.md'; f.write_text(f.read_text().replace('ruf', 'ruff'))")
    assert main(["edit", "preferences/coding", "--reason", "a typo"]) == 0  # without its .md
    assert "Saved preferences/coding.md (version 2)" in capsys.readouterr().out
    assert text_of(url) == "- Use ruff\n" and not drafts_left()
    last = seed(url, lambda pool: FileStore(pool).history(NS, CODING))[-1]
    assert (last.op, last.changed_by, last.reason) == (Op.UPDATE, ChangedBy.USER, "a typo")


def test_edit_makes_a_new_file(url, editor, capsys) -> None:
    editor("assert f.read_text() == ''; f.write_text('\\ufeff- Deploy on Mondays\\r\\n')")
    assert main(["edit", "workflows/deploy.md"]) == 0
    assert text_of(url, "workflows/deploy.md") == "- Deploy on Mondays\n"


@pytest.mark.parametrize("code", ["pass", "f.write_text(f.read_text() + '\\n\\n')", "f.unlink()"])
def test_edit_without_a_change(url, editor, capsys, code: str) -> None:
    editor(code)
    assert main(["edit", CODING]) == 0
    assert "No change" in capsys.readouterr().out
    assert text_of(url) == "- Use ruf\n" and not drafts_left()


def test_edit_does_not_overwrite_what_changed_meanwhile(url, editor, capsys) -> None:
    editor(f"""
import psycopg, asyncio
from remfold.core.db import open_pool
from remfold.core.files import FileStore
async def go():
    pool = await open_pool({url!r})
    await FileStore(pool).add({NS!r}, {CODING!r}, "- Use uv", reason="a dream")
    await pool.close()
asyncio.run(go())
f.write_text("- Mine")""")
    assert main(["edit", CODING]) == 1
    err = capsys.readouterr().err
    assert "was changed in the meantime" in err
    assert text_of(url) == "- Use ruf\n- Use uv\n"
    [draft] = drafts_left()
    assert draft.read_text() == "- Mine" and str(draft) in err
    assert draft.parent.stat().st_mode & 0o077 == 0  # nobody else reads it


@pytest.mark.parametrize(
    ("code", "why", "kept"),
    [
        ("f.write_text('- Mine'); sys.exit(3)", "status 3", True),
        ("f.write_bytes(b'\\xff\\xfe- Mine')", "not UTF-8", True),
        ("f.write_text('- a\\0b')", "NUL", True),
        ("f.write_text('- a' * 40_000)", "over the 100000 limit", True),
        ("f.write_text(' \\n')", "--delete", False),
        ("sys.exit(1)", "status 1", False),
    ],
)
def test_what_can_not_be_saved_is_kept(url, editor, capsys, code, why, kept) -> None:
    editor(code)
    assert main(["edit", CODING]) == 1
    err = capsys.readouterr().err
    assert why in err and ("What you wrote is in" in err) == kept == bool(drafts_left())
    assert text_of(url) == "- Use ruf\n"


@pytest.mark.parametrize("path", ["memory.md", "../x.md", "preferences/coding.md/x.md"])
def test_edit_says_at_once_that_a_path_can_not_be_used(url, editor, capsys, path: str) -> None:
    editor("raise SystemExit('opened')")
    assert main(["edit", path]) == 1
    assert "opened" not in capsys.readouterr().err and not drafts_left()


def test_ctrl_c_belongs_to_the_editor(url, editor) -> None:
    editor("import signal\nos.kill(os.getppid(), signal.SIGINT)\n"
           "assert signal.getsignal(signal.SIGINT) is signal.default_int_handler\n"
           "f.write_text('- Use uv')")  # fmt: skip
    before = signal.getsignal(signal.SIGINT)
    assert main(["edit", CODING]) == 0
    assert text_of(url) == "- Use uv\n" and signal.getsignal(signal.SIGINT) == before


def test_edit_delete(url, capsys) -> None:
    assert main(["edit", CODING, "--delete"]) == 0
    assert "Removed" in capsys.readouterr().out and text_of(url) is None
    assert main(["edit", CODING, "--delete"]) == 1
    assert "no memory file" in capsys.readouterr().err


def test_which_editor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VISUAL", " ")
    monkeypatch.setenv("EDITOR", "code --wait")
    assert editor_command() == ["code", "--wait"]
    monkeypatch.setenv("VISUAL", "vim")
    assert editor_command() == ["vim"]
    for name in ("VISUAL", "EDITOR"):
        monkeypatch.delenv(name)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(EditError, match="EDITOR"):
        editor_command()


# ---------------------------------------------------------------- import


def folder(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    return root


def test_an_export_comes_back_as_it_was(url, tmp_path, capsys) -> None:
    assert main(["export", "--out", "out"]) == 0
    assert main(["import", "out", "--namespace", "u2"]) == 0
    out = capsys.readouterr().out
    assert "new      preferences/coding.md (10 characters)" in out and "Add --yes" in out
    assert not seed(url, lambda pool: FileStore(pool).list_files("u2"))

    assert main(["import", "out", "--namespace", "u2", "--yes"]) == 0
    assert "Imported 1 file(s)" in capsys.readouterr().out
    [file] = seed(url, lambda pool: FileStore(pool).list_files("u2"))
    assert (file.path, file.content) == (CODING, "- Use ruf\n")
    [version] = seed(url, lambda pool: FileStore(pool).history("u2", CODING))
    assert version.changed_by == ChangedBy.USER
    assert version.reason == "imported from out/preferences/coding.md"

    assert main(["import", "out", "--namespace", "u2", "--yes"]) == 0
    assert "1 file(s) are in memory already" in capsys.readouterr().out


def test_import_only_replaces_when_told(url, tmp_path, capsys) -> None:
    source = folder(tmp_path / "in", {CODING: "- Use black", "workflows/new.md": "- New"})
    assert main(["import", str(source), "--yes"]) == 0
    assert "differs  preferences/coding.md" in capsys.readouterr().out
    assert text_of(url) == "- Use ruf\n" and text_of(url, "workflows/new.md") == "- New\n"
    assert main(["import", str(source), "--yes", "--replace"]) == 0
    assert text_of(url) == "- Use black\n"


def test_one_bad_file_does_not_stop_the_others(url, tmp_path, capsys) -> None:
    source = folder(
        tmp_path / "in",
        {"a.md": "- A", "blank.md": "\n", "big.md": "x" * 100_001, ".git/x.md": "- hidden",
         "memory.md": "# Memory index", "photo.png": "", "preferences/coding.md/x.md": "- X"},
    )  # fmt: skip
    (source / "latin.md").write_bytes(b"caf\xe9")
    os.symlink("/gone", source / "gone.md")
    assert main(["import", str(source), "--yes"]) == 1
    out = capsys.readouterr().out
    refused = dict(re.findall(r"refused  (\S+): (.*)", out))
    assert set(refused) == {"blank.md", "big.md", "latin.md", "preferences/coding.md/x.md"}
    assert "2 file(s) skipped, not memory files: memory.md, photo.png" in out
    assert "hidden" not in out and "Imported 1 file(s)" in out
    assert text_of(url, "a.md") == "- A\n" and text_of(url) == "- Use ruf\n"


def test_one_file_needs_a_place(url, tmp_path, capsys) -> None:
    file = str(
        folder(tmp_path, {"CLAUDE.md": "- Use pnpm\nAPI_KEY=abcd1234efgh5678"}) / "CLAUDE.md"
    )
    assert main(["import", file, "--yes"]) == 1
    assert "--to" in capsys.readouterr().err
    assert main(["import", file, "--to", "projects/shop", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "projects/shop.md" in out and "secrets" in out and "abcd1234" not in out
    assert main(["import", file, "--to", "projects/", "--yes"]) == 0
    assert text_of(url, "projects/CLAUDE.md") == text_of(url, "projects/shop.md")
    assert main(["import", str(tmp_path / "nope")]) == 1
    assert "no such file" in capsys.readouterr().err


def test_a_folder_can_go_into_another(url, tmp_path) -> None:
    source = folder(tmp_path / "in", {"a/b.md": "- B"})
    assert main(["import", str(source), "--to", "/notes/old/", "--yes"]) == 0
    assert text_of(url, "notes/old/a/b.md") == "- B\n"
