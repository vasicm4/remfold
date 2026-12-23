"""Bugs found in the Dec 23 hunt (T43). Each test reproduced one, and guards the fix."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import litellm
import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.claude_hooks import Logged, parse_transcript
from remfold.cli import main
from remfold.config import Settings, get_settings
from remfold.core.cache import DiskCache
from remfold.core.chunking import chunk_markdown
from remfold.core.episodes import EpisodeStore, Role
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.files import FileStore
from remfold.core.llm import InvalidReply, LiteLLMChat, LLMError, get_chat_model
from remfold.core.search import Searcher
from remfold.dream.apply import _keep_lost_entries, apply_ops, parse_ops
from remfold.dream.extract import Finding, Findings
from remfold.dream.ops import AddOp
from remfold.dream.pipeline import Dreamer
from remfold.dream.review import approve
from remfold.dream.rollback import RollbackConflict, rollback_dream
from remfold.dream.runs import DreamRunStore
from remfold.dream.write import findings_to_ops, target_path
from remfold.export import ExportError, write_tree
from remfold.forget import forget
from remfold.plugins import MemoryPlugin
from remfold.recall import query_of
from remfold.tools import MemoryTools
from tests.conftest import TEST_EMBEDDING_DIM as DIM

NS = "u1"


def found(*facts: dict) -> str:
    base = {"kind": "fact", "statement": "the sky is blue", "file": "a.md", "evidence": "said"}
    return json.dumps({"findings": [base | f for f in facts]})


async def a_session(pool: AsyncConnectionPool, *texts: str) -> None:
    episodes = EpisodeStore(pool)
    episode = await episodes.open_episode(NS)
    for text in texts:
        await episodes.append_step(episode.id, "user", text)
    await episodes.close_episode(episode.id)


# ---------------------------------------------------------------- transcripts


def queued(prompt: object, **extra: object) -> str:
    attachment = {"type": "queued_command", "prompt": prompt, "commandMode": "prompt"}
    at = "2026-12-01T10:00:00Z"
    return json.dumps({"type": "attachment", "timestamp": at, "attachment": attachment | extra})


def test_a_prompt_typed_while_the_agent_works_is_logged() -> None:
    steps = parse_transcript(
        [
            queued("use tabs", origin={"kind": "human"}),
            queued([{"type": "text", "text": "and no semicolons"}]),
            queued("from an agent", origin={"kind": "peer"}, isMeta=True),
            queued("done", commandMode="task-notification", origin={"kind": "task-notification"}),
            json.dumps({"type": "attachment", "attachment": {"type": "date", "prompt": "x"}}),
            json.dumps({"type": "attachment", "attachment": None}),
        ]
    )
    assert [(s.role, s.content) for s in steps] == [
        (Role.USER, "use tabs"),
        (Role.USER, "and no semicolons"),
    ]
    assert steps[0].at and steps[0].at.year == 2026


def test_what_the_harness_writes_is_not_logged_as_the_users() -> None:
    summary = "This session is being continued from a previous conversation that ran out of context"

    def user(content: object, **extra: object) -> str:
        return json.dumps({"type": "user", "message": {"content": content}} | extra)

    lines = [
        user("The user wants tabs", isCompactSummary=True),
        user(f"{summary}. The user wants tabs"),
        user("<task-notification>the build is done</task-notification>"),
        user([{"type": "text", "text": "<agent-message>hello</agent-message>"}]),
        user("a real prompt"),
    ]
    assert [s.content for s in parse_transcript(lines)] == ["a real prompt"]


async def test_a_forgotten_session_still_knows_where_its_transcript_was(
    pool: AsyncConnectionPool,
) -> None:
    episodes, files = EpisodeStore(pool), FileStore(pool)
    meta = {"source": "claude-code", "claude_session_id": "s", "transcript_lines": 3}
    ep = await episodes.log_episode(NS, [("user", "hi", None)], meta | {"transcript_mark": "ab12"})
    await forget(files, NS, text="ab1", dry_run=False)
    await forget(files, NS, session=ep.id, dry_run=False)
    kept = (await episodes.get_episode(ep.id)).metadata
    assert Logged(kept["transcript_lines"], kept["transcript_mark"]) == Logged(3, "ab12")


# ---------------------------------------------------------------- recall


@pytest.mark.parametrize(
    ("prompt", "query"),
    [
        ("never write scripts in /tmp for this", "never write scripts in /tmp for this"),
        ("why does src/foo fail to build", "why does src/foo fail to build"),
        (" /review the last commit in detail", "the last commit in detail"),
    ],
)
def test_only_a_leading_slash_command_is_left_out(prompt: str, query: str) -> None:
    assert query_of(prompt) == query


# ---------------------------------------------------------------- dreaming


def test_an_entry_inside_a_longer_one_is_not_kept() -> None:
    parts, lost = _keep_lost_entries(
        "- Deadline is May 1\n- Uses tabs\n", [("a.md", "- Deadline is May 12\n- Uses tabs.\n")]
    )
    assert lost == 1 and parts[0][1].endswith("\n- Deadline is May 1")


async def test_a_blank_statement_replaces_nothing(pool: AsyncConnectionPool) -> None:
    file = await FileStore(pool).add(NS, "a.md", "- old fact", reason="r")
    blank = {"kind": "correction", "statement": " - ", "file": "a.md", "evidence": "e"}
    findings = [Finding(**blank), Finding(**blank, replaces="- old fact")]
    assert findings_to_ops(findings, [file]) == []


def test_a_version_number_is_no_file_extension() -> None:
    assert target_path("projects/release-1.2") == "projects/release-1.2.md"
    assert target_path("projects/release-1.2", {"projects/release-1.2"}) == "projects/release-1.2"
    assert target_path("a/b.md") == "a/b.md" and target_path("b.txt") == "b.txt"


@pytest.mark.parametrize("field", ["statement", "evidence", "file", "replaces"])
async def test_a_nul_in_a_reply_does_not_fail_the_dream(
    pool: AsyncConnectionPool, field: str
) -> None:
    await a_session(pool, "hello")
    fact = {"statement": "sky\0", "file": "a.md", field: "a\0b"}
    report = await Dreamer(pool, FakeChat([found(fact)])).dream(NS, consolidate=False)
    assert report.run and report.run.status == "succeeded"
    assert len(await FileStore(pool).list_files(NS)) == 1


async def test_a_nul_in_an_operation_does_not_fail_the_dream(pool: AsyncConnectionPool) -> None:
    await a_session(pool, "hello")
    ops = {"ops": [{"op": "update", "path": "a.md", "old_text": "a\0", "new_text": "", "reason": "r"}]}  # fmt: skip # noqa: E501
    report = await Dreamer(pool, FakeChat([found({}), json.dumps(ops)])).dream(NS)
    assert report.run and report.run.status == "succeeded" and not report.run.error
    assert report.consolidated and len(report.consolidated.rejected) == 1


@pytest.mark.parametrize("review", [False, True])
async def test_findings_a_file_refuses_are_kept_elsewhere(
    pool: AsyncConnectionPool, review: bool
) -> None:
    files = FileStore(pool, max_file_chars=200)
    await files.add(NS, "a.md", "- x", reason="r")
    await files.add(NS, "full.md", "- old\n- " + "y" * 185, reason="r")
    await a_session(pool, "hello")
    facts = found(
        {"file": "a.md/b.md"},
        {"file": "full.md", "statement": "the grass is green"},
        {"file": "full.md", "statement": "new and longer than it was", "replaces": "- old"},
        {"file": "c.md", "statement": "fine"},
    )
    dreamer = Dreamer(pool, FakeChat([facts]), files=files)
    report = await dreamer.dream(NS, consolidate=False, review=review)
    if review:
        await approve(files, NS)
    assert report.applied and len(report.applied.rejected) == 3
    content = (await files.read(NS, "notes/unsorted.md")).content
    assert content.count("# Unsorted") == 1
    lines = content.splitlines()[2:]
    assert sorted(lines) == ["- new and longer than it was", "- the grass is green", "- the sky is blue"]  # fmt: skip # noqa: E501
    assert (await files.read(NS, "c.md")).content == "# C\n\n- fine\n"


async def test_an_empty_session_costs_no_model_call(pool: AsyncConnectionPool) -> None:
    await a_session(pool)
    chat = FakeChat()
    report = await Dreamer(pool, chat).dream(NS)
    assert report.run and report.run.status == "succeeded" and chat.calls == []
    assert await EpisodeStore(pool).undreamed(NS) == []


async def test_tokens_of_failed_calls_are_counted(pool: AsyncConnectionPool) -> None:
    await a_session(pool, "hello")
    await a_session(pool, "hello again")

    async def tokens(*replies: str) -> int:
        report = await Dreamer(pool, FakeChat(replies)).dream(NS)
        assert report.run
        return (await DreamRunStore(pool).get(report.run.id)).tokens_out

    bad = "not json at all"
    assert await tokens(*[bad] * 6) == 24  # no session got through
    assert await tokens(found({})) == len(found({}).split())  # then the model was gone
    facts = found({})
    assert await tokens(facts, facts, bad, bad, bad) == 2 * len(facts.split()) + 12  # consolidate


async def test_a_reply_without_a_choice_is_an_unusable_reply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def nothing(**_: object) -> SimpleNamespace:
        return SimpleNamespace(choices=[], usage=None)

    monkeypatch.setattr(litellm, "acompletion", nothing)
    with pytest.raises(InvalidReply):
        await LiteLLMChat("openai/x").structured([{"role": "user", "content": "x"}], Findings)


# ---------------------------------------------------------------- rollback


async def dreamed(files: FileStore, *ops: dict):
    runs = DreamRunStore(files.pool)
    run = await runs.start(NS)
    parsed = parse_ops([{"reason": "r"} | op for op in ops])
    await apply_ops(files, NS, parsed, dream_run_id=run.id, strict=True)
    await runs.finish(run.id, "succeeded")
    return run.id


async def test_dreams_can_be_rolled_back_one_after_the_other(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await files.add(NS, "a.md", "- one", reason="r")
    first = await dreamed(
        files,
        {"op": "update", "path": "a.md", "old_text": "one", "new_text": "two"},
        {"op": "add", "path": "b.md", "content": "- b"},
    )
    second = await dreamed(
        files,
        {"op": "update", "path": "a.md", "old_text": "two", "new_text": "three"},
        {"op": "delete", "path": "b.md"},
    )
    with pytest.raises(RollbackConflict):  # the wrong way round
        await rollback_dream(files, NS, first)
    await rollback_dream(files, NS, second)
    result = await rollback_dream(files, NS, first)
    assert (result.restored, result.removed) == (["a.md"], ["b.md"])
    assert [(f.path, f.content) for f in await files.list_files(NS)] == [("a.md", "- one\n")]


async def test_rollback_still_refuses_what_changed(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    run = await dreamed(files, {"op": "add", "path": "b.md", "content": "- b"})
    await files.delete(NS, "b.md", reason="r")
    with pytest.raises(RollbackConflict):
        await rollback_dream(files, NS, run)
    await files.add(NS, "b.md", "- mine", reason="r")
    with pytest.raises(RollbackConflict):
        await rollback_dream(files, NS, run)
    assert (await files.read(NS, "b.md")).content == "- mine\n"


# ---------------------------------------------------------------- core


def test_a_code_block_that_starts_on_a_list_item_ends_there() -> None:
    text = "- ```bash\n  # sync\n\n  uv sync\n  ```\n- second\n1. ~~~\n   x\n   ~~~\n- third\n"
    chunks = [c.text for c in chunk_markdown(text)]
    assert chunks == [
        "- ```bash\n  # sync\n\n  uv sync\n  ```",
        "- second",
        "1. ~~~\n   x\n   ~~~",
        "- third",
    ]


async def test_an_added_paragraph_does_not_join_the_entry_above(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    for text in ("- Uses tabs.", "The office is in Oslo.", "The cat is Miso.", "- One\n- Two"):
        await files.add(NS, "a.md", text, reason="r")
    assert [c.text for c in await files.chunks(NS, "a.md")] == [
        "- Uses tabs.", "The office is in Oslo.", "The cat is Miso.", "- One", "- Two",
    ]  # fmt: skip


def test_a_broken_cache_only_means_no_cache(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    cache._db.execute("INSERT INTO cache VALUES ('bad', '{')")
    assert cache.get("bad") is None
    cache._db.execute("DROP TABLE cache")
    cache.set("k", [1.0])
    assert cache.get("k") is None

    (tmp_path / "file").touch()
    s = Settings(_env_file=None, cache_dir=tmp_path / "file" / "cache")
    assert get_chat_model(s).cache is None


@pytest.mark.parametrize(
    ("tool", "args"), [("search_memory", {"query": "a\0b"}), ("fetch_memory", {"path": "a\0/"})]
)
async def test_a_nul_in_a_tool_call_is_an_error_result(
    pool: AsyncConnectionPool, tool: str, args: dict
) -> None:
    searcher = Searcher(pool, FakeEmbedder(DIM))
    tools = MemoryTools(NS, files=FileStore(pool), episodes=EpisodeStore(pool), searcher=searcher)
    assert (await tools.call(tool, args)).is_error


async def test_a_tool_result_that_is_not_json_does_not_break_the_agent(
    pool: AsyncConnectionPool,
) -> None:
    episodes = EpisodeStore(pool)
    plugin = MemoryPlugin(NS, episodes=episodes, files=FileStore(pool))
    start = await plugin.on_session_start()
    loop: dict = {}
    loop["self"] = loop
    await plugin.on_tool_call("t", loop)
    await plugin.on_tool_result("t", {(1, 2): "three"})
    steps = (await episodes.fetch_transcript(NS, start.episode_id)).steps
    assert [s.role for s in steps] == [Role.TOOL_CALL, Role.TOOL_RESULT]
    assert "three" in steps[1].content


# ---------------------------------------------------------------- command line


@pytest.fixture
def cli(migrated_url: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("REMFOLD_DATABASE_URL", migrated_url)
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", str(DIM))
    monkeypatch.setenv("REMFOLD_CACHE_DIR", "")
    monkeypatch.setenv("REMFOLD_LLM_API_BASE", "http://127.0.0.1:1")
    monkeypatch.chdir(tmp_path)
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


@pytest.mark.parametrize("command", ["init", "mcp", "export", "calibrate", "inspect"])
def test_invalid_settings_are_no_traceback(cli, monkeypatch, capsys, command: str) -> None:
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", "abc")
    get_settings.cache_clear()
    assert main([command]) == 1
    assert f"remfold {command}: " in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["review", "--approve", "--dream", ""],
        ["inspect", "--dream", ""],
        ["mcp", "--namespace", ""],
        ["init", "--database-url", ""],
        ["init", "--embedding-dim", "0"],
        ["export", "--out", ""],
        ["worker", "--once", "--interval-hours", "0"],
        ["worker", "--once", "--interval-hours", "-1"],
        ["worker", "--once", "--interval-hours", "nan"],
    ],
)
def test_an_empty_or_zero_option_is_refused_not_ignored(argv: list[str], capsys) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2 and "must" in capsys.readouterr().err


def test_recall_with_the_model_down_is_no_traceback(cli, capsys) -> None:
    assert main(["recall", "what did we decide about tabs"]) == 1
    assert "remfold recall: embedding call to" in capsys.readouterr().err


def test_mcp_with_the_database_down_is_no_traceback(cli, monkeypatch) -> None:
    monkeypatch.setenv("REMFOLD_DATABASE_URL", "postgresql://x:y@127.0.0.1:1/z")
    command = [sys.executable, "-m", "remfold.cli", "mcp"]  # it reads the real stdin
    done = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, timeout=60)
    assert done.returncode == 1 and b"Traceback" not in done.stderr
    assert b"remfold mcp: cannot open the memory: " in done.stderr


def test_export_stays_in_its_folder(cli, capsys) -> None:
    project = cli / "project"
    project.mkdir()
    for namespace in ("../../escaped", str(cli / "escaped")):
        assert main(["export", "--namespace", namespace]) == 1
        assert "--out" in capsys.readouterr().err
    assert not (cli / "escaped").exists() and not (cli.parent / "escaped").exists()
    assert main(["export", "--namespace", "team/ann"]) == 0
    assert (cli / "remfold-export/team/ann/memory.md").is_file()


def test_export_to_a_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "out").touch()
    with pytest.raises(ExportError, match="not a directory"):
        write_tree([("a.md", "x")], tmp_path / "out")


async def test_dream_all_goes_on_after_a_failure(cli, pool, monkeypatch, capsys) -> None:
    import asyncio

    from remfold.sdk.client import Remfold

    episodes = EpisodeStore(pool)
    for ns in ("a", "b"):
        episode = await episodes.open_episode(ns)
        await episodes.append_step(episode.id, "user", "hello")
        await episodes.close_episode(episode.id)
    tried = []

    async def dream(self: Remfold, ns: str, **_: object):
        tried.append(ns)
        raise RuntimeError("boom")

    async def flush(self: Remfold, **_: object) -> None:
        pass  # there is no model to wait for

    monkeypatch.setattr(Remfold, "dream", dream)
    monkeypatch.setattr(Remfold, "flush", flush)
    assert await asyncio.to_thread(main, ["dream", "--all"]) == 1
    assert sorted(tried) == ["a", "b"] and capsys.readouterr().err.count("boom") == 2


def test_an_llm_error_says_what_was_spent() -> None:
    assert LLMError("down").usage.tokens_in == 0
    assert AddOp(op="add", path="a\0", content="x", reason="r").path == "a\ufffd"
