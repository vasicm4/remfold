"""Bugs found in reviews (week 1, the Dec 18 review fixed in 0.1.2, and the Dec 22
review). Each test reproduces one, then guards the fix."""

import asyncio
import io
import json
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from bench import runner
from bench.datasets import locomo
from bench.setups import NoMemory
from remfold.core.db import open_pool
from remfold.core.embed_queue import EmbeddingWorker
from remfold.core.episodes import EpisodeStore, Role
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.files import FileStore, MemoryFile
from remfold.core.llm import EmbedKind, LLMError
from remfold.core.search import Searcher
from remfold.dream.apply import _keep_lost_entries, apply_ops, parse_ops
from remfold.dream.extract import Finding
from remfold.dream.pipeline import Dreamer
from remfold.dream.rollback import RollbackConflict, rollback_dream
from remfold.dream.runs import DreamRunStore
from remfold.dream.write import findings_to_ops
from remfold.plugins import MemoryPlugin
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.dream_sessions import log_session
from tests.test_bench import FIXTURE


async def test_whitespace_only_step_does_not_jam_the_queue(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    await store.append_step(ep.id, Role.TOOL_RESULT, "\n\t\n")  # btrim keeps tabs/newlines
    await store.append_step(ep.id, Role.USER, "real text after it")
    worker = EmbeddingWorker(pool, FakeEmbedder(DIM))
    async with asyncio.timeout(5):
        assert await worker.drain() == 1
    assert await worker.pending() == 0


async def test_text_blank_after_truncation_does_not_jam_the_queue(
    pool: AsyncConnectionPool,
) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    await store.append_step(ep.id, Role.TOOL_RESULT, " " * 50 + "\n" * 50 + "tail text")
    async with asyncio.timeout(5):
        assert await EmbeddingWorker(pool, FakeEmbedder(DIM), max_chars=40).drain() == 1


class PoisonEmbedder(FakeEmbedder):
    """Fails on one particular text every time, as a provider might on bad input."""

    async def embed(
        self, texts: Sequence[str], *, kind: EmbedKind = "document"
    ) -> list[list[float]]:
        if any("POISON" in t for t in texts):
            raise LLMError("provider rejected input")
        return await super().embed(texts, kind=kind)


async def test_one_unembeddable_row_does_not_block_the_rest(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    await store.append_step(ep.id, Role.USER, "POISON")
    for i in range(5):
        await store.append_step(ep.id, Role.USER, f"fine {i}")
    worker = EmbeddingWorker(pool, PoisonEmbedder(DIM), min_backoff=0.01)
    async with worker:
        async with asyncio.timeout(5):
            await worker.wait_idle()
    assert await worker.pending() == 1  # only the poison row is left


async def test_search_with_large_k_does_not_error(pool: AsyncConnectionPool) -> None:
    store = EpisodeStore(pool)
    ep = await store.open_episode("u1")
    await store.append_step(ep.id, Role.USER, "hello world")
    await EmbeddingWorker(pool, FakeEmbedder(DIM)).drain()
    hits = await Searcher(pool, FakeEmbedder(DIM)).search_steps("u1", "hello", k=5000)
    assert len(hits) == 1


@pytest.mark.parametrize(
    "query",
    ["it's", "a & b | c", "!!!", "O'Brien", "C++", "<->", "'", "\\", "foo:*", "(a", "gpt-4o-mini"],
)
async def test_odd_queries_do_not_crash_search(pool: AsyncConnectionPool, query: str) -> None:
    await Searcher(pool, FakeEmbedder(DIM)).search_steps("u1", query)


def test_truncate_cannot_bypass_append_only(migrated_url: str) -> None:
    with psycopg.connect(migrated_url, autocommit=True) as conn:
        for table in ("steps", "episodes", "file_versions"):
            with pytest.raises(psycopg.errors.RaiseException, match="append-only"):
                conn.execute(f"TRUNCATE {table} CASCADE")


async def test_one_failed_llm_call_does_not_abort_a_benchmark_run() -> None:
    convs = locomo.parse(json.loads(FIXTURE.read_text()))

    def answer(messages: Sequence[dict]) -> str:
        if "When did Ana adopt a cat?" in messages[-1]["content"]:
            raise LLMError("ollama timed out")
        return "Miso"

    verdict = json.dumps({"reasoning": "ok", "verdict": "CORRECT"})
    [result] = await runner.run(
        "locomo",
        convs,
        NoMemory(),
        answer_model=FakeChat([answer] * 3),
        judge_model=FakeChat([verdict] * 2),
        progress=False,
    )
    errors = [r for r in result.records if r.get("error")]
    assert len(result.records) == 3 and len(errors) == 1
    assert result.to_json()["summary"]["overall"]["errors"] == 1


def test_bench_cli_rejects_zero_concurrency() -> None:
    from bench.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "locomo", "--concurrency", "0"])


def test_init_reports_connection_failure_without_traceback(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from remfold.cli import main

    url = "postgresql://nobody:x@127.0.0.1:1/none?connect_timeout=2"
    assert main(["init", "--database-url", url]) == 1
    assert "remfold init:" in capsys.readouterr().err


def test_failed_first_migration_does_not_pin_the_embedding_dim(db_url: str) -> None:
    from remfold.core.migrate import Migration, MigrationError, migrate

    broken = [Migration(1, "0001_broken.sql", "SELECT 1/0;")]
    with pytest.raises(psycopg.errors.DivisionByZero):
        migrate(db_url, 768, broken)
    try:
        migrate(db_url, 1024)  # nothing was built, so a different size must be allowed
    except MigrationError as exc:
        pytest.fail(f"refused after a failed first run: {exc}")


# ---------------------------------------------------------------- Dec 18 review (0.1.2)

REVIEW_NS = "u1"


async def test_merge_keeps_entries_the_proposal_dropped(pool: AsyncConnectionPool) -> None:
    files, runs = FileStore(pool), DreamRunStore(pool)
    await files.write(REVIEW_NS, "a.md", "# A\n\n- fact one\n- fact two\n", reason="seed")
    await files.write(REVIEW_NS, "b.md", "# B\n\n- fact three\n- fact two\n", reason="seed")
    run = await runs.start(REVIEW_NS)
    proposal = parse_ops(
        [
            {
                "op": "merge",
                "sources": ["a.md", "b.md"],
                "target": "a.md",
                "content": "# A\n\n- fact one\n",
                "reason": "same subject",
            }
        ]
    )
    await apply_ops(files, REVIEW_NS, proposal, dream_run_id=run.id, strict=True)
    # Dropped entries come back once each, even one both sources stated.
    assert (await files.read(REVIEW_NS, "a.md")).content == (
        "# A\n\n- fact one\n- fact two\n- fact three\n"
    )
    assert [f.path for f in await files.list_files(REVIEW_NS)] == ["a.md"]
    last = (await files.history(REVIEW_NS, "a.md"))[-1]
    assert last.reason == "same subject (kept 2 source entries verbatim)"


def _memory_file(path: str, content: str) -> MemoryFile:
    now = datetime.now(UTC)
    return MemoryFile(1, REVIEW_NS, path, content, "", 1, now, now, None)


def _finding(**kw: object) -> Finding:
    base = {"kind": "fact", "statement": "x", "file": "projects/falcon.md", "evidence": "s1"}
    return Finding.model_validate(base | kw)


def test_a_new_fact_that_starts_like_a_known_one_is_still_added() -> None:
    memory = [_memory_file("projects/falcon.md", "# Falcon\n\n- Deadline is May 12\n")]
    ops = findings_to_ops(
        [
            _finding(statement="Deadline is May 1"),  # a different fact
            _finding(statement="deadline is  May 12."),  # the same one
        ],
        memory,
    )
    assert [(o.op, o.content) for o in ops] == [("add", "- Deadline is May 1")]


def test_replaces_must_be_a_whole_line() -> None:
    memory = [_memory_file("prefs.md", "# Prefs\n\n- Uses Python 3.12 for scripts\n* Likes tea\n")]
    ops = findings_to_ops(
        [
            # Part of a line: replacing it would leave ".12 for scripts" behind.
            _finding(file="prefs.md", replaces="- Uses Python 3", statement="Uses Go 1.22"),
            # A whole line without its marker: still an update, marker kept.
            _finding(file="prefs.md", replaces="Likes tea", statement="- Likes coffee"),
        ],
        memory,
    )
    assert [(o.op, o.path) for o in ops] == [("update", "prefs.md"), ("add", "prefs.md")]
    assert (ops[0].old_text, ops[0].new_text) == ("Likes tea", "Likes coffee")
    assert ops[1].content == "- Uses Go 1.22"


async def test_a_failed_session_end_hook_loses_no_lines(
    pool: AsyncConnectionPool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from remfold import claude_hooks
    from remfold.config import Settings
    from remfold.sdk.client import Remfold

    memory = Remfold(
        pool,
        FakeEmbedder(DIM),
        run_worker=False,
        settings=Settings(_env_file=None, cache_dir=None),
    )

    async def connect() -> Remfold:
        return memory

    monkeypatch.setattr(claude_hooks, "_connect", connect)
    lines = [
        json.dumps({"type": "user", "message": {"role": "user", "content": f"message {i}\x00"}})
        for i in range(5)
    ]
    payload = {"session_id": "s1"}

    # Fail in the middle of storing the steps: Postgres refuses a NUL character
    # when it is not replaced first.
    monkeypatch.setattr(claude_hooks, "cap_step", lambda text: text)
    with pytest.raises(psycopg.DataError):
        await claude_hooks.session_end(REVIEW_NS, payload, lines)
    async with pool.connection() as conn:
        row = await (await conn.execute("SELECT count(*) FROM episodes")).fetchone()
    assert row == (0,)  # no half session, and no transcript_lines claimed

    monkeypatch.undo()
    monkeypatch.setattr(claude_hooks, "_connect", connect)
    assert await claude_hooks.session_end(REVIEW_NS, payload, lines) == 5
    [episode] = await memory.episodes.undreamed(REVIEW_NS)
    steps = await memory.episodes.list_steps(episode.id)
    assert [s.seq for s in steps] == [0, 1, 2, 3, 4]
    assert steps[0].content == "message 0\ufffd"  # NUL replaced, not lost
    assert episode.metadata["transcript_lines"] == 5


async def test_an_unexpected_consolidate_error_fails_the_run(pool: AsyncConnectionPool) -> None:
    episodes, files = EpisodeStore(pool), FileStore(pool)
    episode = await episodes.open_episode(REVIEW_NS)
    await episodes.append_step(episode.id, Role.USER, "Falcon uses Postgres 16.")
    await episodes.close_episode(episode.id)
    findings = {
        "findings": [
            {
                "kind": "fact",
                "statement": "Falcon uses Postgres 16",
                "file": "projects/falcon",
                "evidence": "s1",
            }
        ]
    }

    def outage(_messages: Sequence[dict]) -> str:
        raise RuntimeError("connection reset")

    with pytest.raises(RuntimeError):
        await Dreamer(pool, FakeChat([json.dumps(findings), outage])).dream(REVIEW_NS)
    [run] = await DreamRunStore(pool).recent(REVIEW_NS)
    assert run.status == "failed" and run.finished_at is not None
    assert run.error == "consolidate pass: RuntimeError: connection reset"
    # Its extract changes were committed; they can be rolled back straight away.
    result = await rollback_dream(files, REVIEW_NS, run.id)
    assert result.removed == ["projects/falcon.md"]


async def test_a_dream_returns_its_connection_to_the_pool_unchanged(migrated_url: str) -> None:
    # One connection, so the dream's lock connection is the one checked after.
    pool = await open_pool(migrated_url, min_size=1, max_size=1)
    try:
        with psycopg.connect(migrated_url, autocommit=True) as other:
            other.execute(
                "SELECT pg_advisory_lock(hashtextextended('remfold.dream:' || %s, 0))",
                (REVIEW_NS,),
            )
            report = await Dreamer(pool, FakeChat()).dream(REVIEW_NS)
        assert report.skipped == "another dream is running for this namespace"
        async with pool.connection() as conn:
            assert conn.autocommit  # as open_pool configured it
    finally:
        await pool.close()


async def test_rollback_of_a_dream_that_frees_a_path_and_reuses_it(
    pool: AsyncConnectionPool,
) -> None:
    files, runs = FileStore(pool), DreamRunStore(pool)
    await files.write(REVIEW_NS, "x.md", "# X\n\n- x fact\n", reason="seed")
    await files.write(REVIEW_NS, "y.md", "# Y\n\n- y fact\n", reason="seed")
    run = await runs.start(REVIEW_NS)
    proposal = parse_ops(
        [
            {
                "op": "merge",
                "sources": ["x.md", "y.md"],
                "target": "y.md",
                "content": "# Y\n\n- y fact\n- x fact\n",
                "reason": "same subject",
            },
            {"op": "add", "path": "x.md", "content": "- brand new", "reason": "new"},
        ]
    )
    await apply_ops(files, REVIEW_NS, proposal, dream_run_id=run.id, strict=True)
    await runs.finish(run.id, "succeeded")

    # Nothing changed after the dream: no conflict, and no force needed.
    result = await rollback_dream(files, REVIEW_NS, run.id)
    assert result.removed == ["x.md"]
    assert sorted(result.restored) == ["x.md", "y.md"]
    assert (await files.read(REVIEW_NS, "x.md")).content == "# X\n\n- x fact\n"
    assert (await files.read(REVIEW_NS, "y.md")).content == "# Y\n\n- y fact\n"


async def test_rollback_still_sees_a_path_re_created_after_the_dream(
    pool: AsyncConnectionPool,
) -> None:
    files, runs = FileStore(pool), DreamRunStore(pool)
    await files.write(REVIEW_NS, "x.md", "# X\n\n- x fact\n", reason="seed")
    run = await runs.start(REVIEW_NS)
    proposal = parse_ops([{"op": "delete", "path": "x.md", "reason": "stale"}])
    await apply_ops(files, REVIEW_NS, proposal, dream_run_id=run.id, strict=True)
    await runs.finish(run.id, "succeeded")
    await files.write(REVIEW_NS, "x.md", "- written by the user", reason="later")

    with pytest.raises(RollbackConflict, match=r"x\.md \(re-created\)"):
        await rollback_dream(files, REVIEW_NS, run.id)


# ---------------------------------------------------------------- Dec 22 review


def _fact(statement: str, file: str = "projects/falcon.md", replaces: str | None = None) -> dict:
    return {
        "kind": "fact",
        "statement": statement,
        "file": file,
        "replaces": replaces,
        "evidence": "s1",
    }


def _findings(*facts: dict) -> str:
    return json.dumps({"findings": list(facts)})


class MeddlingChat(FakeChat):
    """Runs `meddle(call number)` before each reply: what others do to memory
    while the model is thinking."""

    def __init__(self, replies: Sequence[object], meddle: Callable[[int], Awaitable[None]]) -> None:
        super().__init__(replies)
        self.meddle = meddle

    async def structured(self, messages, schema, **kwargs):  # noqa: ANN001, ANN003, ANN202
        await self.meddle(len(self.calls))
        return await super().structured(messages, schema, **kwargs)


async def test_a_correction_survives_a_write_during_the_dream(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    path = "projects/falcon.md"
    await files.write(REVIEW_NS, path, "# Falcon\n\n- Deadline is May 12\n", reason="seed")
    await log_session(episodes, REVIEW_NS, [("user", "The deadline is now June 1.")])

    async def meddle(_call: int) -> None:
        await files.update(REVIEW_NS, path, "is May 12", "is May 12, says Ana", reason="detail")

    correction = _fact("Deadline is June 1", replaces="- Deadline is May 12")
    chat = MeddlingChat([_findings(correction)], meddle)
    report = await Dreamer(pool, chat, files=files).dream(REVIEW_NS, consolidate=False)
    assert report.applied and not report.applied.rejected
    # The old text is gone, so the finding is added; it must not be dropped.
    assert "- Deadline is June 1\n" in (await files.read(REVIEW_NS, path)).content


async def test_consolidate_cannot_delete_a_file_it_did_not_see(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await files.write(REVIEW_NS, "changed.md", "- old fact", reason="seed")
    await files.write(REVIEW_NS, "long.md", "- " + "long fact " * 50, reason="seed")
    await files.write(REVIEW_NS, "stale.md", "- stale fact", reason="seed")

    async def meddle(_call: int) -> None:
        await files.add(REVIEW_NS, "changed.md", "- fact added meanwhile", reason="agent")

    deletes = [
        {"op": "delete", "path": p, "reason": "stale"}
        for p in ("changed.md", "long.md", "stale.md")
    ]
    chat = MeddlingChat([json.dumps({"ops": deletes})], meddle)
    dreamer = Dreamer(pool, chat, files=files, memory_chars=200)
    report = await dreamer.dream(REVIEW_NS, consolidate=True)
    assert "- long.md:" in chat.calls[0][-1]["content"]  # too long: listed by summary only
    assert [f.path for f in await files.list_files(REVIEW_NS)] == ["changed.md", "long.md"]
    assert [o.op.path for o in report.consolidated.rejected] == ["changed.md", "long.md"]


async def test_one_unusable_reply_does_not_block_the_other_sessions(
    pool: AsyncConnectionPool,
) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    bad = await log_session(episodes, REVIEW_NS, [("user", "first")])
    good = await log_session(episodes, REVIEW_NS, [("user", "second")])
    chat = FakeChat(["bad", "bad", "bad", _findings(_fact("Falcon uses Postgres 16"))])
    report = await Dreamer(pool, chat).dream(REVIEW_NS, consolidate=False)
    assert report.run.status == "succeeded"
    assert str(bad) in report.run.error and "\n" not in report.run.error
    assert [str(e) for e in report.run.episodes_in] == [str(good)]
    assert [str(e.id) for e in await episodes.undreamed(REVIEW_NS)] == [str(bad)]
    assert "Postgres 16" in (await files.read(REVIEW_NS, "projects/falcon.md")).content


async def test_a_partly_unusable_session_is_left_whole_for_the_next_dream(
    pool: AsyncConnectionPool,
) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    long = await log_session(episodes, REVIEW_NS, [("user", "x" * 1500), ("user", "y" * 1500)])
    await log_session(episodes, REVIEW_NS, [("user", "short")])
    chat = FakeChat(
        [_findings(_fact("From part one")), "bad", "bad", "bad", _findings(_fact("From short"))]
    )
    await Dreamer(pool, chat, max_input_chars=2000).dream(REVIEW_NS, consolidate=False)
    assert "From part one" not in chat.calls[-1][-1]["content"]  # it will not be saved
    content = (await files.read(REVIEW_NS, "projects/falcon.md")).content
    assert "From short" in content and "From part one" not in content
    assert [str(e.id) for e in await episodes.undreamed(REVIEW_NS)] == [str(long)]


async def test_a_model_outage_still_fails_the_whole_dream(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    for text in ("first", "second"):
        await log_session(episodes, REVIEW_NS, [("user", text)])
    chat = FakeChat([_findings(_fact("Falcon uses Postgres 16"))])  # then it is down
    report = await Dreamer(pool, chat).dream(REVIEW_NS)
    assert report.run.status == "failed"
    assert len(await episodes.undreamed(REVIEW_NS)) == 2
    assert await FileStore(pool).list_files(REVIEW_NS) == []


@pytest.mark.parametrize(
    ("entry", "rewritten"),
    [
        ("- Команда перешла с Kafka на другой брокер", "- Kafka хранит логи"),
        ("- ユーザーは紅茶が好き", "- ユーザーは東京に住んでいる"),
        ("- Kestrel release deadline moved to May 12 2026", "- Kestrel release deadline: May 2026"),
    ],
)
def test_split_and_merge_notice_a_lost_entry(entry: str, rewritten: str) -> None:
    [(_, content)], restored = _keep_lost_entries(entry, [("a.md", rewritten)])
    assert restored == 1 and content.endswith("\n" + entry)


def test_a_restored_code_block_keeps_its_lines() -> None:
    block = "```sh\nmake build\n  make ship\n```"
    source = f"# Deploy\n\n- Owner is Priya\n\n{block}\n\n- Runs nightly\n"
    [(_, content)], restored = _keep_lost_entries(source, [("a.md", "# D\n\n- Owner is Priya\n")])
    assert restored == 2
    assert f"\n{block}\n" in content and content.rstrip().endswith("- Runs nightly")


def test_a_restored_sub_item_does_not_join_another_entry() -> None:
    source = "- Kestrel\n  - owned by Priya\n    since March\n"
    [(_, content)], restored = _keep_lost_entries(source, [("a.md", "- Kestrel\n- Heron\n")])
    assert restored == 1
    assert content == "- Kestrel\n- Heron\n- owned by Priya\n  since March"


async def test_rollback_ignores_a_path_the_dream_only_passed_through(
    pool: AsyncConnectionPool,
) -> None:
    files, runs = FileStore(pool), DreamRunStore(pool)
    run = await runs.start(REVIEW_NS)
    proposal = parse_ops(
        [
            {"op": "add", "path": "tmp.md", "content": "- fact", "reason": "new"},
            {"op": "delete", "path": "tmp.md", "reason": "duplicate"},
            {"op": "add", "path": "kept.md", "content": "- fact", "reason": "new"},
        ]
    )
    await apply_ops(files, REVIEW_NS, proposal, dream_run_id=run.id, strict=True)
    await runs.finish(run.id, "succeeded")
    await files.write(REVIEW_NS, "tmp.md", "- written by the user", reason="later")

    result = await rollback_dream(files, REVIEW_NS, run.id)  # leaves tmp.md alone: no conflict
    assert result.removed == ["kept.md"]
    assert (await files.read(REVIEW_NS, "tmp.md")).content == "- written by the user\n"


def test_transcript_lines_end_only_at_newlines(tmp_path: Path) -> None:
    from remfold.claude_hooks import parse_transcript, read_transcript

    texts = ["use\u2028tabs", "next\x85line", "plain"]
    records = [{"type": "user", "message": {"content": t}} for t in texts]
    path = tmp_path / "t.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), "utf-8")
    lines = read_transcript({"session_id": "s1", "transcript_path": str(path)})
    assert lines is not None and len(lines) == 3  # no extra line for the final newline
    assert [s.content for s in parse_transcript(lines)] == texts


async def test_half_an_emoji_does_not_lose_the_step(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    plugin = MemoryPlugin(REVIEW_NS, episodes=episodes, files=FileStore(pool), strict=True)
    start = await plugin.on_session_start()
    await plugin.on_step(Role.USER, json.loads('"cut \\ud83d here, whole \\ud83d\\ude00"'))
    [step] = await episodes.list_steps(start.episode_id)
    assert step.content == "cut \ufffd here, whole \U0001f600"


async def test_a_session_resumed_after_the_idle_close_is_still_logged(
    pool: AsyncConnectionPool,
) -> None:
    episodes = EpisodeStore(pool)
    plugin = MemoryPlugin(REVIEW_NS, episodes=episodes, files=FileStore(pool))
    start = await plugin.on_session_start({"harness": "test"})
    await plugin.on_step(Role.USER, "before the break")
    assert await episodes.close_idle(timedelta(0)) == [start.episode_id]

    await asyncio.gather(*(plugin.on_step(Role.USER, f"after {i}") for i in range(3)))
    follow_on = plugin.episode_id
    assert follow_on is not None and follow_on != start.episode_id
    assert len(await episodes.list_steps(follow_on)) == 3  # one follow-on, not three
    ended = await plugin.on_session_end()
    assert ended is not None and ended.metadata["continues"] == str(start.episode_id)
    assert len(await episodes.undreamed(REVIEW_NS)) == 2


async def test_structured_tool_results_keep_their_letters(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    plugin = MemoryPlugin(REVIEW_NS, episodes=episodes, files=FileStore(pool), strict=True)
    start = await plugin.on_session_start()
    await plugin.on_tool_result("lookup", {"city": "Niš"})
    [step] = await episodes.list_steps(start.episode_id)
    assert step.content == '{"city": "Niš"}'


async def test_a_lone_unembeddable_step_does_not_block_memory_files(
    pool: AsyncConnectionPool,
) -> None:
    episodes, files = EpisodeStore(pool), FileStore(pool)
    ep = await episodes.open_episode("u1")
    await episodes.append_step(ep.id, Role.USER, "POISON")
    await files.add("u1", "a.md", "- a fact", reason="seed")
    worker = EmbeddingWorker(pool, PoisonEmbedder(DIM), min_backoff=0.01)
    assert await worker.drain() == 1
    assert [c.embedded for c in await files.chunks("u1", "a.md")] == [True]
    assert await worker.drain() == 0  # the poison row is set aside, not an outage


async def test_an_embedding_outage_is_still_raised(pool: AsyncConnectionPool) -> None:
    episodes, files = EpisodeStore(pool), FileStore(pool)
    ep = await episodes.open_episode("u1")
    await episodes.append_step(ep.id, Role.USER, "POISON one")
    await files.add("u1", "a.md", "- POISON two", reason="seed")
    worker = EmbeddingWorker(pool, PoisonEmbedder(DIM))
    with pytest.raises(LLMError):
        await worker.drain()
    worker.embedder = FakeEmbedder(DIM)
    assert await worker.drain() == 2  # nothing was set aside: both are embedded at once


def test_hook_with_invalid_settings_does_not_fail_the_session(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    from remfold.cli import main
    from remfold.config import get_settings

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("REMFOLD_EMBEDDING_DIM", "3072")
    monkeypatch.setattr("sys.stdin", io.StringIO("{}"))
    get_settings.cache_clear()
    try:
        assert main(["hook", "session-start"]) == 0
    finally:
        get_settings.cache_clear()
    assert "remfold hook session-start:" in capsys.readouterr().err


def test_cache_dir_expands_the_home_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from remfold.config import Settings

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("REMFOLD_CACHE_DIR", "~/cache")
    assert Settings(_env_file=None).cache_dir == tmp_path / "cache"
