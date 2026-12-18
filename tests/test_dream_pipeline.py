import json

from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat
from remfold.core.files import ChangedBy, FileStore
from remfold.dream.extract import Finding
from remfold.dream.pipeline import PROMPT_VERSION, Dreamer
from remfold.dream.runs import DreamRunStore
from remfold.dream.write import findings_to_ops
from tests.dream_sessions import METRIC_CHANGE, METRIC_SEED, log_session

NS = "u1"
OLD = "- The Falcon team reports weekly on metric 1: p95 checkout latency."
CORRECTION = {
    "kind": "correction",
    "statement": "The Falcon team reports weekly on metric 2: p99 checkout latency "
    "(switched from p95 in the week of 2026-12-14).",
    "file": "projects/falcon.md",
    "replaces": OLD,
    "evidence": "session 2026-12-17: user said the team switched to p99",
}
NEW_FACT = {
    "kind": "preference",
    "statement": "The user wants weekly status notes kept under 100 words.",
    "file": "preferences/writing",
    "replaces": None,
    "evidence": "session 2026-12-17",
}


def finding(**kw: object) -> Finding:
    return Finding.model_validate({**NEW_FACT, **kw})


# ---------------------------------------------------------------- done check


async def test_dream_writes_versions_with_reasons_and_marks_episodes(
    pool: AsyncConnectionPool,
) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await files.add(NS, "projects/falcon.md", METRIC_SEED, reason="seed")
    first = await log_session(episodes, NS, METRIC_CHANGE)
    second = await log_session(episodes, NS, [("user", "hi"), ("assistant", "hello")])
    chat = FakeChat([json.dumps({"findings": [CORRECTION, NEW_FACT]}), '{"findings": []}'])

    report = await Dreamer(pool, chat).dream(NS, consolidate=False)

    # One extract call per session; the second sees what the first found, unsaved.
    assert report.skipped is None and len(chat.calls) == 2
    first_call, second_call = (call[-1]["content"] for call in chat.calls)
    assert "found earlier in this dream" not in first_call and "user: hi" not in first_call
    found = "found earlier in this dream, not saved yet ===\n- The Falcon team reports weekly"
    assert found in second_call
    assert "user: hi" in second_call
    run = report.run
    assert run.status == "succeeded" and run.prompt_version == PROMPT_VERSION
    assert sorted(map(str, run.episodes_in)) == sorted([first, second])
    assert run.tokens_in > 0 and len(run.ops_applied) == 2 and run.ops_rejected == []
    assert await episodes.undreamed(NS) == []
    for ep_id in (first, second):
        assert (await episodes.get_episode(ep_id)).dreamed_at is not None

    falcon = await files.read(NS, "projects/falcon.md")
    assert "metric 2: p99" in falcon.content and "metric 1" not in falcon.content
    last = (await files.history(NS, "projects/falcon.md"))[-1]
    assert (last.changed_by, last.dream_run_id) == (ChangedBy.DREAM, run.id)
    assert last.reason == "correction: session 2026-12-17: user said the team switched to p99"

    prefs = await files.read(NS, "preferences/writing.md")
    assert prefs.content == (
        "# Writing\n\n- The user wants weekly status notes kept under 100 words.\n"
    )

    again = await Dreamer(pool, FakeChat()).dream(NS)
    assert again.skipped == "no new sessions" and again.run is None


async def test_a_model_failure_leaves_episodes_for_the_next_dream(
    pool: AsyncConnectionPool,
) -> None:
    episodes = EpisodeStore(pool)
    await log_session(episodes, NS, METRIC_CHANGE)
    report = await Dreamer(pool, FakeChat(["bad", "bad", "bad"])).dream(NS)
    assert report.run.status == "failed" and "LLMError" in report.run.error
    assert len(await episodes.undreamed(NS)) == 1
    assert await FileStore(pool).list_files(NS) == []


async def test_one_dream_per_namespace_at_a_time(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    await log_session(episodes, NS, METRIC_CHANGE)
    stale = await DreamRunStore(pool).start(NS)  # e.g. a worker killed mid-dream
    async with pool.connection() as conn:
        await conn.set_autocommit(True)
        await conn.execute("SELECT pg_advisory_lock(hashtextextended('remfold.dream:u1', 0))")
        busy = await Dreamer(pool, FakeChat()).dream(NS)
        await conn.execute("SELECT pg_advisory_unlock(hashtextextended('remfold.dream:u1', 0))")
        await conn.set_autocommit(False)
    assert busy.skipped.startswith("another dream") and busy.run is None
    assert (await DreamRunStore(pool).get(stale.id)).status == "running"

    report = await Dreamer(pool, FakeChat(['{"findings": []}'])).dream(NS, consolidate=False)
    assert report.run.status == "succeeded" and report.findings == []
    assert await episodes.undreamed(NS) == []
    stale = await DreamRunStore(pool).get(stale.id)
    assert (stale.status, stale.error) == ("failed", "interrupted")


# ---------------------------------------------------------------- findings -> ops


def memory_file(path: str, content: str):
    from datetime import UTC, datetime

    from remfold.core.files import MemoryFile

    now = datetime.now(UTC)
    return MemoryFile(1, NS, path, content, "", 1, now, now, None)


def test_findings_to_ops() -> None:
    memory = [
        memory_file("projects/falcon.md", METRIC_SEED),
        memory_file("people/ana.md", "# Ana\n\n- Ana leads Falcon.\n"),
    ]
    ops = findings_to_ops(
        [
            Finding.model_validate(CORRECTION),
            # quoted from another file than the one named: still found
            finding(
                kind="correction",
                file="projects/falcon.md",
                replaces="- Ana leads Falcon.",
                statement="Ana left Falcon on 2026-12-01.",
            ),
            # superseded text that is not in memory: added instead
            finding(
                kind="correction",
                file="projects/falcon.md",
                replaces="- nowhere",
                statement="Falcon moved to the payments org.",
            ),
            finding(),
            finding(statement="Status notes go out on Mondays."),
            finding(file="memory.md", statement="Lost fact."),
            finding(file="../etc/passwd", statement="Odd path."),
        ],
        memory,
    )
    assert [(o.op, o.path) for o in ops] == [
        ("update", "projects/falcon.md"),
        ("update", "people/ana.md"),
        ("add", "projects/falcon.md"),
        ("add", "preferences/writing.md"),
        ("add", "notes/unsorted.md"),
    ]
    assert ops[1].new_text == "- Ana left Falcon on 2026-12-01."
    assert ops[2].content == "- Falcon moved to the payments org."  # existing file: no heading
    assert ops[3].content == (
        "# Writing\n\n- The user wants weekly status notes kept under 100 words.\n"
        "- Status notes go out on Mondays."
    )
    assert ops[3].reason.startswith("2 findings: preference: ")
    assert ops[4].content == "# Unsorted\n\n- Lost fact.\n- Odd path."


def test_a_multi_entry_replaces_is_added_not_applied() -> None:
    memory = [memory_file("projects/falcon.md", METRIC_SEED)]
    two_lines = "- Falcon is the user's checkout-latency project at Acme.\n" + OLD
    [op] = findings_to_ops([finding(file="projects/falcon.md", replaces=two_lines)], memory)
    assert op.op == "add"  # restructuring is left to the consolidate pass


def test_entries_already_in_the_file_are_not_added_again() -> None:
    memory = [memory_file("preferences/writing.md", "# Writing\n\n- Use short sentences.\n")]
    ops = findings_to_ops(
        [
            finding(statement="use  short sentences."),  # same entry, other spacing and case
            finding(statement="Avoid jargon."),
            finding(statement="Avoid jargon."),
        ],
        memory,
    )
    assert [(o.op, o.content) for o in ops] == [("add", "- Avoid jargon.")]
