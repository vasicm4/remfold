"""Dreams that wait for approval: nothing is written until then, and what is
written is what was shown."""

import json
import shlex
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from remfold.cli import main
from remfold.config import get_settings
from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat
from remfold.core.files import FileStore
from remfold.dream.pipeline import Dreamer, DreamReport
from remfold.dream.review import (
    FileChange,
    NoProposal,
    Review,
    StaleProposal,
    approve,
    changes_text,
    discard,
    review,
    review_text,
)
from remfold.dream.rollback import rollback_dream
from remfold.dream.runs import DreamRun, DreamRunStore
from remfold.dream.worker import dream_once
from remfold.forget import forget, report_text
from remfold.inspect import dream_view, overview
from tests.dream_sessions import PROJECT_SPLIT, SPLIT_SEED, log_session
from tests.test_dream_cli import cli_env, seed  # noqa: F401  (cli_env is a fixture)
from tests.test_dream_consolidate import FINDINGS as SPLIT_FINDINGS
from tests.test_dream_consolidate import SPLIT
from tests.test_forget import dump

NS = "u1"
REPLIES = [json.dumps(SPLIT_FINDINGS), json.dumps(SPLIT)]
ATLAS = "projects/atlas.md"


async def propose(pool: AsyncConnectionPool, ns: str = NS) -> DreamReport:
    """A proposal that adds to atlas.md, then splits it into two new files."""
    await FileStore(pool).add(ns, ATLAS, SPLIT_SEED, reason="seed")
    await log_session(EpisodeStore(pool), ns, PROJECT_SPLIT)
    return await Dreamer(pool, FakeChat(REPLIES), review=True).dream(ns)


async def contents(pool: AsyncConnectionPool, ns: str = NS) -> dict[str, str]:
    return {f.path: f.content for f in await FileStore(pool).list_files(ns)}


# ---------------------------------------------------------------- propose and approve


async def test_a_proposal_changes_nothing(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    report = await propose(pool)
    assert report.run.status == "proposed" and report.run.ops_applied == []
    assert await contents(pool) == {ATLAS: SPLIT_SEED}
    assert len(await files.history(NS, ATLAS)) == 1
    assert "atlas-ingest" not in await files.index(NS)
    assert len(await episodes.undreamed(NS)) == 1

    text = changes_text(report.changes)
    assert f"=== {ATLAS} (removed)" in text and "atlas-ingest.md (new file)" in text
    assert "-- Atlas ingestion uses Kafka" in text and "split: " in text

    found = await review(files, NS)
    assert found.changes == report.changes and found.stale is None
    assert "--approve" in review_text(found)
    assert await contents(pool) == {ATLAS: SPLIT_SEED}  # looking changes nothing either
    assert (await DreamRunStore(pool).get(report.run.id)).status == "proposed"


async def test_approving_writes_what_a_direct_dream_would(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    report = await propose(pool)
    run = await approve(files, NS)

    await files.add("direct", ATLAS, SPLIT_SEED, reason="seed")
    await log_session(EpisodeStore(pool), "direct", PROJECT_SPLIT)
    direct = await Dreamer(pool, FakeChat(REPLIES)).dream("direct")

    assert await contents(pool) == await contents(pool, "direct")
    assert {c.path: c.after for c in report.changes if c.after} == await contents(pool)
    assert run.status == "succeeded" and run.proposal is None
    assert run.ops_applied == direct.run.ops_applied
    assert run.ops_rejected == direct.run.ops_rejected
    assert await EpisodeStore(pool).undreamed(NS) == []
    assert "atlas-ingest" in await files.index(NS)
    for path in await contents(pool):
        mine, theirs = await files.history(NS, path), await files.history("direct", path)
        assert [(v.op, v.changed_by, v.reason) for v in mine] == [
            (v.op, v.changed_by, v.reason) for v in theirs
        ]
    with pytest.raises(NoProposal):
        await approve(files, NS)

    result = await rollback_dream(files, NS, report.run.id)
    assert result.restored == [ATLAS] and await contents(pool) == {ATLAS: SPLIT_SEED}


async def test_a_file_created_and_removed_again_in_one_dream(pool: AsyncConnectionPool) -> None:
    """Consolidating away a file the same dream made, in review and directly."""
    finding = {"kind": "fact", "statement": "Tea.", "file": "a.md", "evidence": "e"}
    other = {**finding, "file": "b.md", "statement": "Coffee."}
    drop = {"op": "delete", "path": "a.md", "reason": "same as b"}
    replies = [json.dumps({"findings": [finding, other]}), json.dumps({"ops": [drop]})]
    for ns, in_review in ((NS, True), ("direct", False)):
        await log_session(EpisodeStore(pool), ns, [("user", "hi")])
        await Dreamer(pool, FakeChat(replies)).dream(ns, review=in_review)
    await approve(FileStore(pool), NS)
    assert list(await contents(pool)) == list(await contents(pool, "direct")) == ["b.md"]


async def test_a_dream_with_no_changes_needs_no_review(pool: AsyncConnectionPool) -> None:
    await log_session(EpisodeStore(pool), NS, [("user", "hi")])
    report = await Dreamer(pool, FakeChat(['{"findings": []}'])).dream(NS, review=True)
    assert report.run.status == "succeeded" and len(report.run.episodes_in) == 1
    assert await EpisodeStore(pool).undreamed(NS) == []
    assert await review(FileStore(pool), NS) is None


async def test_failures_in_review_mode(pool: AsyncConnectionPool) -> None:
    await log_session(EpisodeStore(pool), NS, PROJECT_SPLIT)
    report = await Dreamer(pool, FakeChat(["x", "y", "z"])).dream(NS, review=True)
    assert report.run.status == "failed"
    # Without the consolidate pass there is still something to propose.
    chat = FakeChat([REPLIES[0], "x", "y", "z"])
    report = await Dreamer(pool, chat).dream(NS, review=True)
    assert report.run.status == "proposed" and "consolidate pass failed" in report.run.error
    assert [c.path for c in (await review(FileStore(pool), NS)).changes] == [ATLAS]


# ---------------------------------------------------------------- waiting


async def test_other_dreams_wait_for_the_review(pool: AsyncConnectionPool) -> None:
    await propose(pool)
    for in_review in (True, False):
        again = await Dreamer(pool, FakeChat()).dream(NS, review=in_review, consolidate=True)
        assert "waiting for `remfold review`" in again.skipped
    tick = await dream_once(Dreamer(pool, FakeChat()), EpisodeStore(pool), idle=timedelta(hours=1))
    assert not tick.errors and tick.reports[0].skipped
    runs = DreamRunStore(pool)
    text = await overview(FileStore(pool), EpisodeStore(pool), runs, NS)
    assert "waiting for your review" in text
    assert "Proposed, not written:\n  [apply 0]" in dream_view(await runs.pending(NS))


async def test_a_change_to_a_touched_file_blocks_approval(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await propose(pool)
    await files.add(NS, "notes/other.md", "- unrelated", reason="agent")
    assert (await review(files, NS)).stale is None

    await files.add(NS, ATLAS, "- Atlas moved to GCS", reason="agent")
    before = await contents(pool)
    found = await review(files, NS)
    assert ATLAS in found.stale and "can't be approved" in review_text(found)
    with pytest.raises(StaleProposal, match="--redream"):
        await approve(files, NS)
    assert await contents(pool) == before
    assert (await DreamRunStore(pool).pending(NS)) is not None


@pytest.mark.parametrize("path", ["projects/atlas-ingest.md", "projects/atlas-ingest.md/x.md"])
async def test_a_new_file_in_the_way_blocks_approval(pool: AsyncConnectionPool, path: str) -> None:
    files = FileStore(pool)
    await propose(pool)
    await files.add(NS, path, "- taken", reason="agent")
    before = await contents(pool)
    assert (await review(files, NS)).stale
    with pytest.raises(StaleProposal):
        await approve(files, NS)
    assert await contents(pool) == before


async def test_a_file_made_again_at_the_same_version_blocks_approval(
    pool: AsyncConnectionPool,
) -> None:
    files = FileStore(pool)
    await propose(pool)
    await files.delete(NS, ATLAS, reason="agent")
    await files.add(NS, ATLAS, SPLIT_SEED, reason="agent")
    with pytest.raises(StaleProposal):
        await approve(files, NS)


# ---------------------------------------------------------------- discard


async def test_discard(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    report = await propose(pool)
    run = await discard(files, NS)
    assert run.status == "discarded" and await contents(pool) == {ATLAS: SPLIT_SEED}
    assert await episodes.undreamed(NS) == []  # or the next dream proposes it again
    assert await review(files, NS) is None
    with pytest.raises(ValueError, match="changed nothing"):
        await rollback_dream(files, NS, report.run.id)


async def test_discard_and_dream_again(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await propose(pool)
    await discard(files, NS, redream=True)
    again = await Dreamer(pool, FakeChat(REPLIES)).dream(NS, review=True)
    assert again.run.status == "proposed"
    await approve(files, NS)


async def test_a_proposal_cannot_be_rolled_back(pool: AsyncConnectionPool) -> None:
    report = await propose(pool)
    with pytest.raises(ValueError, match="changed nothing"):
        await rollback_dream(FileStore(pool), NS, report.run.id, force=True)


async def test_namespaces_do_not_mix(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await propose(pool)
    await propose(pool, "u2")
    await approve(files, "u2")
    assert await contents(pool) == {ATLAS: SPLIT_SEED}
    assert await review(files, "u3") is None


# ---------------------------------------------------------------- what is shown


async def test_only_the_dream_that_was_shown_is_settled(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    first = (await propose(pool)).run
    await discard(files, NS, first.id, redream=True)
    second = (await Dreamer(pool, FakeChat(REPLIES), review=True).dream(NS)).run
    assert second.id != first.id
    for settle in (approve, discard):
        with pytest.raises(NoProposal, match="not waiting for review any more"):
            await settle(files, NS, first.id)
    assert await contents(pool) == {ATLAS: SPLIT_SEED}
    assert (await approve(files, NS, second.id)).status == "succeeded"


def test_the_commands_name_the_dream_and_its_namespace() -> None:
    run = DreamRun(
        uuid4(), "it's me", datetime.now(UTC), None, "proposed", [], [], [], None, None, 0, 0, None
    )
    text = review_text(Review(run))
    commands = [line.split() for line in text.splitlines() if line.startswith("  remfold")]
    for line in [line for line in text.splitlines() if line.startswith("  remfold")]:
        args = shlex.split(line)
        assert args[2] == "--namespace=it's me" and args[3:5] == ["--dream", str(run.id)]
    assert len(commands) == 2


def test_a_diff_shows_every_change_and_nothing_else() -> None:
    change = FileChange(
        "a.md",
        "- one\n- two\n",
        "- one\u2028- two\n- evil\x1b[2K\x1b[1G- tea\n",
        ["update: tidy\n\n=== other.md (removed)"],
    )
    text = changes_text([change])
    assert "+- one\\u2028- two" in text and "+- evil\\x1b[2K\\x1b[1G- tea" in text
    assert "\x1b" not in text and "\n=== other.md" not in text
    assert "@@ -0,0 +1 @@\n+- x" in changes_text([FileChange("b.md", None, "- x\n", [])])


async def test_operations_keep_their_numbers(pool: AsyncConnectionPool) -> None:
    def replies() -> FakeChat:
        ops = [
            {"op": "delete", "path": "zz.md", "text": None, "reason": "no such file"},
            {"op": "add", "path": "b.md", "content": "- b", "reason": "new"},
        ]
        return FakeChat([json.dumps(SPLIT_FINDINGS), json.dumps({"ops": ops})])

    logs = []
    for ns, waits in (("direct", False), ("reviewed", True)):
        await FileStore(pool).add(ns, ATLAS, SPLIT_SEED, reason="seed")
        await log_session(EpisodeStore(pool), ns, PROJECT_SPLIT)
        run = (await Dreamer(pool, replies(), review=waits).dream(ns, consolidate=True)).run
        if waits:
            run = await approve(FileStore(pool), ns)
        logs.append([(o["stage"], o["index"], o["op"]) for o in run.ops_applied + run.ops_rejected])
    assert logs[0] == logs[1] and ("consolidate", 1, "add") in logs[0]


# ---------------------------------------------------------------- forget


async def test_forgotten_text_leaves_the_proposal(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await propose(pool)
    await forget(files, NS, text="Priya", dry_run=False)
    assert "priya" not in (await dump(pool)).lower()
    await approve(files, NS)  # the rest still goes in
    text = str(await contents(pool))
    assert "Priya" not in text and "[forgotten]" in text and "Tom" in text


@pytest.mark.parametrize("text", ["reason", "base", "stages", "path"])
async def test_forgetting_a_word_the_proposal_is_built_with(
    pool: AsyncConnectionPool, text: str
) -> None:
    files = FileStore(pool)
    await propose(pool)
    await forget(files, NS, text=text, dry_run=False)
    found = await review(files, NS)
    if found is None:
        return
    assert found.stale is None  # or it would have been dropped
    await approve(files, NS)


async def propose_edit(pool: AsyncConnectionPool, before: str, old: str, new: str) -> None:
    """A proposal to replace `old` with `new` in a file that holds `before`."""
    await FileStore(pool).add(NS, "a.md", before, reason="seed")
    await log_session(EpisodeStore(pool), NS, [("user", f"it is {new} now")])
    finding = {"kind": "fact", "statement": new, "file": "a.md", "replaces": old, "evidence": "e"}
    dreamer = Dreamer(pool, FakeChat([json.dumps({"findings": [finding]})]), review=True)
    report = await dreamer.dream(NS, consolidate=False)
    assert report.run.status == "proposed", report


@pytest.mark.parametrize(
    ("before", "old", "new", "what", "gone"),
    [
        # The edit joins the text to what is in the file already.
        ("- p95 checkout", "- p95 checkout", "p99 checkout", {"text": "p99 checkout"}, "p99 c"),
        ("- PASSWORD=TBD", "- PASSWORD=TBD", "PASSWORD=hunter2zz9", {"secrets": True}, "hunter2"),
        ("- password: hunter22", "- password: hunter22", "nothing", {"secrets": True}, "hunter22"),
    ],
)
async def test_what_a_proposal_would_write_is_forgotten_too(
    pool: AsyncConnectionPool, before: str, old: str, new: str, what: dict[str, Any], gone: str
) -> None:
    files = FileStore(pool)
    await propose_edit(pool, before, old, new)
    preview = await forget(files, NS, **what)
    done = await forget(files, NS, **what, dry_run=False)
    assert preview.proposal_dropped == done.proposal_dropped
    if await review(files, NS):
        await approve(files, NS)
    assert gone not in await dump(pool)


async def test_a_text_that_only_an_approval_would_make(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    await files.add(NS, "a.md", "- Reports p95 checkout", reason="seed")
    episode = await log_session(EpisodeStore(pool), NS, [("user", "hi")])
    run = await DreamRunStore(pool).start(NS)
    [file] = await files.list_files(NS)
    op = {"op": "update", "path": "a.md", "old_text": "p95", "new_text": "p99", "reason": "r"}
    await DreamRunStore(pool).propose(
        run.id,
        {"stages": [{"stage": "apply", "ops": [op]}], "base": {"a.md": [file.id, file.version]}},
        episodes=[UUID(str(episode))],
        rejected=[],
    )
    preview = await forget(files, NS, text="p99 checkout")
    assert preview.found and "Would discard the dream" in report_text(preview)
    assert await review(files, NS) is not None
    await forget(files, NS, text="p99 checkout", dry_run=False)
    assert await review(files, NS) is None
    assert len(await EpisodeStore(pool).undreamed(NS)) == 1  # the next dream reads it again


async def test_forgetting_a_session_clears_what_was_rejected(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    report = await propose(pool)
    async with pool.connection() as conn:
        await conn.execute(
            "UPDATE dream_runs SET ops_rejected = %s",
            (Jsonb([{"op": "add", "text": "9 Oak Ave"}]),),
        )
    await forget(files, NS, session=report.run.episodes_in[0], dry_run=False)
    assert "Oak" not in await dump(pool)


async def test_a_forgotten_session_takes_the_proposal_with_it(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    report = await propose(pool)
    other = await log_session(EpisodeStore(pool), NS, [("user", "hi")])
    [session] = report.run.episodes_in
    preview = await forget(files, NS, session=session)
    assert "Would discard the dream waiting" in report_text(preview)
    assert await review(files, NS) is not None

    done = await forget(files, NS, session=session, dry_run=False)
    assert "Discarded the dream" in report_text(done) and done.read_by == []
    assert await review(files, NS) is None
    assert "Priya" not in await dump(pool)
    assert [str(e.id) for e in await EpisodeStore(pool).undreamed(NS)] == [other]


async def test_forgetting_the_session_of_a_discarded_dream(pool: AsyncConnectionPool) -> None:
    files = FileStore(pool)
    report = await propose(pool)
    await discard(files, NS)
    await forget(files, NS, session=report.run.episodes_in[0], dry_run=False)
    assert "Priya" not in await dump(pool)


async def test_forget_all_with_a_proposal(pool: AsyncConnectionPool) -> None:
    await propose(pool)
    await forget(FileStore(pool), NS, everything=True, dry_run=False)
    assert await review(FileStore(pool), NS) is None


# ---------------------------------------------------------------- the CLI


def test_cli_review(
    cli_env,  # noqa: ANN001, F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    url, replies = cli_env

    async def start(pool: AsyncConnectionPool) -> None:
        await FileStore(pool).add(NS, ATLAS, SPLIT_SEED, reason="seed")
        await log_session(EpisodeStore(pool), NS, PROJECT_SPLIT)

    assert main(["review"]) == 0
    assert "No dream is waiting" in capsys.readouterr().out
    assert main(["review", "--approve"]) == 1
    assert "no dream is waiting" in capsys.readouterr().err
    assert main(["review", "--redream"]) == 1
    capsys.readouterr()

    seed(url, start)
    replies.extend(REPLIES)
    monkeypatch.setenv("REMFOLD_DREAM_REVIEW", "true")
    get_settings.cache_clear()
    assert main(["dream"]) == 0
    out = capsys.readouterr().out
    assert "operation(s) proposed" in out and "(new file)" in out and "--approve" in out
    assert seed(url, contents) == {ATLAS: SPLIT_SEED}
    assert main(["dream"]) == 0
    assert "skipped, an earlier dream is waiting" in capsys.readouterr().out
    assert main(["review"]) == 0
    assert "Memory has not changed yet" in capsys.readouterr().out
    assert main(["doctor", "--no-models"]) in (0, 1)
    assert "waiting for your approval" in capsys.readouterr().out

    assert main(["review", "--discard", "--redream"]) == 0
    assert "will be dreamed again" in capsys.readouterr().out
    replies.extend(REPLIES)
    assert main(["dream", "--no-review"]) == 0  # over the setting
    assert "applied" in capsys.readouterr().out
    assert len(seed(url, contents)) == 2


def test_cli_approve(cli_env, capsys: pytest.CaptureFixture[str]) -> None:  # noqa: ANN001, F811
    url, replies = cli_env

    async def start(pool: AsyncConnectionPool) -> None:
        await FileStore(pool).add(NS, ATLAS, SPLIT_SEED, reason="seed")
        await log_session(EpisodeStore(pool), NS, PROJECT_SPLIT)

    seed(url, start)
    replies.extend(REPLIES)
    assert main(["dream", "--review"]) == 0
    assert main(["review", "--approve"]) == 0
    out = capsys.readouterr().out
    assert "Approved dream" in out and f"remfold rollback --namespace={NS} --dream" in out
    assert len(seed(url, contents)) == 2
