import pydantic
import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.core.files import ChangedBy, FileNotFound, FileStore, Op
from remfold.dream.apply import OpRejected, apply_ops, parse_ops
from remfold.dream.ops import OperationList
from remfold.dream.runs import DreamRunStore

NS = "u1"
FALCON = "# Falcon\n\n- Tracks metric 1\n- Deploys on Fridays\n"


async def setup(pool: AsyncConnectionPool):
    files, runs = FileStore(pool), DreamRunStore(pool)
    await files.add(NS, "projects/falcon.md", FALCON, reason="seed")
    run = await runs.start(NS, model="test", prompt_version="v0")
    return files, runs, run


def ops(*raw: dict) -> list:
    return parse_ops(list(raw))


# ---------------------------------------------------------------- done check


async def test_a_bad_op_in_strict_mode_writes_nothing(pool: AsyncConnectionPool) -> None:
    files, runs, run = await setup(pool)
    proposal = ops(
        {"op": "add", "path": "people/ana.md", "content": "- Ana leads Falcon", "reason": "s1"},
        {
            "op": "update",
            "path": "projects/falcon.md",
            "old_text": "- Tracks metric 9",  # not in the file
            "new_text": "- Tracks metric 2",
            "reason": "s1",
        },
    )
    with pytest.raises(OpRejected, match="operation 1 .update."):
        await apply_ops(files, NS, proposal, dream_run_id=run.id, strict=True)

    assert [f.path for f in await files.list_files(NS)] == ["projects/falcon.md"]
    assert "people/ana.md" not in await files.index(NS)
    stored = await runs.get(run.id)
    assert stored.ops_applied == [] and stored.ops_rejected == []


async def test_a_bad_op_is_rejected_alone_and_logged(pool: AsyncConnectionPool) -> None:
    files, runs, run = await setup(pool)
    proposal = ops(
        {"op": "add", "path": "people/ana.md", "content": "- Ana leads Falcon", "reason": "s1"},
        {"op": "delete", "path": "nope.md", "reason": "s1"},
        {
            "op": "update",
            "path": "projects/falcon.md",
            "old_text": "metric 1",
            "new_text": "metric 2",
            "reason": "session 3: the team switched to metric 2",
        },
    )
    result = await apply_ops(files, NS, proposal, dream_run_id=run.id)
    assert [o.index for o in result.applied] == [0, 2]
    assert [o.index for o in result.rejected] == [1]
    assert "no memory file" in result.rejected[0].error

    falcon = await files.read(NS, "projects/falcon.md")
    assert "- Tracks metric 2" in falcon.content
    last = (await files.history(NS, "projects/falcon.md"))[-1]
    assert (last.changed_by, last.dream_run_id, last.reason) == (
        ChangedBy.DREAM,
        run.id,
        "session 3: the team switched to metric 2",
    )
    stored = await runs.get(run.id)
    assert [o["index"] for o in stored.ops_applied] == [0, 2]
    assert stored.ops_applied[1]["files"] == [{"path": "projects/falcon.md", "version": 2}]
    assert stored.ops_rejected[0]["path"] == "nope.md" and "error" in stored.ops_rejected[0]
    assert "people/ana.md" in await files.index(NS)


# ---------------------------------------------------------------- split / merge


async def test_split_keeps_every_entry(pool: AsyncConnectionPool) -> None:
    files, _, run = await setup(pool)
    proposal = ops(
        {
            "op": "split",
            "source": "projects/falcon.md",
            "parts": [
                {"path": "projects/falcon/metrics.md", "content": "# Metrics\n\n- Tracks metric 1"},
                {"path": "projects/falcon/deploys.md", "content": "- Deploys on Fridays"},
            ],
            "reason": "the file covers two topics",
        }
    )
    result = await apply_ops(files, NS, proposal, dream_run_id=run.id, strict=True)
    assert [p for p, _ in result.applied[0].files] == [
        "projects/falcon.md",
        "projects/falcon/metrics.md",
        "projects/falcon/deploys.md",
    ]
    assert [f.path for f in await files.list_files(NS)] == [
        "projects/falcon/deploys.md",
        "projects/falcon/metrics.md",
    ]
    history = await files.history(NS, "projects/falcon/metrics.md")
    assert [v.op for v in history] == [Op.SPLIT]


async def test_split_into_a_folder_of_the_same_name(pool: AsyncConnectionPool) -> None:
    files, runs = FileStore(pool), DreamRunStore(pool)
    await files.add(NS, "falcon", "- a\n- b", reason="seed")
    run = await runs.start(NS)
    proposal = ops(
        {
            "op": "split",
            "source": "falcon",
            "parts": [
                {"path": "falcon/a.md", "content": "- a"},
                {"path": "falcon/b.md", "content": "- b"},
            ],
            "reason": "r",
        }
    )
    await apply_ops(files, NS, proposal, dream_run_id=run.id, strict=True)
    assert [f.path for f in await files.list_files(NS)] == ["falcon/a.md", "falcon/b.md"]


async def test_split_keeps_an_entry_the_proposal_dropped(pool: AsyncConnectionPool) -> None:
    files, _, run = await setup(pool)
    proposal = ops(
        {
            "op": "split",
            "source": "projects/falcon.md",
            "parts": [
                {"path": "projects/falcon.md", "content": "# Falcon\n\n- Tracks metric 1"},
                {"path": "projects/falcon-ops.md", "content": "- Deploys sometimes"},
            ],
            "reason": "r",
        }
    )
    await apply_ops(files, NS, proposal, dream_run_id=run.id, strict=True)
    # "Deploys on Fridays" is not in either part: it goes, verbatim, to the
    # part it shares most words with.
    assert (await files.read(NS, "projects/falcon-ops.md")).content == (
        "- Deploys sometimes\n- Deploys on Fridays\n"
    )
    assert (await files.read(NS, "projects/falcon.md")).content == (
        "# Falcon\n\n- Tracks metric 1\n"
    )
    last = (await files.history(NS, "projects/falcon-ops.md"))[-1]
    assert last.reason == "r (kept 1 source entry verbatim)"


async def test_merge(pool: AsyncConnectionPool) -> None:
    files, _, run = await setup(pool)
    await files.add(NS, "projects/project-falcon.md", "- Owned by Ana", reason="seed")
    proposal = ops(
        {
            "op": "merge",
            "sources": ["projects/falcon.md", "projects/project-falcon.md"],
            "target": "projects/falcon.md",
            "content": FALCON + "- Owned by Ana\n",
            "reason": "both files describe the Falcon project",
        }
    )
    await apply_ops(files, NS, proposal, dream_run_id=run.id, strict=True)
    assert [f.path for f in await files.list_files(NS)] == ["projects/falcon.md"]
    assert "- Owned by Ana" in (await files.read(NS, "projects/falcon.md")).content
    assert (await files.history(NS, "projects/falcon.md"))[-1].op == Op.MERGE
    gone = (await files.history(NS, "projects/project-falcon.md"))[-1]
    assert gone.op == Op.DELETE and gone.reason.startswith("merged into projects/falcon.md")


async def test_merge_into_an_unrelated_existing_file_is_rejected(
    pool: AsyncConnectionPool,
) -> None:
    files, _, run = await setup(pool)
    await files.add(NS, "a.md", "- a", reason="seed")
    await files.add(NS, "b.md", "- b", reason="seed")
    proposal = ops(
        {
            "op": "merge",
            "sources": ["a.md", "b.md"],
            "target": "projects/falcon.md",
            "content": "- a\n- b",
            "reason": "r",
        }
    )
    result = await apply_ops(files, NS, proposal, dream_run_id=run.id)
    assert "already exists" in result.rejected[0].error
    assert len(await files.list_files(NS)) == 3


async def test_later_ops_see_earlier_ones(pool: AsyncConnectionPool) -> None:
    files, _, run = await setup(pool)
    proposal = ops(
        {"op": "add", "path": "people/ana.md", "content": "- Ana leads Falcon", "reason": "r"},
        {
            "op": "update",
            "path": "people/ana.md",
            "old_text": "leads",
            "new_text": "founded",
            "reason": "r",
        },
    )
    result = await apply_ops(files, NS, proposal, dream_run_id=run.id, strict=True)
    assert len(result.applied) == 2
    assert (await files.read(NS, "people/ana.md")).content == "- Ana founded Falcon\n"


# ---------------------------------------------------------------- validation


def test_schema_rejects_malformed_ops() -> None:
    bad = [
        {"op": "rename", "path": "a.md", "reason": "r"},
        {"op": "add", "path": "a.md", "content": "x"},  # no reason
        {"op": "add", "path": "a.md", "content": "x", "reason": "r", "extra": 1},
        {
            "op": "split",
            "source": "a.md",
            "parts": [{"path": "b.md", "content": "x"}],
            "reason": "r",
        },
        {
            "op": "split",
            "source": "a.md",
            "parts": [{"path": "b.md", "content": "x"}, {"path": "/b.md", "content": "y"}],
            "reason": "r",
        },
        {
            "op": "merge",
            "sources": ["a.md", "a.md"],
            "target": "a.md",
            "content": "x",
            "reason": "r",
        },
    ]
    for raw in bad:
        with pytest.raises(pydantic.ValidationError):
            parse_ops([raw])
    assert OperationList.model_validate({"ops": []}).ops == []


async def test_run_must_be_running_and_in_the_namespace(pool: AsyncConnectionPool) -> None:
    files, runs, run = await setup(pool)
    add = ops({"op": "add", "path": "x.md", "content": "- x", "reason": "r"})
    with pytest.raises(ValueError, match="another namespace"):
        await apply_ops(files, "u2", add, dream_run_id=run.id)
    await runs.finish(run.id, "succeeded")
    with pytest.raises(ValueError, match="not running"):
        await apply_ops(files, NS, add, dream_run_id=run.id)
    with pytest.raises(FileNotFound):
        await files.read(NS, "x.md")
