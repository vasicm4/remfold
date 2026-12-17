import json

from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat
from remfold.core.files import ChangedBy, FileStore, Op
from remfold.dream.apply import apply_ops, parse_ops
from remfold.dream.pipeline import Dreamer
from remfold.dream.runs import DreamRunStore
from tests.dream_sessions import PROJECT_SPLIT, SPLIT_SEED, log_session

NS = "u1"

FINDINGS = {
    "findings": [
        {
            "kind": "event",
            "statement": "On 2026-12-17 Atlas was split into Atlas Ingest (Kafka to S3, led by "
            "Priya) and Atlas Insights (Superset dashboards, led by Tom).",
            "file": "projects/atlas.md",
            "evidence": "session 2026-12-17",
        }
    ]
}
SPLIT = {
    "ops": [
        {
            "op": "split",
            "source": "projects/atlas.md",
            "parts": [
                {
                    "path": "projects/atlas-ingest.md",
                    "content": "# Atlas Ingest\n\n- Atlas Ingest is the user's data platform "
                    "ingestion project, split from Atlas on 2026-12-17, led by Priya.\n"
                    "- Atlas Ingest ingestion uses Kafka and lands data in S3.",
                },
                {
                    "path": "projects/atlas-insights.md",
                    "content": "# Atlas Insights\n\n- Atlas Insights dashboards are built in "
                    "Superset; split from Atlas on 2026-12-17, led by Tom.",
                },
            ],
            "reason": "session 2026-12-17: Atlas became two projects",
        }
    ]
}


async def test_split_shows_up_after_one_dream(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await files.add(NS, "projects/atlas.md", SPLIT_SEED, reason="seed")
    await log_session(episodes, NS, PROJECT_SPLIT)
    chat = FakeChat([json.dumps(FINDINGS), json.dumps(SPLIT)])

    report = await Dreamer(pool, chat).dream(NS)

    assert report.run.status == "succeeded" and report.run.error is None
    system, user = chat.calls[1]
    assert "C. Contradiction" in system["content"] and "over 4000 characters" in system["content"]
    assert "=== projects/atlas.md (updated " in user["content"]
    assert "- added to projects/atlas.md:" in user["content"]  # the change just made
    assert [f.path for f in await files.list_files(NS)] == [
        "projects/atlas-ingest.md",
        "projects/atlas-insights.md",
    ]
    assert "projects/atlas.md" not in await files.index(NS)
    v = (await files.history(NS, "projects/atlas-ingest.md"))[-1]
    assert (v.op, v.changed_by, v.dream_run_id) == (Op.SPLIT, ChangedBy.DREAM, report.run.id)
    stored = await DreamRunStore(pool).get(report.run.id)
    assert [o["op"] for o in stored.ops_applied] == ["add", "split"]


async def test_a_failed_consolidation_keeps_the_new_facts(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await log_session(episodes, NS, PROJECT_SPLIT)
    report = await Dreamer(pool, FakeChat([json.dumps(FINDINGS), "x", "y", "z"])).dream(NS)
    assert report.run.status == "succeeded"
    assert report.run.error.startswith("consolidate pass failed")
    assert "Atlas Ingest" in (await files.read(NS, "projects/atlas.md")).content
    assert await episodes.undreamed(NS) == []


async def test_consolidation_runs_only_when_needed(pool: AsyncConnectionPool) -> None:
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await files.add(NS, "projects/atlas.md", SPLIT_SEED, reason="seed")
    await log_session(episodes, NS, [("user", "hi")])
    chat = FakeChat(['{"findings": []}'])
    report = await Dreamer(pool, chat).dream(NS)  # nothing changed, nothing too large
    assert report.consolidated is None and len(chat.calls) == 1

    # Forced, with no new sessions: a run with consolidation only.
    chat = FakeChat([json.dumps(SPLIT)])
    report = await Dreamer(pool, chat).dream(NS, consolidate=True)
    assert report.episodes == [] and len(report.consolidated.applied) == 1
    assert len(await files.list_files(NS)) == 2

    # A file past split_chars triggers it without new facts.
    await log_session(episodes, NS, [("user", "hi")])
    chat = FakeChat(['{"findings": []}', '{"ops": []}'])
    report = await Dreamer(pool, chat, split_chars=50).dream(NS)
    assert len(chat.calls) == 2 and report.consolidated.outcomes == []


async def test_a_reworded_split_is_accepted(pool: AsyncConnectionPool) -> None:
    files, runs = FileStore(pool), DreamRunStore(pool)
    await files.add(NS, "projects/atlas.md", SPLIT_SEED, reason="seed")
    run = await runs.start(NS)
    # gemma4's actual proposal, which an exact-text check refused: every entry
    # is there, reworded.
    ingest = (
        "# Atlas Ingest\n\n- Atlas Ingest keeps the Kafka to S3 pipeline and is led by Priya.\n"
        "- Atlas Ingest is part of the user's data platform project, Atlas, which was split "
        "on 2026-12-17.\n"
    )
    insights = (
        "# Atlas Insights\n\n- Atlas Insights takes the Superset dashboards and is led by Tom.\n"
        "- Atlas Insights is part of the user's data platform project, Atlas, which was split "
        "on 2026-12-17.\n"
    )
    proposal = {
        "op": "split",
        "source": "projects/atlas.md",
        "parts": [
            {"path": "projects/atlas-ingest.md", "content": ingest},
            {"path": "projects/atlas-insights.md", "content": insights},
        ],
        "reason": "Atlas was split",
    }
    await apply_ops(files, NS, parse_ops([proposal]), dream_run_id=run.id, strict=True)
    assert (await files.read(NS, "projects/atlas-insights.md")).content == insights
    # "uses Kafka and lands data in S3" -> "keeps the Kafka to S3 pipeline" keeps
    # too few of its words to count as kept, so the original line is added back
    # to the part it belongs to: a repeat at worst, never a lost fact.
    assert (await files.read(NS, "projects/atlas-ingest.md")).content == (
        ingest + "- Atlas ingestion uses Kafka and lands data in S3.\n"
    )
    reason = (await files.history(NS, "projects/atlas-ingest.md"))[-1].reason
    assert reason == "Atlas was split (kept 1 source entry verbatim)"
