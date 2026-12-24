import json
import os

import pytest
from psycopg_pool import AsyncConnectionPool

from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat
from remfold.core.files import FileStore
from remfold.core.llm import LLMError
from remfold.dream.context import (
    batch_units,
    is_with_user,
    load_prompt,
    render_memory,
    session_units,
)
from remfold.dream.extract import extract
from tests.dream_sessions import METRIC_CHANGE, METRIC_SEED, log_session

NS = "u1"
FINDING = {
    "kind": "correction",
    "statement": "From the week of 2026-12-14 the Falcon team reports metric 2 (p99 checkout "
    "latency) instead of metric 1 (p95).",
    "file": "projects/falcon.md",
    "replaces": "- The Falcon team reports weekly on metric 1: p95 checkout latency.",
    "evidence": "session 2026-12-17: user said the team switched to p99",
}


async def scripted(pool: AsyncConnectionPool):
    files, episodes = FileStore(pool), EpisodeStore(pool)
    await files.add(NS, "projects/falcon.md", METRIC_SEED, reason="seed")
    await log_session(episodes, NS, METRIC_CHANGE)
    [episode] = await episodes.undreamed(NS)
    transcript = await episodes.fetch_transcript(NS, episode.id)
    memory = render_memory(await files.list_files(NS), budget=10_000)
    return episode, transcript, memory


async def test_extract_returns_validated_findings(pool: AsyncConnectionPool) -> None:
    episode, transcript, memory = await scripted(pool)
    chat = FakeChat(["not json", json.dumps({"findings": [FINDING], "extra": 1})])
    batches = batch_units(session_units(transcript, 30_000), 30_000)
    result = await extract(chat, memory, batches)

    assert result.calls == 1 and result.usage.tokens_in > 0
    [finding] = result.findings
    assert finding.kind == "correction" and finding.file == "projects/falcon.md"
    system, user = chat.calls[0]
    assert "worth remembering" in system["content"]
    assert "=== projects/falcon.md ===\n# Falcon" in user["content"]
    assert f"### Session {episode.id}, " in user["content"]
    assert "user: Quick update on Falcon" in user["content"]


async def test_extract_gives_up_on_persistently_bad_json(pool: AsyncConnectionPool) -> None:
    _, transcript, memory = await scripted(pool)
    chat = FakeChat(["{}x", '{"findings": [{"kind": "rumour"}]}', "nope"])
    with pytest.raises(LLMError):
        await extract(chat, memory, [session_units(transcript, 30_000)])


async def test_undreamed_skips_open_episodes(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    await episodes.open_episode(NS)
    first = await log_session(episodes, NS, METRIC_CHANGE)
    second = await log_session(episodes, NS, METRIC_CHANGE)
    await log_session(episodes, "u2", METRIC_CHANGE)
    assert [str(e.id) for e in await episodes.undreamed(NS)] == [first, second]


async def test_long_sessions_are_split_and_batched(pool: AsyncConnectionPool) -> None:
    episodes = EpisodeStore(pool)
    await log_session(episodes, NS, [("user", f"fact number {i} " + "x" * 900) for i in range(10)])
    await log_session(episodes, NS, [("user", "short one")])
    units = []
    for ep in await episodes.undreamed(NS):
        units += session_units(await episodes.fetch_transcript(NS, ep.id), budget=3_000)
    assert len(units) == 5  # 10 steps of ~930 characters, 3 per part, then the short one
    assert "(part 1 of 4)" in units[0].text and "(part 4 of 4)" in units[3].text
    assert "fact number 9" in units[3].text
    batches = batch_units(units, budget=3_000)
    assert [len(b) for b in batches] == [1, 1, 1, 2]
    assert all(sum(len(u.text) for u in b) <= 3_000 for b in batches)


@pytest.mark.parametrize(
    ("steps", "with_user"),
    [
        ([("user", "My editor is Helix"), ("assistant", "Noted")], True),
        ([("user", "My editor is Helix")], True),
        ([("user", "Note: use tabs")], True),  # no name of a speaker, or of only one
        ([("user", "Note: use tabs"), ("user", "Also: be brief"), ("user", "thanks")], True),
        # Pasted, but there is an agent, whose user pasted it.
        ([("user", "Ana: hi"), ("user", "Bo: hey"), ("assistant", "What about it?")], True),
        ([("user", "Ana: hi"), ("user", "Bo: hey"), ("tool_call", "{}")], True),
        # As the benchmark logs its conversations.
        ([("user", "Ana: hi"), ("user", "Bo: hey"), ("user", "Ana: my editor is Vim")], False),
        ([("system", "Be brief"), ("user", "Zoë O'Neil: hi"), ("user", "Jean-Luc: hey")], False),
    ],
)
async def test_whose_words_the_user_steps_are(
    pool: AsyncConnectionPool, steps: list, with_user: bool
) -> None:
    """One person's, the user's; or those of people whose conversation was logged."""
    episodes = EpisodeStore(pool)
    await log_session(episodes, "u1", steps)
    [episode] = await episodes.undreamed("u1")
    transcript = await episodes.fetch_transcript("u1", episode.id)
    assert is_with_user(transcript) is with_user
    units = session_units(transcript, 30_000)
    chat = FakeChat(['{"findings": []}'])
    await extract(chat, "(memory is empty)", [units])
    told = load_prompt("extract_user_v1").strip()
    system = chat.calls[0][0]["content"]
    assert system.endswith(told) or system.endswith(told + "\n") if with_user else (
        system == load_prompt("extract_v3")
    )  # fmt: skip


@pytest.mark.parametrize(
    ("file", "where"),
    [
        ("people/the user.md", "people/user.md"),
        ("/people/The-User", "people/user.md"),
        ("people/the_user.md", "people/user.md"),
        ("people/user.md", "people/user.md"),
        ("people/theo.md", "people/theo.md"),
        ("people/the users.md", "people/the users.md"),
    ],
)
async def test_the_user_has_one_file(pool: AsyncConnectionPool, file: str, where: str) -> None:
    episodes = EpisodeStore(pool)
    await log_session(episodes, "u1", [("user", "I live in Graz")])
    [episode] = await episodes.undreamed("u1")
    units = session_units(await episodes.fetch_transcript("u1", episode.id), 30_000)
    found = {"kind": "fact", "statement": "The user lives in Graz.", "file": file, "evidence": "e"}
    result = await extract(FakeChat([json.dumps({"findings": [found]})]), "", [units])
    assert [f.file for f in result.findings] == [where]


def test_memory_past_the_budget_is_listed_not_shown() -> None:
    from datetime import UTC, datetime

    from remfold.core.files import MemoryFile

    now = datetime.now(UTC)

    def mf(path: str, content: str) -> MemoryFile:
        return MemoryFile(1, NS, path, content, "sum of " + path, 1, now, now, None)

    text = render_memory([mf("a.md", "- a\n"), mf("b.md", "- " + "b" * 50 + "\n")], budget=10)
    assert "=== a.md ===\n- a" in text
    assert "- b.md: sum of b.md" in text and "bbbb" not in text
    assert render_memory([], 10) == "(memory is empty)"


@pytest.mark.live
async def test_live_extract_finds_the_metric_change(pool: AsyncConnectionPool) -> None:
    from remfold.config import Settings
    from remfold.core.llm import get_chat_model

    _, transcript, memory = await scripted(pool)
    chat = get_chat_model(Settings(), role="dream")
    result = await extract(chat, memory, [session_units(transcript, 30_000)])
    if os.environ.get("REMFOLD_SHOW"):
        print(json.dumps([f.model_dump() for f in result.findings], indent=2))
    falcon = [f for f in result.findings if "falcon" in f.file.lower()]
    assert falcon, result.findings
    assert any("p99" in f.statement or "metric 2" in f.statement for f in falcon)


def test_unknown_kinds_and_blank_replaces_are_tolerated() -> None:
    from remfold.dream.extract import Finding

    f = Finding.model_validate({**FINDING, "kind": "Person", "replaces": " "})
    assert (f.kind, f.replaces) == ("fact", None)
    assert Finding.model_validate({**FINDING, "kind": "Decision"}).kind == "decision"
