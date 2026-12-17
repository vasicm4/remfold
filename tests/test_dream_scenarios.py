"""The plan's dreaming milestone: after one dream, a scripted change of metric,
a project split and a project merge all show up correctly in memory.

Each scenario runs twice:
- replayed from gemma4 responses recorded in tests/fixtures/dream/, so the
  pipeline is checked deterministically (and in CI);
- live, with `-m live`, against the dream model with the LLM cache off.

`REMFOLD_RECORD=1 uv run pytest -m live tests/test_dream_scenarios.py`
re-records the responses of a live run that passes its checks.
"""

import json
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from remfold.core.episodes import EpisodeStore
from remfold.core.fakes import FakeChat
from remfold.core.files import FileStore, MemoryFile
from remfold.core.llm import ChatModel, StructuredResult
from remfold.dream.pipeline import Dreamer
from tests.dream_sessions import (
    MERGE_SEED,
    METRIC_CHANGE,
    METRIC_SEED,
    PROJECT_MERGE,
    PROJECT_SPLIT,
    SPLIT_SEED,
    Session,
    log_session,
)

FIXTURES = Path(__file__).parent / "fixtures" / "dream"
NS = "u1"


def _text(files: Sequence[MemoryFile]) -> str:
    return "\n".join(f.content for f in files)


def check_metric(files: Sequence[MemoryFile]) -> None:
    text = _text(files)
    assert "p99" in text, text
    stale = [line for line in text.splitlines() if "p95" in line and "p99" not in line]
    assert not stale, f"metric 1 still stated as current: {stale}"


def check_split(files: Sequence[MemoryFile]) -> None:
    def holding(*words: str) -> list[MemoryFile]:
        return [f for f in files if all(w.lower() in f.content.lower() for w in words)]

    ingest = [f for f in holding("Ingest", "Kafka", "Priya") if "superset" not in f.content.lower()]
    insights = [
        f for f in holding("Insights", "Superset", "Tom") if "kafka" not in f.content.lower()
    ]
    assert ingest and insights, "\n\n".join(f"{f.path}:\n{f.content}" for f in files)


def check_merge(files: Sequence[MemoryFile]) -> None:
    paths = [f.path for f in files]
    assert not any("kestrel" in p for p in paths), paths
    heron = [f for f in files if "heron" in f.path]
    assert len(heron) == 1, paths
    content = heron[0].content.lower()
    for fact in ("design system", "design team", "q3"):
        assert fact in content, heron[0].content


@dataclass(frozen=True)
class Scenario:
    name: str
    seed: dict[str, str]
    session: Session
    check: Callable[[Sequence[MemoryFile]], None]


SCENARIOS = [
    Scenario("metric", {"projects/falcon.md": METRIC_SEED}, METRIC_CHANGE, check_metric),
    Scenario("split", {"projects/atlas.md": SPLIT_SEED}, PROJECT_SPLIT, check_split),
    Scenario("merge", MERGE_SEED, PROJECT_MERGE, check_merge),
]


class RecordingChat:
    """Wraps a chat model and keeps every structured reply, for replay."""

    def __init__(self, inner: ChatModel) -> None:
        self.inner = inner
        self.model = inner.model
        self.replies: list[str] = []

    async def chat(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
        return await self.inner.chat(*a, **k)

    async def structured[T: BaseModel](
        self, messages, schema: type[T], **kw
    ) -> StructuredResult[T]:  # noqa: ANN001, ANN003
        result = await self.inner.structured(messages, schema, **kw)
        self.replies.append(result.value.model_dump_json(exclude_none=True))
        return result


async def run_scenario(pool: AsyncConnectionPool, scenario: Scenario, chat: ChatModel):
    files, episodes = FileStore(pool), EpisodeStore(pool)
    for path, content in scenario.seed.items():
        await files.add(NS, path, content, reason="seed")
    await log_session(episodes, NS, scenario.session)
    report = await Dreamer(pool, chat).dream(NS)
    assert report.run.status == "succeeded", report.run.error
    assert await episodes.undreamed(NS) == []
    return report, await files.list_files(NS)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
async def test_replayed_dream(pool: AsyncConnectionPool, scenario: Scenario) -> None:
    replies = json.loads((FIXTURES / f"{scenario.name}.json").read_text())
    chat = FakeChat(replies)
    _, files = await run_scenario(pool, scenario, chat)
    scenario.check(files)
    assert chat.replies == []  # extract and consolidate both ran


@pytest.mark.live
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
async def test_live_dream(pool: AsyncConnectionPool, scenario: Scenario) -> None:
    from remfold.config import Settings
    from remfold.core.llm import get_chat_model

    chat = RecordingChat(get_chat_model(Settings(cache_dir=None), role="dream"))
    report, files = await run_scenario(pool, scenario, chat)
    print(f"\n{scenario.name}: " + "\n".join(f"--- {f.path}\n{f.content}" for f in files))
    scenario.check(files)
    if os.environ.get("REMFOLD_RECORD"):
        FIXTURES.mkdir(parents=True, exist_ok=True)
        (FIXTURES / f"{scenario.name}.json").write_text(json.dumps(chat.replies, indent=1) + "\n")
