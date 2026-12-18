"""The Mem0 baseline adapter, with fake models (real mem0 and in-process Qdrant)."""

import importlib.util
import json
from pathlib import Path

import pytest

# Not importorskip: importing mem0 before bench.mem0_setup would turn its telemetry on.
if importlib.util.find_spec("mem0") is None:
    pytest.skip("needs the bench dependency group", allow_module_level=True)

from bench.datasets import locomo  # noqa: E402
from bench.mem0_setup import Mem0Setup, role_for  # noqa: E402
from remfold.config import Settings  # noqa: E402
from remfold.core.fakes import FakeChat, FakeEmbedder  # noqa: E402

FIXTURE = Path(__file__).parent / "fixtures" / "locomo_tiny.json"


def extraction(*texts: str) -> str:
    return json.dumps({"memory": [{"id": str(i), "text": t} for i, t in enumerate(texts)]})


async def test_mem0_setup_ingests_with_dates_and_answers(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    [conv] = locomo.parse(json.loads(FIXTURE.read_text()))
    chat = FakeChat(
        [
            extraction("Ben showed Ana a photo of a red bike on 2023-05-08."),
            extraction("Ana adopted a cat named Miso on 2023-05-09."),
        ]
    )
    monkeypatch.setattr("bench.mem0_setup.get_chat_model", lambda *a, **k: chat)
    setup = Mem0Setup(Settings(cache_dir=tmp_path), embedder=FakeEmbedder(64))
    try:
        await setup.ingest(conv)
        from mem0.memory import telemetry

        assert telemetry.MEM0_TELEMETRY is False
        stats = setup.stats["conv-x"]
        assert (stats["adds"], stats["failed"], stats["llm_calls"]) == (2, 0, 2)
        assert stats["memories"] == 2 and stats["tokens_in"] > 0
        # The session date reaches the extraction prompt; Mem0 would otherwise use today.
        first_prompt = chat.calls[0][-1]["content"]
        assert "took place on 1:00 pm on 8 May, 2023" in first_prompt
        assert "Ben: Look at this." in first_prompt

        context = await setup.context(conv, conv.questions[0], "mem0")
        assert "[10:00 am on 9 May, 2023] Ana adopted a cat named Miso" in context
        assert setup.workdir is not None and setup.workdir.is_relative_to(tmp_path)
    finally:
        await setup.close()
    assert not setup.workdir.exists()


async def test_a_failed_extraction_does_not_stop_ingest(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    [conv] = locomo.parse(json.loads(FIXTURE.read_text()))
    chat = FakeChat([extraction("Ana adopted a cat named Miso.")])  # the second call fails
    monkeypatch.setattr("bench.mem0_setup.get_chat_model", lambda *a, **k: chat)
    setup = Mem0Setup(Settings(cache_dir=tmp_path), embedder=FakeEmbedder(64))
    try:
        await setup.ingest(conv)
    finally:
        await setup.close()
    assert setup.stats["conv-x"]["adds"] == 1 and setup.stats["conv-x"]["failed"] == 1


def test_roles() -> None:
    [conv] = locomo.parse(json.loads(FIXTURE.read_text()))
    assert role_for(conv, "Ana") == "user" and role_for(conv, "Ben") == "assistant"
    assert role_for(conv, "Assistant") == "assistant"
