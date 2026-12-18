import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from bench import runner
from bench.cli import build_parser
from bench.datasets import locomo
from bench.metrics import normalize_answer, token_f1
from bench.prompts import load_prompt
from bench.setups import SETUPS, NoMemory
from remfold.core.fakes import FakeChat
from remfold.core.llm import Message

FIXTURE = Path(__file__).parent / "fixtures" / "locomo_tiny.json"


def tiny() -> list:
    return locomo.parse(json.loads(FIXTURE.read_text()))


# ---------------------------------------------------------------- loader


def test_parse_orders_sessions_and_keeps_dates_and_photos() -> None:
    [conv] = tiny()
    assert conv.id == "conv-x" and conv.speakers == ("Ana", "Ben")
    assert [s.index for s in conv.sessions] == [1, 2]
    assert conv.sessions[0].date_time == "1:00 pm on 8 May, 2023"
    assert conv.sessions[0].turns[1].text == "Look at this. [shares a photo: a photo of a red bike]"


def test_parse_drops_adversarial_and_stringifies_answers() -> None:
    [conv] = tiny()
    assert [q.category for q in conv.questions] == ["single_hop", "temporal", "multi_hop"]
    assert conv.questions[2].answer == "1"
    assert conv.questions[0].id == "conv-x-q0" and conv.questions[0].evidence == ("D2:1",)
    [only_temporal] = locomo.parse(json.loads(FIXTURE.read_text()), ("temporal",))
    assert [q.question for q in only_temporal.questions] == ["When did Ana adopt a cat?"]


def test_download_rejects_a_tampered_file(tmp_path: Path) -> None:
    (tmp_path / locomo.FILENAME).write_text("[]")
    with pytest.raises(locomo.ChecksumError):
        locomo.download(tmp_path)


# ---------------------------------------------------------------- metrics and prompts


def test_token_f1() -> None:
    assert normalize_answer("The Cat, Miso!") == "cat miso"
    assert token_f1("Miso", "miso") == 1.0
    assert token_f1("a cat called Miso", "Miso") == pytest.approx(0.5)
    assert token_f1("Tofu", "Miso") == 0.0
    assert token_f1("", "") == 1.0


def test_prompts_render_and_have_stable_hashes() -> None:
    p = load_prompt("judge_v1")
    text = p.render(question="Q?", gold="G", answer="A {with braces}")
    assert "Gold answer: G" in text and "A {with braces}" in text
    assert len(p.sha) == 12 and p.sha == load_prompt("judge_v1").sha
    with pytest.raises(KeyError):
        p.render(question="Q?")


# ---------------------------------------------------------------- subset


def test_subset_is_deterministic_and_order_preserving() -> None:
    convs = tiny()
    a = runner.Subset(conversations=1, questions_per_conversation=2, seed=7).apply(convs)
    b = runner.Subset(conversations=1, questions_per_conversation=2, seed=7).apply(convs)
    assert [q.id for q in a[0].questions] == [q.id for q in b[0].questions]
    ids = [q.id for q in a[0].questions]
    assert len(ids) == 2 and ids == sorted(ids)
    assert len(runner.Subset().apply(convs)[0].questions) == 3
    assert len(runner.Subset(questions_per_conversation=99).apply(convs)[0].questions) == 3


# ---------------------------------------------------------------- runner


def scripted_models() -> tuple[FakeChat, FakeChat]:
    answers = {
        "What is the name of Ana's cat?": "Miso",
        "When did Ana adopt a cat?": "I don't know",
        "How many bikes does Ben own?": "one",
    }

    def answer(messages: Sequence[Message]) -> str:
        question = messages[-1]["content"].split("Question: ")[-1].split("\n")[0]
        return answers[question]

    def verdict(messages: Sequence[Message]) -> str:
        content = messages[-1]["content"]
        ok = "Answer to grade: Miso" in content or "Answer to grade: one" in content
        return json.dumps({"reasoning": "compared", "verdict": "CORRECT" if ok else "WRONG"})

    return FakeChat([answer] * 3), FakeChat([verdict] * 3)


async def test_run_scores_and_records_every_question(tmp_path: Path) -> None:
    answer_model, judge_model = scripted_models()
    [result] = await runner.run(
        "locomo",
        tiny(),
        NoMemory(),
        answer_model=answer_model,
        judge_model=judge_model,
        progress=False,
    )
    data = result.to_json()
    overall = data["summary"]["overall"]
    assert overall["n"] == 3 and overall["accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert data["summary"]["by_category"]["temporal"]["accuracy"] == 0.0
    first = data["questions"][0]
    assert first["answer"] == "Miso" and first["correct"] and first["f1"] == 1.0
    assert first["context"] == "(no memories)" and first["answer_tokens_in"] > 0
    assert data["config"]["prompts"].keys() == {"answer_v1", "judge_v1"}
    # The answer prompt names the speakers and carries the memory and question.
    prompt = answer_model.calls[0][0]["content"]
    assert "between Ana and Ben" in prompt and "(no memories)" in prompt
    assert "Question: What is the name of Ana's cat?" in prompt

    path = runner.write_results(result, tmp_path)
    assert json.loads(path.read_text())["summary"]["overall"]["n"] == 3
    assert "overall" in runner.format_summary(result) and "66.7%" in runner.format_summary(result)


async def test_concurrent_run_keeps_question_order() -> None:
    answer_model, judge_model = scripted_models()
    [result] = await runner.run(
        "locomo",
        tiny(),
        NoMemory(),
        answer_model=answer_model,
        judge_model=judge_model,
        concurrency=3,
        progress=False,
    )
    assert [r["id"] for r in result.records] == ["conv-x-q0", "conv-x-q1", "conv-x-q2"]


def test_cli_parses_a_subset_run() -> None:
    args = build_parser().parse_args(
        ["run", "locomo", "--setup", "none", "--conversations", "1", "--questions", "20"]
    )
    assert (args.benchmark, args.setup, args.conversations, args.questions) == (
        "locomo",
        ["none"],
        1,
        20,
    )
    args = build_parser().parse_args(["run", "locomo", "--setup", "all", "--repeats", "3"])
    assert args.setup == list(SETUPS) and args.repeats == 3
    args = build_parser().parse_args(["run", "longmemeval", "--full-context-chars", "600000"])
    assert args.full_context_chars == 600_000 and args.full_context_chars is not None
    args = build_parser().parse_args(["run", "locomo", "--setup", "dream,none,dream"])
    assert args.setup == ["dream", "none"]
    with pytest.raises(SystemExit):
        build_parser().parse_args(["run", "locomo", "--setup", "nope"])


def test_repeats_get_their_own_cache(tmp_path: Path) -> None:
    from bench.cli import repeat_settings
    from remfold.config import Settings

    base = Settings(cache_dir=tmp_path)
    assert repeat_settings(base, 0) is base
    assert repeat_settings(base, 2).cache_dir == tmp_path / "bench-repeats" / "r2"
    off = Settings(cache_dir="")
    assert repeat_settings(off, 1).cache_dir is None


def test_result_files_are_named_by_group_and_repeat(tmp_path: Path) -> None:
    result = runner.RunResult("locomo", "dream", {"group": "g1", "repeat": 2})
    assert runner.write_results(result, tmp_path).name == "g1-locomo-dream-r2.json"


async def test_full_context_keeps_the_latest_sessions() -> None:
    from bench.setups import FullContext

    conv = locomo_conversation()
    full = FullContext()
    await full.ingest(conv)
    text = await full.context(conv, conv.questions[0], "full")
    assert text.startswith("[Session on 1:56 pm on 8 May, 2023]\nCaroline: I went")
    assert "researching adoption" in text and full.stats["conv-x"]["truncated_sessions"] == 0
    full.max_chars = 80
    await full.ingest(conv)
    text = await full.context(conv, conv.questions[0], "full")
    assert "support group" not in text and "adoption" in text
    assert full.stats["conv-x"]["truncated_sessions"] == 1


async def test_a_multi_view_setup_answers_once_per_view() -> None:
    class TwoViews:
        name = "pair"
        views = ("a", "b")

        async def ingest(self, conversation) -> None:  # noqa: ANN001
            self.ingested = conversation.id

        async def context(self, conversation, question, view) -> str:  # noqa: ANN001
            return f"view {view}"

    answers = FakeChat([lambda m: "Miso" if "view a" in m[-1]["content"] else "Tofu"] * 6)
    verdict = json.dumps({"reasoning": "r", "verdict": "CORRECT"})
    wrong = json.dumps({"reasoning": "r", "verdict": "WRONG"})
    judge = FakeChat([lambda m: verdict if "grade: Miso" in m[-1]["content"] else wrong] * 6)
    a, b = await runner.run(
        "locomo", tiny(), TwoViews(), answer_model=answers, judge_model=judge, progress=False
    )
    assert (a.setup, b.setup) == ("a", "b")
    assert a.config["setup"] == "pair" and a.config["view"] == "a"
    assert [r["answer"] for r in a.records] == ["Miso"] * 3
    assert all(r["correct"] for r in a.records) and not any(r["correct"] for r in b.records)
    # Every answer is given before any judging.
    assert len(answers.calls) == 6 and "ingest_seconds" in a.config


# ---------------------------------------------------------------- Remfold setups


def locomo_conversation():  # noqa: ANN201
    from bench.data import Conversation, Question, Session, Turn

    sessions = (
        Session(
            1,
            "1:56 pm on 8 May, 2023",
            (
                Turn("D1:1", "Caroline", "I went to the LGBTQ support group yesterday."),
                Turn("D1:2", "Melanie", "That's great! I painted a sunrise last week."),
            ),
        ),
        Session(
            2,
            "10:37 am on 27 June, 2023",
            (Turn("D2:1", "Caroline", "I'm researching adoption agencies now."),),
        ),
    )
    q = Question("q1", "When did Caroline go to the support group?", "7 May 2023", "2")
    return Conversation("conv-x", ("Caroline", "Melanie"), sessions, (q,))


def test_session_dates_parse() -> None:
    from bench.memory_setups import session_start

    conv = locomo_conversation()
    assert session_start(conv.sessions[0]).isoformat() == "2023-05-08T13:56:00+00:00"
    assert session_start(conv.sessions[1]).isoformat() == "2023-06-27T10:37:00+00:00"


async def test_episodic_and_dream_setups(pool, monkeypatch) -> None:  # noqa: ANN001
    import json

    from bench.memory_setups import Dream, Episodic
    from remfold.core.fakes import FakeChat, FakeEmbedder
    from remfold.sdk.client import Remfold
    from tests.conftest import TEST_EMBEDDING_DIM

    conv = locomo_conversation()
    memory = Remfold(pool, FakeEmbedder(TEST_EMBEDDING_DIM), run_worker=False)

    episodic = Episodic()
    episodic.memory = memory
    await episodic.ingest(conv)
    context = await episodic.context(conv, conv.questions[0], "episodic")
    assert "[1:56 pm on 8 May, 2023] Caroline: I went to the LGBTQ support group" in context
    ns = episodic.namespaces["conv-x"]
    eps = await memory.episodes.undreamed(ns)
    assert [e.started_at.date().isoformat() for e in eps] == ["2023-05-08", "2023-06-27"]

    finding = {
        "kind": "event",
        "statement": "Caroline went to an LGBTQ support group on 2023-05-07.",
        "file": "people/caroline.md",
        "evidence": "session 2023-05-08",
    }
    chat = FakeChat([json.dumps({"findings": [finding]}), '{"ops": []}'])
    monkeypatch.setattr("remfold.sdk.client.get_chat_model", lambda *a, **k: chat)
    dream = Dream()
    dream.memory = memory
    dream.dream_every = 5
    await dream.ingest(conv)  # both sessions in one dream
    assert dream.stats["conv-x"]["dream"]["dreams"] == 1 and dream.stats["conv-x"]["files"] == 1
    assert "session 2 " not in chat.calls[0][1]["content"]
    assert "2023-05-08 13:56 UTC" in chat.calls[0][1]["content"]
    context = await dream.context(conv, conv.questions[0], "dream")
    assert context.startswith("## people/caroline.md\n# Caroline")
    assert "2023-05-07" in context


def _tool_reply(*calls: tuple[str, dict]) -> str:
    return json.dumps({"tool_calls": [{"name": n, "arguments": a} for n, a in calls]})


async def test_tools_setup_saves_through_the_memory_tools(pool) -> None:  # noqa: ANN001
    from bench.memory_setups import Tools
    from remfold.core.fakes import FakeChat, FakeEmbedder
    from remfold.sdk.client import Remfold
    from tests.conftest import TEST_EMBEDDING_DIM

    conv = locomo_conversation()
    add = {
        "path": "people/caroline.md",
        "content": "- 2023-05-07: Caroline went to an LGBTQ support group.",
        "reason": "event from the conversation",
    }
    agent = FakeChat(
        [
            _tool_reply(("add_memory", add), ("no_such_tool", {})),
            "DONE",
            "DONE",  # session 2: nothing new
        ]
    )
    setup = Tools()
    setup.memory = Remfold(pool, FakeEmbedder(TEST_EMBEDDING_DIM), run_worker=False)
    setup.agent = agent
    await setup.ingest(conv)

    stats = setup.stats["conv-x"]
    assert stats["tools"]["sessions"] == 2 and stats["tools"]["turns"] == 3
    assert stats["tools"]["calls"] == 2 and stats["tools"]["errors"] == 1
    assert stats["files"] == 1 and "dream" not in stats
    # The agent saw the memory prompt, the dated transcript, then the tool results.
    first = agent.calls[0]
    assert first[0]["role"] == "system" and "<memory_index>" in first[0]["content"]
    assert "1:56 pm on 8 May, 2023" in first[1]["content"]
    assert "Caroline: I went to the LGBTQ support group" in first[1]["content"]
    results = [m for m in agent.calls[1] if m["role"] == "tool"]
    assert len(results) == 2 and "Error" in results[1]["content"]
    # Session 2's agent sees what session 1 saved.
    assert "people/caroline.md" in agent.calls[2][0]["content"]
    context = await setup.context(conv, conv.questions[0], "tools")
    assert "2023-05-07: Caroline went to an LGBTQ support group" in context


async def test_tools_agent_is_cut_off_and_survives_failures(pool) -> None:  # noqa: ANN001
    from bench.memory_setups import Tools
    from remfold.core.fakes import FakeChat, FakeEmbedder
    from remfold.sdk.client import Remfold
    from tests.conftest import TEST_EMBEDDING_DIM

    conv = locomo_conversation()
    search = _tool_reply(("search_memory", {"query": "Caroline"}))
    setup = Tools()
    setup.tool_rounds = 2
    setup.memory = Remfold(pool, FakeEmbedder(TEST_EMBEDDING_DIM), run_worker=False)
    setup.agent = FakeChat([search, search])  # then runs out: an LLMError in session 2
    await setup.ingest(conv)
    stats = setup.stats["conv-x"]["tools"]
    assert stats["cut_off"] == 1 and stats["failed"] == 1 and stats["sessions"] == 2


async def test_remfold_setup_has_both_views(pool, monkeypatch) -> None:  # noqa: ANN001
    from bench.memory_setups import ToolsAndDream
    from remfold.core.fakes import FakeChat, FakeEmbedder
    from remfold.sdk.client import Remfold
    from tests.conftest import TEST_EMBEDDING_DIM

    conv = locomo_conversation()
    finding = {
        "kind": "fact",
        "statement": "Caroline is researching adoption agencies.",
        "file": "people/caroline.md",
        "evidence": "session 2023-06-27",
    }
    dream_chat = FakeChat([json.dumps({"findings": [finding]}), '{"ops": []}'])
    monkeypatch.setattr("remfold.sdk.client.get_chat_model", lambda *a, **k: dream_chat)
    setup = ToolsAndDream()
    assert setup.views == ("both", "remfold")
    setup.memory = Remfold(pool, FakeEmbedder(TEST_EMBEDDING_DIM), run_worker=False)
    setup.agent = FakeChat(["DONE", "DONE"])
    setup.dream_every = 2
    await setup.ingest(conv)
    await setup.memory.flush()
    stats = setup.stats["conv-x"]
    assert stats["dream"]["dreams"] == 1 and stats["dream"]["undreamed"] == 0
    assert stats["tools"]["sessions"] == 2

    both = await setup.context(conv, conv.questions[0], "both")
    full = await setup.context(conv, conv.questions[0], "remfold")
    assert "adoption agencies" in both and "From past conversations" not in both
    assert full.startswith(both) and "From past conversations:" in full
    assert "[1:56 pm on 8 May, 2023] Caroline: I went to the LGBTQ support group" in full


# ---------------------------------------------------------------- LongMemEval

LME_FIXTURE = Path(__file__).parent / "fixtures" / "longmemeval_tiny.json"


def lme_tiny() -> list:
    from bench.datasets import longmemeval

    return longmemeval.parse(json.loads(LME_FIXTURE.read_text()))


def test_longmemeval_parse_sorts_sessions_and_interleaves_types() -> None:
    from bench.datasets import longmemeval
    from bench.memory_setups import session_start

    convs = lme_tiny()
    # Interleaved by type: the first two cover both types in the fixture.
    assert [c.id for c in convs] == ["q-user-1", "q-time-1", "q-user-2", "q-time-2_abs"]
    first = convs[0]
    assert first.speakers == ("User", "Assistant")
    assert [s.date_time for s in first.sessions] == [
        "2023/05/20 (Sat) 02:21",
        "2023/05/21 (Sun) 10:00",
    ]
    assert first.sessions[1].turns[0].speaker == "User"
    assert first.sessions[1].turns[0].dia_id == "s-b:0"
    assert session_start(first.sessions[0]).isoformat() == "2023-05-20T02:21:00+00:00"
    [q] = first.questions
    assert (q.date, q.category, q.abstention) == (
        "2023/05/30 (Tue) 23:40",
        "single-session-user",
        False,
    )
    assert convs[1].questions[0].answer == "7"
    assert convs[3].questions[0].abstention
    judge_for = longmemeval.RUBRIC.judge_prompt
    assert [judge_for(c.questions[0]) for c in convs] == [
        "judge_lme_default_v1",
        "judge_lme_temporal_v1",
        "judge_lme_default_v1",
        "judge_lme_abstention_v1",
    ]
    only = longmemeval.parse(json.loads(LME_FIXTURE.read_text()), ("temporal-reasoning",))
    assert [c.id for c in only] == ["q-time-1", "q-time-2_abs"]


def test_every_longmemeval_judge_prompt_renders() -> None:
    for name in ("default", "temporal", "update", "preference", "abstention"):
        text = load_prompt(f"judge_lme_{name}_v1").render(question="Q", gold="G", answer="A")
        assert "Q" in text and "G" in text and '"CORRECT"' in text


async def test_longmemeval_run_uses_its_rubric() -> None:
    from bench.datasets import longmemeval

    answers = FakeChat(["I don't know"] * 4)
    verdict = json.dumps({"reasoning": "r", "verdict": "CORRECT"})
    judge_model = FakeChat([verdict] * 4)
    [result] = await runner.run(
        "longmemeval",
        lme_tiny(),
        NoMemory(),
        answer_model=answers,
        judge_model=judge_model,
        progress=False,
        rubric=longmemeval.RUBRIC,
    )
    assert "The current date is 2023/05/30 (Tue) 23:40." in answers.calls[0][0]["content"]
    assert set(result.config["prompts"]) == {
        "answer_lme_v1",
        "judge_lme_default_v1",
        "judge_lme_temporal_v1",
        "judge_lme_abstention_v1",
    }
    judged = [c[0]["content"] for c in judge_model.calls]
    assert "unanswerable question" in judged[3] and "off-by-one" in judged[1]


def test_fetch_downloads_once_and_checks(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    import hashlib
    import io

    from bench.datasets import _download

    body = b'{"ok": true}'
    good = hashlib.sha256(body).hexdigest()
    calls = []

    def urlopen(url, timeout):  # noqa: ANN001, ANN202
        calls.append(url)
        resp = io.BytesIO(body)
        resp.__enter__ = lambda: resp  # type: ignore[method-assign]
        return resp

    monkeypatch.setattr(_download.urllib.request, "urlopen", urlopen)
    path = _download.fetch("https://x.invalid/d.json", tmp_path / "d.json", good)
    assert path.read_bytes() == body
    _download.fetch("https://x.invalid/d.json", tmp_path / "d.json", good)
    assert len(calls) == 1
    with pytest.raises(_download.ChecksumError):
        _download.fetch("https://x.invalid/e.json", tmp_path / "e.json", "0" * 64)
    assert not (tmp_path / "e.json").exists() and not (tmp_path / "e.json.part").exists()
