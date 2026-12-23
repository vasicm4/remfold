"""`remfold calibrate`: the cutoff that tells helpful messages from others."""

import json
import re
import stat

import pytest

from remfold.calibrate import Calibration, Judged, best_cutoff, calibrate, report, save
from remfold.cli import main
from remfold.config import Settings, get_settings, user_env_file
from remfold.core.episodes import NewStep
from remfold.core.fakes import FakeChat, FakeEmbedder
from remfold.core.llm import LLMError
from remfold.sdk.client import Remfold
from tests.conftest import TEST_EMBEDDING_DIM as DIM
from tests.test_recall import env  # noqa: F401  (a fixture)

# ruff: noqa: F811


def pairs(helpful: list[float], others: list[float]) -> list[Judged]:
    return [Judged(s, True) for s in helpful] + [Judged(s, False) for s in others]


def test_the_best_cutoff() -> None:
    assert best_cutoff(pairs([0.8, 0.9], [0.5, 0.6])) == (0.7, 1.0)
    cut, separation = best_cutoff(pairs([0.6, 0.8, 0.9, 0.9], [0.5, 0.5, 0.7, 0.4]))
    assert cut == 0.75 and separation == 0.75  # 0.55 does as well
    assert best_cutoff(pairs([0.5, 0.5], [0.5])) == (0.5, 0.0)
    assert best_cutoff([]) == (0.0, 0.0)
    # Below zero too: some models use the whole range.
    assert best_cutoff(pairs([0.1], [-0.5]))[0] == -0.2


def test_the_report() -> None:
    result = Calibration("m", 0.5, prompts=2, judged=pairs([0.8, 0.9], [0.55, 0.3]), cutoff=0.7)
    text = "\n".join(report(result))
    assert re.search(r"now: 0\.500 +100% +50%", text)
    assert re.search(r"measured: 0\.700 +100% +0%", text)
    result.now = None
    assert "now: none known" in "\n".join(report(result))


WORDS = [
    "amber",
    "birch",
    "cedar",
    "delta",
    "ember",
    "fjord",
    "grove",
    "heath",
    "inlet",
    "jetty",
    "knoll",
    "larch",
    "mango",
    "nylon",
]


def judge(messages) -> str:  # noqa: ANN001
    """Finds a message helpful if it shares the prompt's first word."""
    verdicts = []
    for n, part in enumerate(re.split(r"^# Prompt \d+\n", messages[-1]["content"], flags=re.M)[1:]):
        prompt, *found = part.strip().splitlines()
        helpful = [m for m, line in enumerate(found, start=1)
                   if line.split(": ", 1)[1].split()[0] == prompt.split()[0]]  # fmt: skip
        verdicts.append({"number": n + 1, "helpful": helpful})
    return json.dumps({"verdicts": verdicts})


@pytest.fixture
async def memory(env):
    """Two sessions about each of 14 things: a prompt in both, and much that is
    common to all."""
    async with await Remfold.connect(embedder=FakeEmbedder(DIM), run_worker=False) as m:
        for n in range(2):
            for word in WORDS:
                text = f"{word} {word} {word} please fix number{n} of it today"
                await m.episodes.log_episode(
                    "u1",
                    [NewStep("user", text, {}, None), NewStep("user", "ok", {}, None),
                     NewStep("tool_result", text, {}, None)],
                    {"claude_session_id": f"{word}{n}"},
                )  # fmt: skip
        assert await m.flush()
        yield m


async def test_calibrating(memory: Remfold) -> None:
    chat = FakeChat([judge] * 6)
    result = await calibrate(memory, "u1", chat)
    assert result.problem is None and result.prompts == 28 and result.now == 0.5
    assert sum(j.helpful for j in result.judged) == 28  # the other session on the same thing
    good, bad = result.shares(result.cutoff)
    assert good > 0.9 and bad < 0.2  # some words are alike to the fake embedder


async def test_replies_that_can_not_be_used_do_not_count(memory: Remfold) -> None:
    def odd(messages) -> str:  # noqa: ANN001
        verdicts = json.loads(judge(messages))["verdicts"]
        return json.dumps({"verdicts": [*verdicts[1:], {"number": 99, "helpful": [7]}]})

    result = await calibrate(memory, "u1", FakeChat([odd] * 6))
    assert result.problem is None and len(result.judged) == (28 - 6) * 3


async def test_too_little_to_go_by(memory: Remfold) -> None:
    result = await calibrate(memory, "nobody", FakeChat([]))
    assert result.cutoff is None and "only 0 earlier prompts" in result.problem

    def none(messages) -> str:  # noqa: ANN001
        return json.dumps({"verdicts": [{"number": n, "helpful": []} for n in range(1, 6)]})

    result = await calibrate(memory, "u1", FakeChat([none] * 6))
    assert result.cutoff is None and "0 of 84 messages helpful" in result.problem
    assert "No cutoff can be measured" in "\n".join(report(result))


async def test_a_judge_that_guesses_gives_no_cutoff(memory: Remfold) -> None:
    def guess(messages) -> str:  # noqa: ANN001
        return json.dumps(
            {"verdicts": [{"number": n, "helpful": [n % 3 + 1]} for n in range(1, 6)]}
        )

    result = await calibrate(memory, "u1", FakeChat([guess] * 6))
    assert result.cutoff is None and "hardly more similar" in result.problem


@pytest.mark.parametrize(
    "before",
    [
        "",
        "A=1",
        "REMFOLD_RECALL_MIN_SIMILARITY=0.1\nA=1\nexport REMFOLD_RECALL_MIN_SIMILARITY = 0.2",
    ],
)
def test_saving(tmp_path, monkeypatch, before: str) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    file = user_env_file()
    file.parent.mkdir()
    file.write_text(before)
    assert save(0.712) == (file, None)
    assert file.read_text().count("SIMILARITY") == 1 and ("A=1" in file.read_text()) == bool(before)
    assert Settings(_env_file=file).recall_min_similarity == 0.712
    assert stat.S_IMODE(file.stat().st_mode) == 0o600
    (tmp_path / ".env").write_text("REMFOLD_RECALL_MIN_SIMILARITY=0.3\n")
    assert save(0.7)[1] == "the .env file in this folder"
    monkeypatch.setenv("REMFOLD_RECALL_MIN_SIMILARITY", "0.4")
    assert save(0.7)[1] == "the environment"


def test_the_command(env, tmp_path, monkeypatch, capsys) -> None:
    """Not `memory`: the command runs its own event loop."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    found = Calibration("m", 0.5, prompts=30, judged=pairs([0.8], [0.3]), cutoff=0.61)

    async def fake(*args: object, **kwargs: object) -> Calibration:
        return found

    monkeypatch.setattr("remfold.calibrate.calibrate", fake)
    assert main(["calibrate"]) == 0
    assert "Nothing has changed" in capsys.readouterr().out and not user_env_file().exists()
    assert main(["calibrate", "--save"]) == 0
    assert "the environment has another value" in capsys.readouterr().out
    assert "0.61" in user_env_file().read_text()
    found.cutoff, found.problem = None, "too little"
    user_env_file().unlink()
    assert main(["calibrate", "--save"]) == 1 and not user_env_file().exists()

    async def down(*args: object, **kwargs: object) -> Calibration:
        raise LLMError("no model")

    monkeypatch.setattr("remfold.calibrate.calibrate", down)
    capsys.readouterr()
    assert main(["calibrate"]) == 1 and "no model" in capsys.readouterr().err
    assert main(["calibrate", "--prompts", "3"]) == 1
    get_settings.cache_clear()
