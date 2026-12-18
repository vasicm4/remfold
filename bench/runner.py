"""Run one memory setup over a benchmark and record per-question results."""

import asyncio
import json
import random
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench.data import Conversation, Question, Rubric
from bench.judge import judge
from bench.metrics import summarize, summarize_by_category, token_f1
from bench.prompts import Prompt, load_prompt
from bench.setups import MemorySetup
from remfold.core.llm import ChatModel

DEFAULT_RUBRIC = Rubric()  # LoCoMo's


@dataclass(frozen=True)
class Subset:
    """Which part of a benchmark to run. The same values pick the same questions."""

    conversations: int | None = None
    questions_per_conversation: int | None = None
    seed: int = 0

    def apply(self, conversations: Sequence[Conversation]) -> list[Conversation]:
        chosen = list(conversations[: self.conversations])
        if self.questions_per_conversation is None:
            return chosen
        out = []
        for conv in chosen:
            n = min(self.questions_per_conversation, len(conv.questions))
            rng = random.Random(f"{self.seed}:{conv.id}")
            picked = sorted(rng.sample(range(len(conv.questions)), n))
            out.append(conv.with_questions(tuple(conv.questions[i] for i in picked)))
        return out


@dataclass
class RunResult:
    benchmark: str
    setup: str
    config: dict[str, Any]
    records: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))

    def to_json(self) -> dict[str, Any]:
        return {
            "benchmark": self.benchmark,
            "setup": self.setup,
            "created_at": self.created_at,
            "config": self.config,
            "summary": {
                "overall": summarize(self.records),
                "by_category": summarize_by_category(self.records),
            },
            "questions": self.records,
        }


def _question_fields(conv: Conversation, question: Question) -> dict[str, Any]:
    return {
        "id": question.id,
        "conversation": conv.id,
        "category": question.category,
        "question": question.question,
        "gold": question.answer,
    }


async def _answer_one(
    conv: Conversation,
    question: Question,
    setup: MemorySetup,
    view: str,
    answer_model: ChatModel,
    answer_prompt: Prompt,
    max_tokens: int = 100,
) -> dict[str, Any]:
    start = time.perf_counter()
    context = await setup.context(conv, question, view)
    reply = await answer_model.chat(
        [
            {
                "role": "user",
                "content": answer_prompt.render(
                    speakers=" and ".join(conv.speakers),
                    memory=context,
                    question=question.question,
                    date=question.date or "unknown",
                ),
            }
        ],
        max_tokens=max_tokens,
    )
    latency = time.perf_counter() - start
    answer = reply.text.strip()
    return {
        **_question_fields(conv, question),
        "answer": answer,
        "f1": round(token_f1(answer, question.answer), 4),
        "context": context,
        "answer_tokens_in": reply.usage.tokens_in,
        "answer_tokens_out": reply.usage.tokens_out,
        "latency_s": round(latency, 3),
        "answer_cached": reply.cached,
    }


async def _judge_one(
    record: dict[str, Any], judge_model: ChatModel, judge_prompt: Prompt
) -> dict[str, Any]:
    verdict, usage = await judge(
        judge_model, judge_prompt, record["question"], record["gold"], record["answer"]
    )
    return {
        **record,
        "correct": verdict.verdict == "CORRECT",
        "judge_reasoning": verdict.reasoning,
        "judge_tokens_in": usage.tokens_in,
        "judge_tokens_out": usage.tokens_out,
    }


async def run(
    benchmark: str,
    conversations: Sequence[Conversation],
    setup: MemorySetup,
    *,
    answer_model: ChatModel,
    judge_model: ChatModel,
    subset: Subset = Subset(),
    concurrency: int = 1,
    extra_config: dict[str, Any] | None = None,
    progress: bool = True,
    rubric: Rubric = DEFAULT_RUBRIC,
) -> list[RunResult]:
    """Ingest each conversation, answer its questions under every view of
    `setup`, then judge them. Returns one result per view.

    Each conversation's answers all come before its judging, so a long
    prompt shared by its questions (the full-context ceiling) stays in the
    model server's prompt cache.
    """
    chosen = subset.apply(conversations)
    views = tuple(setup.views)
    answer_prompt = load_prompt(rubric.answer_prompt)
    judges = {
        name: load_prompt(name)
        for name in sorted({rubric.judge_prompt(q) for c in chosen for q in c.questions})
    }
    config = {
        "setup": setup.name,
        "answer_model": answer_model.model,
        "judge_model": judge_model.model,
        "prompts": {p.name: p.sha for p in (answer_prompt, *judges.values())},
        "subset": asdict(subset),
        "conversations": [c.id for c in chosen],
        "concurrency": concurrency,
        **(extra_config or {}),
    }
    results = {v: RunResult(benchmark, v, {**config, "view": v}) for v in views}
    total = sum(len(c.questions) for c in chosen) * len(views)
    gate = asyncio.Semaphore(concurrency)
    answered = judged = correct = 0

    def show() -> None:
        if progress:
            print(
                f"\r{answered}/{total} answered, {judged} judged, {correct} correct",
                end="",
                file=sys.stderr,
                flush=True,
            )

    async def answer(conv: Conversation, q: Question, view: str) -> dict[str, Any]:
        nonlocal answered
        async with gate:
            try:
                record = await _answer_one(
                    conv, q, setup, view, answer_model, answer_prompt, rubric.answer_max_tokens
                )
            except Exception as exc:  # one failed call must not end a long run
                record = {**_question_fields(conv, q), "error": f"{type(exc).__name__}: {exc}"}
        answered += 1
        show()
        return record

    async def grade(q: Question, record: dict[str, Any]) -> dict[str, Any]:
        nonlocal judged, correct
        if record.get("error"):
            record = {**record, "correct": False}
        else:
            async with gate:
                try:
                    record = await _judge_one(record, judge_model, judges[rubric.judge_prompt(q)])
                except Exception as exc:
                    record = {**record, "correct": False, "error": f"judge: {exc}"}
        judged += 1
        correct += record["correct"]
        show()
        return record

    ingest_seconds: dict[str, float] = {}
    try:
        for conv in chosen:
            start = time.perf_counter()
            await setup.ingest(conv)
            ingest_seconds[conv.id] = round(time.perf_counter() - start, 1)
            pairs = [(q, v) for q in conv.questions for v in views]
            answers = await asyncio.gather(*(answer(conv, q, v) for q, v in pairs))
            graded = await asyncio.gather(
                *(grade(q, r) for (q, _), r in zip(pairs, answers, strict=True))
            )
            for (_, view), record in zip(pairs, graded, strict=True):
                results[view].records.append(record)
    finally:
        if close := getattr(setup, "close", None):
            await close()
    stats = getattr(setup, "stats", None) or {}
    for result in results.values():
        result.config["ingest_seconds"] = ingest_seconds
        if stats:
            result.config["setup_stats"] = stats
    if progress and total:
        print(file=sys.stderr)
    return list(results.values())


def write_results(result: RunResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(result.created_at).strftime("%Y%m%dT%H%M%SZ")
    group = result.config.get("group")
    repeat = result.config.get("repeat")
    name = f"{group or stamp}-{result.benchmark}-{result.setup}"
    if repeat is not None:
        name += f"-r{repeat}"
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(result.to_json(), indent=2, ensure_ascii=False) + "\n", "utf-8")
    return path


def format_summary(result: RunResult) -> str:
    data = result.to_json()["summary"]
    rows = [("overall", data["overall"]), *data["by_category"].items()]

    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v * 100:5.1f}%"

    def num(v: float | None, fmt: str) -> str:
        return "-" if v is None else format(v, fmt)

    width = max(12, *(len(name) for name, _ in rows))
    lines = [
        f"{result.benchmark} · setup={result.setup} · answer={result.config['answer_model']}"
        f" · judge={result.config['judge_model']}",
        f"{'':{width}} {'n':>4} {'accuracy':>9} {'F1':>6} {'tokens in':>10} {'latency':>8}",
    ]
    if errors := data["overall"].get("errors"):
        lines.append(f"WARNING: {errors} question(s) failed and are not scored; see 'error'")
    for name, s in rows:
        latency = s.get("latency_s")
        lat = "-" if latency is None else f"{latency:.2f}s"
        tokens = num(s.get("answer_tokens_in"), ".0f")
        lines.append(
            f"{name:{width}} {s['n']:>4} {pct(s.get('accuracy')):>9} {num(s.get('f1'), '.3f'):>6}"
            f" {tokens:>10} {lat:>8}"
        )
    return "\n".join(lines)
