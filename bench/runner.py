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

from bench.data import Conversation, Question
from bench.judge import judge
from bench.metrics import summarize, summarize_by_category, token_f1
from bench.prompts import load_prompt
from bench.setups import MemorySetup
from remfold.core.llm import ChatModel

ANSWER_PROMPT = "answer_v1"
JUDGE_PROMPT = "judge_v1"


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


async def _answer_one(
    conv: Conversation,
    question: Question,
    setup: MemorySetup,
    answer_model: ChatModel,
    judge_model: ChatModel,
) -> dict[str, Any]:
    answer_prompt, judge_prompt = load_prompt(ANSWER_PROMPT), load_prompt(JUDGE_PROMPT)
    start = time.perf_counter()
    context = await setup.context(conv, question)
    reply = await answer_model.chat(
        [
            {
                "role": "user",
                "content": answer_prompt.render(
                    speakers=" and ".join(conv.speakers), memory=context, question=question.question
                ),
            }
        ],
        max_tokens=100,
    )
    latency = time.perf_counter() - start
    answer = reply.text.strip()
    verdict, judge_usage = await judge(
        judge_model, judge_prompt, question.question, question.answer, answer
    )
    return {
        "id": question.id,
        "conversation": conv.id,
        "category": question.category,
        "question": question.question,
        "gold": question.answer,
        "answer": answer,
        "correct": verdict.verdict == "CORRECT",
        "judge_reasoning": verdict.reasoning,
        "f1": round(token_f1(answer, question.answer), 4),
        "context": context,
        "answer_tokens_in": reply.usage.tokens_in,
        "answer_tokens_out": reply.usage.tokens_out,
        "judge_tokens_in": judge_usage.tokens_in,
        "judge_tokens_out": judge_usage.tokens_out,
        "latency_s": round(latency, 3),
        "answer_cached": reply.cached,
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
) -> RunResult:
    chosen = subset.apply(conversations)
    total = sum(len(c.questions) for c in chosen)
    result = RunResult(
        benchmark,
        setup.name,
        {
            "answer_model": answer_model.model,
            "judge_model": judge_model.model,
            "prompts": {p: load_prompt(p).sha for p in (ANSWER_PROMPT, JUDGE_PROMPT)},
            "subset": asdict(subset),
            "conversations": [c.id for c in chosen],
            "concurrency": concurrency,
            **(extra_config or {}),
        },
    )
    gate = asyncio.Semaphore(concurrency)
    done = correct = 0

    async def one(conv: Conversation, q: Question) -> dict[str, Any]:
        nonlocal done, correct
        async with gate:
            try:
                record = await _answer_one(conv, q, setup, answer_model, judge_model)
            except Exception as exc:  # one failed call must not end a long run
                record = {
                    "id": q.id,
                    "conversation": conv.id,
                    "category": q.category,
                    "question": q.question,
                    "gold": q.answer,
                    "correct": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        done += 1
        correct += record["correct"]
        if progress:
            print(
                f"\r{done}/{total} answered, {correct} correct", end="", file=sys.stderr, flush=True
            )
        return record

    try:
        for conv in chosen:
            await setup.ingest(conv)
            result.records += await asyncio.gather(*(one(conv, q) for q in conv.questions))
    finally:
        if close := getattr(setup, "close", None):
            await close()
    if stats := getattr(setup, "stats", None):
        result.config["setup_stats"] = stats
    if progress and total:
        print(file=sys.stderr)
    return result


def write_results(result: RunResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(result.created_at).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{stamp}-{result.benchmark}-{result.setup}.json"
    path.write_text(json.dumps(result.to_json(), indent=2, ensure_ascii=False) + "\n", "utf-8")
    return path


def format_summary(result: RunResult) -> str:
    data = result.to_json()["summary"]
    rows = [("overall", data["overall"]), *data["by_category"].items()]

    def pct(v: float | None) -> str:
        return "-" if v is None else f"{v * 100:5.1f}%"

    def num(v: float | None, fmt: str) -> str:
        return "-" if v is None else format(v, fmt)

    lines = [
        f"{result.benchmark} · setup={result.setup} · answer={result.config['answer_model']}"
        f" · judge={result.config['judge_model']}",
        f"{'':12} {'n':>4} {'accuracy':>9} {'F1':>6} {'tokens in':>10} {'latency':>8}",
    ]
    if errors := data["overall"].get("errors"):
        lines.append(f"WARNING: {errors} question(s) failed and are not scored; see 'error'")
    for name, s in rows:
        latency = s.get("latency_s")
        lat = "-" if latency is None else f"{latency:.2f}s"
        tokens = num(s.get("answer_tokens_in"), ".0f")
        lines.append(
            f"{name:12} {s['n']:>4} {pct(s.get('accuracy')):>9} {num(s.get('f1'), '.3f'):>6}"
            f" {tokens:>10} {lat:>8}"
        )
    return "\n".join(lines)
