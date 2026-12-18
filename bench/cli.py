"""python -m bench run <benchmark> --setup <setup>[,<setup>...] [subset options]"""

import argparse
import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bench import runner
from bench.datasets import locomo, longmemeval
from bench.setups import ALL, SETUPS
from remfold.config import Settings, get_settings
from remfold.core.llm import get_chat_model, get_embedder

BENCHMARKS = {"locomo": locomo, "longmemeval": longmemeval}
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "raw"


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def setup_list(value: str) -> list[str]:
    names = [n.strip() for n in value.split(",") if n.strip()]
    if not names:
        raise argparse.ArgumentTypeError("no setup given")
    out: list[str] = []
    for name in names:
        if name == "all":
            out += ALL
        elif name in SETUPS:
            out.append(name)
        else:
            raise argparse.ArgumentTypeError(
                f"unknown setup {name!r}; choose from {', '.join(ALL)} or all"
            )
    return list(dict.fromkeys(out))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bench")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="fetch and verify a benchmark dataset")
    dl.add_argument("benchmark", choices=sorted(BENCHMARKS))

    r = sub.add_parser("run", help="run memory setups on a benchmark")
    r.add_argument("benchmark", choices=sorted(BENCHMARKS))
    r.add_argument(
        "--setup",
        type=setup_list,
        default=["none"],
        help=f"comma-separated setups, or all ({', '.join(ALL)})",
    )
    r.add_argument("--repeats", type=positive_int, default=1, help="independent runs per setup")
    r.add_argument(
        "--conversations",
        type=positive_int,
        help="use the first N conversations (LongMemEval: N questions, each with its own history)",
    )
    r.add_argument("--questions", type=positive_int, help="sample N questions per conversation")
    r.add_argument("--seed", type=int, default=0, help="seed for the question sample")
    r.add_argument("--concurrency", type=positive_int, default=1, help="questions answered at once")
    r.add_argument("--judge-model", help="LiteLLM model for the judge (default: the LLM model)")
    r.add_argument("--out", type=Path, default=RESULTS_DIR, help="where to write the JSON results")
    r.add_argument("--group", help="label shared by this invocation's files (default: a timestamp)")
    r.add_argument(
        "--dream-every", type=positive_int, default=3, help="sessions per dream (dream, remfold)"
    )
    r.add_argument(
        "--full-context-chars",
        type=positive_int,
        help="full setup: most characters of conversation in the prompt (default 100,000; "
        "raise it for a model with a long context window)",
    )

    rep = sub.add_parser("report", help="write the ablation table for a group of runs")
    rep.add_argument("benchmark", choices=sorted(BENCHMARKS))
    rep.add_argument("--group", help="the run group (default: the latest for this benchmark)")
    rep.add_argument("--dir", type=Path, default=RESULTS_DIR, help="where the JSON results are")
    rep.add_argument("--out", type=Path, help="markdown file (default: bench/results/<b>-<g>.md)")
    return parser


def repeat_settings(base: Settings, repeat: int) -> Settings:
    """Repeat 0 uses the normal LLM cache; each later repeat its own, so it
    makes fresh calls but can itself be rerun from cache."""
    if repeat == 0 or base.cache_dir is None:
        return base
    return base.model_copy(update={"cache_dir": base.cache_dir / "bench-repeats" / f"r{repeat}"})


async def run_all(args: argparse.Namespace) -> list[Path]:
    dataset = BENCHMARKS[args.benchmark]
    base = get_settings()
    # The judge and the embedder are shared by every repeat: the same answer
    # gets the same verdict, and embeddings do not vary.
    judge_model = get_chat_model(
        base.model_copy(update={"llm_model": args.judge_model}) if args.judge_model else base
    )
    embedder = get_embedder(base)
    conversations = dataset.load()
    subset = runner.Subset(args.conversations, args.questions, args.seed)
    group = args.group or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    paths: list[Path] = []
    for name in args.setup:
        for repeat in range(args.repeats):
            settings = repeat_settings(base, repeat)
            setup = SETUPS[name](settings, embedder=embedder)
            if hasattr(setup, "dream_every"):
                setup.dream_every = args.dream_every
            if args.full_context_chars and hasattr(setup, "max_chars"):
                setup.max_chars = args.full_context_chars
            answer_settings = settings
            if (num_ctx := getattr(setup, "answer_num_ctx", None)) and (
                settings.ollama_num_ctx or 0
            ) < num_ctx:
                answer_settings = settings.model_copy(update={"ollama_num_ctx": num_ctx})
            extra: dict[str, Any] = {
                "group": group,
                "repeat": repeat,
                "repeats": args.repeats,
                "embedding_model": base.embedding_model,
                "ollama_think": base.ollama_think,
                "ollama_num_ctx": answer_settings.ollama_num_ctx,
                "dream_model": base.dream_model,
                "dream_every": getattr(setup, "dream_every", None),
                "full_context_chars": getattr(setup, "max_chars", None),
            }
            print(f"== {args.benchmark} · {name} · repeat {repeat + 1}/{args.repeats}", flush=True)
            results = await runner.run(
                args.benchmark,
                conversations,
                setup,
                answer_model=get_chat_model(answer_settings),
                judge_model=judge_model,
                subset=subset,
                concurrency=args.concurrency,
                extra_config=extra,
                rubric=dataset.RUBRIC,
            )
            for result in results:
                paths.append(runner.write_results(result, args.out))
                print(runner.format_summary(result), flush=True)
    return paths


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "download":
        print(BENCHMARKS[args.benchmark].download())
        return 0
    if args.command == "report":
        from bench import report

        print(f"Report: {report.main(args.benchmark, args.group, args.dir, args.out)}")
        return 0
    paths = asyncio.run(run_all(args))
    print("\nResults:\n" + "\n".join(f"  {p}" for p in paths))
    return 0
