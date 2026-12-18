"""python -m bench run <benchmark> --setup <setup> [subset options]"""

import argparse
import asyncio
from pathlib import Path

from bench import runner
from bench.datasets import locomo
from bench.setups import SETUPS
from remfold.config import get_settings
from remfold.core.llm import get_chat_model

BENCHMARKS = {"locomo": locomo}
RESULTS_DIR = Path(__file__).resolve().parent / "results" / "raw"


def positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {n}")
    return n


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m bench")
    sub = parser.add_subparsers(dest="command", required=True)

    dl = sub.add_parser("download", help="fetch and verify a benchmark dataset")
    dl.add_argument("benchmark", choices=sorted(BENCHMARKS))

    r = sub.add_parser("run", help="run one memory setup on a benchmark")
    r.add_argument("benchmark", choices=sorted(BENCHMARKS))
    r.add_argument("--setup", choices=sorted(SETUPS), default="none")
    r.add_argument("--conversations", type=positive_int, help="use the first N conversations")
    r.add_argument("--questions", type=positive_int, help="sample N questions per conversation")
    r.add_argument("--seed", type=int, default=0, help="seed for the question sample")
    r.add_argument("--concurrency", type=positive_int, default=1, help="questions answered at once")
    r.add_argument("--judge-model", help="LiteLLM model for the judge (default: the LLM model)")
    r.add_argument("--out", type=Path, default=RESULTS_DIR, help="where to write the JSON results")
    r.add_argument(
        "--dream-every", type=positive_int, default=3, help="dream setup: sessions per dream"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = BENCHMARKS[args.benchmark]
    if args.command == "download":
        print(dataset.download())
        return 0

    settings = get_settings()
    answer_model = get_chat_model(settings)
    judge_model = (
        get_chat_model(settings.model_copy(update={"llm_model": args.judge_model}))
        if args.judge_model
        else answer_model
    )
    subset = runner.Subset(args.conversations, args.questions, args.seed)
    setup = SETUPS[args.setup]()
    if hasattr(setup, "dream_every"):
        setup.dream_every = args.dream_every
    result = asyncio.run(
        runner.run(
            args.benchmark,
            dataset.load(),
            setup,
            answer_model=answer_model,
            judge_model=judge_model,
            subset=subset,
            concurrency=args.concurrency,
            extra_config={
                "embedding_model": settings.embedding_model,
                "ollama_think": settings.ollama_think,
                "dream_model": settings.dream_model,
                "dream_every": getattr(setup, "dream_every", None),
            },
        )
    )
    path = runner.write_results(result, args.out)
    print(runner.format_summary(result))
    print(f"\nResults: {path}")
    return 0
