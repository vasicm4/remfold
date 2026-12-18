"""Turn a group of result files into the ablation table.

    python -m bench report locomo                 # the latest group for LoCoMo
    python -m bench report locomo --group week4-locomo

A group is one `python -m bench run` invocation (its `--group`): every
setup, view and repeat it wrote. For each view the table gives accuracy as
the mean ± sample standard deviation over repeats, a 95% bootstrap interval
over questions (repeats pooled), accuracy by category, input tokens and
latency per question, and what ingesting cost per session (LLM tokens spent
by the tool agent, dreaming or Mem0, and wall-clock seconds).
"""

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, stdev
from typing import Any

RAW_DIR = Path(__file__).resolve().parent / "results" / "raw"
OUT_DIR = Path(__file__).resolve().parent / "results"

# Display order and labels, as in the project plan.
VIEWS = {
    "none": ("Floor", "no memory"),
    "full": ("Ceiling", "whole conversation in context"),
    "episodic": ("E", "episodic search only"),
    "tools": ("D-tools", "files written by the agent's tools"),
    "dream": ("D-dream", "files written by dreaming"),
    "both": ("D-both", "files from tools + dreaming"),
    "remfold": ("Remfold", "files + episodic search"),
    "mem0": ("Mem0", "Mem0, same models"),
}


@dataclass
class ViewRuns:
    view: str
    runs: list[dict[str, Any]] = field(default_factory=list)

    @property
    def label(self) -> str:
        return VIEWS.get(self.view, (self.view, ""))[0]


def load_group(
    benchmark: str, group: str | None = None, raw_dir: Path = RAW_DIR
) -> tuple[str, dict[str, ViewRuns]]:
    """Every result of one group; the latest group for `benchmark` if none is given."""
    files = []
    for path in sorted(raw_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if data.get("benchmark") == benchmark and data.get("config", {}).get("group"):
            files.append(data)
    if not files:
        raise SystemExit(f"no grouped {benchmark} results in {raw_dir}")
    if group is None:
        group = max(files, key=lambda d: d["created_at"])["config"]["group"]
    views: dict[str, ViewRuns] = {}
    for data in files:
        if data["config"]["group"] != group:
            continue
        view = data["config"].get("view", data["setup"])
        views.setdefault(view, ViewRuns(view)).runs.append(data)
    if not views:
        raise SystemExit(f"no {benchmark} results in group {group!r}")
    for v in views.values():
        v.runs.sort(key=lambda d: d["config"].get("repeat", 0))
    order = list(VIEWS)
    ranked = sorted(views, key=lambda v: (order.index(v) if v in order else len(order), v))
    return group, {v: views[v] for v in ranked}


def _scored(run: dict[str, Any]) -> list[dict[str, Any]]:
    return [q for q in run["questions"] if not q.get("error")]


def bootstrap_ci(
    runs: Sequence[dict[str, Any]], samples: int = 2000, seed: int = 0
) -> tuple[float, float] | None:
    """95% interval for accuracy, resampling questions (each question's
    correctness averaged over the repeats that scored it)."""
    by_question: dict[str, list[float]] = defaultdict(list)
    for run in runs:
        for q in _scored(run):
            by_question[f"{q['conversation']}/{q['id']}"].append(float(q["correct"]))
    scores = [mean(v) for v in by_question.values()]
    if len(scores) < 2:
        return None
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(mean(rng.choices(scores, k=n)) for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def ingest_cost(run: dict[str, Any]) -> tuple[float | None, float | None]:
    """(LLM tokens, seconds) spent ingesting, per session, for one run."""
    stats = run["config"].get("setup_stats") or {}
    seconds = run["config"].get("ingest_seconds") or {}
    sessions = tokens = 0
    for s in stats.values():
        sessions += s.get("sessions", 0)
        for part in ("tools", "dream"):
            if part in s:
                tokens += s[part].get("tokens_in", 0) + s[part].get("tokens_out", 0)
        tokens += s.get("tokens_in", 0) + s.get("tokens_out", 0)  # mem0 keeps them flat
    if not sessions:
        return None, None
    total_seconds = sum(seconds.get(c, 0) for c in stats)
    return tokens / sessions, total_seconds / sessions


@dataclass
class Row:
    label: str
    view: str
    repeats: int
    n: float
    errors: int
    accuracy: float | None
    spread: float | None
    ci: tuple[float, float] | None
    categories: dict[str, float]
    tokens_in: float | None
    latency: float | None
    ingest_tokens: float | None
    ingest_seconds: float | None


def _avg(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return mean(kept) if kept else None


def summarize_view(v: ViewRuns) -> Row:
    overall = [r["summary"]["overall"] for r in v.runs]
    accuracies = [o.get("accuracy") for o in overall if o.get("accuracy") is not None]
    categories: dict[str, list[float]] = defaultdict(list)
    for run in v.runs:
        for name, s in run["summary"]["by_category"].items():
            if s.get("accuracy") is not None:
                categories[name].append(s["accuracy"])
    costs = [ingest_cost(r) for r in v.runs]
    return Row(
        label=v.label,
        view=v.view,
        repeats=len(v.runs),
        n=mean(o.get("n", 0) for o in overall),
        errors=sum(o.get("errors", 0) for o in overall),
        accuracy=mean(accuracies) if accuracies else None,
        spread=stdev(accuracies) if len(accuracies) > 1 else None,
        ci=bootstrap_ci(v.runs),
        categories={c: mean(vals) for c, vals in sorted(categories.items())},
        tokens_in=_avg([o.get("answer_tokens_in") for o in overall]),
        latency=_avg([o.get("latency_s") for o in overall]),
        ingest_tokens=_avg([c[0] for c in costs]),
        ingest_seconds=_avg([c[1] for c in costs]),
    )


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v * 100:.1f}"


def _num(v: float | None, fmt: str = ",.0f") -> str:
    return "–" if v is None else format(v, fmt)


def render(benchmark: str, group: str, views: dict[str, ViewRuns]) -> str:
    rows = [summarize_view(v) for v in views.values()]
    configs = [run["config"] for v in views.values() for run in v.runs]
    first = configs[0]

    def any_value(key: str) -> Any:
        """A setting only some setups have (dream_every): the first one given."""
        return next((c[key] for c in configs if c.get(key) is not None), None)

    prompts: dict[str, str] = {}
    for c in configs:
        prompts.update(c.get("prompts", {}))
    categories = sorted({c for r in rows for c in r.categories})
    repeats = sorted({r.repeats for r in rows})
    head = [
        f"# {benchmark}: ablation ({group})",
        "",
        f"- Answer model: `{first['answer_model']}`; judge: `{first['judge_model']}`; "
        f"dream model: `{first.get('dream_model')}`; embeddings: `{first.get('embedding_model')}`",
        f"- Conversations: {', '.join(first['conversations'])}; subset: `{first['subset']}`",
        f"- Repeats per setup: {', '.join(map(str, repeats))}; "
        f"dream every {any_value('dream_every') or '–'} sessions; "
        f"full context capped at {any_value('full_context_chars') or '–'} characters",
        f"- Prompts: {', '.join(f'{k} `{v}`' for k, v in sorted(prompts.items()))}",
        "",
        "Accuracy is the mean over repeats ± the sample standard deviation between them; "
        "the 95% interval bootstraps over questions. Tokens and latency are per question "
        "(latency counts uncached answers only, and includes retrieval). Ingest cost is "
        "per session: LLM tokens spent writing memory (tool agent, dreaming or Mem0) "
        "and wall-clock seconds, including embedding.",
        "",
    ]
    cols = ["Setup", "Accuracy %", "95% CI", *categories, "Tokens in", "Latency s"]
    cols += ["Ingest tokens/session", "Ingest s/session"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        acc = _pct(r.accuracy) + (f" ± {r.spread * 100:.1f}" if r.spread is not None else "")
        ci = "–" if r.ci is None else f"{r.ci[0] * 100:.0f}–{r.ci[1] * 100:.0f}"
        cells = [f"**{r.label}** ({r.view})", acc, ci]
        cells += [_pct(r.categories.get(c)) for c in categories]
        cells += [_num(r.tokens_in), _num(r.latency, ".1f")]
        cells += [_num(r.ingest_tokens), _num(r.ingest_seconds, ".0f")]
        lines.append("| " + " | ".join(cells) + " |")
    notes = []
    for r in rows:
        if r.errors:
            notes.append(f"- {r.label}: {r.errors} question(s) failed and are not scored.")
    n_note = sorted({round(r.n) for r in rows})
    notes.append(f"- Questions scored per repeat: {', '.join(map(str, n_note))}.")
    return "\n".join(head + lines + ["", *notes]) + "\n"


def main(benchmark: str, group: str | None, raw_dir: Path, out: Path | None) -> Path:
    group, views = load_group(benchmark, group, raw_dir)
    text = render(benchmark, group, views)
    path = out or OUT_DIR / f"{benchmark}-{group}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, "utf-8")
    print(text)
    return path
