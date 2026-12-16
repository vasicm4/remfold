"""Scoring helpers: token F1 (LoCoMo's original metric) and run summaries."""

import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence
from statistics import mean
from typing import Any

_ARTICLES = re.compile(r"\b(a|an|the|and)\b")
_PUNCT = str.maketrans("", "", string.punctuation)


def normalize_answer(text: str) -> str:
    text = text.lower().translate(_PUNCT)
    return " ".join(_ARTICLES.sub(" ", text).split())


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = normalize_answer(prediction).split(), normalize_answer(gold).split()
    if not pred or not ref:
        return float(pred == ref)
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return round(mean(values), 4) if values else None


def summarize(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy, F1, tokens and latency over a set of question records.

    Questions that failed (an `error` field) are counted but not scored.
    Latency counts only answers that missed the cache; it is None when every
    answer came from the cache.
    """
    failed = [r for r in records if r.get("error")]
    records = [r for r in records if not r.get("error")]
    if not records:
        return {"n": 0, "errors": len(failed)}
    uncached = [r for r in records if not r["answer_cached"]]
    return {
        "n": len(records),
        "errors": len(failed),
        "accuracy": _mean(float(r["correct"]) for r in records),
        "f1": _mean(r["f1"] for r in records),
        "answer_tokens_in": _mean(r["answer_tokens_in"] for r in records),
        "context_chars": _mean(len(r["context"]) for r in records),
        "latency_s": _mean(r["latency_s"] for r in uncached),
        "uncached_answers": len(uncached),
    }


def summarize_by_category(records: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    categories = sorted({r["category"] for r in records})
    return {c: summarize([r for r in records if r["category"] == c]) for c in categories}
