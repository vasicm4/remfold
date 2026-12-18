import json
from pathlib import Path

import pytest

from bench import report
from bench.cli import main


def write_run(
    raw: Path,
    group: str,
    view: str,
    repeat: int,
    correct: list[bool],
    *,
    created: str = "2026-12-18T10:00:00+00:00",
    stats: dict | None = None,
    ingest: dict | None = None,
) -> None:
    questions = [
        {
            "id": f"q{i}",
            "conversation": "c1",
            "category": "single_hop" if i % 2 else "temporal",
            "correct": ok,
            "answer_cached": False,
            "context": "x",
        }
        for i, ok in enumerate(correct)
    ]
    n = len(correct)
    acc = sum(correct) / n
    data = {
        "benchmark": "locomo",
        "setup": view,
        "created_at": created,
        "config": {
            "group": group,
            "repeat": repeat,
            "view": view,
            "answer_model": "m",
            "judge_model": "j",
            "dream_model": "d",
            "embedding_model": "e",
            "conversations": ["c1"],
            "subset": {},
            "prompts": {"answer_v1": "abc"},
            "dream_every": 3,
            "ingest_seconds": ingest or {"c1": 0.0},
            **({"setup_stats": stats} if stats else {}),
        },
        "summary": {
            "overall": {
                "n": n,
                "errors": 0,
                "accuracy": acc,
                "answer_tokens_in": 100.0 + repeat,
                "latency_s": 1.0,
            },
            "by_category": {"temporal": {"n": 1, "accuracy": float(correct[0])}},
        },
        "questions": questions,
    }
    (raw / f"{group}-locomo-{view}-r{repeat}.json").write_text(json.dumps(data))


def test_report_aggregates_repeats_and_costs(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    stats = {
        "c1": {
            "sessions": 4,
            "tools": {"tokens_in": 300, "tokens_out": 100},
            "dream": {"tokens_in": 500, "tokens_out": 100},
        }
    }
    write_run(raw, "g1", "dream", 0, [True, True, False, False], stats=stats, ingest={"c1": 40})
    write_run(raw, "g1", "dream", 1, [True, True, True, False], stats=stats, ingest={"c1": 80})
    write_run(raw, "g1", "none", 0, [False] * 4)
    mem0 = {"c1": {"sessions": 2, "tokens_in": 900, "tokens_out": 100}}
    write_run(raw, "g1", "mem0", 0, [True] * 4, stats=mem0, ingest={"c1": 10})
    # An older group is ignored.
    write_run(raw, "g0", "dream", 0, [False] * 4, created="2026-12-01T00:00:00+00:00")
    (raw / "junk.json").write_text("{not json")

    group, views = report.load_group("locomo", raw_dir=raw)
    assert group == "g1" and list(views) == ["none", "dream", "mem0"]
    row = report.summarize_view(views["dream"])
    assert row.repeats == 2 and row.accuracy == pytest.approx(0.625)
    assert row.spread == pytest.approx(0.1768, abs=1e-4)
    assert row.ingest_tokens == pytest.approx(250) and row.ingest_seconds == pytest.approx(15)
    lo, hi = row.ci
    assert 0 <= lo <= 0.625 <= hi <= 1
    assert report.summarize_view(views["mem0"]).ingest_tokens == pytest.approx(500)
    assert report.summarize_view(views["none"]).spread is None

    out = tmp_path / "table.md"
    assert main(["report", "locomo", "--dir", str(raw), "--out", str(out)]) == 0
    text = out.read_text()
    assert "# locomo: ablation (g1)" in text
    assert "| **D-dream** (dream) | 62.5 ± 17.7 |" in text
    assert text.index("**Floor**") < text.index("**D-dream**") < text.index("**Mem0**")
    _, old = report.load_group("locomo", "g0", raw)
    assert list(old) == ["dream"]


def test_report_without_results_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        report.load_group("locomo", raw_dir=tmp_path)
