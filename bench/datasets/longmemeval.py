"""LongMemEval, S split (Wu et al., 2024): 500 questions, each over its own
haystack of about 50 timestamped user–assistant chat sessions (~115k tokens).

https://arxiv.org/abs/2410.10813 · https://github.com/xiaowu0162/LongMemEval
The data (MIT licence) is the cleaned release on Hugging Face, pinned to one
revision and checksum, and downloaded on first use (277 MB) into bench/data/.

Each question becomes its own `Conversation`: its haystack sessions, sorted
by date (211 haystacks are not in date order in the file), and one question
that carries the date it is asked. Questions are interleaved by type, so the
first N (`--conversations N`) cover every type. 30 are abstention questions
(id ending `_abs`): the right answer is that the history does not say.

Grading follows the benchmark's own rubric: LongMemEval's judge prompt for
each question type (bench/prompts/judge_lme_*.md).
"""

import json
from collections import defaultdict
from datetime import datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any

from bench.data import Conversation, Question, Rubric, Session, Turn
from bench.datasets._download import fetch

REVISION = "98d7416c24c778c2fee6e6f3006e7a073259d48f"
URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/"
    f"{REVISION}/longmemeval_s_cleaned.json"
)
SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data"
FILENAME = "longmemeval_s_cleaned.json"
DATE_FORMAT = "%Y/%m/%d (%a) %H:%M"  # e.g. 2023/05/20 (Sat) 02:21
SPEAKERS = {"user": "User", "assistant": "Assistant"}

TYPES = (
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "knowledge-update",
    "temporal-reasoning",
)
_JUDGE = {
    "temporal-reasoning": "judge_lme_temporal_v1",
    "knowledge-update": "judge_lme_update_v1",
    "single-session-preference": "judge_lme_preference_v1",
}


def judge_prompt(question: Question) -> str:
    if question.abstention:
        return "judge_lme_abstention_v1"
    return _JUDGE.get(question.category, "judge_lme_default_v1")


# Preference questions want a personalised suggestion, so answers get more room.
RUBRIC = Rubric(answer_prompt="answer_lme_v1", answer_max_tokens=200, judge_prompt=judge_prompt)


def download(data_dir: Path = DEFAULT_DIR) -> Path:
    return fetch(URL, data_dir / FILENAME, SHA256, timeout=300)


def _date(text: str) -> datetime:
    return datetime.strptime(text, DATE_FORMAT)


def parse_one(entry: dict[str, Any]) -> Conversation:
    dated = sorted(
        zip(
            entry["haystack_dates"],
            entry["haystack_session_ids"],
            entry["haystack_sessions"],
            strict=True,
        ),
        key=lambda item: _date(item[0]),
    )
    sessions = tuple(
        Session(
            index=n,
            date_time=date,
            turns=tuple(
                Turn(f"{session_id}:{i}", SPEAKERS.get(t["role"], t["role"]), t["content"])
                for i, t in enumerate(turns)
            ),
        )
        for n, (date, session_id, turns) in enumerate(dated, start=1)
    )
    qid = entry["question_id"]
    question = Question(
        id=qid,
        question=entry["question"],
        answer=str(entry["answer"]),
        category=entry["question_type"],
        evidence=tuple(entry.get("answer_session_ids", ())),
        date=entry["question_date"],
        abstention=qid.endswith("_abs"),
    )
    return Conversation(qid, tuple(SPEAKERS.values()), sessions, (question,))


def parse(raw: list[dict[str, Any]], types: tuple[str, ...] = TYPES) -> list[Conversation]:
    """Every question of the given types, interleaved by type in file order."""
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in raw:
        if entry["question_type"] in types:
            by_type[entry["question_type"]].append(entry)
    ordered = [
        e
        for group in zip_longest(*(by_type[t] for t in types if t in by_type))
        for e in group
        if e is not None
    ]
    return [parse_one(e) for e in ordered]


def load(data_dir: Path = DEFAULT_DIR, types: tuple[str, ...] = TYPES) -> list[Conversation]:
    return parse(json.loads(download(data_dir).read_text("utf-8")), types)
