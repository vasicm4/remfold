"""LoCoMo (Maharana et al., 2024): 10 long multi-session conversations with QA.

https://arxiv.org/abs/2402.17753 · https://github.com/snap-research/locomo
The data is licensed CC BY-NC 4.0, so it is downloaded on first use and not
kept in this repository. The pinned checksum makes every run use the same file.
"""

import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from bench.data import Conversation, Question, Session, Turn

URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
SHA256 = "79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4"
DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data"
FILENAME = "locomo10.json"

# Category numbers as used in the data file. The names follow the mapping
# that later evaluations (such as Mem0's) use, which matches the questions:
# category 2 asks "when", category 3 needs inference beyond the text.
CATEGORIES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}
# Adversarial questions have no answer in the data; evaluations leave them out.
DEFAULT_CATEGORIES = ("multi_hop", "temporal", "open_domain", "single_hop")

_SESSION_KEY = re.compile(r"^session_(\d+)$")


class ChecksumError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(data_dir: Path = DEFAULT_DIR) -> Path:
    """Fetch the dataset once and verify it. Returns the local path."""
    path = data_dir / FILENAME
    if path.exists():
        if _sha256(path) != SHA256:
            raise ChecksumError(f"{path} does not match the pinned checksum; delete it to refetch")
        return path
    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        tmp.write_bytes(resp.read())
    if (got := _sha256(tmp)) != SHA256:
        tmp.unlink()
        raise ChecksumError(f"downloaded LoCoMo has checksum {got}, expected {SHA256}")
    tmp.rename(path)
    return path


def _turn_text(turn: dict[str, Any]) -> str:
    text = turn.get("text", "")
    if caption := turn.get("blip_caption"):
        text = f"{text} [shares a photo: {caption}]".strip()
    return text


def parse(
    raw: list[dict[str, Any]], categories: tuple[str, ...] = DEFAULT_CATEGORIES
) -> list[Conversation]:
    conversations = []
    for sample in raw:
        conv = sample["conversation"]
        indexes = sorted(
            int(m.group(1))
            for key, value in conv.items()
            if (m := _SESSION_KEY.match(key)) and isinstance(value, list)
        )
        sessions = tuple(
            Session(
                index=i,
                date_time=conv.get(f"session_{i}_date_time"),
                turns=tuple(
                    Turn(t["dia_id"], t["speaker"], _turn_text(t)) for t in conv[f"session_{i}"]
                ),
            )
            for i in indexes
        )
        questions = tuple(
            Question(
                id=f"{sample['sample_id']}-q{n}",
                question=q["question"],
                answer=str(q["answer"]),
                category=CATEGORIES[q["category"]],
                evidence=tuple(q.get("evidence", ())),
            )
            for n, q in enumerate(sample["qa"])
            if CATEGORIES[q["category"]] in categories and q.get("answer") is not None
        )
        conversations.append(
            Conversation(
                id=sample["sample_id"],
                speakers=(conv["speaker_a"], conv["speaker_b"]),
                sessions=sessions,
                questions=questions,
            )
        )
    return conversations


def load(
    data_dir: Path = DEFAULT_DIR, categories: tuple[str, ...] = DEFAULT_CATEGORIES
) -> list[Conversation]:
    return parse(json.loads(download(data_dir).read_text("utf-8")), categories)
