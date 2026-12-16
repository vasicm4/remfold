"""Versioned prompt files. A run records each prompt's name and hash, so
results can always be traced to the exact wording used."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from string import Template

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"


@dataclass(frozen=True)
class Prompt:
    name: str
    text: str

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:12]

    def render(self, **values: str) -> str:
        # $name placeholders, so prompt text may contain braces freely.
        return Template(self.text).substitute(values)


def load_prompt(name: str) -> Prompt:
    return Prompt(name, (PROMPT_DIR / f"{name}.md").read_text("utf-8"))
