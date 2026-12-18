"""Dream pass 2, apply: turn extract findings into file operations.

This is done in code, not by another LLM call: a finding already says what
to remember, where, and which memory text it supersedes. So the pass costs
nothing, and it cannot invent text the extract pass did not produce.

- A finding whose `replaces` text is one line that occurs exactly once in a
  memory file becomes an `update` of that text.
- Every other finding becomes an `add`. The findings for one file are
  grouped into one operation, and a new file gets a heading. An entry the
  file already has, word for word, is skipped.

When the superseded text cannot be found, the finding is still added, and
the consolidate pass resolves the contradiction this may leave.
"""

import re
from collections.abc import Sequence

from remfold.core.files import InvalidPath, MemoryFile, normalize_path
from remfold.core.index import is_reserved
from remfold.dream.extract import Finding
from remfold.dream.ops import AddOp, Operation, UpdateOp

WRITE_RULES_VERSION = "write_rules_v3"
MAX_REASON_CHARS = 500
FALLBACK_PATH = "notes/unsorted.md"


def _reason(finding: Finding) -> str:
    text = f"{finding.kind}: {finding.evidence.strip()}"
    return text if len(text) <= MAX_REASON_CHARS else text[: MAX_REASON_CHARS - 3] + "..."


def target_path(raw: str) -> str:
    """The finding's file as a memory path, with '.md' added when it has no extension."""
    path = normalize_path(raw.strip().strip("`'\""))
    if "." not in path.rsplit("/", 1)[-1]:
        path += ".md"
    return path


def _title(path: str) -> str:
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return re.sub(r"[-_]+", " ", stem).strip().capitalize() or "Notes"


def _entry(statement: str) -> str:
    text = " ".join(statement.split())
    return text if text.startswith(("- ", "* ")) else f"- {text}"


def _norm(text: str) -> str:
    return " ".join(text.split()).lower()


def _find_owner(files: dict[str, str], preferred: str, text: str) -> str | None:
    """The file where `text` occurs exactly once, trying `preferred` first."""
    order = [preferred] + [p for p in files if p != preferred]
    for path in order:
        content = files.get(path)
        if content is not None and content.count(text) == 1:
            return path
    return None


def findings_to_ops(findings: Sequence[Finding], memory: Sequence[MemoryFile]) -> list[Operation]:
    """Operations for `findings`, in order: updates first, then one add per file."""
    files = {f.path: f.content for f in memory}
    updates: list[Operation] = []
    adds: dict[str, list[Finding]] = {}
    for finding in findings:
        try:
            path = target_path(finding.file)
        except InvalidPath:
            path = FALLBACK_PATH
        if is_reserved(path):
            path = FALLBACK_PATH
        old = (finding.replaces or "").strip()
        # Only a single entry may be replaced here: restructuring several
        # entries at once is the consolidate pass's job, where it is checked.
        owner = _find_owner(files, path, old) if old and "\n" not in old else None
        if owner is not None:
            new = _entry(finding.statement) if old.startswith(("- ", "* ")) else finding.statement
            updates.append(
                UpdateOp(
                    op="update", path=owner, old_text=old, new_text=new, reason=_reason(finding)
                )
            )
            files[owner] = files[owner].replace(old, new, 1)  # later findings see the change
            continue
        adds.setdefault(path, []).append(finding)

    ops = updates
    for path, all_findings in adds.items():
        # An entry already in the file (or repeated in this batch) is not added again.
        known = _norm(files.get(path, ""))
        group: list[Finding] = []
        for f in all_findings:
            entry = _norm(_entry(f.statement))
            if entry not in known:
                group.append(f)
                known += "\n" + entry
        if not group:
            continue
        entries = "\n".join(_entry(f.statement) for f in group)
        content = entries if path in files else f"# {_title(path)}\n\n{entries}"
        reason = (
            _reason(group[0])
            if len(group) == 1
            else (f"{len(group)} findings: " + "; ".join(_reason(f) for f in group))[
                :MAX_REASON_CHARS
            ]
        )
        ops.append(AddOp(op="add", path=path, content=content, reason=reason))
    return ops
