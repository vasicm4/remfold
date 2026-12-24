"""Dream pass 2, apply: turn extract findings into file operations.

This is done in code, not by another LLM call: a finding already says what
to remember, where, and which memory text it supersedes. So the pass costs
nothing, and it cannot invent text the extract pass did not produce.

- A finding whose `replaces` text is one whole line (its list marker may be
  left out) that occurs exactly once in a memory file becomes an `update` of
  that text. Part of a line is not enough: replacing it would leave the rest
  of the old line behind.
- Every other finding becomes an `add`. The findings for one file are
  grouped into one operation, and a new file gets a heading. An entry the
  file already has, word for word (ignoring case, spacing and the list
  marker), is skipped; one that only starts the same way is not.

When the superseded text cannot be found, the finding is still added, and
the consolidate pass resolves the contradiction this may leave. What a file
refuses, being full or a folder, goes to `FALLBACK_PATH`.

A finding never replaces text of a project that its own file is not of, nor a
project's finding a text that holds everywhere: it is added next to it.
"""

import re
from collections.abc import Collection, Sequence

from remfold.core.chunking import chunk_markdown
from remfold.core.files import InvalidPath, MemoryFile, normalize_path
from remfold.core.index import is_reserved
from remfold.dream.extract import Finding
from remfold.dream.ops import AddOp, Operation, UpdateOp
from remfold.projects import owner as project_owner

WRITE_RULES_VERSION = "write_rules_v5"
MAX_REASON_CHARS = 500
FALLBACK_PATH = "notes/unsorted.md"
_EXTENSION = re.compile(r"\.[^\W\d][^\W_]*$")


def _reason(finding: Finding) -> str:
    text = f"{finding.kind}: {finding.evidence.strip()}"
    return text if len(text) <= MAX_REASON_CHARS else text[: MAX_REASON_CHARS - 3] + "..."


def target_path(raw: str, known: Collection[str] = ()) -> str:
    """The finding's file as a memory path, with '.md' added when it has no extension
    ('release-1.2' has none) and is not one of the `known` files."""
    path = normalize_path(raw.strip().strip("`'\""))
    if path not in known and not _EXTENSION.search(path):
        path = normalize_path(path + ".md")
    return path


def _title(path: str) -> str:
    stem = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return re.sub(r"[-_]+", " ", stem).strip().capitalize() or "Notes"


def _entry(statement: str) -> str:
    text = " ".join(statement.split())
    return text if text.startswith(("- ", "* ")) else f"- {text}"


_MARKER = re.compile(r"^([-*+]|\d{1,9}[.)])\s+")


def _key(text: str) -> str:
    """An entry for comparison: one line, lower case, without its list marker
    or final punctuation."""
    return _MARKER.sub("", " ".join(text.split()).lower()).rstrip(" .;")


def _known(content: str) -> set[str]:
    """Keys of a file's entries: each line, and each multi-line entry whole."""
    keys = {_key(line) for line in content.split("\n")}
    keys |= {_key(c.text) for c in chunk_markdown(content)}
    keys.discard("")
    return keys


def _whole_line(content: str, text: str) -> bool:
    """Whether the one occurrence of `text` is a whole line, give or take
    indentation and a list marker before it and spaces after it."""
    pattern = r"^[ \t]*(?:(?:[-*+]|\d{1,9}[.)])[ \t]+)?" + re.escape(text) + r"[ \t]*$"
    return re.search(pattern, content, re.MULTILINE) is not None


def _find_owner(files: dict[str, str], preferred: str, text: str) -> str | None:
    """The file where `text` occurs exactly once, as a whole line, trying
    `preferred` first."""
    order = [preferred] + [p for p in files if p != preferred]
    for path in order:
        content = files.get(path)
        if content is not None and content.count(text) == 1 and _whole_line(content, text):
            return path
    return None


def findings_to_ops(
    findings: Sequence[Finding], memory: Sequence[MemoryFile], projects: Collection[str] = ()
) -> list[Operation]:
    """Operations for `findings`, in order: updates first, then one add per file.
    `projects` are those the user works in (see `remfold.projects`)."""
    files = {f.path: f.content for f in memory}
    updates: list[Operation] = []
    adds: dict[str, list[Finding]] = {}
    for finding in findings:
        if not re.search(r"\w", finding.statement):
            continue  # says nothing, and must not replace something that does
        try:
            path = target_path(finding.file, files)
        except InvalidPath:
            path = FALLBACK_PATH
        if is_reserved(path):
            path = FALLBACK_PATH
        old = (finding.replaces or "").strip()
        # Only a single entry may be replaced here: restructuring several
        # entries at once is the consolidate pass's job, where it is checked.
        project = project_owner(path, projects)
        may_change = {p: c for p, c in files.items() if project_owner(p, projects) == project}
        owner = _find_owner(may_change, path, old) if old and "\n" not in old else None
        if owner is not None:
            # The new entry keeps the old one's list marker, if `old` included it.
            marker = m.group(0) if (m := _MARKER.match(old)) else ""
            new = marker + _MARKER.sub("", " ".join(finding.statement.split()))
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
        known = _known(files.get(path, ""))
        group: list[Finding] = []
        for f in all_findings:
            entry = _key(f.statement)
            if entry not in known:
                group.append(f)
                known.add(entry)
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


def fallback_op(refused: Sequence[AddOp | UpdateOp], paths: Collection[str]) -> AddOp | None:
    """One operation that puts the text of those that their own files refused in
    `FALLBACK_PATH`, given the `paths` that exist. None if that is what refused."""
    entries = []
    for op in refused:
        if op.path == FALLBACK_PATH:
            continue
        if isinstance(op, UpdateOp):
            entries.append(_entry(_MARKER.sub("", op.new_text)))
        else:  # without the heading of a new file
            entries.append(re.sub(r"\A# .*\n\n", "", op.content))
    if not entries:
        return None
    title = "" if FALLBACK_PATH in paths else f"# {_title(FALLBACK_PATH)}\n\n"
    reason = "; ".join(dict.fromkeys(op.reason for op in refused))[:MAX_REASON_CHARS]
    return AddOp(op="add", path=FALLBACK_PATH, content=title + "\n".join(entries), reason=reason)
