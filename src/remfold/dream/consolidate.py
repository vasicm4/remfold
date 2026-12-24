"""Dream pass 3, consolidate: tidy the whole memory after new facts went in.

One LLM call sees every memory file (with its last update) and the changes
the dream just made, and proposes operations: update or delete to resolve
contradictions and duplicates, split for files that are too large or cover
subjects that have separated, merge for files about the same subject. The
applier validates them, so a bad proposal is refused, not written.

If the user works in projects (see `remfold.projects`), there is a call for the
files of each project that changed, and one for the rest. Seeing two projects
at once, a model takes their different rules for a contradiction, and equal
ones for a duplicate.
"""

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass

from remfold.core.files import MemoryFile
from remfold.core.llm import ChatModel, Usage
from remfold.dream.apply import ApplyResult
from remfold.dream.context import load_prompt, render_memory
from remfold.dream.ops import AddOp, MergeOp, Operation, OperationList, SplitOp, UpdateOp
from remfold.projects import file_name, main_file, owner

log = logging.getLogger("remfold.dream")

CONSOLIDATE_PROMPT_VERSION = "consolidate_v3"
CONSOLIDATE_PROJECTS_PROMPT = "consolidate_projects_v1"  # added to it for a project's files
SPLIT_CHARS = 4_000
MAX_OPS = 20
MAX_OUTPUT_TOKENS = 4_000


def needs_consolidation(
    files: Sequence[MemoryFile], applied: ApplyResult | None, split_chars: int = SPLIT_CHARS
) -> bool:
    """Whether the dream changed memory, or a file has grown past `split_chars`."""
    return bool(applied and applied.applied) or any(len(f.content) > split_chars for f in files)


@dataclass(frozen=True)
class Group:
    """Files that are consolidated together: a project's, or those of none."""

    project: str | None
    files: list[MemoryFile]
    applied: ApplyResult | None  # what the dream changed in them


def groups(
    files: Sequence[MemoryFile],
    applied: ApplyResult | None,
    projects: Collection[str],
    *,
    split_chars: int = SPLIT_CHARS,
    everything: bool = False,
) -> list[Group]:
    """The groups that need consolidation, or `everything`. Without `projects`,
    all files are one."""
    if not projects:
        return [Group(None, list(files), applied)]
    found = []
    for project in sorted({owner(f.path, projects) for f in files}, key=lambda p: p or ""):
        own = [f for f in files if owner(f.path, projects) == project]
        done = (
            [o for o in applied.outcomes if owner(o.op.path, projects) == project]
            if applied
            else []
        )
        group = Group(project, own, ApplyResult(done))
        if everything or needs_consolidation(own, group.applied, split_chars):
            found.append(group)
    return found


def confined(
    op: Operation, project: str | None, folder: str, projects: Collection[str]
) -> Operation | None:
    """`op` with the new files it makes for `project` in the project's folder, or
    None if it is on files of others, which the model was not shown."""

    def inside(path: str) -> str:
        path = path.strip().lstrip("/")
        if project is None or owner(path, projects) == project:
            return path
        return f"{folder}/{path.rsplit('/', 1)[-1]}"

    if isinstance(op, SplitOp):
        parts = [p.model_copy(update={"path": inside(p.path)}) for p in op.parts]
        op = op.model_copy(update={"parts": parts})
        paths = [op.source, *(p.path for p in parts)]
    elif isinstance(op, MergeOp):
        op = op.model_copy(update={"target": inside(op.target)})
        paths = [*op.sources, op.target]
    else:
        paths = [op.path]
    if not all(owner(path.strip().lstrip("/"), projects) == project for path in paths):
        why = "on files of another project"
    elif isinstance(op, SplitOp) and len(set(paths[1:])) < len(op.parts):
        why = "with two parts in one file"  # one would overwrite the other
    else:
        return op
    log.warning("left out a %s %s: %s", op.op, why, ", ".join(paths))
    return None


def _describe(op: Operation) -> str:
    if isinstance(op, AddOp):
        return f"- added to {op.path}:\n{op.content}"
    if isinstance(op, UpdateOp):
        return f"- in {op.path}, replaced {op.old_text!r} with {op.new_text!r}"
    if isinstance(op, SplitOp):
        return f"- split {op.source} into {', '.join(p.path for p in op.parts)}"
    if isinstance(op, MergeOp):
        return f"- merged {', '.join(op.sources)} into {op.target}"
    what = f"{op.text!r} from {op.path}" if op.text else f"the file {op.path}"
    return f"- removed {what}"


def render_changes(applied: ApplyResult | None) -> str:
    if not applied or not applied.applied:
        return "(none)"
    return "\n".join(f"{_describe(o.op)}\n  reason: {o.op.reason}" for o in applied.applied)


def consolidate_messages(
    memory: str,
    changes: str,
    *,
    split_chars: int = SPLIT_CHARS,
    max_ops: int = MAX_OPS,
    project_file: str | None = None,
) -> list[dict[str, str]]:
    prompt = load_prompt(CONSOLIDATE_PROMPT_VERSION)
    prompt = prompt.replace("{split_chars}", str(split_chars)).replace("{max_ops}", str(max_ops))
    if project_file:
        extra = load_prompt(CONSOLIDATE_PROJECTS_PROMPT)
        for name, value in (
            ("{name}", file_name(project_file)),
            ("{file}", project_file),
            ("{folder}", project_file.removesuffix(".md")),
        ):
            extra = extra.replace(name, value)
        prompt = prompt.rstrip("\n") + extra
    return [
        {"role": "system", "content": prompt},
        {
            "role": "user",
            "content": f"<memory>\n{memory}\n</memory>\n\n"
            f"<changes_just_made>\n{changes}\n</changes_just_made>",
        },
    ]


@dataclass(frozen=True)
class ConsolidateProposal:
    ops: list[Operation]
    usage: Usage


async def propose_consolidation(
    chat: ChatModel,
    files: Sequence[MemoryFile],
    applied: ApplyResult | None,
    *,
    memory_chars: int,
    split_chars: int = SPLIT_CHARS,
    max_ops: int = MAX_OPS,
    project: str | None = None,
    projects: Collection[str] = (),
) -> ConsolidateProposal:
    """Ask for consolidation operations (at most `max_ops` are kept). The `files`
    are those of one `project`, or of none of the `projects`."""
    memory = render_memory(files, memory_chars, dates=True)
    file = main_file(project, [f.path for f in files]) if project else None
    messages = consolidate_messages(
        memory,
        render_changes(applied),
        split_chars=split_chars,
        max_ops=max_ops,
        project_file=file,
    )
    result = await chat.structured(messages, OperationList, retries=2, max_tokens=MAX_OUTPUT_TOKENS)
    ops = result.value.ops[:max_ops]
    if projects:
        folder = (file or "").removesuffix(".md")
        ops = [o for op in ops if (o := confined(op, project, folder, projects))]
    return ConsolidateProposal(ops, result.usage)
