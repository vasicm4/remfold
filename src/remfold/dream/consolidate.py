"""Dream pass 3, consolidate: tidy the whole memory after new facts went in.

One LLM call sees every memory file (with its last update) and the changes
the dream just made, and proposes operations: update or delete to resolve
contradictions and duplicates, split for files that are too large or cover
subjects that have separated, merge for files about the same subject. The
applier validates them, so a bad proposal is refused, not written.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from remfold.core.files import MemoryFile
from remfold.core.llm import ChatModel, Usage
from remfold.dream.apply import ApplyResult
from remfold.dream.context import load_prompt, render_memory
from remfold.dream.ops import AddOp, MergeOp, Operation, OperationList, SplitOp, UpdateOp

CONSOLIDATE_PROMPT_VERSION = "consolidate_v3"
SPLIT_CHARS = 4_000
MAX_OPS = 20
MAX_OUTPUT_TOKENS = 4_000


def needs_consolidation(
    files: Sequence[MemoryFile], applied: ApplyResult | None, split_chars: int = SPLIT_CHARS
) -> bool:
    """Whether the dream changed memory, or a file has grown past `split_chars`."""
    return bool(applied and applied.applied) or any(len(f.content) > split_chars for f in files)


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
    memory: str, changes: str, *, split_chars: int = SPLIT_CHARS, max_ops: int = MAX_OPS
) -> list[dict[str, str]]:
    prompt = load_prompt(CONSOLIDATE_PROMPT_VERSION)
    prompt = prompt.replace("{split_chars}", str(split_chars)).replace("{max_ops}", str(max_ops))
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
) -> ConsolidateProposal:
    """Ask for consolidation operations (at most `max_ops` are kept)."""
    memory = render_memory(files, memory_chars, dates=True)
    messages = consolidate_messages(
        memory, render_changes(applied), split_chars=split_chars, max_ops=max_ops
    )
    result = await chat.structured(messages, OperationList, retries=2, max_tokens=MAX_OUTPUT_TOKENS)
    return ConsolidateProposal(result.value.ops[:max_ops], result.usage)
