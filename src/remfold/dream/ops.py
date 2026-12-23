"""The operations dreaming may apply to derived memory, as Pydantic models.

The LLM proposes them as JSON; `remfold.dream.apply` validates and applies
them, so a bad proposal is refused rather than corrupting memory.

- add: create a file, or append to one
- update: replace exact text in a file
- delete: remove exact text, or a whole file
- split: divide one file into several (every entry must survive)
- merge: combine several files into one (every entry must survive)
"""

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

from remfold.core.episodes import storable

# One NUL in a reply would make Postgres refuse the whole dream, each time.
Text = Annotated[str, BeforeValidator(storable)]

_REASON = Field(
    min_length=1,
    description="Why, citing the evidence: e.g. 'session 2026-12-01: user said the team "
    "now reports metric 2 instead of metric 1'.",
)
_PATH = Field(min_length=1, description="Memory file path, e.g. 'projects/falcon.md'.")


class _Op(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AddOp(_Op):
    op: Literal["add"]
    path: Text = _PATH
    content: Text = Field(min_length=1, description="Markdown to create the file with or append.")
    reason: Text = _REASON


class UpdateOp(_Op):
    op: Literal["update"]
    path: Text = _PATH
    old_text: Text = Field(min_length=1, description="Exact current text; must occur once.")
    new_text: Text = Field(description="Replacement text; empty removes old_text.")
    reason: Text = _REASON


class DeleteOp(_Op):
    op: Literal["delete"]
    path: Text = _PATH
    text: Text | None = Field(
        default=None, description="Exact text to remove; omit to delete the whole file."
    )
    reason: Text = _REASON


class FilePart(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: Text = _PATH
    content: Text = Field(min_length=1)


class SplitOp(_Op):
    op: Literal["split"]
    source: Text = Field(min_length=1, description="The file to divide.")
    parts: list[FilePart] = Field(
        min_length=2,
        description="The new files. Together they must keep every entry of the source; "
        "reuse the source path for one part to keep it, else the source is removed.",
    )
    reason: Text = _REASON

    @model_validator(mode="after")
    def _distinct(self) -> "SplitOp":
        paths = [p.path.strip().lstrip("/") for p in self.parts]
        if len(set(paths)) != len(paths):
            raise ValueError("split parts must have different paths")
        return self


class MergeOp(_Op):
    op: Literal["merge"]
    sources: list[Text] = Field(min_length=2, description="The files to combine.")
    target: Text = Field(min_length=1, description="Where the merged file goes; may be a source.")
    content: Text = Field(min_length=1, description="The merged file's full content.")
    reason: Text = _REASON

    @model_validator(mode="after")
    def _distinct(self) -> "MergeOp":
        paths = [p.strip().lstrip("/") for p in self.sources]
        if len(set(paths)) != len(paths):
            raise ValueError("merge sources must be different files")
        return self


Operation = Annotated[AddOp | UpdateOp | DeleteOp | SplitOp | MergeOp, Field(discriminator="op")]


class OperationList(BaseModel):
    """What the LLM returns: the operations to apply, in order."""

    model_config = ConfigDict(extra="forbid")
    ops: list[Operation] = Field(default_factory=list)
