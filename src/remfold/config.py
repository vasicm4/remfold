"""Runtime settings, read from REMFOLD_* environment variables, a .env file in
the current folder, or the user's own ~/.config/remfold/.env, in that order.

The last one is for Claude Code's hooks and MCP server, which are started from
whatever project it is in. `remfold setup claude-code` writes it.

Defaults run everything locally through Ollama. Any LiteLLM model name works
instead, for example `openai/gpt-4o-mini` with `embedding_dim=1536`.
"""

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def default_cache_dir() -> Path:
    """The per-user cache folder ($XDG_CACHE_HOME/remfold, else ~/.cache/remfold).

    Absolute on purpose: an MCP server is started from whatever folder the
    client is in, and must not leave a cache in each of them.
    """
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "remfold"


def user_env_file() -> Path:
    """The per-user settings file ($XDG_CONFIG_HOME/remfold/.env, else under ~/.config)."""
    base = os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config"
    return Path(base) / "remfold" / ".env"


def readable(path: Path) -> bool:
    """Whether `path` is a file this user may read. Never raises: a service may
    run with a home folder it can't enter, or none."""
    try:
        return path.is_file() and os.access(path, os.R_OK)
    except OSError:
        return False


def env_files() -> list[Path]:
    """The settings files, the one that wins last. The user's own is left out
    if it can't be read, since every command looks for it."""
    try:
        user = [user_env_file()]
    except RuntimeError:  # no home folder
        user = []
    return [*filter(readable, user), Path(".env")]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REMFOLD_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://remfold:remfold@localhost:5432/remfold"
    """Postgres connection string (libpq URL). The database needs the pgvector extension."""

    inline_memory_chars: int = Field(default=2000, ge=0)
    """Memory files that fit in this many characters (in total) are put in the
    session prompt in full, below the memory.md index. 0 sends the index alone,
    as MemCurrent does."""

    namespace: str = "default"
    """Whose memory the MCP server and Claude Code hooks use: one user or agent
    profile. SDK callers pass a namespace per call instead."""

    llm_model: str = "ollama_chat/gemma4"
    """LiteLLM model name used by agents and the benchmark judge."""

    dream_model: str = "ollama_chat/gemma4"
    """LiteLLM model name used by the dreaming worker."""

    embedding_model: str = "ollama/nomic-embed-text"
    """LiteLLM embedding model name."""

    embedding_dim: int = Field(default=768, gt=0, le=2000)
    """Embedding vector size. Must match embedding_model; the migrations use it.
    At most 2000, the largest size pgvector can index with HNSW."""

    llm_api_base: str | None = None
    """Base URL for the LLM and embedding provider. None uses LiteLLM's default
    (http://localhost:11434 for Ollama)."""

    ollama_think: bool = False
    """Let Ollama thinking models (such as gemma4) reason before answering.
    Off by default: with it on, structured calls are several times slower."""

    ollama_num_ctx: int | None = Field(default=16384, gt=0)
    """Context window (tokens) requested from Ollama for chat calls. Ollama's
    own default (4096) is too small for dreaming: longer prompts fail. None
    keeps the server's default."""

    cache_dir: Path | None = Field(default_factory=default_cache_dir)
    """Where LLM and embedding responses are cached on disk. Set it empty
    (REMFOLD_CACHE_DIR=) to turn caching off; a leading ~ is your home folder.
    Embeddings are always cached; chat calls only at temperature 0."""

    redact_secrets: bool = True
    """Mask API keys, tokens and passwords in session steps before they are
    stored. They are recognised by their shape, so an unusual one can slip by."""

    recall_steps: int = Field(default=5, ge=0, le=12)
    """Most messages of earlier sessions that the Claude Code hook adds to a
    prompt they are relevant to. 0 turns that off."""

    recall_min_similarity: float | None = Field(default=None, ge=-1, le=1)
    """How similar to the prompt (cosine) such a message has to be. None uses
    the value measured for the embedding model; a model without one recalls
    nothing until this is set."""

    recall_lines: int | None = Field(default=None, ge=0, le=12)
    """Most lines of memory files added to a prompt they are relevant to, if the
    session was not given them yet. 0 turns that off. None is 5, or 0 if
    recall_steps is: that turned all of recall off before there were lines."""

    recall_lines_min_similarity: float | None = Field(default=None, ge=-1, le=1)
    """How similar to the prompt (cosine) such a line has to be. None uses the
    value measured for the embedding model, or else that for messages."""

    recall_other_projects: bool = True
    """Recall what was said in other projects (git repositories) when the one the
    prompt is typed in has nothing on it. Off, only this project is searched."""

    update_check: bool = True
    """Ask PyPI, at most once a day, whether a newer Remfold is out, and say so
    after a command run in a terminal. The date is kept in cache_dir, so turning
    that off turns this off too."""

    llm_timeout: float = Field(default=600.0, gt=0)
    """Seconds before a chat call is abandoned."""

    llm_retries: int = Field(default=6, ge=0)
    """Retries for a chat call that hits a rate limit, timeout or server error,
    with exponential backoff (or the server's Retry-After), at most 60s apart."""

    embedding_timeout: float = Field(default=60.0, gt=0)
    """Seconds before an embedding call is abandoned. Kept short because the
    embedding worker holds row locks while it waits."""

    auto_dream: bool = False
    """Let the hooks of Claude Code and other harnesses start a dream when a
    session ends (or starts), if sessions wait and the last dream is
    dream_interval_hours ago. `remfold setup` turns it on."""

    dream_interval_hours: float = Field(default=6.0, gt=0)
    """How often the scheduled worker dreams, and the least time between two
    dreams that the hooks start."""

    episode_idle_hours: float = Field(default=12.0, gt=0)
    """The worker closes sessions with no new step for this long (an agent that
    crashed or never ended its session), so they can be dreamed."""

    dream_review: bool = False
    """Dreams, the worker's too, only propose their changes; `remfold review`
    shows them, to approve or discard. No other dream runs in the meantime."""

    dream_notice: bool = True
    """Have the start of a session tell the user, not the model, which memory
    files dreams have changed since the last one, and how to undo it."""

    dream_max_input_chars: int = Field(default=30_000, ge=2_000)
    """Most characters of session transcript sent to the dream model in one
    call; more sessions are dreamed in several calls. Keep it well inside the
    model's context window (about 3.5 characters per token)."""

    dream_memory_chars: int = Field(default=20_000, ge=0)
    """Most characters of existing memory files shown to the dream model in
    full; files past it are listed by path and summary only."""

    @property
    def most_lines(self) -> int:
        """`recall_lines`, or what it is if it is not set."""
        if self.recall_lines is None:
            return 5 if self.recall_steps else 0
        return self.recall_lines

    @field_validator(
        "recall_min_similarity", "recall_lines", "recall_lines_min_similarity", mode="before"
    )
    @classmethod
    def _empty_means_default(cls, value: object) -> object:
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("cache_dir", mode="before")
    @classmethod
    def _empty_means_off(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        # No shell expands a ~ in a .env file.
        return Path(value).expanduser() if isinstance(value, str | Path) else value


def export_api_keys(env_file: str | Path = ".env") -> list[str]:
    """Copy provider keys (names ending in _API_KEY) from `env_file` into the
    process environment, so LiteLLM finds them. A variable that is already
    set wins. Returns the names exported; never their values."""
    path = Path(env_file)
    if not path.is_file():
        return []
    from dotenv import dotenv_values

    exported = []
    for name, value in dotenv_values(path).items():
        if name.endswith("_API_KEY") and value and not os.environ.get(name):
            os.environ[name] = value
            exported.append(name)
    return exported


@lru_cache
def get_settings() -> Settings:
    files = env_files()
    for file in reversed(files):  # a key that is already set wins
        export_api_keys(file)
    return Settings(_env_file=files)
