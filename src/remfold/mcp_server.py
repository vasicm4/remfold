"""MCP server exposing Remfold memory to MCP clients (Claude Code, Cursor, ...).

It serves one namespace, from REMFOLD_NAMESPACE or `--namespace`:

- the five memory tools, with the same schemas as `remfold.tools`;
- `memory://index`, the memory.md index, as a resource;
- a `memory` prompt with the usage instructions and the index.

An MCP server only answers requests, so it cannot put memory.md into the
system prompt or log the session by itself. For Claude Code, the hooks in
`remfold.claude_hooks` do both (see the README).

Run it with `remfold mcp` (stdio) or `remfold mcp --transport http`.
"""

import os
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations
from pydantic import BaseModel, Field

from remfold import __version__
from remfold.sdk.client import Remfold
from remfold.tools import (
    AddMemoryArgs,
    DeleteMemoryArgs,
    FetchMemoryArgs,
    MemoryTools,
    SearchMemoryArgs,
    UpdateMemoryArgs,
    get_tool,
)

INSTRUCTIONS = """\
Remfold is the user's long-term memory, kept across sessions.
- At the start of a task, read the index with fetch_memory(path="memory.md") unless it \
is already in your context, and follow the preferences and rules saved there.
- Use search_memory before acting on anything that may depend on the user's \
preferences, past decisions or earlier work.
- When the user states a lasting preference, rule, correction or fact (for example \
"never write scripts in /tmp"), save it at once with add_memory, in a file grouped by \
topic such as preferences/coding.md. What holds only in the project you work in goes in \
projects/<name of its folder>.md. Fix wrong or stale memory with update_memory or \
delete_memory."""

ConnectFn = Callable[[], AbstractAsyncContextManager[Remfold]]


def _desc(model: type[BaseModel], field: str) -> str:
    description = model.model_fields[field].description
    assert description, f"{model.__name__}.{field} needs a description"
    return description


class _State:
    tools: MemoryTools | None = None
    memory: Remfold | None = None


def build_server(namespace: str, connect: ConnectFn, *, cwd: str | None = None) -> MCPServer:
    """An MCP server for `namespace`. `connect` opens the Remfold runtime for the
    server's lifetime (the lifespan), so tests can pass one with fakes. `cwd` is
    the folder the client works in, if that is known."""
    if not namespace or not namespace.strip():
        raise ValueError("namespace must be a non-empty string")
    state = _State()

    @asynccontextmanager
    async def lifespan(_server: MCPServer) -> AsyncIterator[dict[str, Any]]:
        async with connect() as memory:
            state.memory, state.tools = memory, memory.tools(namespace)
            try:
                yield {}
            finally:
                state.memory = state.tools = None

    server = MCPServer(
        "remfold",
        title="Remfold memory",
        instructions=INSTRUCTIONS,
        version=__version__,
        lifespan=lifespan,
    )

    async def run(name: str, arguments: dict[str, Any]) -> str:
        if state.tools is None:
            raise ToolError("memory is not connected yet")
        out = await state.tools.call(name, arguments)
        if out.is_error:
            raise ToolError(out.text)
        return out.text

    def register(fn: Callable[..., Any], *, read_only: bool) -> None:
        spec = get_tool(fn.__name__)
        server.add_tool(
            fn,
            name=spec.name,
            description=spec.description,
            annotations=ToolAnnotations(
                readOnlyHint=read_only, destructiveHint=False, openWorldHint=False
            ),
            structured_output=False,
        )

    # Signatures mirror the Pydantic models in remfold.tools, which validate again
    # in MemoryTools.call; a test checks the two schemas agree.
    S, F, A, U, D = (
        SearchMemoryArgs,
        FetchMemoryArgs,
        AddMemoryArgs,
        UpdateMemoryArgs,
        DeleteMemoryArgs,
    )

    async def search_memory(
        query: Annotated[str, Field(min_length=1, description=_desc(S, "query"))],
        scope: Annotated[
            Literal["episodic", "derived", "all"], Field(description=_desc(S, "scope"))
        ] = "all",
        k: Annotated[int, Field(ge=1, le=50, description=_desc(S, "k"))] = 8,
        project: Annotated[str | None, Field(description=_desc(S, "project"))] = None,
        since: Annotated[str | None, Field(description=_desc(S, "since"))] = None,
        until: Annotated[str | None, Field(description=_desc(S, "until"))] = None,
    ) -> str:
        args = {"query": query, "scope": scope, "k": k}
        args |= {"project": project, "since": since, "until": until}
        return await run("search_memory", args)

    async def fetch_memory(
        id: Annotated[str | None, Field(description=_desc(F, "id"))] = None,
        path: Annotated[str | None, Field(description=_desc(F, "path"))] = None,
    ) -> str:
        args = {k: v for k, v in (("id", id), ("path", path)) if v is not None}
        return await run("fetch_memory", args)

    async def add_memory(
        path: Annotated[str, Field(min_length=1, description=_desc(A, "path"))],
        content: Annotated[str, Field(min_length=1, description=_desc(A, "content"))],
        reason: Annotated[str, Field(min_length=1, description=_desc(A, "reason"))],
    ) -> str:
        return await run("add_memory", {"path": path, "content": content, "reason": reason})

    async def update_memory(
        path: Annotated[str, Field(min_length=1, description=_desc(U, "path"))],
        old_text: Annotated[str, Field(min_length=1, description=_desc(U, "old_text"))],
        new_text: Annotated[str, Field(description=_desc(U, "new_text"))],
        reason: Annotated[str, Field(min_length=1, description=_desc(U, "reason"))],
    ) -> str:
        args = {"path": path, "old_text": old_text, "new_text": new_text, "reason": reason}
        return await run("update_memory", args)

    async def delete_memory(
        path: Annotated[str, Field(min_length=1, description=_desc(D, "path"))],
        reason: Annotated[str, Field(min_length=1, description=_desc(D, "reason"))],
        text: Annotated[str | None, Field(description=_desc(D, "text"))] = None,
    ) -> str:
        args = {"path": path, "reason": reason} | ({"text": text} if text is not None else {})
        return await run("delete_memory", args)

    register(search_memory, read_only=True)
    register(fetch_memory, read_only=True)
    register(add_memory, read_only=False)
    register(update_memory, read_only=False)
    register(delete_memory, read_only=False)

    async def _index() -> str:
        if state.memory is None:
            raise ToolError("memory is not connected yet")
        return await state.memory.files.index(namespace)

    @server.resource(
        "memory://index",
        name="memory-index",
        title="Memory index (memory.md)",
        description="Every memory file for this user, with a one-line summary each.",
        mime_type="text/markdown",
    )
    async def memory_index() -> str:
        return await _index()

    @server.prompt(
        name="memory",
        title="Load long-term memory",
        description="Usage instructions, the memory.md index and short memory files in full, "
        "to start a session with.",
    )
    async def memory_prompt() -> str:
        if state.memory is None:
            raise ToolError("memory is not connected yet")
        return await state.memory.memory_prompt(namespace, cwd=cwd)

    return server


def default_connect() -> AbstractAsyncContextManager[Remfold]:
    @asynccontextmanager
    async def connect() -> AsyncIterator[Remfold]:
        memory = await Remfold.connect()
        try:
            yield memory
        finally:
            await memory.close()

    return connect()


def serve(
    namespace: str,
    *,
    transport: Literal["stdio", "http"] = "stdio",
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    # Over stdio, the client starts the server in the folder it works in.
    cwd = os.getcwd() if transport == "stdio" else None
    server = build_server(namespace, default_connect, cwd=cwd)
    if transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=host, port=port)
