"""Command-line entry point: remfold init | mcp | hook (dream, inspect and export come later)."""

import argparse
import sys

from remfold import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="remfold", description="Agent memory with dreaming.")
    parser.add_argument("--version", action="version", version=f"remfold {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    init = sub.add_parser("init", help="create or upgrade the database schema")
    init.add_argument("--database-url", help="overrides REMFOLD_DATABASE_URL")
    init.add_argument(
        "--embedding-dim", type=int, help="overrides REMFOLD_EMBEDDING_DIM (first run only)"
    )
    init.set_defaults(func=_cmd_init)

    mcp = sub.add_parser("mcp", help="run the MCP server")
    mcp.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    mcp.add_argument("--host", default="127.0.0.1", help="for --transport http")
    mcp.add_argument("--port", type=int, default=8765, help="for --transport http")
    mcp.add_argument("--namespace", help="whose memory; overrides REMFOLD_NAMESPACE")
    mcp.set_defaults(func=_cmd_mcp)

    hook = sub.add_parser("hook", help="Claude Code hooks (read the hook JSON on stdin)")
    hook.add_argument("event", choices=("session-start", "session-end"))
    hook.add_argument("--namespace", help="whose memory; overrides REMFOLD_NAMESPACE")
    hook.set_defaults(func=_cmd_hook)
    return parser


def _namespace(args: argparse.Namespace) -> str:
    from remfold.config import get_settings

    return args.namespace or get_settings().namespace


def _cmd_mcp(args: argparse.Namespace) -> int:
    import logging

    from remfold.mcp_server import serve

    # stdout carries the stdio protocol: every log line must go to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(name)s: %(message)s")
    serve(_namespace(args), transport=args.transport, host=args.host, port=args.port)
    return 0


def _cmd_hook(args: argparse.Namespace) -> int:
    from remfold.claude_hooks import run_hook

    return run_hook(args.event, _namespace(args), sys.stdin.read())


def _cmd_init(args: argparse.Namespace) -> int:
    import psycopg

    from remfold.config import get_settings
    from remfold.core.migrate import MigrationError, migrate

    settings = get_settings()
    url = args.database_url or settings.database_url
    dim = args.embedding_dim or settings.embedding_dim
    try:
        applied = migrate(url, dim)
    except MigrationError as exc:
        print(f"remfold init: {exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        print(f"remfold init: cannot connect to the database: {exc}", file=sys.stderr)
        return 1
    if applied:
        print(f"Applied {len(applied)} migration(s): {', '.join(applied)}")
    else:
        print("Database is up to date.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
