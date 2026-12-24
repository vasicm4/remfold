"""Command-line entry point:

remfold init | setup | doctor | mcp | hook | backfill | dream | review | worker | inspect |
edit | rollback | forget | export | import | search | recall | calibrate
"""

import argparse
import math
import os
import sys
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from remfold import __version__
from remfold.banner import print_banner

if TYPE_CHECKING:
    from uuid import UUID

    from remfold.sdk.client import Remfold


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="remfold", description="Agent memory with dreaming.")
    parser.add_argument("--version", action="version", version=f"remfold {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    init = sub.add_parser("init", help="create or upgrade the database schema")
    init.add_argument("--database-url", type=_given, help="overrides REMFOLD_DATABASE_URL")
    init.add_argument(
        "--embedding-dim",
        type=_positive(int),
        help="overrides REMFOLD_EMBEDDING_DIM (first run only)",
    )
    init.set_defaults(func=_cmd_init)

    setup = sub.add_parser(
        "setup", help="connect Remfold to Claude Code or Codex: MCP server and hooks"
    )
    setup.add_argument("client", choices=("claude-code", "codex"))
    setup.add_argument(
        "--scope",
        choices=("user", "local"),
        default="user",
        help="all your projects (the default), or only the current folder (Claude Code only)",
    )
    setup.add_argument(
        "--namespace", type=_given, help="whose memory; the default is the one in the settings"
    )
    setup.add_argument("--dry-run", action="store_true", help="only show what would change")
    setup.add_argument("--remove", action="store_true", help="disconnect; the memory is kept")
    setup.set_defaults(func=_cmd_setup)

    doctor = sub.add_parser("doctor", help="check the database, the models, Claude Code and Codex")
    _ns_arg(doctor)
    doctor.add_argument("--no-models", action="store_true", help="don't call the models")
    doctor.set_defaults(func=_cmd_doctor)

    mcp = sub.add_parser("mcp", help="run the MCP server")
    mcp.add_argument("--transport", choices=("stdio", "http"), default="stdio")
    mcp.add_argument("--host", default="127.0.0.1", help="for --transport http")
    mcp.add_argument("--port", type=int, default=8765, help="for --transport http")
    _ns_arg(mcp)
    mcp.set_defaults(func=_cmd_mcp)

    hook = sub.add_parser("hook", help="Claude Code hooks (read the hook JSON on stdin)")
    hook.add_argument("event", choices=("session-start", "user-prompt", "turn-end", "session-end"))
    _ns_arg(hook)
    hook.add_argument(
        "--source", type=_given, help="the harness, if it is not Claude Code, such as codex"
    )
    hook.set_defaults(func=_cmd_hook)

    recall = sub.add_parser("recall", help="print what memory says about a prompt")
    recall.add_argument("prompt", nargs="?", help="read from stdin if left out")
    _ns_arg(recall)
    recall.set_defaults(func=_cmd_recall)

    search = sub.add_parser("search", help="search memory files and past sessions")
    search.add_argument("query", type=_given, nargs="+", help="what to look for, in plain words")
    _ns_arg(search)
    search.add_argument(
        "--project",
        type=_given,
        metavar="NAME",
        help="only this project: its name, or a path to it such as . for the one you are in",
    )
    search.add_argument(
        "--since", type=_given, metavar="YYYY-MM-DD", help="only what was said from this day on"
    )
    search.add_argument(
        "--until", type=_given, metavar="YYYY-MM-DD", help="only what was said up to this day"
    )
    where = search.add_mutually_exclusive_group()
    where.add_argument("--files", action="store_true", help="only memory files")
    where.add_argument("--sessions", action="store_true", help="only past sessions")
    search.add_argument("-k", type=int, default=8, help="how many matches (default 8, at most 50)")
    search.set_defaults(func=_cmd_search)

    calibrate = sub.add_parser(
        "calibrate", help="measure how similar a message has to be to be recalled"
    )
    _ns_arg(calibrate)
    calibrate.add_argument(
        "--prompts", type=int, default=60, help="how many earlier prompts to replay (default 60)"
    )
    calibrate.add_argument("--save", action="store_true", help="use the cutoff it finds")
    calibrate.set_defaults(func=_cmd_calibrate)

    backfill = sub.add_parser("backfill", help="log the Claude Code sessions from before Remfold")
    _ns_arg(backfill)
    backfill.add_argument(
        "--path", type=_given, metavar="DIR", help="the transcripts (default: ~/.claude/projects)"
    )
    backfill.add_argument(
        "--project", type=_given, metavar="DIR", help="only sessions run in this folder"
    )
    backfill.add_argument(
        "--since", type=_given, metavar="YYYY-MM-DD", help="only sessions active since then"
    )
    backfill.add_argument(
        "--dream-old",
        action="store_true",
        help="also dream sessions older than those already dreamed",
    )
    backfill.add_argument(
        "--yes", action="store_true", help="log them; without it, only show what would be logged"
    )
    backfill.set_defaults(func=_cmd_backfill)

    dream = sub.add_parser("dream", help="dream now: fold new sessions into memory")
    _ns_arg(dream)
    dream.add_argument("--all", action="store_true", help="every namespace with new sessions")
    group = dream.add_mutually_exclusive_group()
    group.add_argument(
        "--consolidate",
        dest="consolidate",
        action="store_true",
        default=None,
        help="always run the consolidate pass (even with no new sessions)",
    )
    group.add_argument(
        "--no-consolidate",
        dest="consolidate",
        action="store_false",
        help="skip the consolidate pass",
    )
    dream.add_argument(
        "--review",
        action=argparse.BooleanOptionalAction,
        help="only propose the changes, for `remfold review`; overrides REMFOLD_DREAM_REVIEW",
    )
    dream.add_argument(
        "--auto", action="store_true", help="only if one is due; the hooks run this by themselves"
    )
    dream.set_defaults(func=_cmd_dream)

    review = sub.add_parser("review", help="show the dream waiting for approval, or settle it")
    _ns_arg(review)
    settle = review.add_mutually_exclusive_group()
    settle.add_argument("--approve", action="store_true", help="write its changes to memory")
    settle.add_argument("--discard", action="store_true", help="drop its changes")
    review.add_argument(
        "--dream",
        type=_given,
        metavar="ID",
        help="only if this is the dream that waits, not a later one",
    )
    review.add_argument(
        "--redream",
        action="store_true",
        help="with --discard: let the next dream take its sessions again",
    )
    review.set_defaults(func=_cmd_review)

    worker = sub.add_parser("worker", help="dream on a schedule (and close idle sessions)")
    worker.add_argument(
        "--interval-hours", type=_positive(float), help="overrides REMFOLD_DREAM_INTERVAL_HOURS"
    )
    worker.add_argument("--once", action="store_true", help="one tick, then exit")
    worker.set_defaults(func=_cmd_worker)

    inspect = sub.add_parser("inspect", help="show memory, a file's history, a dream or a session")
    _ns_arg(inspect)
    inspect.add_argument("path", nargs="?", help="a memory file: its text and history")
    one = inspect.add_mutually_exclusive_group()
    one.add_argument(
        "--session", type=_given, metavar="ID", help="one session: what was said in it"
    )
    one.add_argument(
        "--dream",
        type=_given,
        metavar="ID",
        help="one dream: its operations and reasons; 'last' for the latest",
    )
    inspect.set_defaults(func=_cmd_inspect)

    edit = sub.add_parser("edit", help="change a memory file in your editor")
    _ns_arg(edit)
    edit.add_argument(
        "path", type=_given, help="a memory file, such as preferences/coding.md; may be a new one"
    )
    edit.add_argument("--reason", type=_given, help="why, for the file's history")
    edit.add_argument("--delete", action="store_true", help="remove the file from memory instead")
    edit.set_defaults(func=_cmd_edit)

    rollback = sub.add_parser("rollback", help="undo a dream")
    _ns_arg(rollback)
    rollback.add_argument("--dream", metavar="ID", required=True)
    rollback.add_argument(
        "--force", action="store_true", help="also overwrite changes made after the dream"
    )
    rollback.add_argument(
        "--redream", action="store_true", help="let the next dream take its sessions again"
    )
    rollback.set_defaults(func=_cmd_rollback)

    forget = sub.add_parser("forget", help="erase something from memory for good")
    _ns_arg(forget)
    what = forget.add_mutually_exclusive_group(required=True)
    what.add_argument("--text", help="replace this text with [forgotten] everywhere")
    what.add_argument("--session", metavar="ID", help="erase one session's steps")
    what.add_argument(
        "--secrets", action="store_true", help="mask the API keys and passwords logged so far"
    )
    what.add_argument("--all", action="store_true", help="erase the whole namespace")
    forget.add_argument(
        "--yes", action="store_true", help="erase; without it, only show what would go"
    )
    forget.set_defaults(func=_cmd_forget)

    export = sub.add_parser("export", help="write memory out as markdown files")
    _ns_arg(export)
    export.add_argument(
        "--out", type=_given, help="directory (default: ./remfold-export/<namespace>)"
    )
    export.add_argument("--force", action="store_true", help="write into a non-empty directory")
    export.set_defaults(func=_cmd_export)

    import_ = sub.add_parser("import", help="bring markdown files into memory")
    _ns_arg(import_)
    import_.add_argument(
        "source", type=_given, help="a folder, such as an export, or one markdown file"
    )
    import_.add_argument(
        "--to",
        type=_given,
        metavar="PATH",
        help="where in memory: the path for a file, or the folder to put a folder's files in",
    )
    import_.add_argument(
        "--replace", action="store_true", help="overwrite files that memory has with another text"
    )
    import_.add_argument(
        "--yes", action="store_true", help="import; without it, only show what would change"
    )
    import_.set_defaults(func=_cmd_import)
    return parser


def _given(value: str) -> str:
    """An option's value. Empty is a mistake, most likely a variable that is not
    set: `forget --all --namespace "$USR"` must not take the default one."""
    if not value.strip():
        raise argparse.ArgumentTypeError("must not be empty")
    return value


def _positive(kind: Callable[[str], float]) -> Callable[[str], float]:
    """An option's number, more than 0: 0 would be taken for "not given"."""

    def number(value: str) -> float:
        try:
            n = kind(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number: {value!r}") from None
        if not 0 < n < math.inf:
            raise argparse.ArgumentTypeError("must be more than 0")
        return n

    return number


def _ns_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--namespace", type=_given, help="whose memory; overrides REMFOLD_NAMESPACE"
    )


def _namespace(args: argparse.Namespace) -> str:
    from remfold.config import get_settings

    return args.namespace or get_settings().namespace


def _cmd_setup(args: argparse.Namespace) -> int:
    import psycopg

    from remfold import setup_claude, setup_codex
    from remfold.core.migrate import MigrationError
    from remfold.setup_claude import SetupError

    try:
        if args.client == "codex":
            if args.scope != "user":
                raise SetupError("Codex is set up for all your projects; leave out --scope")
            change = setup_codex.remove if args.remove else setup_codex.setup
            change(namespace=args.namespace, dry_run=args.dry_run)
        else:
            run = setup_claude.remove if args.remove else setup_claude.setup
            run(args.scope, namespace=args.namespace, dry_run=args.dry_run)
    except psycopg.OperationalError as exc:
        return _fail("setup", f"cannot connect to the database, nothing was changed: {exc}")
    except psycopg.Error as exc:
        return _fail("setup", f"cannot create the tables, nothing else was changed: {exc}")
    except (SetupError, MigrationError, ValueError, OSError) as exc:
        return _fail("setup", exc)
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    import asyncio

    from remfold.doctor import run_checks

    try:
        namespace = _namespace(args)
    except ValueError as exc:
        return _fail("doctor", f"invalid settings: {exc}")
    return asyncio.run(run_checks(namespace, models=not args.no_models))


def _cmd_mcp(args: argparse.Namespace) -> int:
    import logging

    import psycopg

    from remfold.core.migrate import MigrationError
    from remfold.mcp_server import serve

    # stdout carries the stdio protocol: every log line must go to stderr.
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(name)s: %(message)s")
    try:
        serve(_namespace(args), transport=args.transport, host=args.host, port=args.port)
    except* (psycopg.Error, MigrationError) as group:
        cause: BaseException = group
        while isinstance(cause, BaseExceptionGroup):
            cause = cause.exceptions[0]
        failed = _fail("mcp", f"cannot open the memory: {cause}")
    else:
        failed = 0
    return failed


def _cmd_hook(args: argparse.Namespace) -> int:
    from remfold.claude_hooks import run_hook

    return run_hook(args.event, args.namespace, sys.stdin.read(), args.source)


def _cmd_recall(args: argparse.Namespace) -> int:
    from remfold.config import get_settings
    from remfold.recall import connect, recall

    prompt = sys.stdin.read() if args.prompt is None else args.prompt

    async def run() -> int:
        async with await connect(get_settings()) as conn:
            text = await recall(conn, get_settings(), _namespace(args), prompt, cwd=os.getcwd())
        if text:
            print(text)
        return 0

    return _run("recall", run())


def _cmd_search(args: argparse.Namespace) -> int:
    import logging

    from remfold.config import get_settings
    from remfold.core.episodes import EpisodeStore
    from remfold.core.files import FileStore
    from remfold.core.query_embed import QueryEmbedder
    from remfold.core.search import Searcher
    from remfold.dream.review import printable
    from remfold.projects import folder_slug
    from remfold.recall import EMBED_TIMEOUT, connect
    from remfold.tools import MemoryTools
    from remfold.turns import OneConnection

    project = args.project
    if project and (project.startswith(("~", ".")) or "/" in project or os.sep in project):
        project = folder_slug(os.path.expanduser(project))
        if not project:  # not given would mean all of them
            return _fail("search", f"{args.project} is not the folder of a project")
    arguments = {
        "query": " ".join(args.query),
        "scope": "derived" if args.files else "episodic" if args.sessions else "all",
        "k": args.k,
        "project": project,
        "since": args.since,
        "until": args.until,
    }

    async def run() -> int:
        s = get_settings()
        embedder = QueryEmbedder(s, EMBED_TIMEOUT)
        async with await connect(s) as conn:
            pool: Any = OneConnection(conn)
            tools = MemoryTools(
                _namespace(args),
                files=FileStore(pool),
                episodes=EpisodeStore(pool),
                searcher=Searcher(pool, embedder),
            )
            out = await tools.call("search_memory", arguments)
        if out.is_error:
            return _fail("search", out.text.removeprefix("Error: "))
        if embedder.error:
            print(f"remfold search: by keyword only: {embedder.error}", file=sys.stderr)
        print(printable(out.text))
        return 0

    log = logging.getLogger("remfold.search")
    log.disabled = True  # it would print a traceback; what went wrong is said above
    try:
        return _run("search", run())
    finally:
        log.disabled = False


def _cmd_calibrate(args: argparse.Namespace) -> int:
    from remfold.calibrate import MIN_PROMPTS, calibrate, report, save
    from remfold.config import get_settings
    from remfold.core.llm import LLMError, get_chat_model
    from remfold.setup_claude import SetupError

    if args.prompts < MIN_PROMPTS:
        return _fail("calibrate", f"--prompts must be at least {MIN_PROMPTS}")
    ns = _namespace(args)

    async def run() -> int:
        s = get_settings()
        memory = await _connect()
        try:
            print(f"Namespace {ns}, {s.embedding_model}. {s.dream_model} judges, which takes "
                  "a while if it is a local model.", flush=True)  # fmt: skip
            result = await calibrate(
                memory, ns, get_chat_model(s, role="dream"), prompts=args.prompts
            )
        except LLMError as exc:
            return _fail("calibrate", exc)
        finally:
            await memory.close()
        print("\n".join(report(result)))
        if result.cutoff is None:
            return 1
        print("\nThe measured one suits prompts like those replayed: if they are long, short")
        print("questions will find less.")
        if not args.save:
            print("Nothing has changed. To use the measured one, add --save.")
            return 0
        try:
            path, winner = save(result.cutoff)
        except (SetupError, OSError) as exc:
            return _fail("calibrate", exc)
        print(f"Saved in {path}. It belongs to this embedding model: measure again if you")
        print("change it, or when the memory has grown a lot.")
        if winner:
            print(f"Note: {winner} has another value, which wins over it here.")
        return 0

    return _run("calibrate", run())


def _fail(command: str, message: object) -> int:
    print(f"remfold {command}: {message}", file=sys.stderr)
    return 1


async def _connect(run_worker: bool = False, init_schema: bool = False):  # noqa: ANN202
    from remfold.sdk.client import Remfold

    return await Remfold.connect(init_schema=init_schema, run_worker=run_worker, connect_timeout=10)


def _flush() -> None:
    """Python prints an error when it exits if what reads our output, such as
    `head`, has stopped."""
    try:
        sys.stdout.flush()
    except BrokenPipeError:
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def _run(command: str, coro) -> int:  # noqa: ANN001
    """Run a command's coroutine, turning expected failures into one line on stderr."""
    import asyncio

    import psycopg

    from remfold.core.episodes import EpisodeNotFound
    from remfold.core.files import MemoryFileError
    from remfold.core.llm import LLMError
    from remfold.core.migrate import MigrationError
    from remfold.dream.review import NoProposal, StaleProposal
    from remfold.dream.rollback import RollbackConflict
    from remfold.dream.runs import DreamRunNotFound
    from remfold.edit import EditError
    from remfold.export import ExportError
    from remfold.importer import ImportSourceError

    try:
        return asyncio.run(coro)
    except BrokenPipeError:
        return 1  # main() deals with it
    except psycopg.OperationalError as exc:
        return _fail(command, f"cannot connect to the database: {exc}")
    except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn):
        return _fail(command, "the database schema is missing or out of date; run `remfold init`")
    except (
        DreamRunNotFound,
        EpisodeNotFound,
        RollbackConflict,
        NoProposal,
        StaleProposal,
        EditError,
        ExportError,
        ImportSourceError,
        MemoryFileError,
        MigrationError,
        LLMError,
        ValueError,
        OSError,
    ) as exc:
        return _fail(command, exc)
    except psycopg.Error as exc:  # such as no right to a table
        return _fail(command, f"the database refused: {exc}")
    except KeyboardInterrupt:
        return 130


def _uuid(value: str, what: str = "dream"):  # noqa: ANN202
    from uuid import UUID

    try:
        return UUID(value)
    except ValueError:
        raise ValueError(f"not a {what} ID: {value!r}") from None


def _cmd_backfill(args: argparse.Namespace) -> int:
    from datetime import datetime
    from pathlib import Path

    from remfold.backfill import backfill, claude_projects_dir, report_text

    folder = Path(args.path).expanduser() if args.path else claude_projects_dir()

    async def go() -> int:
        try:
            since = datetime.fromisoformat(args.since).astimezone() if args.since else None
        except ValueError:
            raise ValueError(f"--since is not a date: {args.since!r}") from None
        memory = await _connect(run_worker=args.yes, init_schema=args.yes)
        try:
            report = await backfill(
                memory,
                _namespace(args),
                folder,
                project=Path(args.project) if args.project else None,
                since=since,
                dream_old=args.dream_old,
                dry_run=not args.yes,
            )
            print(report_text(report))
            if args.yes and report.sessions and not await memory.flush(max_wait=120):
                print("Search finds them by keyword now, and by meaning once they are embedded.")
            return 1 if report.failed else 0
        finally:
            await memory.close()

    return _run("backfill", go())


async def _tell(memory: "Remfold", namespace: str, run_id: "UUID", *, seen: bool) -> None:
    """Print which files a dream changed and how to undo it. Never raises: what
    it is about has been done."""
    from remfold.dream.notice import just_ended
    from remfold.dream.review import ns_option

    try:
        text = await just_ended(memory.pool, namespace, run_id, seen=seen)
    except Exception as exc:
        print(f"remfold: can't tell what it changed: {type(exc).__name__}: {exc}", file=sys.stderr)
        text = f"To undo it: remfold rollback {ns_option(namespace)} --dream {run_id}"
    if text:
        print(text)


def _cmd_dream(args: argparse.Namespace) -> int:
    if args.auto:
        if args.all or args.consolidate is not None or args.review is not None:
            return _fail("dream", "--auto goes with --namespace only")

        async def auto() -> int:
            from remfold.config import get_settings
            from remfold.dream.auto import dream_if_due

            ns = _namespace(args)
            ok, what = await dream_if_due(get_settings(), ns)
            print(f"{ns}: {what}")
            return 0 if ok else 1

        return _run("dream", auto())

    async def go() -> int:
        import psycopg

        from remfold.dream.review import changes_text, next_steps
        from remfold.inspect import report_summary

        memory = await _connect(run_worker=True)
        try:
            namespaces = (
                await memory.episodes.undreamed_namespaces() if args.all else [_namespace(args)]
            )
            if not namespaces:
                print("No namespace has sessions waiting for a dream.")
            failed = False
            for ns in namespaces:
                try:
                    report = await memory.dream(
                        ns, consolidate=args.consolidate, review=args.review
                    )
                except Exception as exc:
                    if not args.all or isinstance(exc, psycopg.OperationalError):
                        raise
                    _fail("dream", f"{ns}: {type(exc).__name__}: {exc}")  # the others go on
                    failed = True
                    continue
                print(report_summary(report))
                if report.run and report.run.status == "proposed":
                    print(f"\n{changes_text(report.changes)}\n\n{next_steps(report.run)}")
                elif report.run:
                    # Of one that cron ran, the next session tells as well.
                    await _tell(memory, ns, report.run.id, seen=sys.stdout.isatty())
                failed |= bool(report.run and report.run.status == "failed")
            await memory.flush(max_wait=120)  # embed the new memory lines before exiting
            return 1 if failed else 0
        finally:
            await memory.close()

    return _run("dream", go())


def _cmd_review(args: argparse.Namespace) -> int:
    if args.redream and not args.discard:
        return _fail("review", "--redream goes with --discard")

    async def go() -> int:
        from remfold.dream.review import review_text

        ns = _namespace(args)
        dream = _uuid(args.dream) if args.dream else None
        memory = await _connect(run_worker=args.approve)
        try:
            if args.approve:
                run = await memory.approve_dream(ns, dream)
                print(f"Approved dream {run.id}: {len(run.ops_applied)} operation(s) applied.")
                await _tell(memory, ns, run.id, seen=True)
                await memory.flush(max_wait=120)
            elif args.discard:
                run = await memory.discard_dream(ns, dream, redream=args.redream)
                then = "will be dreamed again" if args.redream else "count as dreamed"
                print(f"Discarded dream {run.id}. Its {len(run.episodes_in)} session(s) {then}.")
            elif found := await memory.review(ns):
                print(review_text(found))
            else:
                print(f"No dream is waiting for review in namespace {ns}.")
            return 0
        finally:
            await memory.close()

    return _run("review", go())


def _cmd_worker(args: argparse.Namespace) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    for noisy in ("LiteLLM", "httpx", "apscheduler.executors.default"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    async def go() -> int:
        import asyncio
        import signal
        from datetime import UTC, datetime, timedelta

        from apscheduler.schedulers.asyncio import AsyncIOScheduler

        from remfold.dream.worker import dream_once
        from remfold.inspect import report_summary

        log = logging.getLogger("remfold.worker")
        memory = await _connect(run_worker=True, init_schema=True)
        s = memory.settings
        dreamer = memory.dreamer()
        idle = timedelta(hours=s.episode_idle_hours)

        async def tick() -> bool:
            """One round of dreams. Returns whether all of them went through."""
            result = await dream_once(
                dreamer,
                memory.episodes,
                idle=idle,
                on_report=lambda r: log.info("%s", report_summary(r)),
            )
            if not result.reports and not result.errors:
                log.info("no sessions waiting")
            failed = any(r.run and r.run.status == "failed" for r in result.reports)
            return not (failed or result.errors)

        try:
            if args.once:
                ok = await tick()
                await memory.flush(max_wait=120)
                return 0 if ok else 1
            hours = args.interval_hours or s.dream_interval_hours
            scheduler = AsyncIOScheduler()
            scheduler.add_job(
                tick,
                "interval",
                hours=hours,
                next_run_time=datetime.now(UTC),
                max_instances=1,
                coalesce=True,
            )
            stop = asyncio.Event()
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                loop.add_signal_handler(sig, stop.set)
            scheduler.start()
            log.info("dreaming every %sh with %s; Ctrl-C to stop", hours, dreamer.chat.model)
            await stop.wait()
            scheduler.shutdown(wait=False)
            return 0
        finally:
            await memory.close()

    return _run("worker", go())


def _cmd_inspect(args: argparse.Namespace) -> int:
    async def go() -> int:
        from remfold.core.episodes import EpisodeNotFound
        from remfold.dream.review import printable
        from remfold.dream.runs import DreamRunStore
        from remfold.inspect import dream_view, file_view, overview

        memory = await _connect()
        try:
            runs = DreamRunStore(memory.pool)
            ns = _namespace(args)
            if args.dream == "last":
                latest = await runs.recent(ns, 1)
                if not latest:
                    print(f"No dreams yet in namespace {ns}.")
                    return 1
                print(dream_view(latest[0]))
            elif args.dream:
                run = await runs.get(_uuid(args.dream))
                print(dream_view(run))
            elif args.session:
                session_id = _uuid(args.session, "session")
                try:
                    session = await memory.episodes.fetch_transcript(ns, session_id)
                except EpisodeNotFound:
                    raise ValueError(f"no session {session_id} in namespace {ns}") from None
                print(printable(session.render()))
            elif args.path:
                print(await file_view(memory.files, ns, args.path))
            else:
                print(await overview(memory.files, memory.episodes, runs, ns))
            return 0
        finally:
            await memory.close()

    return _run("inspect", go())


def _cmd_edit(args: argparse.Namespace) -> int:
    from remfold.edit import DEFAULT_REASON, Draft, open_file, save

    reason = args.reason or DEFAULT_REASON

    async def delete(ns: str) -> int:
        from remfold.core.files import ChangedBy

        memory = await _connect()
        try:
            path, text = await open_file(memory.files, ns, args.path)
            if text is None:
                return _fail("edit", f"no memory file at {path!r}")
            await memory.files.delete(ns, path, reason=reason, changed_by=ChangedBy.USER)
            print(f"Removed {path}. Its history keeps the text; `remfold forget` erases it.")
            return 0
        finally:
            await memory.close()

    async def go() -> int:
        ns = _namespace(args)
        if args.delete:
            return await delete(ns)
        memory = await _connect()
        try:
            path, before = await open_file(memory.files, ns, args.path)
        finally:
            await memory.close()  # the editor may stay open for hours

        draft = Draft(path, before or "")
        try:
            draft.edit()
            if not draft.changed():
                print(f"No change to {path}. (An editor that opens in the background has to be")
                print("told to wait, as in EDITOR='code --wait'.)")
                return 0
            memory = await _connect(run_worker=True)
            try:
                file = await save(memory.files, ns, path, before, draft.text(), reason)
                draft.remove()
                print(f"Saved {file.path} (version {file.version}).")
                await memory.flush(max_wait=120)
                return 0
            finally:
                await memory.close()
        finally:
            if draft.worth_keeping():
                print(f"What you wrote is in {draft.file}", file=sys.stderr)
            else:
                draft.remove()

    return _run("edit", go())


def _cmd_rollback(args: argparse.Namespace) -> int:
    async def go() -> int:
        from remfold.dream.rollback import rollback_dream

        memory = await _connect(run_worker=True)
        try:
            result = await rollback_dream(
                memory.files,
                _namespace(args),
                _uuid(args.dream),
                force=args.force,
                redream=args.redream,
            )
            print(f"Rolled back dream {args.dream}:")
            for path in result.restored:
                print(f"  restored {path}")
            for path in result.removed:
                print(f"  removed  {path} (created by the dream)")
            if args.redream:
                print(f"  {result.episodes_reopened} session(s) will be dreamed again")
            await memory.flush(max_wait=120)
            return 0
        finally:
            await memory.close()

    return _run("rollback", go())


def _cmd_forget(args: argparse.Namespace) -> int:
    async def go() -> int:
        from remfold.core.cache import CACHE_FILE
        from remfold.forget import report_text

        session = _uuid(args.session, "session") if args.session else None
        # The schema is brought up to date first: older ones refuse to change
        # the append-only tables.
        memory = await _connect(run_worker=args.yes, init_schema=True)
        try:
            report = await memory.forget(
                _namespace(args),
                text=args.text,
                session=session,
                secrets=args.secrets,
                everything=args.all,
                dry_run=not args.yes,
            )
            cache = memory.settings.cache_dir
            left_alone = (args.session or args.all) and cache and (cache / CACHE_FILE).exists()
            print(report_text(report, cache_path=str(cache / CACHE_FILE) if left_alone else None))
            if args.yes:
                await memory.flush(max_wait=120)  # embed the redacted text
            return 1 if report.cache_error else 0
        finally:
            await memory.close()

    return _run("forget", go())


def _cmd_export(args: argparse.Namespace) -> int:
    from pathlib import Path

    from remfold.export import memory_items, write_tree

    ns = _namespace(args)
    exports = Path("remfold-export")
    out = Path(args.out) if args.out else exports / ns
    if not args.out and not out.resolve().is_relative_to(exports.resolve()):
        return _fail("export", f"namespace {ns!r} is no folder name; say where with --out")

    async def go() -> list[tuple[str, str]]:
        memory = await _connect()
        try:
            return await memory_items(memory.files, ns)
        finally:
            await memory.close()

    async def run() -> int:
        items = await go()
        count = write_tree(items, out, force=args.force)
        print(f"Wrote {count} file(s) to {out}")
        return 0

    return _run("export", run())


def _cmd_import(args: argparse.Namespace) -> int:
    from pathlib import Path

    from remfold.importer import find_sources, import_files, report_text

    source = Path(args.source).expanduser()

    async def go() -> int:
        ns = _namespace(args)
        sources, skipped = find_sources(source, args.to)
        memory = await _connect(run_worker=args.yes, init_schema=args.yes)
        try:
            report = await import_files(
                memory.files, ns, sources, replace=args.replace, dry_run=not args.yes
            )
            report.skipped = skipped
            print(f"Namespace {ns}, from {args.source}:")
            print(report_text(report))
            if report.written and args.yes:
                await memory.flush(max_wait=120)
            return 1 if report.refused else 0
        finally:
            await memory.close()

    return _run("import", go())


def _cmd_init(args: argparse.Namespace) -> int:
    import psycopg

    from remfold.config import get_settings
    from remfold.core.db import database_name
    from remfold.core.migrate import MigrationError, migrate

    settings = get_settings()
    url = args.database_url or settings.database_url
    dim = args.embedding_dim or settings.embedding_dim
    try:
        database_name(url)  # is it valid?
        applied = migrate(url, dim)
    except (MigrationError, ValueError) as exc:
        print(f"remfold init: {exc}", file=sys.stderr)
        return 1
    except psycopg.OperationalError as exc:
        print(f"remfold init: cannot connect to the database: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:  # no right to create tables, or no pgvector
        print(f"remfold init: cannot create the tables: {exc}", file=sys.stderr)
        return 1
    if sys.stdout.isatty():
        print_banner(sys.stdout)
    if applied:
        print(f"Applied {len(applied)} migration(s): {', '.join(applied)}")
    else:
        print("Database is up to date.")
    return 0


def _call(args: argparse.Namespace) -> int:
    """Run the command. Settings that are not valid are one line, not a traceback."""
    try:
        return args.func(args)
    except ValueError as exc:
        from pydantic import ValidationError
        from pydantic_settings import SettingsError

        if isinstance(exc, ValidationError | SettingsError):
            return _fail(args.command, f"invalid settings: {exc}")
        raise


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        # From a hook, Claude Code takes 2 for "reject what the user typed".
        if exc.code == 2 and (sys.argv[1:] if argv is None else argv)[:1] == ["hook"]:
            return 1
        raise
    if args.command is None:
        print_banner(sys.stdout)
        parser.print_help()
        return 0
    if args.command in (
        "mcp",
        "hook",
        "recall",
    ):  # started by other programs, which read their output
        return _call(args)

    from remfold.update_check import start_check

    show_notice = start_check()
    if args.command == "worker":  # runs until stopped, so the end is too late
        show_notice()
        return _call(args)
    code = _call(args)
    _flush()
    show_notice()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
