"""Plain-text views of memory for `remfold inspect`."""

from remfold.core.episodes import EpisodeStore
from remfold.core.files import FileStore
from remfold.dream.pipeline import DreamReport
from remfold.dream.runs import DreamRun, DreamRunStore


def _when(ts) -> str:  # noqa: ANN001
    return ts.strftime("%Y-%m-%d %H:%M") if ts else "-"


def _run_line(run: DreamRun) -> str:
    error = f"  ({run.error})" if run.error else ""
    return (
        f"{run.id}  {_when(run.started_at)}  {run.status:<11} "
        f"{len(run.episodes_in)} session(s), {len(run.ops_applied)} applied, "
        f"{len(run.ops_rejected)} rejected, {run.tokens_in + run.tokens_out} tokens{error}"
    )


async def overview(files: FileStore, episodes: EpisodeStore, runs: DreamRunStore, ns: str) -> str:
    lines = [f"Namespace {ns}", ""]
    memory = await files.list_files(ns)
    lines.append(f"Memory files ({len(memory)}):")
    for f in memory:
        lines.append(
            f"  {f.path:<40} v{f.version:<3} {len(f.content):>6} chars  {_when(f.updated_at)}"
        )
    if not memory:
        lines.append("  (none)")
    waiting = await episodes.undreamed(ns, limit=10_000)
    lines += ["", f"Sessions waiting for a dream: {len(waiting)}"]
    if await runs.pending(ns):
        lines.append("A dream is waiting for your review: `remfold review`")
    lines += ["", "Recent dreams:"]
    recent = await runs.recent(ns, limit=10)
    lines += [f"  {_run_line(r)}" for r in recent] or ["  (none)"]
    return "\n".join(lines)


async def file_view(files: FileStore, ns: str, path: str) -> str:
    history = await files.history(ns, path)
    lines = []
    try:
        live = await files.read(ns, path)
        lines += [f"{live.path} (version {live.version})", "", live.content.rstrip(), ""]
    except LookupError:
        lines += [f"{path}: no live file", ""]
    lines.append("History:")
    for v in history:
        run = f" (dream {v.dream_run_id})" if v.dream_run_id else ""
        lines.append(
            f"  v{v.version:<3} {_when(v.created_at)}  {v.op:<8} by {v.changed_by}{run}: {v.reason}"
        )
    return "\n".join(lines)


def _op_line(op: dict) -> str:
    target = op.get("path") or op.get("source") or op.get("target")
    label = f"{op.get('stage', 'apply')} {op.get('index')}"
    return f"[{label}] {op.get('op')} {target}: {op.get('reason')}"


def dream_view(run: DreamRun) -> str:
    lines = [
        _run_line(run),
        f"model {run.model}, prompts {run.prompt_version}",
        "sessions: " + (", ".join(map(str, run.episodes_in)) or "(none)"),
        "",
        "Applied:",
    ]
    for op in run.ops_applied:
        files = ", ".join(f"{f['path']} v{f['version']}" for f in op.get("files", []))
        lines.append(f"  {_op_line(op)}  -> {files}")
    if not run.ops_applied:
        lines.append("  (none)")
    if run.proposal:
        lines.append("Proposed, not written:")
        for stage in run.proposal["stages"]:
            for index, op in enumerate(stage["ops"]):
                lines.append(f"  {_op_line({**op, 'stage': stage['stage'], 'index': index})}")
    lines.append("Rejected:")
    for op in run.ops_rejected:
        lines.append(f"  {_op_line(op)}\n      error: {op.get('error')}")
    if not run.ops_rejected:
        lines.append("  (none)")
    return "\n".join(lines)


def report_summary(report: DreamReport) -> str:
    if report.skipped:
        return f"{report.namespace}: skipped, {report.skipped}"
    run = report.run
    assert run is not None
    applied = len(report.applied.applied) if report.applied else 0
    rejected = len(report.applied.rejected) if report.applied else 0
    if report.consolidated:
        applied += len(report.consolidated.applied)
        rejected += len(report.consolidated.rejected)
    error = f"; {run.error}" if run.error else ""
    done = "proposed" if run.status == "proposed" else "applied"
    return (
        f"{report.namespace}: dream {run.id} {run.status}: {len(report.episodes)} session(s), "
        f"{len(report.findings)} finding(s), {applied} operation(s) {done}, "
        f"{rejected} rejected, {run.tokens_in + run.tokens_out} tokens{error}"
    )
