"""The scheduled dreaming worker.

Every `interval` it closes sessions that have gone idle, then dreams each
namespace that has sessions waiting. Runs are logged in `dream_runs`; a
failure in one namespace does not stop the others.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta

from remfold.core.episodes import EpisodeStore
from remfold.dream.pipeline import Dreamer, DreamReport

log = logging.getLogger("remfold.dream")


@dataclass
class Tick:
    closed: int
    reports: list[DreamReport]
    errors: dict[str, str]


async def dream_once(
    dreamer: Dreamer,
    episodes: EpisodeStore,
    *,
    idle: timedelta,
    namespaces: list[str] | None = None,
    on_report: Callable[[DreamReport], None] | None = None,
) -> Tick:
    """One worker tick: close idle sessions, then dream `namespaces` (default:
    every namespace with sessions waiting)."""
    closed = await episodes.close_idle(idle)
    if closed:
        log.info("closed %d idle session(s)", len(closed))
    todo = namespaces if namespaces is not None else await episodes.undreamed_namespaces()
    tick = Tick(len(closed), [], {})
    for ns in todo:
        try:
            report = await dreamer.dream(ns)
        except Exception as exc:  # keep going with the other namespaces
            log.exception("dream failed for %s", ns)
            tick.errors[ns] = f"{type(exc).__name__}: {exc}"
            continue
        tick.reports.append(report)
        if on_report:
            on_report(report)
    return tick
