"""Undo a dream: put every file it touched back as it was before the dream.

The rollback is itself a set of new versions (changed_by='user', op
'rollback' or 'delete'), so it can be inspected and undone in turn. It is
all or nothing: if a file no longer reads as the dream left it, nothing is
rolled back unless `force` is set, which overwrites those later changes too.
A later change that was itself undone does not count, so dreams can be rolled
back one after the other, the newest first.
"""

from dataclasses import dataclass, field
from uuid import UUID

from remfold.core.files import ChangedBy, FileStore, Op
from remfold.dream.runs import DreamRunNotFound


class RollbackConflict(Exception):
    def __init__(self, conflicts: list[str]) -> None:
        super().__init__(
            "changed after the dream: " + ", ".join(conflicts) + " (use force to overwrite)"
        )
        self.conflicts = conflicts


@dataclass
class RollbackResult:
    restored: list[str] = field(default_factory=list)  # paths written back
    removed: list[str] = field(default_factory=list)  # paths the dream created
    episodes_reopened: int = 0


_TOUCHED = """
SELECT f.path, min(v.version) AS first_v,
       (SELECT content FROM file_versions p
        WHERE p.file_id = v.file_id AND p.version = min(v.version) - 1) AS before,
       (SELECT content FROM file_versions p
        WHERE p.file_id = v.file_id AND p.version = max(v.version)) AS after
FROM file_versions v JOIN memory_files f ON f.id = v.file_id
WHERE v.dream_run_id = %s AND f.namespace = %s
GROUP BY v.file_id, f.path
ORDER BY min(v.id)
"""


async def rollback_dream(
    files: FileStore, namespace: str, run_id: UUID, *, force: bool = False, redream: bool = False
) -> RollbackResult:
    result = RollbackResult()
    reason = f"rollback of dream {run_id}"
    async with files.batch(namespace) as batch:
        conn = batch.conn
        run = await (
            await conn.execute(
                "SELECT status FROM dream_runs WHERE id = %s AND namespace = %s FOR UPDATE",
                (run_id, namespace),
            )
        ).fetchone()
        if run is None:
            raise DreamRunNotFound(f"no dream {run_id} in namespace {namespace!r}")
        if run[0] == "running":
            raise ValueError(f"dream {run_id} is still running")
        if run[0] in ("proposed", "discarded"):
            raise ValueError(f"dream {run_id} was {run[0]} for review, and changed nothing")
        if run[0] == "rolled_back":
            raise ValueError(f"dream {run_id} was already rolled back")

        touched = await (await conn.execute(_TOUCHED, (run_id, namespace))).fetchall()
        live = {f.path: f.content for f in await batch.list_files()}
        # `after` is empty where the dream removed the file.
        # Paths whose live file the dream created. A path it deleted and then
        # created again (a merge frees it, a later operation reuses it) was not
        # re-created after the dream: that new file is checked, and removed,
        # on its own row. Nor does the rollback touch a file the dream both
        # created and removed, so its path is free for others to use.
        created = {path for path, first_v, _before, after in touched if first_v == 1 and after}
        conflicts = []
        for path, first_v, _before, after in touched:
            if after and live.get(path) != after:
                conflicts.append(path)
            elif not after and first_v > 1 and path not in created and path in live:
                conflicts.append(f"{path} (re-created)")
        if conflicts and not force:
            raise RollbackConflict(conflicts)

        # Deletions first, so a path the dream freed can be restored.
        for path, first_v, _before, after in touched:
            if first_v == 1 and after and path in live:  # the dream created it
                await batch.delete(path, reason=reason, changed_by=ChangedBy.USER)
                result.removed.append(path)
        for path, first_v, before, _after in touched:
            if first_v > 1 and before:
                await batch.write(
                    path, before, reason=reason, changed_by=ChangedBy.USER, op=Op.ROLLBACK
                )
                result.restored.append(path)

        await conn.execute("UPDATE dream_runs SET status = 'rolled_back' WHERE id = %s", (run_id,))
        if redream:
            cur = await conn.execute(
                "UPDATE episodes SET dreamed_at = NULL WHERE id = ANY("
                "SELECT unnest(episodes_in) FROM dream_runs WHERE id = %s) AND namespace = %s "
                "AND NOT metadata ? 'forgotten'",  # `remfold forget` left nothing to read
                (run_id, namespace),
            )
            result.episodes_reopened = cur.rowcount
    return result
