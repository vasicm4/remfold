-- A dream can stop before it writes and wait for a person to look at it. Its
-- operations are then in `proposal`, and nothing in memory has changed:
-- {"stages": [{"stage": "apply", "ops": [...]}, ...],
--  "base": {"projects/a.md": [<file id>, <version>], "new.md": null}}
-- `base` is the files the operations touch, as they were.
ALTER TABLE dream_runs ADD COLUMN proposal jsonb;
ALTER TABLE dream_runs DROP CONSTRAINT dream_runs_status_check;
ALTER TABLE dream_runs ADD CONSTRAINT dream_runs_status_check CHECK
    (status IN ('running', 'succeeded', 'failed', 'rolled_back', 'proposed', 'discarded'));
-- A second one would be made without knowing of the first.
CREATE UNIQUE INDEX dream_runs_one_proposal_idx ON dream_runs (namespace)
    WHERE status = 'proposed';
