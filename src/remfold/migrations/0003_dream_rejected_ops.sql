-- Operations a dream proposed but the applier refused, with the reason, kept
-- beside the ones it applied so a run can be inspected and prompts improved.
ALTER TABLE dream_runs ADD COLUMN ops_rejected jsonb NOT NULL DEFAULT '[]';
