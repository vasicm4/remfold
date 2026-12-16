-- Remfold core schema.
-- {{EMBEDDING_DIM}} is replaced with Settings.embedding_dim when the migration runs.
-- Every table carries `namespace`: the user who owns the memory.

CREATE EXTENSION IF NOT EXISTS vector;

-- Guards for append-only tables, on DELETE and on TRUNCATE (which skips row
-- triggers). A purge (for example deleting a user's data) must opt in with:
-- SET LOCAL remfold.allow_purge = 'on';
CREATE FUNCTION remfold_forbid_delete() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF coalesce(current_setting('remfold.allow_purge', true), '') = 'on' THEN
        RETURN OLD;
    END IF;
    RAISE EXCEPTION '% is append-only: rows cannot be deleted', TG_TABLE_NAME;
END $$;

CREATE FUNCTION remfold_forbid_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is append-only: rows cannot be changed', TG_TABLE_NAME;
END $$;

-- steps may only gain an embedding after insert; everything else is frozen.
CREATE FUNCTION remfold_steps_guard_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (NEW.episode_id, NEW.namespace, NEW.seq, NEW.role, NEW.content, NEW.metadata, NEW.created_at)
       IS DISTINCT FROM
       (OLD.episode_id, OLD.namespace, OLD.seq, OLD.role, OLD.content, OLD.metadata, OLD.created_at)
    THEN
        RAISE EXCEPTION 'steps is append-only: only the embedding can be set after insert';
    END IF;
    RETURN NEW;
END $$;

-- ---------------------------------------------------------------- search helpers

-- Text normalisation shared by the stored tsvectors and by queries, so both
-- sides always agree. The english parser keeps paths and file names whole
-- ('/tmp', 'src/remfold/core', 'memory.md'), so a search for "tmp" or
-- "memory" would miss them. Splitting on slashes, and on dots before a letter,
-- indexes the parts; version numbers such as 3.12 stay whole.
CREATE FUNCTION remfold_search_text(t text) RETURNS text
    LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT
    RETURN regexp_replace(t, '[/\\]|\.(?=[[:alpha:]])', ' ', 'g');

-- An OR query over the words in `q`: any shared word is a match, and
-- ts_rank_cd ranks rows that share more words higher. NULL when `q` has no
-- searchable words (only stop words or punctuation).
CREATE FUNCTION remfold_or_query(q text) RETURNS tsquery
    LANGUAGE sql IMMUTABLE PARALLEL SAFE STRICT
    RETURN nullif(
        replace(plainto_tsquery('english', remfold_search_text(q))::text, ' & ', ' | '), ''
    )::tsquery;

-- ---------------------------------------------------------------- episodic

CREATE TABLE episodes (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    namespace   text NOT NULL CHECK (namespace <> ''),
    started_at  timestamptz NOT NULL DEFAULT now(),
    ended_at    timestamptz,
    dreamed_at  timestamptz,
    summary     text,
    metadata    jsonb NOT NULL DEFAULT '{}',
    CHECK (ended_at IS NULL OR ended_at >= started_at),
    CHECK (dreamed_at IS NULL OR ended_at IS NOT NULL)
);
CREATE INDEX episodes_namespace_started_idx ON episodes (namespace, started_at DESC);
-- Closed episodes waiting for the next dream.
CREATE INDEX episodes_undreamed_idx ON episodes (namespace, ended_at)
    WHERE ended_at IS NOT NULL AND dreamed_at IS NULL;
CREATE TRIGGER episodes_no_delete BEFORE DELETE ON episodes
    FOR EACH ROW EXECUTE FUNCTION remfold_forbid_delete();
CREATE TRIGGER episodes_no_truncate BEFORE TRUNCATE ON episodes
    FOR EACH STATEMENT EXECUTE FUNCTION remfold_forbid_delete();

CREATE TABLE steps (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    episode_id  uuid NOT NULL REFERENCES episodes (id),
    namespace   text NOT NULL,
    seq         integer NOT NULL CHECK (seq >= 0),
    role        text NOT NULL
                CHECK (role IN ('system', 'user', 'assistant', 'tool_call', 'tool_result')),
    content     text NOT NULL,
    metadata    jsonb NOT NULL DEFAULT '{}',
    created_at  timestamptz NOT NULL DEFAULT now(),
    embedding   vector({{EMBEDDING_DIM}}),
    tsv         tsvector GENERATED ALWAYS AS
                (to_tsvector('english', remfold_search_text(content))) STORED,
    UNIQUE (episode_id, seq)
);
CREATE INDEX steps_namespace_idx ON steps (namespace);
CREATE INDEX steps_embedding_idx ON steps USING hnsw (embedding vector_cosine_ops);
CREATE INDEX steps_tsv_idx ON steps USING gin (tsv);
-- Work queue for the background embedder.
CREATE INDEX steps_unembedded_idx ON steps (id) WHERE embedding IS NULL;
CREATE TRIGGER steps_append_only BEFORE UPDATE ON steps
    FOR EACH ROW EXECUTE FUNCTION remfold_steps_guard_update();
CREATE TRIGGER steps_no_delete BEFORE DELETE ON steps
    FOR EACH ROW EXECUTE FUNCTION remfold_forbid_delete();
CREATE TRIGGER steps_no_truncate BEFORE TRUNCATE ON steps
    FOR EACH STATEMENT EXECUTE FUNCTION remfold_forbid_delete();

-- ---------------------------------------------------------------- dreaming log

CREATE TABLE dream_runs (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    namespace       text NOT NULL,
    started_at      timestamptz NOT NULL DEFAULT now(),
    finished_at     timestamptz,
    status          text NOT NULL DEFAULT 'running'
                    CHECK (status IN ('running', 'succeeded', 'failed', 'rolled_back')),
    episodes_in     uuid[] NOT NULL DEFAULT '{}',
    ops_applied     jsonb NOT NULL DEFAULT '[]',
    model           text,
    prompt_version  text,
    tokens_in       integer NOT NULL DEFAULT 0,
    tokens_out      integer NOT NULL DEFAULT 0,
    cost_usd        numeric(12, 6),
    error           text
);
CREATE INDEX dream_runs_namespace_idx ON dream_runs (namespace, started_at DESC);

-- ---------------------------------------------------------------- derived

-- Derived memory as a virtual file tree. A deleted file keeps its row
-- (deleted_at set) so its history in file_versions stays reachable.
CREATE TABLE memory_files (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    namespace   text NOT NULL CHECK (namespace <> ''),
    path        text NOT NULL CHECK (path <> '' AND path !~ '(^/|\.\.|//)'),
    content     text NOT NULL DEFAULT '',
    version     integer NOT NULL DEFAULT 1 CHECK (version >= 1),
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    deleted_at  timestamptz
);
-- One live file per path; a deleted path can be created again.
CREATE UNIQUE INDEX memory_files_live_path_idx ON memory_files (namespace, path)
    WHERE deleted_at IS NULL;

CREATE TABLE memory_chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_id     bigint NOT NULL REFERENCES memory_files (id) ON DELETE CASCADE,
    namespace   text NOT NULL,
    line_start  integer NOT NULL CHECK (line_start >= 1),
    line_end    integer NOT NULL,
    text        text NOT NULL,
    embedding   vector({{EMBEDDING_DIM}}),
    tsv         tsvector GENERATED ALWAYS AS
                (to_tsvector('english', remfold_search_text(text))) STORED,
    CHECK (line_end >= line_start)
);
CREATE INDEX memory_chunks_file_idx ON memory_chunks (file_id, line_start);
CREATE INDEX memory_chunks_namespace_idx ON memory_chunks (namespace);
CREATE INDEX memory_chunks_embedding_idx ON memory_chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX memory_chunks_tsv_idx ON memory_chunks USING gin (tsv);
CREATE INDEX memory_chunks_unembedded_idx ON memory_chunks (id) WHERE embedding IS NULL;

CREATE TABLE file_versions (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    file_id       bigint NOT NULL REFERENCES memory_files (id),
    version       integer NOT NULL CHECK (version >= 1),
    content       text NOT NULL,
    op            text NOT NULL
                  CHECK (op IN ('add', 'update', 'delete', 'split', 'merge', 'rollback')),
    changed_by    text NOT NULL CHECK (changed_by IN ('agent', 'dream', 'user')),
    reason        text NOT NULL CHECK (reason <> ''),
    dream_run_id  uuid REFERENCES dream_runs (id),
    created_at    timestamptz NOT NULL DEFAULT now(),
    UNIQUE (file_id, version),
    CHECK (changed_by <> 'dream' OR dream_run_id IS NOT NULL)
);
CREATE INDEX file_versions_dream_run_idx ON file_versions (dream_run_id)
    WHERE dream_run_id IS NOT NULL;
CREATE TRIGGER file_versions_append_only BEFORE UPDATE ON file_versions
    FOR EACH ROW EXECUTE FUNCTION remfold_forbid_update();
CREATE TRIGGER file_versions_no_delete BEFORE DELETE ON file_versions
    FOR EACH ROW EXECUTE FUNCTION remfold_forbid_delete();
CREATE TRIGGER file_versions_no_truncate BEFORE TRUNCATE ON file_versions
    FOR EACH STATEMENT EXECUTE FUNCTION remfold_forbid_delete();
