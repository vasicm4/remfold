-- `remfold forget` replaces text inside append-only rows. The update guards
-- now honour the same opt-in as the delete guard, for one transaction:
-- SET LOCAL remfold.allow_purge = 'on';
CREATE OR REPLACE FUNCTION remfold_forbid_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF coalesce(current_setting('remfold.allow_purge', true), '') = 'on' THEN
        RETURN NEW;
    END IF;
    RAISE EXCEPTION '% is append-only: rows cannot be changed', TG_TABLE_NAME;
END $$;

CREATE OR REPLACE FUNCTION remfold_steps_guard_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF coalesce(current_setting('remfold.allow_purge', true), '') = 'on' THEN
        RETURN NEW;
    END IF;
    IF (NEW.episode_id, NEW.namespace, NEW.seq, NEW.role, NEW.content, NEW.metadata, NEW.created_at)
       IS DISTINCT FROM
       (OLD.episode_id, OLD.namespace, OLD.seq, OLD.role, OLD.content, OLD.metadata, OLD.created_at)
    THEN
        RAISE EXCEPTION 'steps is append-only: only the embedding can be set after insert';
    END IF;
    RETURN NEW;
END $$;
