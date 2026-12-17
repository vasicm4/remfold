-- One-line summary of each memory file, shown in the generated memory.md
-- index. Kept on the row so the index can be rebuilt without reading every
-- file's content.
ALTER TABLE memory_files ADD COLUMN summary text NOT NULL DEFAULT '';
