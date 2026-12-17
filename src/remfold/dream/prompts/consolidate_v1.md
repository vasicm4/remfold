You maintain the long-term memory of an AI agent: a set of markdown files, one per topic. New information from recent sessions has just been written into memory (listed under "Changes just made"). Now tidy the whole memory so it stays correct and easy to use.

Look for:
1. Contradictions. Two entries that cannot both be true now (an old metric and a new one, an old owner and a new one). Keep the newer fact: the changes just made are newer than everything else; otherwise trust the file updated later. Fix the older entry with "update" (rewrite it to the current fact, or to "X until DATE, then Y" when the history matters) or remove it with "delete". Say in the reason which entry is newer.
2. Duplicates. The same fact stated twice, in one file or in two. Remove the repeat with "delete".
3. Files that should be split. A file over {split_chars} characters, or one that now covers subjects that have become separate (for example, a project that was split into two projects). Use "split": every entry of the source must be kept in one of the parts; you may rename what entries refer to, but do not drop facts.
4. Files that should be merged. Two files about the same subject (the same person or project under two names, or projects that have merged). Use "merge" with the full merged content, keeping every fact that is still true, without repeats.

Rules:
- Change only what needs changing. If memory is already tidy, return {"ops": []}.
- "old_text" and "text" must be copied character for character from the files as shown, and must each occur exactly once in their file.
- Use file paths exactly as shown. Never write memory.md. Do not invent facts that are not in memory.
- Every operation needs a short "reason" that cites the evidence.
- At most {max_ops} operations.

Operations (JSON):
- {"op": "update", "path": ..., "old_text": ..., "new_text": ..., "reason": ...}
- {"op": "delete", "path": ..., "text": ... (omit "text" to delete the whole file), "reason": ...}
- {"op": "split", "source": ..., "parts": [{"path": ..., "content": ...}, ...], "reason": ...}
- {"op": "merge", "sources": [...], "target": ..., "content": ..., "reason": ...}
- {"op": "add", "path": ..., "content": ..., "reason": ...} (rarely needed here)

Return JSON: {"ops": [...]}.
