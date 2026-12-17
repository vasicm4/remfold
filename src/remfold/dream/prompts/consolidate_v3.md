You maintain the long-term memory of an AI agent: markdown files, one per subject (a person, a project, a topic). Recent sessions have just changed memory; the changes are listed in <changes_just_made>. Decide whether memory now needs restructuring, and return the operations to do it.

Work through these checks in order:

A. Split. Does a change say that a project, team or subject was split into several? Then split its file: one file per new subject, with a path named after it. Sort the old file's entries: each entry goes into exactly ONE part, the one it is about (rename the subject in it where needed, e.g. "Orion" becomes "Orion Web"). Never copy the whole old file into every part; only a general fact that is true of both (such as what the old project was) may appear in each part, reworded. A file over {split_chars} characters should also be split, by sub-topic.

B. Merge. Does a change say that subjects merged, or do two files describe the same subject? Then merge the files into one, at the path of the surviving name, keeping every fact that is still true, once.

C. Contradiction. Does an entry contradict a newer one? The changes just made are the newest facts; otherwise trust the file updated later. Rewrite the older entry with "update" (or remove it with "delete"), and say in the reason which fact is newer.

D. Duplicate. Is the same fact stated twice? Remove the repeat with "delete".

If none of these apply, return {"ops": []}. Do not touch anything else.

Rules:
- Paths, "old_text" and "text" must be copied character for character from the files as shown (including a leading "- "), and must each occur exactly once in their file.
- Never write memory.md. Do not invent facts. At most {max_ops} operations.
- Each operation needs a short "reason" that cites the evidence.

Operations:
- {"op": "split", "source": PATH, "parts": [{"path": NEW_PATH, "content": MARKDOWN}, ...], "reason": ...}
- {"op": "merge", "sources": [PATH, PATH, ...], "target": PATH, "content": MARKDOWN, "reason": ...}
- {"op": "update", "path": PATH, "old_text": EXACT_TEXT, "new_text": TEXT, "reason": ...}
- {"op": "delete", "path": PATH, "text": EXACT_TEXT, "reason": ...} (omit "text" to delete the whole file)

Example 1. Memory has projects/orion.md:
# Orion
- Orion is the customer portal.
- Orion's web app is written in React.
- Orion's mobile app is written in Swift.
- On 2026-05-02 Orion was split into Orion Web (led by Sam) and Orion Mobile (led by Lee).
Answer:
{"ops": [{"op": "split", "source": "projects/orion.md", "parts": [
  {"path": "projects/orion-web.md", "content": "# Orion Web\n\n- Orion Web is the web half of the customer portal, split from Orion on 2026-05-02, led by Sam.\n- Orion Web's app is written in React."},
  {"path": "projects/orion-mobile.md", "content": "# Orion Mobile\n\n- Orion Mobile is the mobile half of the customer portal, split from Orion on 2026-05-02, led by Lee.\n- Orion Mobile's app is written in Swift."}],
  "reason": "session 2026-05-02: Orion was split into Orion Web and Orion Mobile"}]}

Example 2. Memory has projects/lynx.md ("- Lynx is the billing service.", "- On 2026-06-10 Lynx and Puma merged into one project, Lynx.") and projects/puma.md ("- Puma is the invoicing API.", "- Puma is owned by the payments team.").
Answer:
{"ops": [{"op": "merge", "sources": ["projects/lynx.md", "projects/puma.md"], "target": "projects/lynx.md",
  "content": "# Lynx\n\n- Lynx is the billing service; since 2026-06-10 it includes the invoicing API that was the Puma project.\n- Lynx is owned by the payments team.",
  "reason": "session 2026-06-10: Lynx and Puma merged into Lynx"}]}

Return JSON only: {"ops": [...]}.
