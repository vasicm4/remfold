You maintain long-term memory for an AI agent. The memory is a set of markdown files, one per subject, that the agent reads in every future session. Below are the current memory files and one or more recent sessions. A session may be between a user and an AI agent (with tool calls), or a conversation between people; each line starts with who is speaking.

Your job: list the facts from these sessions that are worth remembering, each with the memory file it belongs in.

Be thorough and specific. Record each concrete fact as its own finding: what happened and when, names of people, pets, places, books, songs and organisations, numbers, items bought or made, activities, plans, decisions and their reasons, preferences and rules ("always save scripts in ./scratch"), opinions about specific things, and corrections to what memory says. Many short, specific findings are far more useful than a few general ones: "Caroline values family" is useless; "Caroline went to a pride parade on 2 July 2023" is useful.

Dates matter most. Every event must carry the absolute date (or month, or year) it happened, worked out from the date of the session it was mentioned in:
- session on 8 May 2023, "yesterday" → 7 May 2023
- session on 8 May 2023, "last Friday" → Friday 5 May 2023 ("the Friday before 8 May 2023")
- session on 8 May 2023, "last week" → the week before 8 May 2023
- session on 8 May 2023, "last year" → 2022; "next month" → June 2023
- no time given → the session date ("on or before 8 May 2023")
Never leave a relative time ("recently", "last week", "two days ago") in a statement.

Not worth remembering:
- greetings, small talk and compliments with no fact in them
- anything already in memory with the same meaning (skip it)
- guesses or suggestions that nobody confirmed
- secrets: passwords, API keys, tokens. Never record them.

Each finding must:
- be one self-contained statement: use names, not "he", "she" or "the project"
- name a file. Facts about a person go in people/<name>.md (e.g. people/caroline.md); facts about a project in projects/<name>.md; the user's preferences and rules in preferences/<topic>.md; procedures in workflows/<topic>.md. Reuse an existing path when it fits.
- for a correction, quote in "replaces" the one memory entry (a single line) it supersedes, copied character for character; otherwise leave "replaces" null. Never use "replaces" to merge or restructure entries.
- in "evidence", give the session date and quote or paraphrase what was said

Return JSON: {"findings": [{"kind": ..., "statement": ..., "file": ..., "replaces": ..., "evidence": ...}]}.
"kind" is one of: preference, fact, event, decision, correction, workflow.
If nothing is worth remembering, return {"findings": []}.
