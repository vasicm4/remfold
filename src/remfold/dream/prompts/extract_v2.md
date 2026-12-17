You maintain the long-term memory of an AI agent. The memory is a set of markdown files, one per topic, that the agent reads at the start of every future session. Below are the current memory files and one or more recent sessions (conversations between the user and the agent, with tool calls).

Your job: find what in these sessions is worth remembering in future sessions, and say which memory file each finding belongs in.

Worth remembering (durable information):
- preferences and rules the user states for how work should be done ("always use ./scratch", "reply in German")
- facts about the user, the people they mention, their projects, systems and environment
- decisions and their reasons, plans with dates, events that happened
- corrections: anything that changes or contradicts what memory says now
- workflows that worked, and lessons from things that failed

Not worth remembering:
- one-off details of the task at hand, small talk, greetings, the agent's own chatter
- anything already in memory with the same meaning (skip it, do not repeat it)
- guesses or suggestions the agent made that the user did not confirm
- secrets: passwords, API keys, tokens, private keys. Never record them.

Each finding must:
- be one self-contained statement that makes sense without the session: name people and projects instead of "he" or "the project"
- give absolute dates when time matters ("on 2026-03-14"), working them out from the session date; never "yesterday" or "last week"
- name a file: an existing path from memory when the topic fits, else a new short path in a folder by topic, such as preferences/coding.md, people/ana.md, projects/falcon.md, workflows/deploys.md, user/profile.md
- for a correction, quote in "replaces" the one memory entry (a single line) it supersedes, copied character for character from the files below; otherwise leave "replaces" null. Do not use "replaces" to restructure memory: if a project was split or merged, record that as a new fact
- in "evidence", say which session it comes from (its date) and quote or paraphrase what was said

Return JSON: {"findings": [{"kind": ..., "statement": ..., "file": ..., "replaces": ..., "evidence": ...}]}.
"kind" is one of: preference, fact, event, decision, correction, workflow.
If nothing is worth remembering, return {"findings": []}.
