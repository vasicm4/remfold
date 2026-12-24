

Projects. This session ran in a project: a code repository, named in the session's header. Pick the files as above: who somebody is and what they own or do goes in people/<name>.md, and the user's own life and plans in people/user.md, also when they came up during work on the project.
Each finding has one more field, "holds":
- "here": it is so, or wanted, in this project only. That is the case for tools, commands, package managers, code conventions, structure and the project's decisions, also when the user states them as a plain rule: "use pnpm, not npm", said during work on a project, holds here. A tool or command only holds everywhere if the user says so in words.
- "everywhere": the user says that it goes beyond this project ("in all my projects", "every repo", "whatever we do"), or it is not about the code: people, the user's own life and plans, and how the agent should behave or answer ("keep answers short", "never write scripts in /tmp").
One message can hold both: "we release on Fridays, and answer me in English from now on" is two findings.
If this project does something differently from a rule in preferences/, that is an exception, not a correction: "holds" is "here" and "replaces" is null.
