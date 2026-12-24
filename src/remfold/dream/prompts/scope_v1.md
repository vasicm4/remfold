A user works with an AI agent on several projects. The agent has a saved rule that applies in all of them. In the session below, which ran in one project, the user said something else about it. Decide whether the user changed the rule itself, or only said how it is in this project.

Return JSON with these fields, in this order:
- "quote": the user's words about it, copied exactly from the session.
- "rule": what the user wants now, in one sentence, taken from the quote and not from the saved rule.
- "applies_to": how far the quote goes.
  - "this project" if it is about this project, codebase, repository, team or client, or what is being worked on ("we use X in here", "this one has Y"), or does not say how far it goes.
  - "all projects" if it says that it goes beyond this project ("from now on, everywhere", "in all my projects", "I changed my mind about ..."), or is about how the agent should talk or behave towards the user, not about the code.
