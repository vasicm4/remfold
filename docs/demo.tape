# The README demo: a decision mentioned in passing, a dream that writes it to
# memory, and a new session that knows it.
#
# Record from the repository root:   vhs docs/demo.tape   (writes docs/demo.gif)
#
# Needs: VHS (https://github.com/charmbracelet/vhs, with ttyd and ffmpeg), the
# quickstart done (database up, `remfold init`), and a hosted chat model in .env,
# so the GIF doesn't show minutes of CPU time. The README's "Without a GPU"
# section has the three lines. Each recording uses a new namespace
# (demo-<timestamp>), so it always starts from empty memory.
#
# Session 1 is worded so the agent answers instead of saving the decision itself:
# the point is to show dreaming pick it up. Checked 3 of 3 times on Mistral Small 4.

Output docs/demo.gif

Require uv

Set Shell "bash"
Set FontSize 16
Set Width 1280
Set Height 540
Set Padding 24
Set TypingSpeed 35ms
Set Theme "Catppuccin Mocha"
Set WindowBar Colorful

# Setup, not shown: a short prompt, a fresh namespace and a short alias.
Hide
Type "export PS1='> ' REMFOLD_NAMESPACE=demo-$(date +%s)" Enter
Type "alias agent='uv run python examples/openai_agents_agent.py'" Enter
Type "uv run remfold --version > /dev/null && clear" Enter
Wait@60s />\s*$/
Show

Type "uv run remfold init" Enter
Wait@60s />\s*$/
Sleep 3s
Hide
Type "clear" Enter
Show

Type "# Session 1: a team decision, mentioned in passing." Enter
Sleep 500ms
Type 'agent "Our team decided this week to report p99 latency instead of p95. In one sentence, why would a team make that switch?"'
Sleep 400ms
Enter
Wait@90s />\s*$/
Sleep 2s

Type "# Dreaming reads the session and writes what matters to memory." Enter
Sleep 500ms
Type "uv run remfold dream" Enter
Wait@180s />\s*$/
Sleep 1s
Type "uv run remfold inspect" Enter
Wait@60s />\s*$/
Sleep 3.5s
Hide
Type "clear" Enter
Show

Type "# Session 2: a new process. It only has memory to go on." Enter
Sleep 500ms
Type 'agent "Which latency percentile should my new dashboard show?"'
Sleep 400ms
Enter
Wait@90s />\s*$/
Sleep 5s
